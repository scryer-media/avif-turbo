//! A picture handed over as planes: what is asked of it, and how it fills
//! the encoder's frames.

use std::ops::Range;

use crate::av1::enc::prelude::{
    ChromaSampling, ColorPrimaries, Context, Frame, MatrixCoefficients, Pixel, PixelRange,
    StreamedEncoder, TransferCharacteristics,
};

use super::{
    BAND_ROWS, EncodeOptions, bands, check_size,
    still::{Format, StillRole, finish_av1, prepare_av1},
    workers::Workers,
};
use crate::{
    container::Cicp,
    error::EncodeError,
    plane::{Channel, Layout, Samples, SamplesMut},
};

/// One plane of a [`PlanarImage`].
#[derive(Clone, Copy, Debug)]
#[must_use]
pub struct InputPlane<'a> {
    samples: Samples<'a>,
    stride: usize,
}

impl<'a> InputPlane<'a> {
    /// `stride` is the distance between the starts of two rows, in samples.
    /// Samples between the end of a row and the start of the next are not
    /// read, and the last row may end with its last sample.
    pub const fn new(samples: Samples<'a>, stride: usize) -> Self {
        Self { samples, stride }
    }
}

/// What the planes of a picture to encode are: their size, layout, depth and
/// meaning. Nothing here is checked until the picture is encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[must_use]
pub struct PlanarFormat {
    width: u32,
    height: u32,
    layout: Layout,
    bit_depth: u8,
    cicp: Cicp,
    alpha: bool,
}

impl PlanarFormat {
    /// `width` and `height` are those of the picture; `bit_depth` is 8, 10 or
    /// 12.
    pub const fn new(width: u32, height: u32, layout: Layout, bit_depth: u8, cicp: Cicp) -> Self {
        Self {
            width,
            height,
            layout,
            bit_depth,
            cicp,
            alpha: false,
        }
    }

    /// Adds an alpha plane, as [`PlanarImage::with_alpha`] does.
    pub const fn with_alpha(mut self) -> Self {
        self.alpha = true;
        self
    }

    pub(super) fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// The width in pixels.
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// The height in pixels.
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// The colour planes and how their chroma is subsampled.
    pub const fn layout(&self) -> Layout {
        self.layout
    }

    /// Bits per sample.
    pub const fn bit_depth(&self) -> u8 {
        self.bit_depth
    }

    /// What the colour samples mean.
    pub const fn cicp(&self) -> Cicp {
        self.cicp
    }

    /// True when there is an alpha plane.
    pub const fn has_alpha(&self) -> bool {
        self.alpha
    }

    /// How the colour is encoded, when all that is asked for can be done.
    pub(super) fn checked(&self, options: &EncodeOptions<'_>) -> Result<Format, EncodeError> {
        check_size(self.width, self.height)?;
        options.check()?;
        Ok(Format {
            for_error: options.for_error(),
            ..self.color_format()?
        })
    }

    /// How the colour is encoded, once its bit depth and description are
    /// known to be ones AV1 has.
    fn color_format(&self) -> Result<Format, EncodeError> {
        let Cicp {
            primaries,
            transfer,
            matrix,
            full_range,
        } = self.cicp;
        if !matches!(self.bit_depth, 8 | 10 | 12) {
            return Err(EncodeError::BitDepth(self.bit_depth));
        }
        let format = Format {
            bit_depth: self.bit_depth.into(),
            chroma_sampling: match self.layout {
                Layout::I400 => ChromaSampling::Cs400,
                Layout::I420 => ChromaSampling::Cs420,
                Layout::I422 => ChromaSampling::Cs422,
                Layout::I444 => ChromaSampling::Cs444,
            },
            pixel_range: if full_range {
                PixelRange::Full
            } else {
                PixelRange::Limited
            },
            primaries: PRIMARIES
                .into_iter()
                .find(|code| *code as u16 == primaries)
                .ok_or(EncodeError::Primaries(primaries))?,
            transfer: TRANSFERS
                .into_iter()
                .find(|code| *code as u16 == transfer)
                .ok_or(EncodeError::Transfer(transfer))?,
            matrix: MATRICES
                .into_iter()
                .find(|code| *code as u16 == matrix)
                .ok_or(EncodeError::Matrix(matrix))?,
            role: StillRole::ColorPicture,
            for_error: false,
        };
        if matches!(format.matrix, MatrixCoefficients::Identity) {
            if self.layout != Layout::I444 {
                return Err(EncodeError::IdentitySubsampled);
            }
            // AV1 has no range bit for this description.
            if (primaries, transfer) == (1, 13) && !full_range {
                return Err(EncodeError::SrgbLimitedRange);
            }
        }
        Ok(format)
    }

    /// The planes of the colour.
    pub(super) fn channels(&self) -> &'static [Channel] {
        self.layout.channels()
    }

    /// The width and height of a plane; nothing when there is no such plane.
    fn plane_size(&self, channel: Channel) -> (usize, usize) {
        self.layout
            .plane_size(channel, self.width, self.height)
            .map_or((0, 0), |(width, height)| (width as usize, height as usize))
    }
}

/// A picture to encode as it is, sample for sample, with what its samples
/// mean. Nothing here is checked until [`encode_planes`](crate::encode_planes)
/// takes it.
#[derive(Clone, Copy, Debug)]
#[must_use]
pub struct PlanarImage<'a> {
    format: PlanarFormat,
    planes: &'a [InputPlane<'a>],
    alpha: Option<InputPlane<'a>>,
}

impl<'a> PlanarImage<'a> {
    /// `planes` holds the planes of `layout` in the order of
    /// [`Layout::channels`], each of the size [`Layout::plane_size`] gives.
    /// `bit_depth` is 8, with [`Samples::U8`], or 10 or 12, with
    /// [`Samples::U16`].
    pub const fn new(
        width: u32,
        height: u32,
        layout: Layout,
        bit_depth: u8,
        cicp: Cicp,
        planes: &'a [InputPlane<'a>],
    ) -> Self {
        Self {
            format: PlanarFormat::new(width, height, layout, bit_depth, cicp),
            planes,
            alpha: None,
        }
    }

    /// Adds an alpha plane of the picture's width and height, with the bit
    /// depth of the colour and always in full range: 0 is transparent and
    /// the largest value opaque. The colour is taken as not multiplied by
    /// it, and is encoded as it is under transparent pixels too.
    pub const fn with_alpha(mut self, alpha: InputPlane<'a>) -> Self {
        self.format = self.format.with_alpha();
        self.alpha = Some(alpha);
        self
    }

    /// What its planes are.
    pub const fn format(&self) -> &PlanarFormat {
        &self.format
    }

    /// The colour planes, checked.
    pub(super) fn color_views<T: Sample>(&self) -> Result<Vec<View<'a, T>>, EncodeError> {
        let channels = self.format.layout.channels();
        if self.planes.len() != channels.len() {
            return Err(EncodeError::PlaneCount {
                expected: channels.len(),
                actual: self.planes.len(),
            });
        }
        channels
            .iter()
            .zip(self.planes)
            .map(|(&channel, plane)| self.view(channel, plane))
            .collect()
    }

    /// The alpha plane, checked.
    pub(super) fn alpha_view<T: Sample>(&self) -> Result<Option<View<'a, T>>, EncodeError> {
        self.alpha
            .as_ref()
            .map(|plane| self.view(Channel::Alpha, plane))
            .transpose()
    }

    fn view<T: Sample>(
        &self,
        plane: Channel,
        input: &InputPlane<'a>,
    ) -> Result<View<'a, T>, EncodeError> {
        let samples = T::of(input.samples).ok_or(EncodeError::SampleType { plane })?;
        let (width, height) = self.format.plane_size(plane);
        let stride = input.stride;
        if stride < width {
            return Err(EncodeError::PlaneStride {
                plane,
                width,
                stride,
            });
        }
        let expected = height
            .saturating_sub(1)
            .saturating_mul(stride)
            .saturating_add(width);
        if samples.len() < expected {
            return Err(EncodeError::PlaneLength {
                plane,
                expected,
                actual: samples.len(),
            });
        }
        Ok(View { samples, stride })
    }
}

/// A sample type the encoder takes.
pub(super) trait Sample: Pixel + Into<u32> {
    /// The samples when they are of this type.
    fn of(samples: Samples<'_>) -> Option<&[Self]>;
    /// The samples when they are of this type, to write.
    fn of_mut(samples: SamplesMut<'_>) -> Option<&mut [Self]>;
    fn wrap(samples: &mut [Self]) -> SamplesMut<'_>;
}

impl Sample for u8 {
    fn of(samples: Samples<'_>) -> Option<&[Self]> {
        match samples {
            Samples::U8(samples) => Some(samples),
            Samples::U16(_) => None,
        }
    }
    fn of_mut(samples: SamplesMut<'_>) -> Option<&mut [Self]> {
        match samples {
            SamplesMut::U8(samples) => Some(samples),
            SamplesMut::U16(_) => None,
        }
    }
    fn wrap(samples: &mut [Self]) -> SamplesMut<'_> {
        SamplesMut::U8(samples)
    }
}

impl Sample for u16 {
    fn of(samples: Samples<'_>) -> Option<&[Self]> {
        match samples {
            Samples::U8(_) => None,
            Samples::U16(samples) => Some(samples),
        }
    }
    fn of_mut(samples: SamplesMut<'_>) -> Option<&mut [Self]> {
        match samples {
            SamplesMut::U8(_) => None,
            SamplesMut::U16(samples) => Some(samples),
        }
    }
    fn wrap(samples: &mut [Self]) -> SamplesMut<'_> {
        SamplesMut::U16(samples)
    }
}

/// A plane known to hold every row.
pub(super) struct View<'a, T> {
    samples: &'a [T],
    stride: usize,
}

impl<T: Sample> View<'_, T> {
    /// Copies the rows that `out` is of.
    pub fn copy_to(&self, out: &mut InputPlaneRows<'_>) {
        let width = out.width;
        for y in out.rows() {
            let row = &self.samples[y * self.stride..][..width];
            if let Some(out) = out.row_mut(y).and_then(T::of_mut) {
                out.copy_from_slice(row);
            }
        }
    }
}

/// Some rows of a picture to encode, plane by plane, for the caller of
/// [`encode_planes_rows`](crate::encode_planes_rows) to fill.
#[derive(Debug)]
pub struct InputRows<'a> {
    rows: Range<u32>,
    planes: Vec<InputPlaneRows<'a>>,
}

impl<'a> InputRows<'a> {
    /// The rows of luma, and of alpha, that these are. The first is even, and
    /// the end is even or the height of the picture, so that no row of chroma
    /// is shared with the next ones.
    pub fn rows(&self) -> Range<u32> {
        self.rows.clone()
    }

    /// The rows of one plane; `None` when there is none of that name.
    pub fn plane_mut(&mut self, channel: Channel) -> Option<&mut InputPlaneRows<'a>> {
        self.planes
            .iter_mut()
            .find(|plane| plane.channel == channel)
    }

    /// The rows of every plane, in the order of [`Layout::channels`], with
    /// those of the alpha last.
    pub fn planes_mut(&mut self) -> &mut [InputPlaneRows<'a>] {
        &mut self.planes
    }
}

/// The rows of one plane of [`InputRows`].
#[derive(Debug)]
pub struct InputPlaneRows<'a> {
    channel: Channel,
    width: usize,
    rows: Range<usize>,
    stride: usize,
    /// From the first sample of the first row to the last of the last one.
    samples: SamplesMut<'a>,
}

impl InputPlaneRows<'_> {
    /// Which plane these rows are of.
    pub fn channel(&self) -> Channel {
        self.channel
    }

    /// Samples in a row, which is the width of the plane.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Which rows of the plane these are.
    pub fn rows(&self) -> Range<usize> {
        self.rows.clone()
    }

    /// The distance between the starts of two rows in [`Self::samples_mut`].
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// The samples of all the rows, from the first of the first row to the last
    /// of the last one: [`SamplesMut::U8`] for 8 bits, else
    /// [`SamplesMut::U16`]. They hold anything until they are written. What
    /// lies between two rows is not read.
    pub fn samples_mut(&mut self) -> SamplesMut<'_> {
        self.samples.reborrow()
    }

    /// Row `y` of the plane from left to right; `None` unless it is in
    /// [`Self::rows`].
    pub fn row_mut(&mut self, y: usize) -> Option<SamplesMut<'_>> {
        if !self.rows.contains(&y) {
            return None;
        }
        let start = (y - self.rows.start) * self.stride;
        let width = self.width;
        self.samples.reborrow().get(start..start + width)
    }
}

/// What writes the samples of some rows.
pub(super) type Fill<'f, E> = dyn FnMut(&mut InputRows<'_>) -> Result<(), E> + 'f;

/// The rows of some planes in the encoder's frame, whose first row is `first`.
pub(super) fn plane_rows<'f, T: Sample>(
    format: &PlanarFormat,
    channels: &[Channel],
    frame: &'f mut Frame<T>,
    first: usize,
    rows: &Range<usize>,
) -> impl Iterator<Item = InputPlaneRows<'f>> {
    channels
        .iter()
        .zip(&mut frame.planes)
        .map(move |(&channel, plane)| {
            let (width, height) = format.plane_size(channel);
            let stride = plane.cfg.stride;
            let down = plane.cfg.ydec;
            let rows = rows.start >> down..height.min(rows.end.div_ceil(1 << down));
            // The encoder's planes have no margin above or to the left.
            let samples = &mut plane.data[(rows.start - (first >> down)) * stride..];
            InputPlaneRows {
                channel,
                width,
                stride,
                samples: T::wrap(&mut samples[..(rows.len() - 1) * stride + width]),
                rows,
            }
        })
}

/// Has `fill` write some rows, and checks them.
pub(super) fn fill_rows<T: Sample, E: From<EncodeError>>(
    format: &PlanarFormat,
    rows: Range<usize>,
    planes: Vec<InputPlaneRows<'_>>,
    fill: &mut Fill<'_, E>,
) -> Result<(), E> {
    let limit = 1u32 << format.bit_depth;
    let mut band = InputRows {
        // A side is at most `MAX_DIMENSION`.
        rows: rows.start as u32..rows.end as u32,
        planes,
    };
    fill(&mut band)?;
    for plane in &mut band.planes {
        for y in plane.rows() {
            let row = plane.row_mut(y).and_then(T::of_mut).unwrap_or_default();
            if row.iter().any(|&sample| Into::<u32>::into(sample) >= limit) {
                let plane = plane.channel;
                return Err(EncodeError::SampleValue { plane }.into());
            }
        }
    }
    Ok(())
}

/// One picture of a file, the colour or the alpha.
pub(super) struct Item<'c, T: Pixel> {
    /// What its planes are to the caller.
    pub channels: &'c [Channel],
    pub encoder: Context<T>,
}

/// The AV1 data of each item. Its planes are held as a whole, and `fill` is
/// asked for every row once.
pub(super) fn encode_gathered<T: Sample, E: From<EncodeError>>(
    format: &PlanarFormat,
    items: Vec<Item<'_, T>>,
    workers: &Workers,
    fill: &mut Fill<'_, E>,
) -> Result<Vec<Vec<u8>>, E> {
    let mut frames: Vec<_> = items.iter().map(|item| item.encoder.new_frame()).collect();
    for rows in bands(0..format.height as usize) {
        let planes = items.iter().zip(&mut frames);
        let planes = planes
            .flat_map(|(item, frame)| plane_rows(format, item.channels, frame, 0, &rows))
            .collect();
        fill_rows::<T, E>(format, rows, planes, fill)?;
    }
    let filled = items.into_iter().zip(frames).collect();
    let coded = workers.map(filled, |(item, frame): (Item<'_, T>, Frame<T>)| {
        finish_av1(prepare_av1(item.encoder, frame)?)
    });
    Ok(coded?)
}

/// As [`encode_gathered`], but where the settings allow it only the planes of
/// the tiles being coded are held. `fill` is then asked for all rows twice, the
/// first time for no more than the luma and the alpha.
pub(super) fn encode_refilled<T: Sample, E: From<EncodeError>>(
    format: &PlanarFormat,
    items: Vec<Item<'_, T>>,
    workers: &Workers,
    fill: &mut Fill<'_, E>,
) -> Result<Vec<Vec<u8>>, E> {
    let coders = items.iter().map(|item| StreamedEncoder::new(&item.encoder));
    let coders = coders.collect::<Option<Vec<_>>>().filter(|coders| {
        // The tiles of 4:2:2 can differ from those of the alpha.
        let rows = |coder: &StreamedEncoder<T>| coder.tile_rows().collect::<Vec<_>>();
        let first = coders.first().map(rows).unwrap_or_default();
        first.len() > 1 && coders.iter().all(|coder| rows(coder) == first)
    });
    let Some(mut coders) = coders else {
        return encode_gathered(format, items, workers, fill);
    };
    let channels: Vec<_> = items.into_iter().map(|item| item.channels).collect();

    let mut frames: Vec<_> = (coders.iter())
        .map(|coder| coder.new_frame(BAND_ROWS))
        .collect();
    for rows in bands(0..format.height as usize) {
        let planes = (channels.iter().zip(&mut frames))
            .flat_map(|(channels, frame)| {
                plane_rows(format, &channels[..1], frame, rows.start, &rows)
            })
            .collect();
        fill_rows::<T, E>(format, rows.clone(), planes, fill)?;
        for (coder, frame) in coders.iter_mut().zip(&mut frames) {
            coder.survey(rows.clone(), frame);
        }
    }
    drop(frames);
    StreamedEncoder::encode(coders, workers.pool(), |tiles, frames| {
        for rows in bands(tiles.clone()) {
            let planes = (channels.iter().zip(&mut *frames))
                .flat_map(|(channels, frame)| {
                    plane_rows(format, channels, frame, tiles.start, &rows)
                })
                .collect();
            fill_rows::<T, E>(format, rows, planes, fill)?;
        }
        Ok(())
    })
}

/// The codes AV1 defines; the others are reserved.
const PRIMARIES: [ColorPrimaries; 12] = [
    ColorPrimaries::BT709,
    ColorPrimaries::Unspecified,
    ColorPrimaries::BT470M,
    ColorPrimaries::BT470BG,
    ColorPrimaries::BT601,
    ColorPrimaries::SMPTE240,
    ColorPrimaries::GenericFilm,
    ColorPrimaries::BT2020,
    ColorPrimaries::XYZ,
    ColorPrimaries::SMPTE431,
    ColorPrimaries::SMPTE432,
    ColorPrimaries::EBU3213,
];

const TRANSFERS: [TransferCharacteristics; 17] = [
    TransferCharacteristics::BT709,
    TransferCharacteristics::Unspecified,
    TransferCharacteristics::BT470M,
    TransferCharacteristics::BT470BG,
    TransferCharacteristics::BT601,
    TransferCharacteristics::SMPTE240,
    TransferCharacteristics::Linear,
    TransferCharacteristics::Log100,
    TransferCharacteristics::Log100Sqrt10,
    TransferCharacteristics::IEC61966,
    TransferCharacteristics::BT1361,
    TransferCharacteristics::SRGB,
    TransferCharacteristics::BT2020_10Bit,
    TransferCharacteristics::BT2020_12Bit,
    TransferCharacteristics::SMPTE2084,
    TransferCharacteristics::SMPTE428,
    TransferCharacteristics::HLG,
];

const MATRICES: [MatrixCoefficients; 14] = [
    MatrixCoefficients::Identity,
    MatrixCoefficients::BT709,
    MatrixCoefficients::Unspecified,
    MatrixCoefficients::FCC,
    MatrixCoefficients::BT470BG,
    MatrixCoefficients::BT601,
    MatrixCoefficients::SMPTE240,
    MatrixCoefficients::YCgCo,
    MatrixCoefficients::BT2020NCL,
    MatrixCoefficients::BT2020CL,
    MatrixCoefficients::SMPTE2085,
    MatrixCoefficients::ChromatNCL,
    MatrixCoefficients::ChromatCL,
    MatrixCoefficients::ICtCp,
];
