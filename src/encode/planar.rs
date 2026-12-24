//! A picture handed over as planes: what is asked of it, and how it fills
//! the encoder's frames.

use rav1e::prelude::{
    ChromaSampling, ColorPrimaries, Frame, MatrixCoefficients, Pixel, PixelRange,
    TransferCharacteristics,
};

use super::still::{Format, StillRole};
use crate::{
    container::Cicp,
    error::EncodeError,
    plane::{Channel, Layout, Samples},
};

/// One plane of a [`PlanarImage`].
#[derive(Clone, Copy, Debug)]
pub struct InputPlane<'a> {
    samples: Samples<'a>,
    stride: usize,
}

impl<'a> InputPlane<'a> {
    /// `stride` is the distance between the starts of two rows, in samples.
    /// Samples between the end of a row and the start of the next are not
    /// read, and the last row may end with its last sample.
    pub fn new(samples: Samples<'a>, stride: usize) -> Self {
        Self { samples, stride }
    }
}

/// A picture to encode as it is, sample for sample, with what its samples
/// mean. Nothing here is checked until [`encode_planes`](crate::encode_planes)
/// takes it.
#[derive(Clone, Copy, Debug)]
pub struct PlanarImage<'a> {
    width: u32,
    height: u32,
    layout: Layout,
    bit_depth: u8,
    cicp: Cicp,
    planes: &'a [InputPlane<'a>],
    alpha: Option<InputPlane<'a>>,
}

impl<'a> PlanarImage<'a> {
    /// `planes` holds the planes of `layout` in the order of
    /// [`Layout::channels`], each of the size [`Layout::plane_size`] gives.
    /// `bit_depth` is 8, with [`Samples::U8`], or 10 or 12, with
    /// [`Samples::U16`].
    pub fn new(
        width: u32,
        height: u32,
        layout: Layout,
        bit_depth: u8,
        cicp: Cicp,
        planes: &'a [InputPlane<'a>],
    ) -> Self {
        Self {
            width,
            height,
            layout,
            bit_depth,
            cicp,
            planes,
            alpha: None,
        }
    }

    /// Adds an alpha plane of the picture's width and height, with the bit
    /// depth of the colour and always in full range: 0 is transparent and
    /// the largest value opaque. The colour is taken as not multiplied by
    /// it, and is encoded as it is under transparent pixels too.
    pub fn with_alpha(mut self, alpha: InputPlane<'a>) -> Self {
        self.alpha = Some(alpha);
        self
    }

    pub(super) fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub(super) fn cicp(&self) -> Cicp {
        self.cicp
    }

    /// How the colour is encoded, once its bit depth and description are
    /// known to be ones AV1 has.
    pub(super) fn color_format(&self) -> Result<Format, EncodeError> {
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

    /// The colour planes, checked.
    pub(super) fn color_views<T: Sample>(&self) -> Result<Vec<View<'a, T>>, EncodeError> {
        let channels = self.layout.channels();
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
        let (width, height) = self
            .layout
            .plane_size(plane, self.width, self.height)
            .map_or((0, 0), |(width, height)| (width as usize, height as usize));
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
        let view = View {
            samples,
            stride,
            width,
            height,
        };
        let limit = 1u32 << self.bit_depth;
        if view
            .rows()
            .flatten()
            .any(|&sample| Into::<u32>::into(sample) >= limit)
        {
            return Err(EncodeError::SampleValue { plane });
        }
        Ok(view)
    }
}

/// A sample type the encoder takes.
pub(super) trait Sample: Pixel + Into<u32> {
    /// The samples when they are of this type.
    fn of(samples: Samples<'_>) -> Option<&[Self]>;
}

impl Sample for u8 {
    fn of(samples: Samples<'_>) -> Option<&[Self]> {
        match samples {
            Samples::U8(samples) => Some(samples),
            Samples::U16(_) => None,
        }
    }
}

impl Sample for u16 {
    fn of(samples: Samples<'_>) -> Option<&[Self]> {
        match samples {
            Samples::U8(_) => None,
            Samples::U16(samples) => Some(samples),
        }
    }
}

/// A plane known to hold every row, with samples of its bit depth.
pub(super) struct View<'a, T> {
    samples: &'a [T],
    stride: usize,
    width: usize,
    height: usize,
}

impl<'a, T: Sample> View<'a, T> {
    fn rows(&self) -> impl Iterator<Item = &'a [T]> {
        let width = self.width;
        self.samples
            .chunks(self.stride.max(1))
            .take(self.height)
            .filter_map(move |row| row.get(..width))
    }
}

/// Copies planes into the encoder's frame.
pub(super) fn fill_planes<T: Sample>(frame: &mut Frame<T>, views: &[View<'_, T>]) {
    for (plane, view) in frame.planes.iter_mut().zip(views) {
        let mut slice = plane.mut_slice(Default::default());
        for (out, row) in slice.rows_iter_mut().zip(view.rows()) {
            for (out, sample) in out.iter_mut().zip(row) {
                *out = *sample;
            }
        }
    }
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
