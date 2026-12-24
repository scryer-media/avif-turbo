//! The decoded samples as the file stores them, a few rows at a time while
//! the AV1 decoder works.

use std::ops::Range;

use rav1d::PlanarImageComponent;

use super::{
    Layer, check_planes,
    convert::Planes,
    decode_av1,
    planes::{CodedPlanes, Format, sample_slice},
    still::stream,
};
use crate::{
    av1::SequenceHeader,
    container::Image,
    error::{Av1Error, DecodeError, Stop},
    plane::{Channel, Layout, Samples},
};

/// The rows of luma that are put together at a time from tiles that lie side
/// by side. An even number, so that they have whole rows of chroma.
const JOINED_ROWS: usize = 64;

/// Some rows of the colour or of the alpha of a picture, plane by plane, as
/// the file stores them: before any [`Transform`](crate::Transform), and
/// before the matrix. [`Still::decode_rows`](crate::Still::decode_rows) hands
/// them out.
#[derive(Clone, Debug)]
pub struct CodedRows<'a> {
    width: u32,
    height: u32,
    bit_depth: u8,
    format: Format,
    rows: Range<u32>,
    planes: Vec<PlaneRows<'a>>,
}

impl<'a> CodedRows<'a> {
    /// The width of the whole picture in luma samples, before any crop or
    /// rotation.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// The height of the whole picture in luma samples, before any crop or
    /// rotation.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// The rows of luma, or of alpha, that these are. In [`Layout::I420`] the
    /// first is even, and the end is even or the height of the picture, so
    /// that no row of chroma is shared with the next ones.
    pub fn rows(&self) -> Range<u32> {
        self.rows.clone()
    }

    /// Bits per sample: 8, 10 or 12. Colour and alpha may differ.
    pub fn bit_depth(&self) -> u8 {
        self.bit_depth
    }

    /// The planes there are and how chroma is subsampled; alpha is
    /// [`Layout::I400`].
    pub fn layout(&self) -> Layout {
        self.format.layout
    }

    /// Samples use the full range of their bit depth, and not the limited
    /// range that starts at 16 in 8 bits.
    pub fn is_full_range(&self) -> bool {
        self.format.full_range
    }

    /// True for rows of alpha, whose only plane is [`Channel::Alpha`].
    pub fn is_alpha(&self) -> bool {
        self.format.channels == [Channel::Alpha]
    }

    /// The rows of one plane; `None` when there is none of that name.
    pub fn plane(&self, channel: Channel) -> Option<&PlaneRows<'a>> {
        self.planes.iter().find(|plane| plane.channel == channel)
    }

    /// The rows of every plane, luma first.
    pub fn planes(&self) -> &[PlaneRows<'a>] {
        &self.planes
    }
}

/// The rows of one plane of [`CodedRows`].
#[derive(Clone, Debug)]
pub struct PlaneRows<'a> {
    channel: Channel,
    width: usize,
    rows: Range<usize>,
    stride: usize,
    /// From the first sample of the first row to the last of the last one.
    samples: Samples<'a>,
}

impl<'a> PlaneRows<'a> {
    /// `samples` starts with the first of `rows`; what it holds past the last
    /// one is left out.
    fn new(
        channel: Channel,
        width: usize,
        rows: Range<usize>,
        samples: Samples<'a>,
        stride: usize,
    ) -> Result<Self, DecodeError> {
        let len = match rows.len() {
            0 => 0,
            count => stride * (count - 1) + width,
        };
        let samples = samples
            .get(0..len)
            .filter(|_| stride >= width)
            .ok_or(Av1Error::Planes)?;
        Ok(Self {
            channel,
            width,
            rows,
            stride,
            samples,
        })
    }

    /// Which plane these rows are of.
    pub fn channel(&self) -> Channel {
        self.channel
    }

    /// Samples in a row, which is the width of the plane.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Which rows of the plane these are. The next ones handed out start
    /// where these end, and the last ones end at the height of the plane.
    pub fn rows(&self) -> Range<usize> {
        self.rows.clone()
    }

    /// The distance between the starts of two rows in [`Self::samples`].
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// The samples of all the rows, from the first of the first row to the
    /// last of the last one: [`Samples::U8`] for 8 bits, else
    /// [`Samples::U16`]. What lies between two rows means nothing.
    pub fn samples(&self) -> Samples<'a> {
        self.samples
    }

    /// Row `y` of the plane from left to right; `None` unless it is in
    /// [`Self::rows`].
    pub fn row(&self, y: usize) -> Option<Samples<'a>> {
        if !self.rows.contains(&y) {
            return None;
        }
        let start = (y - self.rows.start) * self.stride;
        self.samples.get(start..start + self.width)
    }
}

type Take<'t> = dyn FnMut(&CodedRows<'_>) -> Result<(), Stop> + 't;

/// Decodes `image` and hands its rows to `take` from the top down, each once.
pub(super) fn hand_out(
    image: &Image<'_>,
    header: &SequenceHeader,
    format: Format,
    threads: u16,
    take: &mut Take<'_>,
) -> Result<(), DecodeError> {
    let columns = image.columns.max(1) as usize;
    let tile = image.coded.first().ok_or(Av1Error::Planes)?;
    let tile_size = (tile.width as usize, tile.height as usize);
    format.check_grid(columns, image.cells.len().div_ceil(columns), tile_size)?;
    let picture = CodedRows {
        width: image.width,
        height: image.height,
        bit_depth: header.bit_depth,
        format,
        rows: 0..0,
        planes: Vec::new(),
    };
    if columns == 1 {
        one_below_the_other(image, header, &picture, threads, take)
    } else {
        side_by_side(image, header, &picture, threads, take)
    }
}

/// Stills as wide as the picture: their rows are handed out as the decoder
/// finishes them.
fn one_below_the_other(
    image: &Image<'_>,
    header: &SequenceHeader,
    picture: &CodedRows<'_>,
    threads: u16,
    take: &mut Take<'_>,
) -> Result<(), DecodeError> {
    let mut top = 0;
    for &cell in &image.cells {
        let still = image.coded.get(cell).ok_or(Av1Error::Planes)?;
        stream(still, threads, |rows| {
            check_planes(&Planes::of_rows(rows)?, rows.bit_depth(), header)?;
            let Range { start, end } = rows.rows();
            // The picture is cut from the grid.
            let end = (top + end).min(picture.height);
            let start = top + start;
            if start >= end {
                return Ok(());
            }
            picture.hand(start..end, take, |channel| {
                let component = match channel {
                    Channel::Luma | Channel::Alpha => PlanarImageComponent::Y,
                    Channel::Cb => PlanarImageComponent::U,
                    Channel::Cr => PlanarImageComponent::V,
                };
                let stride = rows.stride(component) as usize;
                sample_slice(rows.plane(component), stride, rows.bit_depth())
            })
        })?;
        top += still.height;
    }
    Ok(())
}

/// A grid with stills side by side: the decoder makes one after the other, so
/// each row of them is held whole while its rows are put together.
fn side_by_side(
    image: &Image<'_>,
    header: &SequenceHeader,
    picture: &CodedRows<'_>,
    threads: u16,
    take: &mut Take<'_>,
) -> Result<(), DecodeError> {
    let columns = image.columns as usize;
    let mut top = 0;
    for shown in image.cells.chunks(columns) {
        // The stills of this row, each once.
        let mut stills = shown.to_vec();
        stills.sort_unstable();
        stills.dedup();
        let place = |cell| stills.binary_search(cell).map_err(|_| Av1Error::Planes);
        let cells = shown.iter().map(place).collect::<Result<Vec<_>, _>>()?;
        let mut decoded = Vec::with_capacity(stills.len());
        for &still in &stills {
            let still = decode_av1(image.coded.get(still).ok_or(Av1Error::Planes)?, threads)?;
            check_planes(&Planes::of(&still)?, still.bit_depth(), header)?;
            decoded.push(still);
        }
        let tile = image.coded.first().ok_or(Av1Error::Planes)?;
        let bottom = (top + tile.height).min(picture.height);
        let layer = Layer {
            header: *header,
            width: image.width as usize,
            height: (bottom - top) as usize,
            columns,
            tile_width: tile.width as usize,
            tile_height: tile.height as usize,
            stills: decoded,
            cells,
        };
        let planes = CodedPlanes::of(&layer, picture.format)?;
        let mut joined = vec![Joined::default(); planes.planes().len()];
        for start in (top..bottom).step_by(JOINED_ROWS) {
            let end = bottom.min(start + JOINED_ROWS as u32);
            for (plane, joined) in planes.planes().iter().zip(&mut joined) {
                let rows = picture
                    .format
                    .plane_rows(plane.channel(), start - top..end - top)?;
                joined.clear();
                for piece in rows.flat_map(|y| plane.row(y)) {
                    joined.extend(piece);
                }
            }
            picture.hand(start..end, take, |channel| {
                let at = planes.planes().iter().position(|p| p.channel() == channel);
                let at = at.ok_or(Av1Error::Planes)?;
                let samples = joined[at].samples(header.bit_depth);
                Ok((samples, planes.planes()[at].width()))
            })?;
        }
        top = bottom;
    }
    Ok(())
}

impl CodedRows<'_> {
    /// Hands `rows` of this picture to `take`. `plane` gives the samples of a
    /// plane, starting with the first of its rows, and their stride.
    fn hand<'a>(
        &self,
        rows: Range<u32>,
        take: &mut Take<'_>,
        plane: impl Fn(Channel) -> Result<(Samples<'a>, usize), DecodeError>,
    ) -> Result<(), DecodeError> {
        let planes = self.format.channels.iter().map(|&channel| {
            let (width, _) = (self.format.layout)
                .plane_size(channel, self.width, self.height)
                .ok_or(Av1Error::Planes)?;
            let (samples, stride) = plane(channel)?;
            let rows = self.format.plane_rows(channel, rows.clone())?;
            PlaneRows::new(channel, width as usize, rows, samples, stride)
        });
        let given = CodedRows {
            planes: planes.collect::<Result<_, DecodeError>>()?,
            rows,
            ..*self
        };
        take(&given).map_err(DecodeError::Stopped)
    }
}

/// Rows of a plane without a gap between them. Only one of the two is used.
#[derive(Clone, Default)]
struct Joined {
    bytes: Vec<u8>,
    words: Vec<u16>,
}

impl Joined {
    fn clear(&mut self) {
        self.bytes.clear();
        self.words.clear();
    }

    fn extend(&mut self, samples: Samples<'_>) {
        match samples {
            Samples::U8(samples) => self.bytes.extend_from_slice(samples),
            Samples::U16(samples) => self.words.extend_from_slice(samples),
        }
    }

    fn samples(&self, bit_depth: u8) -> Samples<'_> {
        if bit_depth == 8 {
            Samples::U8(&self.bytes)
        } else {
            Samples::U16(&self.words)
        }
    }
}
