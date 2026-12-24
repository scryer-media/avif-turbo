//! The decoded samples as the file stores them, a few rows at a time while
//! the AV1 decoder works.

use std::ops::Range;

use rav1d::{PlanarImageComponent, Rows};

use super::{
    check_planes,
    convert::Planes,
    planes::{Format, sample_slice},
    still::stream,
};
use crate::{
    av1::SequenceHeader,
    container::Image,
    error::{Av1Error, DecodeError, Stop},
    plane::{Channel, Layout, Samples},
};

/// The rows of luma that are handed out at a time from tiles that lie side by
/// side. An even number, so that they have whole rows of chroma.
const HANDED_ROWS: usize = 64;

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
            picture.hand(start..end, take, |channel| plane_of(rows, channel))
        })?;
        top += still.height;
    }
    Ok(())
}

/// A grid with stills side by side: the decoder makes one after the other, so
/// one row of them is put together at a time, from the rows it hands out.
fn side_by_side(
    image: &Image<'_>,
    header: &SequenceHeader,
    picture: &CodedRows<'_>,
    threads: u16,
    take: &mut Take<'_>,
) -> Result<(), DecodeError> {
    let columns = image.columns as usize;
    let tile = image.coded.first().ok_or(Av1Error::Planes)?;
    let mut strips = (picture.format.channels.iter())
        .map(|&channel| Strip::new(picture, channel, tile.width))
        .collect::<Result<Vec<_>, _>>()?;
    let mut top = 0;
    for shown in image.cells.chunks(columns) {
        let bottom = (top + tile.height).min(picture.height);
        for strip in &mut strips {
            strip.make_room(header.bit_depth, 0..bottom - top, picture.format)?;
        }
        for (column, &cell) in shown.iter().enumerate() {
            // One that is there twice is decoded once.
            if shown[..column].contains(&cell) {
                continue;
            }
            stream(
                image.coded.get(cell).ok_or(Av1Error::Planes)?,
                threads,
                |rows| {
                    check_planes(&Planes::of_rows(rows)?, rows.bit_depth(), header)?;
                    // The picture is cut from the grid.
                    let Range { start, end } = rows.rows();
                    let range = start..end.min(bottom - top);
                    if range.is_empty() {
                        return Ok(());
                    }
                    for strip in &mut strips {
                        let from = plane_of(rows, strip.channel)?;
                        let range = picture.format.plane_rows(strip.channel, range.clone())?;
                        let columns = shown.iter().enumerate().filter(|&(_, &c)| c == cell);
                        for (column, _) in columns {
                            strip.put(column, range.clone(), from)?;
                        }
                    }
                    Ok(())
                },
            )?;
        }
        for start in (top..bottom).step_by(HANDED_ROWS) {
            let end = bottom.min(start + HANDED_ROWS as u32);
            picture.hand(start..end, take, |channel| {
                let strip = strips.iter().find(|strip| strip.channel == channel);
                let strip = strip.ok_or(Av1Error::Planes)?;
                let rows = (picture.format).plane_rows(channel, start - top..end - top)?;
                let samples = strip.samples(header.bit_depth);
                let samples = samples.get(rows.start * strip.width..samples.len());
                Ok((samples.ok_or(Av1Error::Planes)?, strip.width))
            })?;
        }
        top = bottom;
    }
    Ok(())
}

/// The samples of a plane in `rows`, and the distance between two rows.
fn plane_of<'a>(rows: &'a Rows<'_>, channel: Channel) -> Result<(Samples<'a>, usize), DecodeError> {
    let component = match channel {
        Channel::Luma | Channel::Alpha => PlanarImageComponent::Y,
        Channel::Cb => PlanarImageComponent::U,
        Channel::Cr => PlanarImageComponent::V,
    };
    let stride = rows.stride(component) as usize;
    sample_slice(rows.plane(component), stride, rows.bit_depth())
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

/// One plane of a row of tiles, put together and as wide as the picture. Only
/// one of the two buffers is used.
struct Strip {
    channel: Channel,
    width: usize,
    tile_width: usize,
    bytes: Vec<u8>,
    words: Vec<u16>,
}

impl Strip {
    fn new(
        picture: &CodedRows<'_>,
        channel: Channel,
        tile_width: u32,
    ) -> Result<Self, DecodeError> {
        let width = |of| picture.format.layout.plane_size(channel, of, 1);
        let (width, _) = width(picture.width).ok_or(Av1Error::Planes)?;
        let (across, _) = (picture.format.layout.shifts(channel)).ok_or(Av1Error::Planes)?;
        Ok(Self {
            channel,
            width: width as usize,
            tile_width: tile_width.div_ceil(1 << across) as usize,
            bytes: Vec::new(),
            words: Vec::new(),
        })
    }

    /// Makes it as high as `rows` of luma are. They are rows of the picture,
    /// whose size was held to the caller's limit.
    fn make_room(
        &mut self,
        bit_depth: u8,
        rows: Range<u32>,
        format: Format,
    ) -> Result<(), DecodeError> {
        let len = self.width * format.plane_rows(self.channel, rows)?.len();
        if bit_depth == 8 {
            self.bytes.resize(len, 0);
        } else {
            self.words.resize(len, 0);
        }
        Ok(())
    }

    /// Copies `rows` of the tile in `column`, the first of which is where
    /// `from` starts.
    fn put(
        &mut self,
        column: usize,
        rows: Range<usize>,
        (from, stride): (Samples<'_>, usize),
    ) -> Result<(), DecodeError> {
        fn copy<T: Copy>(to: &mut [T], from: &[T]) -> Option<()> {
            (to.len() == from.len()).then(|| to.copy_from_slice(from))
        }
        let left = column * self.tile_width;
        // The picture is cut from the grid.
        let Some(len) = self.width.checked_sub(left) else {
            return Ok(());
        };
        let len = len.min(self.tile_width);
        for (index, y) in rows.enumerate() {
            let samples = from.get(index * stride..index * stride + len);
            let place = y * self.width + left..y * self.width + left + len;
            match samples {
                Some(Samples::U8(from)) => self.bytes.get_mut(place).and_then(|to| copy(to, from)),
                Some(Samples::U16(from)) => self.words.get_mut(place).and_then(|to| copy(to, from)),
                None => None,
            }
            .ok_or(Av1Error::Planes)?;
        }
        Ok(())
    }

    fn samples(&self, bit_depth: u8) -> Samples<'_> {
        if bit_depth == 8 {
            Samples::U8(&self.bytes)
        } else {
            Samples::U16(&self.words)
        }
    }
}
