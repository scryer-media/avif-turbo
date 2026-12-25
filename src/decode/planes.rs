//! The decoded samples as the file stores them, borrowed from the decoder.

use std::ops::Range;

use crate::av1::dec::{Picture as Planar, PlanarImageComponent};

use super::Layer;
use crate::{
    av1::SequenceHeader,
    error::{Av1Error, DecodeError, Malformed},
    plane::{Channel, Layout, Samples},
};

/// What the planes of a colour or of an alpha picture are.
#[derive(Clone, Copy, Debug)]
pub(super) struct Format {
    pub layout: Layout,
    pub channels: &'static [Channel],
    pub full_range: bool,
}

impl Format {
    pub fn color(header: &SequenceHeader, full_range: bool) -> Self {
        let layout = match (header.monochrome, header.subsampling) {
            (true, _) => Layout::I400,
            (false, (true, true)) => Layout::I420,
            (false, (true, false)) => Layout::I422,
            (false, (false, _)) => Layout::I444,
        };
        Self {
            layout,
            channels: layout.channels(),
            full_range,
        }
    }

    /// The luma of an alpha picture; any chroma in it means nothing.
    pub fn alpha(header: &SequenceHeader) -> Self {
        Self {
            layout: Layout::I400,
            channels: &[Channel::Alpha],
            full_range: header.cicp.full_range,
        }
    }

    /// Refuses a grid of tiles whose chroma does not make up one plane: that
    /// of a tile of odd size covers a sample of the next one.
    pub fn check_grid(
        self,
        columns: usize,
        rows: usize,
        (tile_width, tile_height): (usize, usize),
    ) -> Result<(), DecodeError> {
        let splits =
            |tiles: usize, side: usize, shift| tiles > 1 && !side.is_multiple_of(1usize << shift);
        for &channel in self.channels {
            let (across, down) = self.layout.shifts(channel).ok_or(Av1Error::Planes)?;
            if splits(columns, tile_width, across) || splits(rows, tile_height, down) {
                return Err(Malformed::GridChroma.into());
            }
        }
        Ok(())
    }

    /// The rows of a plane that go with `rows` of luma, whose start is even.
    pub fn plane_rows(
        self,
        channel: Channel,
        rows: Range<u32>,
    ) -> Result<Range<usize>, DecodeError> {
        let (_, down) = self.layout.shifts(channel).ok_or(Av1Error::Planes)?;
        Ok((rows.start >> down) as usize..rows.end.div_ceil(1 << down) as usize)
    }
}

/// The colour or the alpha of a decoded picture, plane by plane, as the file
/// stores it: before any [`Transform`](crate::Transform), and before the
/// matrix.
#[derive(Clone, Debug)]
pub struct CodedPlanes<'a> {
    width: u32,
    height: u32,
    bit_depth: u8,
    layout: Layout,
    full_range: bool,
    planes: Vec<CodedPlane<'a>>,
}

impl<'a> CodedPlanes<'a> {
    pub(super) fn color(layer: &'a Layer, full_range: bool) -> Result<Self, DecodeError> {
        Self::of(layer, Format::color(&layer.header, full_range))
    }

    pub(super) fn alpha(layer: &'a Layer) -> Result<Self, DecodeError> {
        Self::of(layer, Format::alpha(&layer.header))
    }

    pub(super) fn of(layer: &'a Layer, format: Format) -> Result<Self, DecodeError> {
        let rows = layer.cells.len().div_ceil(layer.columns.max(1));
        let tile = (layer.tile_width, layer.tile_height);
        format.check_grid(layer.columns, rows, tile)?;
        Ok(Self {
            width: layer.width as u32,
            height: layer.height as u32,
            bit_depth: layer.header.bit_depth,
            layout: format.layout,
            full_range: format.full_range,
            planes: format
                .channels
                .iter()
                .map(|&channel| CodedPlane::of(layer, format.layout, channel))
                .collect::<Result<_, _>>()?,
        })
    }

    /// The width in luma samples, before any crop or rotation.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// The height in luma samples, before any crop or rotation.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Bits per sample: 8, 10 or 12. Colour and alpha may differ.
    pub fn bit_depth(&self) -> u8 {
        self.bit_depth
    }

    /// The planes there are and how chroma is subsampled; an alpha picture
    /// is [`Layout::I400`].
    pub fn layout(&self) -> Layout {
        self.layout
    }

    /// Samples use the full range of their bit depth, and not the limited
    /// range that starts at 16 in 8 bits.
    pub fn is_full_range(&self) -> bool {
        self.full_range
    }

    /// One plane; `None` when there is none of that name. An alpha picture
    /// has only [`Channel::Alpha`].
    pub fn plane(&self, channel: Channel) -> Option<&CodedPlane<'a>> {
        self.planes.iter().find(|plane| plane.channel == channel)
    }

    /// Every plane, luma first.
    pub fn planes(&self) -> &[CodedPlane<'a>] {
        &self.planes
    }
}

/// One plane of a [`CodedPlanes`].
#[derive(Clone, Debug)]
pub struct CodedPlane<'a> {
    channel: Channel,
    width: usize,
    height: usize,
    /// The tiles in a row of the grid; 1 without one.
    columns: usize,
    tile_width: usize,
    tile_height: usize,
    /// For each cell the samples of the still it shows, and the distance
    /// between two of its rows.
    cells: Vec<(Samples<'a>, usize)>,
}

impl<'a> CodedPlane<'a> {
    fn of(layer: &'a Layer, layout: Layout, channel: Channel) -> Result<Self, DecodeError> {
        let (across, down) = layout.shifts(channel).ok_or(Av1Error::Planes)?;
        let component = match channel {
            Channel::Luma | Channel::Alpha => PlanarImageComponent::Y,
            Channel::Cb => PlanarImageComponent::U,
            Channel::Cr => PlanarImageComponent::V,
        };
        let stills = layer
            .stills
            .iter()
            .map(|still| samples(still, component))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            channel,
            width: layer.width.div_ceil(1 << across),
            height: layer.height.div_ceil(1 << down),
            columns: layer.columns,
            tile_width: layer.tile_width.div_ceil(1 << across),
            tile_height: layer.tile_height.div_ceil(1 << down),
            cells: layer
                .cells
                .iter()
                .map(|&still| stills.get(still).copied())
                .collect::<Option<_>>()
                .ok_or(Av1Error::Planes)?,
        })
    }

    /// Which plane this is.
    pub fn channel(&self) -> Channel {
        self.channel
    }

    /// Samples in a row.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Rows.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Row `y` from left to right, borrowed from the decoder. It comes in one
    /// piece, or in one for each tile the row crosses when the picture is a
    /// grid; the pieces add up to [`Self::width`] samples. Past the last row
    /// there are none.
    pub fn row(&self, y: usize) -> impl Iterator<Item = Samples<'a>> + '_ {
        let inside = y < self.height;
        let (row, y) = (y / self.tile_height.max(1), y % self.tile_height.max(1));
        let cells = self.cells.chunks(self.columns.max(1)).nth(row);
        cells
            .filter(|_| inside)
            .unwrap_or_default()
            .iter()
            .enumerate()
            .map_while(move |(column, &(samples, stride))| {
                let left = self.width.checked_sub(column * self.tile_width)?;
                let start = y * stride;
                samples.get(start..start + left.min(self.tile_width))
            })
    }
}

/// The whole of a decoded plane with its stride, both in samples.
fn samples(
    still: &Planar,
    component: PlanarImageComponent,
) -> Result<(Samples<'_>, usize), DecodeError> {
    let stride = still.stride(component) as usize;
    sample_slice(still.plane(component), stride, still.bit_depth())
}

/// The bytes of a plane, whose rows are `stride` bytes apart, as samples. The
/// stride that is returned counts samples.
pub(super) fn sample_slice(
    bytes: &[u8],
    stride: usize,
    bit_depth: usize,
) -> Result<(Samples<'_>, usize), DecodeError> {
    if bit_depth == 8 {
        return Ok((Samples::U8(bytes), stride));
    }
    // SAFETY: every bit pattern is a `u16`, and `align_to` only puts bytes
    // that are aligned and whole into the middle part.
    let (before, samples, after) = unsafe { bytes.align_to::<u16>() };
    if !(before.is_empty() && after.is_empty() && stride.is_multiple_of(2)) {
        return Err(Av1Error::Planes.into());
    }
    Ok((Samples::U16(samples), stride / 2))
}
