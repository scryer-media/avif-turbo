//! How much memory a decode takes, worked out from the headers. It follows
//! what the other files here allocate, and has to change with them.

use std::mem::size_of;

use crate::av1::dec::FrameMemory;

use super::{
    Still, av1_failed,
    bands::{self, HANDED_ROWS, Turns},
    pixels::{self, PIXEL_ROWS},
    planes::Format,
    settings_for,
    still::stills_at_once,
};
use crate::{
    av1::SequenceHeader,
    container::Image,
    error::{Av1Error, DecodeError},
};

/// The lists and other small things of a decode.
const SMALL: u64 = 8 << 10;
/// What it takes to start a thread, besides its stack.
const THREAD: u64 = 2 << 10;
/// What is kept for a cell of a grid.
const CELL: u64 = 256;
/// What a band has besides its samples.
const BAND: u64 = 512;

/// What a [`Still`] is decoded to: one for each of its functions that decode.
/// [`Still::memory_estimate`] tells them apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DecodeOutput {
    /// [`Still::write_rgba8`]: RGBA8 in the caller's buffer.
    WriteRgba8,
    /// [`Still::write_rgba16`]: RGBA of 16 bits in the caller's buffer.
    WriteRgba16,
    /// [`Still::to_rgba8`]: RGBA8 in a new buffer.
    ToRgba8,
    /// [`Still::to_rgba16`]: RGBA of 16 bits in a new buffer.
    ToRgba16,
    /// [`Still::decode`]: a [`Picture`](crate::Picture), which keeps all
    /// planes.
    Planes,
    /// [`Still::decode_rows`]: a few rows of the planes at a time.
    Rows,
    /// [`Still::decode_pixel_rows`]: a few rows of RGBA8 at a time.
    PixelRows,
}

/// The most bytes that decoding `still` to `output` takes on `threads`
/// threads.
pub(super) fn estimate(
    still: &Still<'_>,
    output: DecodeOutput,
    threads: u16,
) -> Result<u64, DecodeError> {
    let color = Stills::new(&still.file.color, &still.color)?;
    let alpha = match (&still.file.alpha, &still.alpha) {
        (Some(image), Some(header)) => Some(Stills::new(image, header)?),
        _ => None,
    };
    // The alpha comes when what the colour took is free again.
    let larger = |of: &dyn Fn(&Stills<'_>) -> Result<u64, DecodeError>| {
        let alpha = alpha.as_ref().map_or(Ok(0), of)?;
        Ok::<_, DecodeError>(of(&color)?.max(alpha))
    };
    let write = |sample: u64, buffers: u64| {
        let width = still.file.color.width;
        let is_whole = still.view.is_whole(width as usize);
        let row = if is_whole { 0 } else { u64::from(width) * 4 };
        let decode = larger(&|stills| Ok(stills.write(threads, is_whole)))?;
        let out = still.rgba_len() as u64 * buffers;
        Ok::<_, DecodeError>(sum([decode, (row + out).saturating_mul(sample)]))
    };
    let rows = || {
        let color = color.rows(Format::color(&still.color, still.cicp.full_range), threads)?;
        let alpha = match (&alpha, &still.alpha) {
            (Some(alpha), Some(header)) => alpha.rows(Format::alpha(header), threads)?,
            _ => 0,
        };
        Ok::<_, DecodeError>((color, alpha))
    };
    let needed = match output {
        DecodeOutput::WriteRgba8 => write(1, 0)?,
        DecodeOutput::WriteRgba16 => write(2, 0)?,
        DecodeOutput::ToRgba8 => write(1, 1)?,
        DecodeOutput::ToRgba16 => write(2, 1)?,
        DecodeOutput::Planes => {
            let metadata = [still.icc_profile(), still.exif(), still.xmp()];
            let metadata = metadata.into_iter().flatten().map(|of| of.len() as u64);
            let (mut kept, mut most) = (sum(metadata), 0);
            for stills in std::iter::once(&color).chain(&alpha) {
                for (frame, data) in &stills.frames {
                    most = most.max(sum([kept, *data, frame.decode_picture(threads)]));
                    kept = sum([kept, frame.picture()]);
                }
            }
            most
        }
        DecodeOutput::Rows => {
            let (color, alpha) = rows()?;
            color.max(alpha)
        }
        // The whole picture is made first, as `to_rgba8` makes it.
        DecodeOutput::PixelRows if !pixels::come_in_order(still) => write(1, 1)?,
        DecodeOutput::PixelRows => {
            let (color, alpha) = rows()?;
            let (width, height) = (still.file.color.width, still.file.color.height);
            let (_, view) = still.view.rows(0..height as usize);
            let is_whole = view.is_whole(width as usize);
            let row = if is_whole { 0 } else { u64::from(width) * 4 };
            let shown = u64::from(still.width());
            let band = shown * 4 * u64::from(still.height()).min(PIXEL_ROWS as u64);
            // The alpha is there in full before the colour is decoded.
            let plane = if still.has_alpha() {
                shown * u64::from(still.height())
            } else {
                0
            };
            let color = sum([color, row, band]);
            sum([plane, color.max(sum([alpha, width.into()]))])
        }
    };
    Ok(sum([needed, SMALL]))
}

fn sum(parts: impl IntoIterator<Item = u64>) -> u64 {
    parts.into_iter().fold(0, u64::saturating_add)
}

/// The colour or the alpha of a picture.
struct Stills<'a> {
    image: &'a Image<'a>,
    header: &'a SequenceHeader,
    /// For each still, its frame and the bytes of a copy of its data, which it
    /// needs when that is in pieces.
    frames: Vec<(FrameMemory, u64)>,
}

impl<'a> Stills<'a> {
    fn new(image: &'a Image<'a>, header: &'a SequenceHeader) -> Result<Self, DecodeError> {
        let frames = image.coded.iter().map(|still| {
            let data = still.data.joined()?;
            let frame = FrameMemory::new(&data, &settings_for(still, 1)?).map_err(av1_failed)?;
            Ok((frame, still.data.copy_len() as u64))
        });
        Ok(Self {
            image,
            header,
            frames: frames.collect::<Result<_, DecodeError>>()?,
        })
    }

    fn scratch(&self) -> u64 {
        FrameMemory::scratch(self.frames.iter().map(|(frame, _)| frame))
    }

    /// `Streams`, for any of the stills.
    fn one_after_the_other(&self, threads: u16) -> u64 {
        if threads > 1 || self.frames.len() == 1 {
            let each =
                |(frame, data): &(FrameMemory, u64)| sum([frame.decode_rows(threads), *data]);
            return self.frames.iter().map(each).max().unwrap_or(0);
        }
        sum([self.scratch(), self.decoders(1)])
    }

    /// Decoders for `count` of the stills, with their data.
    fn decoders(&self, count: usize) -> u64 {
        let each = |(frame, data): &(FrameMemory, u64)| sum([frame.row_decoder(), *data]);
        let mut decoders: Vec<u64> = self.frames.iter().map(each).collect();
        decoders.sort_unstable_by(|a, b| b.cmp(a));
        sum(decoders.into_iter().take(count))
    }

    /// `Writer::write`.
    fn write(&self, threads: u16, is_whole: bool) -> u64 {
        let cells = self.image.cells.len() as u64 * CELL;
        let tiles = || self.frames.first().map(|(frame, _)| frame.n_tiles());
        let at_once = stills_at_once(self.image, threads, tiles);
        if at_once <= 1 {
            return sum([cells, self.one_after_the_other(threads)]);
        }
        let places = if is_whole {
            let rows = u64::from(self.image.height) * u64::from(self.image.columns);
            rows * size_of::<&mut [u8]>() as u64
        } else {
            0
        };
        let scratch = (self.scratch() + THREAD).saturating_mul(at_once as u64);
        sum([cells, places, scratch, self.decoders(at_once)])
    }

    /// `bands::hand_out`.
    fn rows(&self, format: Format, threads: u16) -> Result<u64, DecodeError> {
        let one_after_the_other = self.one_after_the_other(threads);
        let cells = self.image.cells.len() as u64 * CELL;
        if self.image.columns <= 1 {
            return Ok(sum([cells, one_after_the_other]));
        }
        let first = self.image.coded.first().ok_or(Av1Error::Planes)?;
        let threads: usize = threads.clamp(1, 256).into();
        // Bands and scratches are kept for the next row of the grid.
        let (mut held, mut most, mut scratches) = (0, 0, 0);
        let mut left = self.image.height;
        for cells in self.image.cells.chunks(self.image.columns as usize) {
            let mut cells = cells.to_vec();
            cells.sort_unstable();
            cells.dedup();
            let frames = cells.iter().map(|&cell| self.frames.get(cell));
            let frames: Vec<_> = (frames.collect::<Option<_>>()).ok_or(Av1Error::Planes)?;
            let data = sum(frames.iter().map(|(_, data)| *data));
            let all = first.height.min(left).div_ceil(HANDED_ROWS);
            left = left.saturating_sub(first.height);
            let copied = usize::try_from(data).unwrap_or(usize::MAX);
            let may_take_turns =
                bands::may_take_turns(first, format, self.header.bit_depth, copied)?;
            let in_turns = may_take_turns
                && (frames.iter())
                    .all(|(frame, _)| bands::takes_turns(frame, cells.len(), threads));
            if in_turns {
                let threads = threads.min(cells.len() + 1);
                let rows = frames.iter().map(|(frame, _)| frame.rows_at_once()).max();
                let ahead = if threads == 1 { 0 } else { Turns::AHEAD };
                // One more is with the caller.
                let bands = (rows.unwrap_or(0) + ahead).div_ceil(HANDED_ROWS) + 2;
                held = held.max(bands.min(all));
                scratches = scratches.max(threads as u64);
                let decoders = frames.iter().map(|(frame, _)| frame.row_decoder());
                most = most.max(sum([data, sum(decoders)]));
            } else {
                held = held.max(all);
                most = most.max(one_after_the_other);
                if may_take_turns {
                    // The copies are there while that is found out.
                    most = most.max(data);
                }
            }
        }
        let band = self.band(format)?.saturating_mul(held.into());
        let scratches = (self.scratch() + THREAD).saturating_mul(scratches);
        Ok(sum([cells, most, scratches, band]))
    }

    fn band(&self, format: Format) -> Result<u64, DecodeError> {
        let sample = if self.header.bit_depth == 8 { 1 } else { 2 };
        let rows = HANDED_ROWS.min(self.image.height);
        let mut samples = 0;
        for &channel in format.channels {
            let size = (format.layout).plane_size(channel, self.image.width, rows);
            let (width, height) = size.ok_or(Av1Error::Planes)?;
            samples += u64::from(width) * u64::from(height);
        }
        Ok(samples * sample + BAND)
    }
}
