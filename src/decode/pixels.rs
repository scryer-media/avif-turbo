//! The converted pixels a few rows at a time, from the top of the shown
//! picture down, while the AV1 decoder works.

use std::ops::Range;

use super::{
    AlphaOutput, Still, adjustment, bands,
    convert::{AlphaScale, Conversion, Output, Planes},
    planes::Format,
    still::{Canvas, Span},
    view::View,
    zeroed,
};
use crate::{av1::SequenceHeader, container::Image, error::DecodeError};

/// The most rows that are converted and handed out at a time. An even number,
/// so that they have whole rows of chroma.
pub(super) const PIXEL_ROWS: usize = 16;

/// Some rows of the shown picture as RGBA8, after the file's crop, rotation
/// and mirroring. [`Still::decode_pixel_rows`] hands them out.
#[derive(Clone, Debug)]
pub struct PixelRows<'a> {
    width: u32,
    height: u32,
    rows: Range<u32>,
    pixels: &'a [u8],
}

impl<'a> PixelRows<'a> {
    /// `pixels` are `rows` of the picture that `view` shows.
    fn new(view: &View, rows: Range<usize>, pixels: &'a [u8]) -> Self {
        Self {
            width: view.width as u32,
            height: view.height as u32,
            rows: rows.start as u32..rows.end as u32,
            pixels,
        }
    }

    /// Which rows of the shown picture these are, counted from the top. The
    /// next ones handed out start where these end, and the last ones end at
    /// [`Self::height`].
    pub fn rows(&self) -> Range<u32> {
        self.rows.clone()
    }

    /// The width of the shown picture in pixels, as [`Still::width`] gives it.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// The height of the whole shown picture in pixels, as [`Still::height`]
    /// gives it.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// The bytes from the start of one row to that of the next in
    /// [`Self::pixels`]. It is always the width times 4, as nothing lies
    /// between two rows.
    pub fn stride(&self) -> usize {
        self.width as usize * 4
    }

    /// The pixels of all the rows from left to right, four bytes each: red,
    /// green, blue and alpha. They are [`Self::stride`] bytes for each of
    /// [`Self::rows`].
    pub fn pixels(&self) -> &[u8] {
        self.pixels
    }

    /// The pixels of row `y` of the shown picture, [`Self::stride`] bytes;
    /// `None` unless it is in [`Self::rows`].
    pub fn row(&self, y: u32) -> Option<&[u8]> {
        if !self.rows.contains(&y) {
            return None;
        }
        let start = (y - self.rows.start) as usize * self.stride();
        self.pixels.get(start..start + self.stride())
    }
}

pub(super) type Take<'t> = dyn FnMut(&PixelRows<'_>) -> Result<(), DecodeError> + 't;

/// Whether the shown rows can be converted in the order they are decoded in.
/// They cannot when the picture is turned or mirrored top to bottom, or is a
/// grid whose tiles cut through chroma samples.
pub(super) fn come_in_order(still: &Still<'_>) -> bool {
    let format = Format::color(&still.color, still.cicp.full_range);
    still.view.keeps_rows() && bands::check_grid(&still.file.color, format).is_ok()
}

/// Decodes `still`, whose rows come in order, and hands them to `take` until
/// that fails.
pub(super) fn hand_out(
    still: &Still<'_>,
    output: AlphaOutput,
    take: &mut Take<'_>,
) -> Result<(), DecodeError> {
    let (view, image) = (still.view, &still.file.color);
    let width = image.width as usize;
    // The alpha comes first, as it takes less to hold than the colour.
    let alpha = match (&still.file.alpha, &still.alpha) {
        (Some(image), Some(header)) => Some(alpha_plane(still, image, header)?),
        _ => None,
    };
    let adjust = adjustment(still.file.premultiplied, output);
    let conversion = Conversion::of(still.color.bit_depth, still.cicp.full_range, still.matrix);
    let mut band = zeroed::<u8>(view.width * 4 * view.height.min(PIXEL_ROWS))?;
    let format = Format::color(&still.color, still.cicp.full_range);
    bands::hand_out(image, &still.color, format, still.threads, &mut |rows| {
        let planes = Planes::of_coded(rows)?;
        let decoded = rows.rows().start as usize..rows.rows().end as usize;
        for top in decoded.clone().step_by(PIXEL_ROWS) {
            let (shown, part) = view.rows(top..decoded.end.min(top + PIXEL_ROWS));
            if shown.is_empty() {
                continue;
            }
            let first = view.source(0, shown.start).1 - decoded.start;
            let out = &mut band[..shown.len() * view.width * 4];
            let mut canvas = Canvas::new(part, width, out);
            for y in 0..shown.len() {
                let at = Span {
                    x: 0,
                    y,
                    len: width,
                };
                canvas.with(at, false, |row| {
                    u8::convert_row(&planes, &conversion, first + y, row);
                });
            }
            if let Some(alpha) = &alpha {
                let alpha = &alpha[shown.start * view.width..shown.end * view.width];
                for (pixel, &alpha) in out.as_chunks_mut::<4>().0.iter_mut().zip(alpha) {
                    pixel[3] = alpha;
                }
                if let Some(adjust) = adjust {
                    adjust(out);
                }
            }
            take(&PixelRows::new(&view, shown, out))?;
        }
        Ok(())
    })
}

/// The alpha of the shown picture, a byte for each pixel.
fn alpha_plane(
    still: &Still<'_>,
    image: &Image<'_>,
    header: &SequenceHeader,
) -> Result<Vec<u8>, DecodeError> {
    let (view, width) = (still.view, image.width as usize);
    let scale = AlphaScale::new(header.bit_depth, header.cicp.full_range);
    let mut plane = zeroed::<u8>(view.width * view.height)?;
    let mut scratch = zeroed::<u8>(width)?;
    let format = Format::alpha(header);
    bands::hand_out(image, header, format, still.threads, &mut |rows| {
        let planes = Planes::of_coded(rows)?;
        for (index, y) in rows.rows().enumerate() {
            let (shown, start, step) = view.shown(0, y as usize, width);
            if shown.is_empty() {
                continue;
            }
            planes.alpha_samples(&scale, index, &mut scratch);
            let place = |i: usize| (start + step * i as isize) as usize;
            if step == 1 {
                plane[place(shown.start)..][..shown.len()].copy_from_slice(&scratch[shown]);
            } else {
                for i in shown {
                    plane[place(i)] = scratch[i];
                }
            }
        }
        Ok(())
    })?;
    Ok(plane)
}

/// Hands the `pixels` of the whole picture that `view` shows to `take` until
/// that fails.
pub(super) fn hand_out_whole(
    view: &View,
    pixels: &[u8],
    take: &mut Take<'_>,
) -> Result<(), DecodeError> {
    let stride = view.width * 4;
    for (index, band) in pixels.chunks(stride * PIXEL_ROWS).enumerate() {
        let start = index * PIXEL_ROWS;
        take(&PixelRows::new(
            view,
            start..start + band.len() / stride,
            band,
        ))?;
    }
    Ok(())
}
