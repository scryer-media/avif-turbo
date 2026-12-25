//! Pictures whose rows a caller hands over as it gets them.
//!
//! The quantizer is fitted to the texture of all of the luma, and the
//! background of the clean-up is found in all of the picture, so no tile can be
//! coded before the last row is there. Until then the planes are held.

use std::fmt;

use crate::av1::enc::prelude::{ChromaSampling, Context, Frame};

use super::{
    EncodeOptions, check_size,
    clean::{Background, Cleaner, Pixels, Samples},
    color::color_row,
    picture_tiles,
    rgba::{alpha_row, color_rows, is_opaque, split_alpha},
    still::{Format, encoder, finish_av1, prepare_av1},
    workers::Workers,
    wrap,
};
use crate::error::EncodeError;

#[cfg(test)]
mod tests;

/// Encodes a picture whose rows are handed over as they are made, for a source
/// that calls out with its rows, such as a decoder or a resize. The file is the
/// one [`encode_rgba8`](crate::encode_rgba8) writes of the same pixels.
///
/// The rows come from the top down, any whole number of them at a time, and may
/// be dropped once [`push_rows`](Self::push_rows) returns. How they are divided
/// changes nothing.
///
/// What is held is the encoder's planes, three bytes a pixel, and a fourth for
/// alpha from the first pixel on that is not opaque, as by
/// [`encode_rgba8_rows`](crate::encode_rgba8_rows). All of them are needed before
/// the first tile is coded, because the quantizer depends on all of the picture.
/// So the encoding is done by [`finish`](Self::finish).
/// [`encode_rgba8_reread`](crate::encode_rgba8_reread) holds less when the rows
/// can be made again.
///
/// The threads of [`EncodeOptions::with_threads`] are started by
/// [`finish`](Self::finish) and end with it; until then none are. The encoder
/// may be moved to another thread at any time.
///
/// ```
/// use avif_turbo::{EncodeOptions, RowEncoder, encode_rgba8};
///
/// let options = EncodeOptions::new(8, 80);
/// let mut encoder = RowEncoder::rgba8(40, 100, &options)?;
/// for y in 0..100 {
///     encoder.push_rows(&[y, 80, 80, 255].repeat(40))?;
/// }
/// let file = encoder.finish()?;
///
/// let whole: Vec<u8> = (0..100).flat_map(|y| [y, 80, 80, 255].repeat(40)).collect();
/// assert_eq!(file, encode_rgba8(whole, 40, 100, &options)?);
/// # Ok::<(), avif_turbo::EncodeError>(())
/// ```
#[must_use = "`finish` makes the file"]
pub struct RowEncoder<'a> {
    options: EncodeOptions<'a>,
    width: u32,
    height: u32,
    tiles: usize,
    /// Bytes: 3, or 4 with alpha.
    pixel: usize,
    /// How many rows have come.
    taken: usize,
    /// The last of them in RGBA8, as long as all are opaque.
    last: Vec<u8>,
    color: Frame<u8>,
    clear: Option<Clear>,
    /// What makes the frame of the alpha, where there may be some.
    alpha: Option<Context<u8>>,
}

impl<'a> RowEncoder<'a> {
    /// An encoder for rows of RGBA8, the colour not multiplied by alpha. The
    /// file has an alpha item when a pixel is not opaque.
    ///
    /// # Errors
    ///
    /// Refuses dimensions, a speed or a quality outside what is allowed:
    /// [`EncodeError::Dimensions`], [`EncodeError::Speed`] and
    /// [`EncodeError::Quality`].
    pub fn rgba8(
        width: u32,
        height: u32,
        options: &EncodeOptions<'a>,
    ) -> Result<Self, EncodeError> {
        Self::new(width, height, 4, options)
    }

    /// An encoder for rows of RGB8, three bytes a pixel, for a source without
    /// alpha such as a JPEG. The file is that of the same pixels in RGBA8 with
    /// all of them opaque.
    ///
    /// ```
    /// use avif_turbo::{EncodeOptions, RowEncoder};
    ///
    /// let mut encoder = RowEncoder::rgb8(64, 48, &EncodeOptions::new(8, 80))?;
    /// for _ in 0..3 {
    ///     encoder.push_rows(&[200, 40, 40].repeat(64 * 16))?;
    /// }
    /// let file = encoder.finish()?;
    /// # assert!(!avif_turbo::read(&file, 4000).unwrap().has_alpha());
    /// # Ok::<(), avif_turbo::EncodeError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Those of [`rgba8`](Self::rgba8).
    pub fn rgb8(width: u32, height: u32, options: &EncodeOptions<'a>) -> Result<Self, EncodeError> {
        Self::new(width, height, 3, options)
    }

    fn new(
        width: u32,
        height: u32,
        pixel: usize,
        options: &EncodeOptions<'a>,
    ) -> Result<Self, EncodeError> {
        check_size(width, height)?;
        options.check()?;
        let &EncodeOptions { speed, quality, .. } = options;
        let tiles = picture_tiles(width, height, speed, quality, ChromaSampling::Cs444);
        let (w, h) = (width as usize, height as usize);
        let context = |format| encoder::<u8>(w, h, speed, quality, tiles, format, true);
        let color = context(Format::RGBA8)?.new_frame();
        let alpha = (pixel == 4).then(|| context(Format::RGBA8.alpha()));
        Ok(Self {
            options: *options,
            width,
            height,
            tiles,
            pixel,
            taken: 0,
            last: vec![255; w * 4],
            color,
            clear: None,
            alpha: alpha.transpose()?,
        })
    }

    /// Takes the next rows: any number of them, one after the other without
    /// padding. None is a number too.
    ///
    /// # Errors
    ///
    /// [`EncodeError::RowLength`] when `rows` does not end with a row, and
    /// [`EncodeError::RowCount`] when it has more rows than the picture has
    /// left. No row is taken then, and the encoder can still be used.
    pub fn push_rows(&mut self, rows: &[u8]) -> Result<(), EncodeError> {
        let row = self.width as usize * self.pixel;
        if !rows.len().is_multiple_of(row) {
            return Err(EncodeError::RowLength {
                expected: row,
                actual: rows.len(),
            });
        }
        let pushed = rows.len() / row;
        if pushed > self.height as usize - self.taken {
            return Err(EncodeError::RowCount {
                expected: self.height,
                actual: self.taken as u64 + pushed as u64,
            });
        }
        for row in rows.chunks_exact(row) {
            self.push_row(row);
        }
        Ok(())
    }

    fn push_row(&mut self, row: &[u8]) {
        let (y, width) = (self.taken, self.width as usize);
        self.taken += 1;
        if let Some(alpha) = &self.alpha
            && self.clear.is_none()
            && !is_opaque(row)
        {
            // Every row so far is opaque.
            let mut frame = alpha.new_frame();
            frame.planes[0].data.fill(255);
            let mut above = std::mem::take(&mut self.last);
            if y == 0 {
                above.clear();
            }
            self.clear = Some(Clear {
                first: y,
                above,
                alpha: frame,
            });
        }

        let [a, b, c] = color_rows(&mut self.color, y, width);
        if let Some(clear) = &mut self.clear {
            let planes = a.iter_mut().zip(b).zip(c);
            for (((r, g), b), px) in planes.zip(row.as_chunks::<4>().0) {
                [*r, *g, *b, _] = *px;
            }
            split_alpha(row, alpha_row(&mut clear.alpha, y, width));
            return;
        }
        if self.pixel == 4 {
            self.last.copy_from_slice(row);
        } else {
            let pixels = self.last.as_chunks_mut::<4>().0.iter_mut();
            for (out, px) in pixels.zip(row.as_chunks::<3>().0) {
                out[..3].copy_from_slice(px);
            }
        }
        color_row(&self.last, a, b, c);
    }

    /// Encodes the picture, once all of its rows have come, and gives the
    /// file. This is where nearly all of the time goes.
    ///
    /// # Errors
    ///
    /// [`EncodeError::RowCount`] with the rows that came when some are
    /// missing. Otherwise a failure of the encoder, or a
    /// file that is too large.
    pub fn finish(self) -> Result<Vec<u8>, EncodeError> {
        let Self {
            options,
            width,
            height,
            tiles,
            taken,
            mut color,
            clear,
            ..
        } = self;
        let (w, h) = (width as usize, height as usize);
        if taken < h {
            return Err(EncodeError::RowCount {
                expected: height,
                actual: taken as u64,
            });
        }
        let alpha = clear.map(|clear| clear.clean_up(&mut color, w, h));

        let EncodeOptions { speed, quality, .. } = options;
        let workers = Workers::new(options.threads, tiles * 2);
        let serial = workers.is_serial();
        let encode = |format, frame| {
            let encoder = encoder(w, h, speed, quality, tiles, format, serial)?;
            finish_av1(prepare_av1(encoder, frame)?)
        };
        let (color, alpha) = workers.join(
            || encode(Format::RGBA8, color),
            || {
                let alpha = alpha.map(|alpha| encode(Format::RGBA8.alpha(), alpha));
                alpha.transpose()
            },
        );
        wrap(width, height, color?, alpha?.as_deref(), None, &options)
    }
}

impl fmt::Debug for RowEncoder<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RowEncoder")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("options", &self.options)
            .field("rows_taken", &self.taken)
            .finish_non_exhaustive()
    }
}

/// What a picture has once one of its pixels is not opaque.
///
/// From the first row with such a pixel on, the frame of the colour holds red,
/// green and blue until [`clean_up`](Self::clean_up).
struct Clear {
    /// The first row with a pixel that is not opaque.
    first: usize,
    /// The pixels of the row above it, which the clean-up reads and whose
    /// planes are made already. Empty when there is none.
    above: Vec<u8>,
    alpha: Frame<u8>,
}

impl Clear {
    /// Makes the planes of the rows that are held as they came, with the colour
    /// under transparent pixels cleaned up, and gives the alpha. All rows have
    /// to be there.
    ///
    /// Rows further up than `above` are opaque with opaque neighbours. They
    /// change nothing and are not changed.
    fn clean_up(self, color: &mut Frame<u8>, width: usize, height: usize) -> Frame<u8> {
        let Self {
            first,
            above,
            alpha,
        } = self;
        // Rows are counted from here on.
        let top = first.saturating_sub(1);
        let count = height - top;
        let mut line = vec![0; width * 4];
        // The first three rows, which are needed together.
        let mut head = above;
        for y in first..height.min(top + 3) {
            read_row(color, &alpha, y, &mut line);
            head.extend_from_slice(&line);
        }
        let head = Pixels {
            samples: Samples::Rgba(&head),
            first: 0,
        };

        let mut background = Background::default();
        for at in 0..count {
            // Of the rows below the head only the next one is read.
            let below = (at > 1).then(|| kept(color, &alpha, first, top));
            background.add_row(below.as_ref().unwrap_or(&head), at, width, count);
        }
        let Some(background) = background.color() else {
            for y in first..height {
                read_row(color, &alpha, y, &mut line);
                let [luma, cb, cr] = color_rows(color, y, width);
                color_row(&line, luma, cb, cr);
            }
            return alpha;
        };
        let mut cleaner = Cleaner::new(&head, background, width, count);
        for at in 0..count {
            // Only the second row below is read, which is not cleaned up yet.
            let below = (at > 0).then(|| kept(color, &alpha, first, top));
            let cleaned = cleaner.row(below.as_ref().unwrap_or(&head), at);
            let [luma, cb, cr] = color_rows(color, top + at, width);
            color_row(cleaned.as_flattened(), luma, cb, cr);
        }
        alpha
    }
}

/// The rows from `first` on, which hold red, green and blue, as rows of a
/// picture that starts with row `top`.
fn kept<'p>(color: &'p Frame<u8>, alpha: &'p Frame<u8>, first: usize, top: usize) -> Pixels<'p> {
    let [r, g, b] = &color.planes;
    let samples = [r, g, b, &alpha.planes[0]].map(|plane| {
        let stride = plane.cfg.stride;
        (&plane.data[first * stride..], stride)
    });
    Pixels {
        samples: Samples::Planes(samples),
        first: first - top,
    }
}

/// One of these rows as RGBA8.
fn read_row(color: &Frame<u8>, alpha: &Frame<u8>, y: usize, out: &mut [u8]) {
    let [r, g, b] = &color.planes;
    let [r, g, b, alpha] =
        [r, g, b, &alpha.planes[0]].map(|plane| &plane.data[y * plane.cfg.stride..]);
    let samples = r.iter().zip(g).zip(b).zip(alpha);
    for (px, (((&r, &g), &b), &a)) in out.as_chunks_mut::<4>().0.iter_mut().zip(samples) {
        *px = [r, g, b, a];
    }
}
