//! RGBA8 rows into the encoder's planes, with the alpha split off as they
//! come.

use std::ops::Range;

use rav1e::prelude::{Context, Frame, Plane};

use super::{
    BAND_ROWS, EncodeOptions,
    clean::{Cleaner, Pixels},
    convert::color_row,
    still::{Format, encoder, finish_av1, prepare_av1, ycbcr},
};
use crate::error::EncodeError;

/// Where the rows of a picture come from.
pub(super) trait Source {
    type Error: From<EncodeError>;
    /// The pixels of some rows, one after the other. They are asked for from
    /// the top down, each once.
    fn rows(&mut self, rows: Range<usize>) -> Result<&[u8], Self::Error>;
}

/// A picture that is in memory.
pub(super) struct Whole<'a> {
    pub rgba: &'a [u8],
    pub width: usize,
}

impl Source for Whole<'_> {
    type Error = EncodeError;
    fn rows(&mut self, rows: Range<usize>) -> Result<&[u8], EncodeError> {
        let row = self.width * 4;
        Ok(&self.rgba[rows.start * row..rows.end * row])
    }
}

/// A picture whose rows a caller writes.
pub(super) struct Pulled<F> {
    pub fill: F,
    pub width: usize,
    pub band: Vec<u8>,
}

impl<E: From<EncodeError>, F: FnMut(Range<u32>, &mut [u8]) -> Result<(), E>> Source for Pulled<F> {
    type Error = E;
    fn rows(&mut self, rows: Range<usize>) -> Result<&[u8], E> {
        self.band.resize(rows.len() * self.width * 4, 0);
        // A side is at most `MAX_DIMENSION`.
        (self.fill)(rows.start as u32..rows.end as u32, &mut self.band)?;
        Ok(&self.band)
    }
}

/// The planes of a whole picture, with the encoders they are for.
pub(super) struct Gathered {
    encoder: Context<u8>,
    pub color: Frame<u8>,
    translucent: Option<Translucent>,
}

impl Gathered {
    /// The alpha plane; `None` when the picture is opaque.
    #[cfg(test)]
    pub fn alpha(&self) -> Option<&Frame<u8>> {
        self.translucent.as_ref().map(|t| &t.alpha)
    }

    /// The AV1 data of the colour and of the alpha.
    pub fn encode(self) -> Result<(Vec<u8>, Option<Vec<u8>>), EncodeError> {
        let Self {
            encoder,
            color,
            translucent,
        } = self;
        // Both stay on the caller's pool.
        let (color, alpha) = rayon::join(
            || finish_av1(prepare_av1(encoder, color)?),
            || {
                translucent
                    .map(|t| finish_av1(prepare_av1(t.encoder, t.alpha)?))
                    .transpose()
            },
        );
        Ok((color?, alpha?))
    }
}

/// Reads a picture into the planes of its encoders. An opaque one gets no
/// alpha.
pub(super) fn gather<S: Source>(
    source: &mut S,
    (width, height): (usize, usize),
    tiles: usize,
    options: &EncodeOptions<'_>,
) -> Result<Gathered, S::Error> {
    let &EncodeOptions { speed, quality, .. } = options;
    let encoder = |format| encoder::<u8>(width, height, speed, quality, tiles, format);
    let color_encoder = encoder(Format::RGBA8)?;
    let mut planes = Planes {
        width,
        height,
        color: color_encoder.new_frame(),
        translucent: None,
    };
    for first in (0..height).step_by(BAND_ROWS) {
        let rows = first..height.min(first + BAND_ROWS);
        planes.push(first, source.rows(rows)?, || encoder(Format::RGBA8.alpha()))?;
    }
    let (color, translucent) = planes.finish();
    Ok(Gathered {
        encoder: color_encoder,
        color,
        translucent,
    })
}

/// The planes of a picture some of whose rows are there.
///
/// How the colour under transparent pixels is cleaned up depends on all of
/// the picture, and a row of it on the rows around it. So from the row before
/// the first that is not opaque, the planes hold red, green and blue until the
/// last row is there. Rows above are not changed by the clean-up and are
/// converted at once, but for the last of them, which waits to see the next.
struct Planes {
    width: usize,
    height: usize,
    color: Frame<u8>,
    translucent: Option<Translucent>,
}

/// What a picture has once one of its pixels is not opaque.
struct Translucent {
    /// The first row whose colour is not converted.
    raw: usize,
    alpha: Frame<u8>,
    encoder: Context<u8>,
}

impl Planes {
    /// Takes the rows from `first` on.
    fn push(
        &mut self,
        first: usize,
        rgba: &[u8],
        encoder: impl FnOnce() -> Result<Context<u8>, EncodeError>,
    ) -> Result<(), EncodeError> {
        let rows = || rgba.chunks_exact(self.width * 4);
        let count = rows().len();
        // The first of these rows whose colour stays as it is for now.
        let raw = match &self.translucent {
            Some(_) => 0,
            None => {
                let clear = rows().position(|row| !is_opaque(row));
                if first > 0 && clear != Some(0) {
                    self.convert(first - 1);
                }
                if let Some(clear) = clear {
                    let encoder = encoder()?;
                    // Every row so far is opaque.
                    let mut alpha = encoder.new_frame();
                    alpha.planes[0].data.fill(255);
                    self.translucent = Some(Translucent {
                        raw: (first + clear).saturating_sub(1),
                        alpha,
                        encoder,
                    });
                }
                clear.unwrap_or(count).saturating_sub(1)
            }
        };
        for (at, source) in rgba.chunks_exact(self.width * 4).enumerate() {
            let [y, u, v] = color_rows(&mut self.color, first + at, self.width);
            if at < raw {
                color_row(source, y, u, v);
            } else {
                split_row(source, y, u, v);
            }
            if let Some(translucent) = &mut self.translucent {
                let alpha = alpha_row(&mut translucent.alpha, first + at, self.width);
                for (alpha, px) in alpha.iter_mut().zip(source.as_chunks::<4>().0) {
                    *alpha = px[3];
                }
            }
        }
        Ok(())
    }

    /// Turns a row of red, green and blue into YCbCr.
    fn convert(&mut self, row: usize) {
        let [y, u, v] = color_rows(&mut self.color, row, self.width);
        for ((y, u), v) in y.iter_mut().zip(u).zip(v) {
            [*y, *u, *v] = ycbcr(*y, *u, *v);
        }
    }

    /// Converts what is left, when the last row is there.
    fn finish(mut self) -> (Frame<u8>, Option<Translucent>) {
        let Some(translucent) = self.translucent.take() else {
            self.convert(self.height - 1);
            return (self.color, None);
        };
        let raw = translucent.raw;
        let count = self.height - raw;
        let alpha = &translucent.alpha.planes[0];
        match Cleaner::new(&pixels(&self.color, alpha, raw), self.width, count) {
            Some(mut cleaner) => {
                for at in 0..count {
                    let cleaned = cleaner.row(&pixels(&self.color, alpha, raw), at);
                    let [y, u, v] = color_rows(&mut self.color, raw + at, self.width);
                    for (x, &[r, g, b]) in cleaned.iter().enumerate() {
                        [y[x], u[x], v[x]] = ycbcr(r, g, b);
                    }
                }
            }
            None => (raw..self.height).for_each(|row| self.convert(row)),
        }
        (self.color, Some(translucent))
    }
}

/// The pixels from row `from` on, red, green and blue being in the colour
/// planes.
fn pixels<'a>(color: &'a Frame<u8>, alpha: &'a Plane<u8>, from: usize) -> Pixels<'a> {
    let [r, g, b] = &color.planes;
    Pixels([r, g, b, alpha].map(|p| (&p.data[from * p.cfg.stride..], p.cfg.stride)))
}

pub(super) fn is_opaque(rgba: &[u8]) -> bool {
    // All of a group are looked at, so that they can be at the same time.
    let mut groups = rgba.as_chunks::<4>().0.chunks(256);
    groups.all(|group| group.iter().fold(255, |all, px| all & px[3]) == 255)
}

/// Writes red, green and blue to a row each.
fn split_row(rgba: &[u8], r: &mut [u8], g: &mut [u8], b: &mut [u8]) {
    let planes = r.iter_mut().zip(g).zip(b);
    for (((r, g), b), px) in planes.zip(rgba.as_chunks::<4>().0) {
        [*r, *g, *b, _] = *px;
    }
}

fn alpha_row(frame: &mut Frame<u8>, row: usize, width: usize) -> &mut [u8] {
    let plane = &mut frame.planes[0];
    // The encoder's planes have no margin above or to the left.
    let start = row * plane.cfg.stride;
    &mut plane.data[start..start + width]
}

fn color_rows(frame: &mut Frame<u8>, row: usize, width: usize) -> [&mut [u8]; 3] {
    frame.planes.each_mut().map(|plane| {
        let start = row * plane.cfg.stride;
        &mut plane.data[start..start + width]
    })
}
