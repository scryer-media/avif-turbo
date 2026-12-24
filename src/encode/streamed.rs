//! RGBA8 pictures whose rows can be read more than once, coded a row of tiles
//! at a time. Only the planes of the tiles being coded are held.

use std::ops::Range;

use crate::av1::enc::prelude::{Frame, StreamedEncoder};

use super::{
    BAND_ROWS, EncodeOptions, bands,
    clean::{Background, Cleaner, Pixels, Samples},
    color::{color_row, luma_row},
    rgba::{Source, alpha_row, color_rows, is_opaque, split_alpha},
    still::{Format, encoder},
    workers::Workers,
};
use crate::error::EncodeError;

/// The AV1 data of the colour, and of the alpha where there is some.
type Coded = (Vec<u8>, Option<Vec<u8>>);

/// A picture to be coded this way.
pub(super) struct Streamed<'o> {
    width: usize,
    height: usize,
    tiles: usize,
    options: &'o EncodeOptions<'o>,
    workers: &'o Workers,
    color: StreamedEncoder<u8>,
}

impl<'o> Streamed<'o> {
    /// `None` when the settings need the whole picture, or it is one row of
    /// tiles, so that nothing is gained.
    pub fn new(
        (width, height): (usize, usize),
        tiles: usize,
        options: &'o EncodeOptions<'o>,
        workers: &'o Workers,
    ) -> Result<Option<Self>, EncodeError> {
        let &EncodeOptions { speed, quality, .. } = options;
        let (format, serial) = (Format::RGBA8, workers.is_serial());
        let color = encoder(width, height, speed, quality, tiles, format, serial)?;
        let color = StreamedEncoder::new(&color).filter(|color| color.tile_rows().len() > 1);
        Ok(color.map(|color| Self {
            width,
            height,
            tiles,
            options,
            workers,
            color,
        }))
    }

    /// The AV1 data of the colour and of the alpha.
    pub fn encode<S: Source>(mut self, source: &mut S) -> Result<Coded, S::Error> {
        let (width, height, pool) = (self.width, self.height, self.workers.pool());
        let Some(Clear { above, background }) = self.survey_opaque(source)? else {
            let mut color = StreamedEncoder::encode(vec![self.color], pool, |rows, frames| {
                for band in bands(rows.clone()) {
                    let first = band.start - rows.start;
                    let rgba = source.rows(band)?.chunks_exact(width * 4);
                    for (at, rgba) in rgba.enumerate() {
                        let [y, u, v] = color_rows(frames[0], first + at, width);
                        color_row(rgba, y, u, v);
                    }
                }
                Ok::<_, S::Error>(())
            })?;
            return Ok((color.pop().unwrap_or_default(), None));
        };

        let &EncodeOptions { speed, quality, .. } = self.options;
        let (format, serial) = (Format::RGBA8.alpha(), self.workers.is_serial());
        let alpha = encoder(width, height, speed, quality, self.tiles, format, serial)?;
        let mut alpha = StreamedEncoder::new(&alpha).ok_or(EncodeError::Encoder)?;
        let mut frames = [&self.color, &alpha].map(|encoder| encoder.new_frame(BAND_ROWS));
        let mut picture = Translucent::new(source, width, height, background);
        for band in bands(0..height) {
            let [color_frame, alpha_frame] = &mut frames;
            picture.write(
                band.clone(),
                color_frame,
                alpha_frame,
                |rgba, [luma, ..]| {
                    luma_row(rgba, luma);
                },
            )?;
            // The rows above have been counted, and once is enough.
            if band.start >= above {
                self.color.survey(band.clone(), color_frame);
            }
            alpha.survey(band, alpha_frame);
        }
        drop(frames);
        picture.rewind();
        let mut coded = StreamedEncoder::encode(vec![self.color, alpha], pool, |rows, frames| {
            let [color, alpha] = frames else {
                return Err(EncodeError::Encoder.into());
            };
            picture.write(rows, color, alpha, |rgba, [luma, cb, cr]| {
                color_row(rgba, luma, cb, cr);
            })
        })?;
        let alpha = coded.pop();
        Ok((coded.pop().unwrap_or_default(), alpha))
    }

    /// Surveys the luma of a picture as long as it is opaque. When a pixel is
    /// not, the rest is only read for the background of the clean-up.
    fn survey_opaque<S: Source>(&mut self, source: &mut S) -> Result<Option<Clear>, S::Error> {
        let (width, height) = (self.width, self.height);
        let mut frame = self.color.new_frame(BAND_ROWS);
        for band in bands(0..height) {
            let rgba = source.rows(band.clone())?;
            if !is_opaque(rgba) {
                // The rows above are opaque, which for this is the same as if
                // there were none.
                let above = band.start;
                let mut window = Window {
                    rgba: rgba.to_vec(),
                    rows: band,
                };
                let mut background = Background::default();
                for y in above..height {
                    let near = y.saturating_sub(1).max(above)..height.min(y + 2);
                    let mut pixels = window.pixels(source, near, width, height)?;
                    pixels.first -= above;
                    background.add_row(&pixels, y - above, width, height - above);
                }
                let background = background.color();
                return Ok(Some(Clear { above, background }));
            }
            for (at, rgba) in rgba.chunks_exact(width * 4).enumerate() {
                let [luma, ..] = color_rows(&mut frame, at, width);
                luma_row(rgba, luma);
            }
            self.color.survey(band, &mut frame);
        }
        Ok(None)
    }
}

/// What is known of a picture that is not opaque.
struct Clear {
    /// How many rows at the top are opaque and have been surveyed. A band of
    /// rows starts after them.
    above: usize,
    /// The background of the clean-up, where it has one.
    background: Option<[u8; 3]>,
}

/// Some rows of a source, to look at more than one at a time.
struct Window {
    rgba: Vec<u8>,
    rows: Range<usize>,
}

impl Window {
    /// The pixels of `rows` at least. Neither end may be above what it was.
    fn pixels<S: Source>(
        &mut self,
        source: &mut S,
        rows: Range<usize>,
        width: usize,
        height: usize,
    ) -> Result<Pixels<'_>, S::Error> {
        let row = width * 4;
        if self.rows.end < rows.end {
            self.rgba.drain(..(rows.start - self.rows.start) * row);
            self.rows.start = rows.start;
        }
        while self.rows.end < rows.end {
            let next = self.rows.end..height.min(self.rows.end + BAND_ROWS);
            self.rgba.extend_from_slice(source.rows(next.clone())?);
            self.rows.end = next.end;
        }
        Ok(Pixels {
            samples: Samples::Rgba(&self.rgba),
            first: self.rows.start,
        })
    }

    /// One row of those held.
    fn row(&self, y: usize, width: usize) -> &[u8] {
        &self.rgba[(y - self.rows.start) * width * 4..][..width * 4]
    }
}

/// The planes of a picture that is not opaque, a few rows at a time.
struct Translucent<'s, S> {
    source: &'s mut S,
    width: usize,
    height: usize,
    background: Option<[u8; 3]>,
    window: Window,
    cleaner: Option<Cleaner>,
}

impl<'s, S: Source> Translucent<'s, S> {
    fn new(source: &'s mut S, width: usize, height: usize, background: Option<[u8; 3]>) -> Self {
        Self {
            source,
            width,
            height,
            background,
            window: Window {
                rgba: Vec::new(),
                rows: 0..0,
            },
            cleaner: None,
        }
    }

    /// Goes back to the first row.
    fn rewind(&mut self) {
        self.window.rgba.clear();
        self.window.rows = 0..0;
        self.cleaner = None;
    }

    /// Writes the next rows to the top of the frames, the colour with
    /// `convert`.
    fn write(
        &mut self,
        rows: Range<usize>,
        color: &mut Frame<u8>,
        alpha: &mut Frame<u8>,
        convert: impl Fn(&[u8], [&mut [u8]; 3]),
    ) -> Result<(), S::Error> {
        let (width, height) = (self.width, self.height);
        for (at, y) in rows.enumerate() {
            // The clean-up reads two rows ahead.
            let near = y..height.min(y + 3);
            let pixels = self.window.pixels(self.source, near, width, height)?;
            let planes = color_rows(color, at, width);
            if let Some(background) = self.background {
                let cleaner = self
                    .cleaner
                    .get_or_insert_with(|| Cleaner::new(&pixels, background, width, height));
                convert(cleaner.row(&pixels, y).as_flattened(), planes);
            } else {
                convert(self.window.row(y, width), planes);
            }
            split_alpha(self.window.row(y, width), alpha_row(alpha, at, width));
        }
        Ok(())
    }
}
