//! RGBA8 to AVIF through the AV1 encoder.
//!
//! The colour is one AV1 still picture: 8-bit YCbCr 4:4:4, full range, with
//! the BT.601 matrix, BT.709 primaries and the sRGB transfer. Quality maps
//! to a fixed quantizer, and speed picks the encoder's preset with
//! still-picture adjustments to partition sizes, transforms and the loop
//! filters. A translucent image also gets a monochrome alpha item at the
//! same quality, after the colour under transparent pixels is smoothed
//! toward its neighbours so it costs fewer bits; an opaque one has no alpha
//! item. An optional Exif item describes the colour item.
//!
//! The encoder's nested work runs on the calling Rayon pool, which only
//! decides how many tiles encode at once. The tile count comes from the
//! picture's area alone (see [`PIXELS_PER_TILE`]), so the bytes never depend
//! on the pool or the host.

mod clean;
mod still;
#[cfg(test)]
mod tests;
mod tuning;

use std::borrow::Cow;

use rav1e::prelude::{ChromaSampling, Frame};

use self::{
    still::{fill_alpha, fill_color, finish_av1, prepare_av1},
    tuning::{quality_to_quantizer, speed_settings},
};
use crate::{container, error::EncodeError};

/// AV1 caps each frame side at 65,536 pixels.
pub const MAX_DIMENSION: u32 = 65_536;
/// The largest picture [`encode_rgba8`] accepts, in pixels.
pub const MAX_PIXELS: u64 = 100_000_000;

/// How to encode a picture.
#[derive(Clone, Copy, Debug)]
pub struct EncodeOptions<'a> {
    speed: u8,
    quality: u8,
    exif: Option<&'a [u8]>,
}

impl<'a> EncodeOptions<'a> {
    /// `speed` runs from 1, the slowest and smallest, to 10; `quality` from
    /// 1 to 100, the best. Values outside those ranges are refused by the
    /// encode.
    pub fn new(speed: u8, quality: u8) -> Self {
        Self {
            speed,
            quality,
            exif: None,
        }
    }

    /// Attaches Exif metadata: a TIFF block, or an already framed HEIF Exif
    /// item.
    pub fn with_exif(mut self, exif: &'a [u8]) -> Self {
        self.exif = Some(exif);
        self
    }
}

/// Encodes RGBA8 pixels (row by row, no padding, colour not multiplied by
/// alpha) as an AVIF file.
///
/// `rgba` may be borrowed or owned. An owned buffer is freed once the
/// encoder's own planes are filled from it, before the encode runs, so it is
/// never held alongside the encoder's working memory. The bytes are the same
/// either way.
///
/// The parallel work stays on the calling Rayon pool, so concurrent encodes
/// on one pool together use at most its threads; called off any pool, that
/// work lands on the global pool. The size of the pool never changes the
/// bytes.
///
/// # Errors
///
/// Refuses dimensions, a buffer length, a speed or a quality outside what is
/// allowed, and reports a failure of the encoder; see [`EncodeError`].
pub fn encode_rgba8<'a>(
    rgba: impl Into<Cow<'a, [u8]>>,
    width: u32,
    height: u32,
    options: &EncodeOptions<'_>,
) -> Result<Vec<u8>, EncodeError> {
    encode_source(rgba.into(), width, height, options)
}

/// Picture area per AV1 tile: a 300x300 square. Tiles bound the encoder's
/// working memory, so more of them lower the peak at a small cost in file
/// size. A 250-wide or smaller copy stays one tile.
const PIXELS_PER_TILE: usize = 300 * 300;

/// How many tiles an encode uses. The target is the picture's area over
/// [`PIXELS_PER_TILE`], capped by [`area_tiles`], rounded down
/// to a power of two, and at least one. rav1e cannot lay out every count:
/// asked for `n`, it encodes the first layout on its ladder with at least
/// `n` tiles, which on a 3840x2160 picture turns a request for 64 into 105.
/// So this returns the largest count rav1e actually lays out that does not
/// exceed the target, and requesting it yields exactly that many tiles.
/// The pool never enters into it.
fn picture_tiles(width: u32, height: u32, speed: u8, quality: u8) -> usize {
    // An empty picture has no layout; the encode refuses it afterwards.
    if width == 0 || height == 0 {
        return 1;
    }
    let wanted = (width as usize * height as usize) / PIXELS_PER_TILE;
    let target = 1
        << wanted
            .min(area_tiles(width, height, speed, quality))
            .max(1)
            .ilog2();
    (1..=target)
        .rev()
        .map(|requested| rav1e_tiles(width, height, requested))
        .find(|&actual| actual <= target)
        .unwrap_or(1)
}

/// The number of tiles rav1e encodes when asked for `requested`: its own
/// selection loop over [`rav1e::tiling::TilingInfo`], for a still picture
/// (one frame per second) with 64x64 superblocks and no 4:2:2.
fn rav1e_tiles(width: u32, height: u32, requested: usize) -> usize {
    use rav1e::tiling::TilingInfo;
    const SB_SIZE_LOG2: usize = 6;
    const FRAME_RATE: f64 = 1.0;
    let layout = |cols_log2, rows_log2| {
        TilingInfo::from_target_tiles(
            SB_SIZE_LOG2,
            width as usize,
            height as usize,
            FRAME_RATE,
            cols_log2,
            rows_log2,
            false,
        )
    };
    let mut tiling = layout(0, 0);
    let (mut rows_log2, mut cols_log2) = (0, 0);
    while rows_log2 < tiling.max_tile_rows_log2 || cols_log2 < tiling.max_tile_cols_log2 {
        tiling = layout(cols_log2, rows_log2);
        if tiling.rows * tiling.cols >= requested {
            break;
        }
        if (tiling.tile_height_sb >= tiling.tile_width_sb
            && tiling.tile_rows_log2 < tiling.max_tile_rows_log2)
            || cols_log2 >= tiling.max_tile_cols_log2
        {
            rows_log2 += 1;
        } else {
            cols_log2 += 1;
        }
    }
    tiling.rows * tiling.cols
}

/// The most tiles the speed and quality allow: the image area over the
/// smallest tile area [`speed_settings`] permits.
fn area_tiles(width: u32, height: u32, speed: u8, quality: u8) -> usize {
    let quantizer = quality_to_quantizer(f32::from(quality));
    let (_, min_tile) = speed_settings(speed.min(10), quantizer);
    (width as usize * height as usize) / (min_tile * min_tile)
}

fn encode_source(
    source: Cow<'_, [u8]>,
    width: u32,
    height: u32,
    options: &EncodeOptions<'_>,
) -> Result<Vec<u8>, EncodeError> {
    let &EncodeOptions {
        speed,
        quality,
        exif,
    } = options;
    let rgba = &source[..];
    let pixels = u64::from(width) * u64::from(height);
    if width == 0
        || height == 0
        || width > MAX_DIMENSION
        || height > MAX_DIMENSION
        || pixels > MAX_PIXELS
    {
        return Err(EncodeError::Dimensions { width, height });
    }
    let expected = pixels as usize * 4;
    if rgba.len() != expected {
        return Err(EncodeError::BufferLength {
            expected,
            actual: rgba.len(),
        });
    }
    if !(1..=10).contains(&speed) {
        return Err(EncodeError::Speed(speed));
    }
    if !(1..=100).contains(&quality) {
        return Err(EncodeError::Quality(quality));
    }
    let tiles = picture_tiles(width, height, speed, quality);
    let (w, h) = (width as usize, height as usize);
    let prepare = |chroma, fill: &dyn Fn(&mut Frame<u8>)| {
        prepare_av1(w, h, speed, quality, tiles, chroma, fill)
    };
    // Every plane is filled before any encode starts, so the source is
    // released first and never held beside the encoder's working memory.
    if rgba.as_chunks::<4>().0.iter().all(|px| px[3] == 255) {
        let color = prepare(ChromaSampling::Cs444, &|frame| {
            fill_color(frame, rgba, w, h, false)
        })?;
        drop(source);
        let color = finish_av1(color)?;
        return container::write(&color, None, width, height, exif);
    }
    let (color, alpha) = rayon::join(
        || {
            prepare(ChromaSampling::Cs444, &|frame| {
                fill_color(frame, rgba, w, h, true)
            })
        },
        || {
            prepare(ChromaSampling::Cs400, &|frame| {
                fill_alpha(frame, rgba, w, h)
            })
        },
    );
    let (color, alpha) = (color?, alpha?);
    drop(source);
    // Colour and alpha encode side by side; both stay on this pool and each
    // takes the same tile count.
    let (color, alpha) = rayon::join(|| finish_av1(color), || finish_av1(alpha));
    container::write(&color?, Some(&alpha?), width, height, exif)
}
