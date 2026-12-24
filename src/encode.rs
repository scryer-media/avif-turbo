//! RGBA8 or planes to AVIF through the AV1 encoder.
//!
//! From RGBA8 the colour is one AV1 still picture: 8-bit YCbCr 4:4:4, full range, with
//! the BT.601 matrix, BT.709 primaries and the sRGB transfer. Quality maps
//! to a fixed quantizer, and speed picks the encoder's preset with
//! still-picture adjustments to partition sizes, transforms and the loop
//! filters. A translucent image also gets a monochrome alpha item at the
//! same quality, after the colour under transparent pixels is smoothed
//! toward its neighbours so it costs fewer bits; an opaque one has no alpha
//! item. Planes are encoded as they are, whatever their depth and layout,
//! with the same settings; those were chosen for 8-bit 4:4:4. An ICC profile
//! and Exif and XMP items may describe the colour item.
//!
//! The encoder's nested work runs on the calling Rayon pool, which only
//! decides how many tiles encode at once. The tile count comes from the
//! picture's area alone (see [`PIXELS_PER_TILE`]), so the bytes never depend
//! on the pool or the host.

mod clean;
mod direct;
mod planar;
#[cfg(test)]
mod planar_tests;
#[cfg(test)]
mod reconstruction_tests;
mod screening;
mod small;
mod still;
#[cfg(test)]
mod tests;
mod tuning;

use std::borrow::Cow;

use rav1e::prelude::{ChromaSampling, Frame};

pub use self::planar::{InputPlane, PlanarImage};
use self::{
    planar::{Sample, fill_planes},
    still::{
        Format, encoder, fill_alpha, fill_color, finish_av1, interleave, prepare_av1,
        prepare_interleaved,
    },
    tuning::area_tiles,
};
use crate::{
    av1::SequenceHeader,
    container::{self, Cicp, Coded, Still},
    error::EncodeError,
};

/// AV1 caps each frame side at 65,536 pixels.
pub const MAX_DIMENSION: u32 = 65_535;
/// The largest picture that is encoded, in pixels.
pub const MAX_PIXELS: u64 = 100_000_000;

/// How to encode a picture.
#[derive(Clone, Copy, Debug)]
pub struct EncodeOptions<'a> {
    speed: u8,
    quality: u8,
    icc: Option<&'a [u8]>,
    exif: Option<&'a [u8]>,
    xmp: Option<&'a [u8]>,
}

impl<'a> EncodeOptions<'a> {
    /// `speed` runs from 1, the slowest and smallest, to 10; `quality` from
    /// 1 to 100, the best. Values outside those ranges are refused by the
    /// encode.
    pub fn new(speed: u8, quality: u8) -> Self {
        Self {
            speed,
            quality,
            icc: None,
            exif: None,
            xmp: None,
        }
    }

    /// Attaches Exif metadata: a TIFF block, or an already framed HEIF Exif
    /// item.
    pub fn with_exif(mut self, exif: &'a [u8]) -> Self {
        self.exif = Some(exif);
        self
    }

    /// Attaches an ICC profile, as it is; an empty one is left out. Readers
    /// use it for the primaries and the transfer. The matrix and the range
    /// still come from the colour description.
    pub fn with_icc_profile(mut self, icc: &'a [u8]) -> Self {
        self.icc = Some(icc).filter(|icc| !icc.is_empty());
        self
    }

    /// Attaches an XMP packet, as it is; an empty one is left out.
    pub fn with_xmp(mut self, xmp: &'a [u8]) -> Self {
        self.xmp = Some(xmp).filter(|xmp| !xmp.is_empty());
        self
    }

    fn check(&self) -> Result<(), EncodeError> {
        if !(1..=10).contains(&self.speed) {
            return Err(EncodeError::Speed(self.speed));
        }
        if !(1..=100).contains(&self.quality) {
            return Err(EncodeError::Quality(self.quality));
        }
        Ok(())
    }
}

/// Encodes RGBA8 pixels (row by row, no padding, colour not multiplied by
/// alpha) as an AVIF file.
///
/// `rgba` may be borrowed or owned. The planes of an owned opaque picture are
/// made in its own buffer, unless it is too small, and any other owned buffer
/// is freed once the encoder's planes are filled from it, before the encode
/// runs. So an owned buffer is never held alongside a second copy of the
/// picture while it encodes. The bytes are the same either way.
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

/// Encodes planes of 8, 10 or 12 bits, in 4:4:4, 4:2:2, 4:2:0 or luma alone,
/// as an AVIF file. The samples go to the encoder as they are, and the file
/// says of them what the image's [`Cicp`] says.
///
/// Speed and quality mean what they mean to [`encode_rgba8`], and the same
/// rules pick the tiles, so the pool never changes the bytes here either.
///
/// Every matrix AV1 has a code for is written, also those
/// [`decode`](crate::decode) refuses because they need more than a sum.
///
/// # Errors
///
/// Refuses what [`encode_rgba8`] refuses, planes that do not match the
/// image's size, layout and bit depth, and a colour description AV1 does not
/// allow; see [`EncodeError`].
pub fn encode_planes(
    image: &PlanarImage<'_>,
    options: &EncodeOptions<'_>,
) -> Result<Vec<u8>, EncodeError> {
    let (width, height) = image.size();
    check_size(width, height)?;
    options.check()?;
    let format = image.color_format()?;
    if format.bit_depth == 8 {
        encode_views::<u8>(image, format, options)
    } else {
        encode_views::<u16>(image, format, options)
    }
}

fn encode_views<T: Sample>(
    image: &PlanarImage<'_>,
    format: Format,
    options: &EncodeOptions<'_>,
) -> Result<Vec<u8>, EncodeError> {
    let (width, height) = image.size();
    let &EncodeOptions { speed, quality, .. } = options;
    let color = image.color_views::<T>()?;
    let alpha = image.alpha_view::<T>()?;
    let encode = |format: Format, views: &[_]| {
        let tiles = picture_tiles(width, height, speed, quality, format.chroma_sampling);
        let (w, h) = (width as usize, height as usize);
        let encoder = encoder(w, h, speed, quality, tiles, format)?;
        finish_av1(prepare_av1(encoder, &|frame| fill_planes(frame, views))?)
    };
    let (color, alpha) = rayon::join(
        || encode(format, &color),
        || {
            alpha
                .map(|alpha| encode(format.alpha(), &[alpha]))
                .transpose()
        },
    );
    wrap(
        width,
        height,
        &color?,
        alpha?.as_deref(),
        Some(image.cicp()),
        options,
    )
}

/// The file around encoded pictures.
fn wrap(
    width: u32,
    height: u32,
    color: &[u8],
    alpha: Option<&[u8]>,
    cicp: Option<Cicp>,
    options: &EncodeOptions<'_>,
) -> Result<Vec<u8>, EncodeError> {
    let coded = |data| {
        let header = SequenceHeader::find(data).map_err(|_| EncodeError::Encoder)?;
        Ok::<_, EncodeError>(Coded { data, header })
    };
    container::write(&Still {
        width,
        height,
        color: coded(color)?,
        alpha: alpha.map(coded).transpose()?,
        cicp,
        icc: options.icc,
        exif: options.exif,
        xmp: options.xmp,
    })
}

fn check_size(width: u32, height: u32) -> Result<(), EncodeError> {
    let pixels = u64::from(width) * u64::from(height);
    if width == 0
        || height == 0
        || width > MAX_DIMENSION
        || height > MAX_DIMENSION
        || pixels > MAX_PIXELS
    {
        return Err(EncodeError::Dimensions { width, height });
    }
    Ok(())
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
fn picture_tiles(width: u32, height: u32, speed: u8, quality: u8, chroma: ChromaSampling) -> usize {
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
        .map(|requested| rav1e_tiles(width, height, requested, chroma))
        .find(|&actual| actual <= target)
        .unwrap_or(1)
}

/// The number of tiles rav1e encodes when asked for `requested`: its own
/// selection loop over [`rav1e::tiling::TilingInfo`], for a still picture
/// (one frame per second) with 64x64 superblocks. 4:2:2 tiles are an even
/// number of superblocks wide.
fn rav1e_tiles(width: u32, height: u32, requested: usize, chroma: ChromaSampling) -> usize {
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
            chroma == ChromaSampling::Cs422,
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

fn encode_source(
    source: Cow<'_, [u8]>,
    width: u32,
    height: u32,
    options: &EncodeOptions<'_>,
) -> Result<Vec<u8>, EncodeError> {
    let &EncodeOptions { speed, quality, .. } = options;
    let rgba = &source[..];
    check_size(width, height)?;
    let expected = width as usize * height as usize * 4;
    if rgba.len() != expected {
        return Err(EncodeError::BufferLength {
            expected,
            actual: rgba.len(),
        });
    }
    options.check()?;
    let tiles = picture_tiles(width, height, speed, quality, ChromaSampling::Cs444);
    let (w, h) = (width as usize, height as usize);
    let prepare = |format, fill: &dyn Fn(&mut Frame<u8>)| {
        prepare_av1(encoder(w, h, speed, quality, tiles, format)?, fill)
    };
    // Every plane is filled before any encode starts, so the source is
    // released first and never held beside the encoder's working memory.
    if rgba.as_chunks::<4>().0.iter().all(|px| px[3] == 255) {
        // An owned buffer becomes the planes. Where they do not fit in it, and
        // for a borrowed one, the encoder has planes of its own.
        let source = match source {
            Cow::Owned(rgba) => interleave(rgba, w, h).map_err(Cow::Owned),
            borrowed => Err(borrowed),
        };
        let color = match source {
            Ok(planes) => {
                let encoder = encoder(w, h, speed, quality, tiles, Format::RGBA8)?;
                prepare_interleaved(encoder, planes)?
            }
            Err(rgba) => prepare(Format::RGBA8, &|frame| {
                fill_color(frame, &rgba, w, h, false);
            })?,
        };
        let color = finish_av1(color)?;
        return wrap(width, height, &color, None, None, options);
    }
    let (color, alpha) = rayon::join(
        || prepare(Format::RGBA8, &|frame| fill_color(frame, rgba, w, h, true)),
        || {
            prepare(Format::RGBA8.alpha(), &|frame| {
                fill_alpha(frame, rgba, w, h)
            })
        },
    );
    let (color, alpha) = (color?, alpha?);
    drop(source);
    // Colour and alpha encode side by side; both stay on this pool and each
    // takes the same tile count.
    let (color, alpha) = rayon::join(|| finish_av1(color), || finish_av1(alpha));
    wrap(width, height, &color?, Some(&alpha?), None, options)
}
