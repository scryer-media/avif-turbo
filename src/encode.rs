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
//! The number of threads only decides how many tiles encode at once. The tile
//! count comes from the picture's area alone (see [`PIXELS_PER_TILE`]), so the
//! bytes never depend on the threads or the host.

mod clean;
mod color;
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod convert;
mod direct;
mod planar;
#[cfg(test)]
mod planar_tests;
mod push;
#[cfg(all(test, repository, not(target_family = "wasm")))]
mod reconstruction_tests;
mod rgba;
#[cfg(test)]
mod rows_tests;
mod screening;
mod slow;
mod small;
mod still;
mod streamed;
#[cfg(test)]
mod tests;
mod tuning;
mod workers;

use std::{borrow::Cow, ops::Range};

use crate::av1::enc::prelude::{ChromaSampling, Context};

pub use self::{
    planar::{InputPlane, InputPlaneRows, InputRows, PlanarFormat, PlanarImage},
    push::RowEncoder,
};
use self::{
    planar::{Item, Sample, View},
    rgba::{Pulled, Whole, is_opaque},
    still::{Format, encoder, finish_av1, interleave, prepare_interleaved},
    streamed::Streamed,
    tuning::area_tiles,
    workers::Workers,
};
use crate::{
    av1::SequenceHeader,
    container::{self, Cicp, Coded, Still},
    error::EncodeError,
    plane::Channel,
};

/// The widest and the highest picture that is encoded, in pixels.
pub const MAX_DIMENSION: u32 = 65_535;
/// The largest picture that is encoded, in pixels, and the largest that is
/// decoded with the default [`DecodeLimits`](crate::DecodeLimits).
pub const MAX_PIXELS: u64 = 100_000_000;
/// The most rows that are asked for at a time. An even number, so that they
/// have whole rows of chroma.
const BAND_ROWS: usize = 16;

/// How to encode a picture: speed and quality, the threads to use, and the
/// metadata that goes into the file.
///
/// ```
/// use avif_turbo::EncodeOptions;
///
/// let profile = [0; 128];
/// let options = EncodeOptions::new(6, 85)
///     .with_threads(4)
///     .with_icc_profile(&profile);
/// ```
#[derive(Clone, Copy, Debug)]
#[must_use]
pub struct EncodeOptions<'a> {
    speed: u8,
    quality: u8,
    threads: u16,
    icc: Option<&'a [u8]>,
    exif: Option<&'a [u8]>,
    xmp: Option<&'a [u8]>,
    tune: Tune,
}

/// What the encoder spends the bytes of a colour picture on.
///
/// ```
/// use avif_turbo::{EncodeOptions, Tune};
///
/// let options = EncodeOptions::new(1, 85).with_tune(Tune::Psnr);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Tune {
    /// How the picture looks: texture and flat areas are kept at the cost of
    /// exact sample values. Files are smaller at the same SSIMULACRA 2 score.
    #[default]
    Perception,
    /// The least squared error against the source. Files are smaller at the
    /// same PSNR, and larger at the same SSIMULACRA 2 score.
    Psnr,
}

impl<'a> EncodeOptions<'a> {
    /// `speed` runs from 1, the slowest and smallest, to 10; `quality` from
    /// 1 to 100, the best. Values outside those ranges are refused by the
    /// encode, with [`EncodeError::Speed`] and [`EncodeError::Quality`].
    /// Speeds 1 and 2 weigh every mode in full, and count the texture a block
    /// of a colour picture loses. For a colour picture speed 1 also weighs
    /// every level, predicts luma by filters and divides blocks in every
    /// shape.
    pub const fn new(speed: u8, quality: u8) -> Self {
        Self {
            speed,
            quality,
            threads: 1,
            icc: None,
            exif: None,
            xmp: None,
            tune: Tune::Perception,
        }
    }

    /// Encodes on up to `threads` threads, from 1, which is the default and what
    /// 0 means too, to 256. The bytes are the same for any number.
    ///
    /// With 1 all of the work is done on the calling thread. With more, the
    /// tiles of the picture are encoded at the same time, those of the colour
    /// and of the alpha together, on threads that are started for the call and
    /// end with it. No more are started than there are tiles.
    ///
    /// When a call with more than 1 is made on a thread of a Rayon pool, no
    /// threads are started: that pool does the work, and its size is the limit
    /// in place of `threads`. So encodes that run side by side on one pool
    /// together use no more than its threads.
    ///
    /// On WebAssembly without threads any number is taken for 1.
    pub const fn with_threads(mut self, threads: u16) -> Self {
        self.threads = threads;
        self
    }

    /// Attaches Exif metadata: a TIFF block, or an already framed HEIF Exif
    /// item. An empty one is left out.
    pub fn with_exif(mut self, exif: &'a [u8]) -> Self {
        self.exif = Some(exif).filter(|exif| !exif.is_empty());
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

    /// Chooses what the colour is coded for, at any speed;
    /// [`Tune::Perception`] is the default. Alpha is coded the same for either.
    pub const fn with_tune(mut self, tune: Tune) -> Self {
        self.tune = tune;
        self
    }

    /// Whether the colour is coded for squared error.
    const fn for_error(&self) -> bool {
        matches!(self.tune, Tune::Psnr)
    }

    /// What the pixels of an RGBA8 picture are coded as.
    fn rgba8(&self) -> Format {
        Format {
            for_error: self.for_error(),
            ..Format::RGBA8
        }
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
/// The file describes its colour as [`Cicp::SRGB`]. It has an alpha item when a
/// pixel is not opaque, and the colour under transparent pixels is then
/// smoothed so that it takes fewer bytes.
///
/// ```
/// use avif_turbo::{EncodeOptions, encode_rgba8};
///
/// let pixels = [200, 40, 40, 255].repeat(32 * 16);
/// let options = EncodeOptions::new(8, 80);
/// let kept = encode_rgba8(&pixels, 32, 16, &options)?;
/// let given = encode_rgba8(pixels, 32, 16, &options)?;
/// assert_eq!(kept, given);
/// # Ok::<(), avif_turbo::EncodeError>(())
/// ```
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

/// Encodes a picture whose RGBA8 rows are asked for a few at a time, so that it
/// need not be in memory as a whole. The file is the one [`encode_rgba8`]
/// writes of the same pixels.
///
/// `fill` gets the numbers of some rows and a buffer for their pixels: row by
/// row, no padding, colour not multiplied by alpha. It writes all of the
/// buffer, which may hold anything before. The rows are asked for from the top
/// down, each once, a few at a time. How many come together may change from
/// one release to the next.
///
/// What is held is the encoder's planes, three bytes a pixel, and a fourth for
/// alpha from the first pixel on that is not opaque. Encoding starts once the
/// last row is there, because the quantizer depends on all of the picture.
/// [`encode_rgba8_reread`] holds less when the rows can be made again. For a
/// source that hands its rows over there is [`RowEncoder`].
///
/// ```
/// use avif_turbo::{EncodeError, EncodeOptions, encode_rgba8, encode_rgba8_rows};
///
/// let options = EncodeOptions::new(8, 80);
/// let file = encode_rgba8_rows(40, 100, &options, |rows, pixels| {
///     for (y, row) in rows.zip(pixels.chunks_exact_mut(40 * 4)) {
///         row.as_chunks_mut::<4>().0.fill([y as u8, 80, 80, 255]);
///     }
///     Ok::<_, EncodeError>(())
/// })?;
///
/// let whole: Vec<u8> = (0..100).flat_map(|y| [y, 80, 80, 255].repeat(40)).collect();
/// assert_eq!(file, encode_rgba8(whole, 40, 100, &options)?);
/// # Ok::<(), EncodeError>(())
/// ```
///
/// # Errors
///
/// Refuses what [`encode_rgba8`] refuses, before it asks for any row. When
/// `fill` fails it is not called again, and its error comes back.
pub fn encode_rgba8_rows<E: From<EncodeError>>(
    width: u32,
    height: u32,
    options: &EncodeOptions<'_>,
    fill: impl FnMut(Range<u32>, &mut [u8]) -> Result<(), E>,
) -> Result<Vec<u8>, E> {
    check_size(width, height)?;
    options.check()?;
    let &EncodeOptions { speed, quality, .. } = options;
    let tiles = picture_tiles(width, height, speed, quality, ChromaSampling::Cs444);
    let size = (width as usize, height as usize);
    let mut source = Pulled {
        fill,
        width: size.0,
        band: Vec::new(),
    };
    let workers = Workers::new(options.threads, tiles * 2);
    let picture = rgba::gather(&mut source, size, tiles, options, &workers)?;
    drop(source);
    let (color, alpha) = picture.encode(&workers)?;
    Ok(wrap(width, height, color, alpha.as_deref(), None, options)?)
}

/// Encodes a picture as [`encode_rgba8_rows`] does, but holds only the planes
/// of the tiles being coded, by asking for the rows more than once. The file is
/// the same.
///
/// `fill` is asked for all rows from the top down, a few at a time, and
/// then for all of them again: twice when the picture is opaque, else three
/// times. It has to give the same pixels each time; when it does not, the file
/// is that of no one picture. For a picture with one row of tiles, and at
/// speed 1, all planes are held and the rows asked for once.
///
/// How much is held grows with [`EncodeOptions::with_threads`]: the rows of
/// tiles the threads can work on, and one more when there are several threads.
///
/// ```
/// use avif_turbo::{EncodeError, EncodeOptions, encode_rgba8_reread};
///
/// // Each pixel of a 100x150 picture becomes four of the file.
/// let small: Vec<[u8; 4]> = (0..15_000_u32).map(|at| [at as u8, 90, 60, 255]).collect();
/// let file = encode_rgba8_reread(200, 300, &EncodeOptions::new(9, 80), |rows, pixels| {
///     for (y, row) in rows.zip(pixels.chunks_exact_mut(200 * 4)) {
///         let source = &small[y as usize / 2 * 100..][..100];
///         for (pair, pixel) in row.chunks_exact_mut(8).zip(source) {
///             pair[..4].copy_from_slice(pixel);
///             pair[4..].copy_from_slice(pixel);
///         }
///     }
///     Ok::<_, EncodeError>(())
/// })?;
/// # assert!(!file.is_empty());
/// # Ok::<(), EncodeError>(())
/// ```
///
/// # Errors
///
/// Those of [`encode_rgba8_rows`].
pub fn encode_rgba8_reread<E: From<EncodeError>>(
    width: u32,
    height: u32,
    options: &EncodeOptions<'_>,
    fill: impl FnMut(Range<u32>, &mut [u8]) -> Result<(), E>,
) -> Result<Vec<u8>, E> {
    check_size(width, height)?;
    options.check()?;
    let &EncodeOptions { speed, quality, .. } = options;
    let tiles = picture_tiles(width, height, speed, quality, ChromaSampling::Cs444);
    let size = (width as usize, height as usize);
    let workers = Workers::new(options.threads, tiles * 2);
    let Some(streamed) = Streamed::new(size, tiles, options, &workers)? else {
        return encode_rgba8_rows(width, height, options, fill);
    };
    let (color, alpha) = streamed.encode(&mut Pulled {
        fill,
        width: size.0,
        band: Vec::new(),
    })?;
    Ok(wrap(width, height, color, alpha.as_deref(), None, options)?)
}

/// Encodes planes of 8, 10 or 12 bits, in 4:4:4, 4:2:2, 4:2:0 or luma alone,
/// as an AVIF file. The samples go to the encoder as they are, and the file
/// says of them what the image's [`Cicp`] says.
///
/// Speed, quality and threads mean what they mean to [`encode_rgba8`].
///
/// Every matrix AV1 has a code for is written, also those
/// [`decode`](crate::decode) refuses because they need more than a sum.
///
/// ```
/// use avif_turbo::{
///     Cicp, EncodeOptions, InputPlane, Layout, PlanarImage, Samples, encode_planes,
/// };
///
/// // 4:2:0 in 10 bits, each plane without a gap between its rows.
/// let luma = vec![400_u16; 64 * 48];
/// let chroma = vec![512_u16; 32 * 24];
/// let planes = [
///     InputPlane::new(Samples::U16(&luma), 64),
///     InputPlane::new(Samples::U16(&chroma), 32),
///     InputPlane::new(Samples::U16(&chroma), 32),
/// ];
/// let image = PlanarImage::new(64, 48, Layout::I420, 10, Cicp::BT2100_PQ, &planes);
/// let file = encode_planes(&image, &EncodeOptions::new(8, 80))?;
/// # assert_eq!(avif_turbo::read(&file, 4000).unwrap().cicp(), Cicp::BT2100_PQ);
/// # Ok::<(), avif_turbo::EncodeError>(())
/// ```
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
    let format = image.format();
    let coded = format.checked(options)?;
    if coded.bit_depth == 8 {
        encode_views::<u8>(image, coded, options)
    } else {
        encode_views::<u16>(image, coded, options)
    }
}

/// Encodes planes whose rows are asked for a few at a time, so that the picture
/// need not be in memory a second time. The file is the one [`encode_planes`]
/// writes of the same samples.
///
/// `fill` writes the samples of the rows it gets, straight into the encoder's
/// planes: every row of every plane, and of the alpha when the format has it.
/// The rows come from the top down, each once, a few at a time, and how many
/// come together may change from one release to the next. They match what
/// [`Still::decode_rows`](crate::Still::decode_rows) gives, but for the alpha,
/// which comes together with the colour here.
///
/// ```
/// use avif_turbo::{
///     Channel, Cicp, EncodeError, EncodeOptions, Layout, PlanarFormat, SamplesMut,
///     encode_planes_rows,
/// };
///
/// let format = PlanarFormat::new(40, 100, Layout::I420, 10, Cicp::new(1, 13, 6, false));
/// let file = encode_planes_rows(&format, &EncodeOptions::new(8, 80), |rows| {
///     for plane in rows.planes_mut() {
///         let luma = plane.channel() == Channel::Luma;
///         for y in plane.rows() {
///             if let Some(SamplesMut::U16(row)) = plane.row_mut(y) {
///                 row.fill(if luma { 64 + y as u16 } else { 512 });
///             }
///         }
///     }
///     Ok::<_, EncodeError>(())
/// })?;
/// assert_eq!(avif_turbo::read(&file, 4000).unwrap().height(), 100);
/// # Ok::<(), EncodeError>(())
/// ```
///
/// # Errors
///
/// Refuses what [`encode_planes`] refuses: a size, options or a format before
/// it asks for any row, a sample that is too large when it gets it. When
/// `fill` fails it is not called again, and its error comes back.
pub fn encode_planes_rows<E: From<EncodeError>>(
    format: &PlanarFormat,
    options: &EncodeOptions<'_>,
    mut fill: impl FnMut(&mut InputRows<'_>) -> Result<(), E>,
) -> Result<Vec<u8>, E> {
    let coded = format.checked(options)?;
    if coded.bit_depth == 8 {
        encode_filled(
            planar::encode_gathered::<u8, E>,
            format,
            coded,
            options,
            &mut fill,
        )
    } else {
        encode_filled(
            planar::encode_gathered::<u16, E>,
            format,
            coded,
            options,
            &mut fill,
        )
    }
}

/// Encodes planes as [`encode_planes_rows`] does, but holds only the planes of
/// the tiles being coded, by asking for the rows more than once. The file is the
/// same.
///
/// `fill` is asked for all rows from the top down, a few at a time, and then
/// for all of them again. The first time the planes are the luma and, when the
/// format has it, the alpha; the second time they are all there.
/// It has to give the same samples both times; when it does not, the file is
/// that of no one picture.
///
/// For a picture with one row of tiles, at speed 1, and for some sizes of 4:2:2
/// with alpha, all planes are held and the rows asked for once, with every
/// plane.
///
/// What is held grows with the threads as for [`encode_rgba8_reread`].
///
/// # Errors
///
/// Those of [`encode_planes_rows`].
pub fn encode_planes_reread<E: From<EncodeError>>(
    format: &PlanarFormat,
    options: &EncodeOptions<'_>,
    mut fill: impl FnMut(&mut InputRows<'_>) -> Result<(), E>,
) -> Result<Vec<u8>, E> {
    let coded = format.checked(options)?;
    if coded.bit_depth == 8 {
        encode_filled(
            planar::encode_refilled::<u8, E>,
            format,
            coded,
            options,
            &mut fill,
        )
    } else {
        encode_filled(
            planar::encode_refilled::<u16, E>,
            format,
            coded,
            options,
            &mut fill,
        )
    }
}

fn encode_views<T: Sample>(
    image: &PlanarImage<'_>,
    coded: Format,
    options: &EncodeOptions<'_>,
) -> Result<Vec<u8>, EncodeError> {
    let views = image.color_views::<T>()?;
    let alpha = image.alpha_view::<T>()?;
    let format = image.format();
    let workers = planar_workers(format, coded, options);
    let part = |channels: &[Channel], coded, views: &[View<'_, T>]| {
        let encoder = planar_encoder::<T>(format, coded, options, &workers)?;
        let items = vec![Item { channels, encoder }];
        planar::encode_refilled(format, items, &workers, &mut |rows| {
            for (rows, view) in rows.planes_mut().iter_mut().zip(views) {
                view.copy_to(rows);
            }
            Ok::<_, EncodeError>(())
        })
        .map(|mut coded| coded.pop().unwrap_or_default())
    };
    let (color, alpha) = workers.join(
        || part(format.channels(), coded, &views),
        || {
            alpha
                .as_ref()
                .map(|view| part(&[Channel::Alpha], coded.alpha(), std::slice::from_ref(view)))
                .transpose()
        },
    );
    let (width, height) = format.size();
    let cicp = Some(format.cicp());
    wrap(width, height, color?, alpha?.as_deref(), cicp, options)
}

/// The threads for a picture of planes.
fn planar_workers(format: &PlanarFormat, coded: Format, options: &EncodeOptions<'_>) -> Workers {
    let (width, height) = format.size();
    let &EncodeOptions { speed, quality, .. } = options;
    let tiles = |chroma| picture_tiles(width, height, speed, quality, chroma);
    let mut all = tiles(coded.chroma_sampling);
    if format.has_alpha() {
        all += tiles(ChromaSampling::Cs400);
    }
    Workers::new(options.threads, all)
}

fn planar_encoder<T: Sample>(
    format: &PlanarFormat,
    coded: Format,
    options: &EncodeOptions<'_>,
    workers: &Workers,
) -> Result<Context<T>, EncodeError> {
    let (width, height) = format.size();
    let &EncodeOptions { speed, quality, .. } = options;
    let tiles = picture_tiles(width, height, speed, quality, coded.chroma_sampling);
    let (w, h) = (width as usize, height as usize);
    encoder(w, h, speed, quality, tiles, coded, workers.is_serial())
}

/// Encodes with one of the functions of [`planar`] that ask `fill` for rows.
fn encode_filled<T: Sample, E: From<EncodeError>>(
    encode: impl FnOnce(
        &PlanarFormat,
        Vec<Item<'_, T>>,
        &Workers,
        &mut planar::Fill<'_, E>,
    ) -> Result<Vec<Vec<u8>>, E>,
    format: &PlanarFormat,
    coded: Format,
    options: &EncodeOptions<'_>,
    fill: &mut planar::Fill<'_, E>,
) -> Result<Vec<u8>, E> {
    let (width, height) = format.size();
    let workers = planar_workers(format, coded, options);
    let item = |channels, coded| {
        let encoder = planar_encoder::<T>(format, coded, options, &workers)?;
        Ok::<_, EncodeError>(Item { channels, encoder })
    };
    let mut items = vec![item(format.channels(), coded)?];
    if format.has_alpha() {
        items.push(item(&[Channel::Alpha], coded.alpha())?);
    }
    let mut data = encode(format, items, &workers, fill)?.into_iter();
    let color = data.next().unwrap_or_default();
    let (alpha, cicp) = (data.next(), Some(format.cicp()));
    Ok(wrap(width, height, color, alpha.as_deref(), cicp, options)?)
}

/// The parts of some rows that a source is asked for.
fn bands(rows: Range<usize>) -> impl Iterator<Item = Range<usize>> {
    let end = rows.end;
    rows.step_by(BAND_ROWS)
        .map(move |start| start..end.min(start + BAND_ROWS))
}

/// The file around encoded pictures.
fn wrap(
    width: u32,
    height: u32,
    color: Vec<u8>,
    alpha: Option<&[u8]>,
    cicp: Option<Cicp>,
    options: &EncodeOptions<'_>,
) -> Result<Vec<u8>, EncodeError> {
    let header = |data| SequenceHeader::find(data).map_err(|_| EncodeError::Encoder);
    let alpha = alpha.map(|data| {
        let header = header(data)?;
        Ok::<_, EncodeError>(Coded { data, header })
    });
    let still = Still {
        width,
        height,
        color: header(&color)?,
        alpha: alpha.transpose()?,
        cicp,
        icc: options.icc,
        exif: options.exif,
        xmp: options.xmp,
    };
    container::write(&still, color)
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

/// Picture area per tile from speed 4 on in a picture of more than
/// [`LARGE_PICTURE`]. What the encoder holds whatever the tiles are outweighs
/// a tile there, so half as many save 0.5% to 1%, and on one thread leave the
/// peak as it is.
const PIXELS_PER_LARGE_TILE: usize = 2 * PIXELS_PER_TILE;

/// The most pixels of a picture with tiles of [`PIXELS_PER_TILE`].
const LARGE_PICTURE: usize = 2_000_000;

/// How many tiles an encode uses. The target is the picture's area over
/// [`PIXELS_PER_TILE`], or [`PIXELS_PER_LARGE_TILE`], capped by
/// [`area_tiles`], rounded down
/// to a power of two, and at least one. rav1e cannot lay out every count:
/// asked for `n`, it encodes the first layout on its ladder with at least
/// `n` tiles, which on a 3840x2160 picture turns a request for 64 into 105.
/// So this returns the largest count rav1e actually lays out that does not
/// exceed the target, and requesting it yields exactly that many tiles.
/// The threads never enter into it.
fn picture_tiles(width: u32, height: u32, speed: u8, quality: u8, chroma: ChromaSampling) -> usize {
    // An empty picture has no layout; the encode refuses it afterwards.
    if width == 0 || height == 0 {
        return 1;
    }
    let pixels = width as usize * height as usize;
    let wanted = if speed >= 4 && pixels > LARGE_PICTURE {
        pixels / PIXELS_PER_LARGE_TILE
    } else {
        pixels / PIXELS_PER_TILE
    };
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
/// selection loop over [`crate::av1::enc::tiling::TilingInfo`], for a still picture
/// (one frame per second) with 64x64 superblocks. 4:2:2 tiles are an even
/// number of superblocks wide.
fn rav1e_tiles(width: u32, height: u32, requested: usize, chroma: ChromaSampling) -> usize {
    use crate::av1::enc::tiling::TilingInfo;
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
    let workers = Workers::new(options.threads, tiles * 2);
    // The planes of an owned opaque picture are made in its own buffer, where
    // they fit in it.
    let source = match source {
        Cow::Owned(rgba) if is_opaque(&rgba) => match interleave(rgba, w, h) {
            Ok(planes) => {
                let (format, serial) = (options.rgba8(), workers.is_serial());
                let encoder = encoder(w, h, speed, quality, tiles, format, serial)?;
                let prepared = prepare_interleaved(encoder, planes)?;
                let color = workers.run(|| finish_av1(prepared))?;
                return wrap(width, height, color, None, None, options);
            }
            Err(rgba) => Cow::Owned(rgba),
        },
        other => other,
    };
    let rgba = &source[..];
    if let Some(streamed) = Streamed::new((w, h), tiles, options, &workers)? {
        let (color, alpha) = streamed.encode(&mut Whole { rgba, width: w })?;
        return wrap(width, height, color, alpha.as_deref(), None, options);
    }
    let source_rows = &mut Whole { rgba, width: w };
    let picture = rgba::gather(source_rows, (w, h), tiles, options, &workers)?;
    // The source is released before the encode starts, and so is never held
    // beside the encoder's working memory.
    drop(source);
    let (color, alpha) = picture.encode(&workers)?;
    wrap(width, height, color, alpha.as_deref(), None, options)
}
