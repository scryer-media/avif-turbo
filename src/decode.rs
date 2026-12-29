//! AVIF decoding: the container is taken apart, the AV1 decoder decodes each
//! still, and the YUV planes are converted straight into a buffer the caller
//! owns: either while they are decoded, a few rows at a time, or from a
//! [`Picture`] that keeps them, which can also be read as they are.

mod bands;
mod convert;
mod limits;
mod memory;
mod pixels;
mod planes;
#[cfg(all(test, repository, not(target_family = "wasm")))]
mod reference_tests;
mod still;
#[cfg(test)]
mod still_tests;
#[cfg(test)]
mod tests;
mod view;

use crate::av1::dec::{Picture as Planar, Rav1dError, Settings};

pub use self::{
    bands::{CodedRows, PlaneRows},
    limits::DecodeLimits,
    memory::DecodeOutput,
    pixels::PixelRows,
    planes::{CodedPlane, CodedPlanes},
    still::{Still, read},
};
use self::{
    convert::{AlphaScale, Conversion, Matrix, Output, Planes, demultiply, premultiply},
    planes::Format,
    view::View,
};
#[cfg(test)]
use crate::container;
use crate::{
    av1::SequenceHeader,
    container::{Cicp, CodedImage, Image, Transform},
    error::{Av1Error, DecodeError, Malformed, Unsupported},
    plane::Layout,
};

/// How alpha lands in the output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AlphaOutput {
    /// Colour not multiplied by alpha.
    #[default]
    Straight,
    /// Colour multiplied by alpha.
    Premultiplied,
}

/// A decoded AVIF still: the decoder's YUV planes, not yet converted.
///
/// It borrows nothing and is `Send` and `Sync`.
pub struct Picture {
    color: Layer,
    alpha: Option<Layer>,
    alpha_premultiplied: bool,
    cicp: Cicp,
    matrix: Matrix,
    transforms: Vec<Transform>,
    view: View,
    icc: Option<Vec<u8>>,
    exif: Option<Vec<u8>>,
    xmp: Option<Vec<u8>>,
}

impl Picture {
    /// The width in pixels, after the file's crop and rotation.
    pub fn width(&self) -> u32 {
        self.view.width as u32
    }

    /// The height in pixels, after the file's crop and rotation.
    pub fn height(&self) -> u32 {
        self.view.height as u32
    }

    /// Samples in the converted picture, four for each pixel: the bytes
    /// [`Self::write_rgba8`] fills and the `u16`s [`Self::write_rgba16`]
    /// fills.
    pub fn rgba_len(&self) -> usize {
        self.view.width * self.view.height * 4
    }

    /// Bits per colour sample in the file: 8, 10 or 12.
    pub fn bit_depth(&self) -> u8 {
        self.color.header.bit_depth
    }

    /// True when the picture carries an alpha plane.
    pub fn has_alpha(&self) -> bool {
        self.alpha.is_some()
    }

    /// True when the file's colour is stored multiplied by its alpha. The
    /// converted pixels come out as asked for either way;
    /// [`Self::color_planes`] holds them as stored.
    pub fn is_alpha_premultiplied(&self) -> bool {
        self.alpha_premultiplied && self.has_alpha()
    }

    /// The planes the colour has and how its chroma is subsampled.
    pub fn layout(&self) -> Layout {
        Format::color(&self.color.header, self.cicp.full_range).layout
    }

    /// True when the picture is luma only.
    pub fn is_monochrome(&self) -> bool {
        self.color.header.monochrome
    }

    /// The colour description: the container's when it has one, else the AV1
    /// data's. [`Self::write_rgba8`] applies its matrix and range; primaries
    /// and transfer are left to the caller.
    pub fn cicp(&self) -> Cicp {
        self.cicp
    }

    /// The ICC profile, when the file has one that is not empty.
    pub fn icc_profile(&self) -> Option<&[u8]> {
        self.icc.as_deref()
    }

    /// The Exif metadata as a TIFF block, when the file has any that can be
    /// read: `None` when it is empty or has no TIFF header. Its orientation tag
    /// is not applied; the file's own rotation is.
    pub fn exif(&self) -> Option<&[u8]> {
        self.exif.as_deref()
    }

    /// The XMP metadata, when the file has any that can be read and is not
    /// empty.
    pub fn xmp(&self) -> Option<&[u8]> {
        self.xmp.as_deref()
    }

    /// The colour samples as the file stores them, without a copy:
    /// [`Self::cicp`] says what they mean. The planes are the whole coded
    /// picture; [`Self::transforms`] says how to cut and turn it for show,
    /// which subsampled chroma does not always allow before conversion.
    ///
    /// # Errors
    ///
    /// Refuses a grid whose tiles cut through chroma samples.
    pub fn color_planes(&self) -> Result<CodedPlanes<'_>, DecodeError> {
        CodedPlanes::color(&self.color, self.cicp.full_range)
    }

    /// The alpha samples as the file stores them, when it has any: one plane,
    /// [`Channel::Alpha`](crate::Channel::Alpha), of the size of the luma of
    /// [`Self::color_planes`]. Its bit depth and range are its own.
    ///
    /// # Errors
    ///
    /// Reports planes that do not cover the picture.
    pub fn alpha_plane(&self) -> Result<Option<CodedPlanes<'_>>, DecodeError> {
        self.alpha.as_ref().map(CodedPlanes::alpha).transpose()
    }

    /// The changes, in the order they apply, that make the shown picture out
    /// of [`Self::color_planes`] and [`Self::alpha_plane`]. The converted
    /// pixels have them applied.
    pub fn transforms(&self) -> &[Transform] {
        &self.transforms
    }

    /// Converts the picture into `out` as RGBA8, [`Self::rgba_len`] bytes,
    /// rows packed, cropped, rotated and mirrored as the file says. Without
    /// an alpha plane every pixel is opaque, so both [`AlphaOutput`]s write
    /// the same bytes.
    ///
    /// Deeper samples are scaled to 8 bits. Subsampled chroma is taken from
    /// the nearest sample. An unspecified matrix is read as BT.601.
    ///
    /// # Errors
    ///
    /// Refuses a buffer that is not [`Self::rgba_len`] bytes.
    pub fn write_rgba8(&self, out: &mut [u8], alpha: AlphaOutput) -> Result<(), DecodeError> {
        self.write(out, alpha)
    }

    /// Converts the picture into `out` as RGBA of 16-bit samples in native
    /// byte order, [`Self::rgba_len`] of them. Otherwise the same as
    /// [`Self::write_rgba8`].
    ///
    /// Red, green, blue and alpha are worked out at the bit depth the file
    /// stores them with, then widened to 16 bits by repeating their high bits
    /// in the low ones, so 0 stays 0, the largest value becomes 65,535, and
    /// the high bits are the value before widening. Multiplying or dividing
    /// by alpha comes after that, in 16 bits.
    ///
    /// # Errors
    ///
    /// Refuses a buffer that is not [`Self::rgba_len`] samples.
    pub fn write_rgba16(&self, out: &mut [u16], alpha: AlphaOutput) -> Result<(), DecodeError> {
        self.write(out, alpha)
    }

    /// The picture as RGBA8, as [`Self::write_rgba8`] writes it, in a buffer of
    /// its own.
    ///
    /// # Errors
    ///
    /// [`DecodeError::OutOfMemory`] when there is no memory for the buffer.
    pub fn to_rgba8(&self, alpha: AlphaOutput) -> Result<Vec<u8>, DecodeError> {
        let mut out = zeroed(self.rgba_len())?;
        self.write_rgba8(&mut out, alpha)?;
        Ok(out)
    }

    /// The picture as RGBA of 16-bit samples, as [`Self::write_rgba16`] writes
    /// it, in a buffer of its own.
    ///
    /// # Errors
    ///
    /// [`DecodeError::OutOfMemory`] when there is no memory for the buffer.
    pub fn to_rgba16(&self, alpha: AlphaOutput) -> Result<Vec<u16>, DecodeError> {
        let mut out = zeroed(self.rgba_len())?;
        self.write_rgba16(&mut out, alpha)?;
        Ok(out)
    }

    fn write<T: Output>(&self, out: &mut [T], alpha: AlphaOutput) -> Result<(), DecodeError> {
        if out.len() != self.rgba_len() {
            return Err(DecodeError::BufferLength {
                expected: self.rgba_len(),
                actual: out.len(),
            });
        }
        let source = Source::new(self, alpha)?;
        let (width, height) = (self.view.width, self.view.height);
        if self.view.is_whole(self.color.width) {
            for (y, row) in out.chunks_exact_mut(width * 4).enumerate() {
                source.row(y, row);
            }
            return Ok(());
        }
        // Each source row is converted once, then its pixels are placed.
        let mut scratch = vec![T::default(); self.color.width * 4];
        if self.view.is_sideways() {
            // A source row is an output column.
            for x in 0..width {
                source.row(self.view.source(x, 0).1, &mut scratch);
                let pixels = scratch.as_chunks::<4>().0;
                for (y, row) in out.chunks_exact_mut(width * 4).enumerate().take(height) {
                    row.as_chunks_mut::<4>().0[x] = pixels[self.view.source(x, y).0];
                }
            }
        } else {
            for (y, row) in out.chunks_exact_mut(width * 4).enumerate() {
                source.row(self.view.source(0, y).1, &mut scratch);
                let pixels = scratch.as_chunks::<4>().0;
                for (x, pixel) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    *pixel = pixels[self.view.source(x, y).0];
                }
            }
        }
        Ok(())
    }
}

/// A buffer of `len` samples for a picture whose size was held to the caller's
/// limits.
fn zeroed<T: Output>(len: usize) -> Result<Vec<T>, DecodeError> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| DecodeError::OutOfMemory)?;
    out.resize(len, T::default());
    Ok(out)
}

impl std::fmt::Debug for Picture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Picture")
            .field("width", &self.width())
            .field("height", &self.height())
            .field("bit_depth", &self.bit_depth())
            .field("has_alpha", &self.has_alpha())
            .field("cicp", &self.cicp)
            .finish_non_exhaustive()
    }
}

/// Reads and decodes an AVIF still, and keeps its planes.
///
/// To get the pixels once, [`read`] and [`Still::write_rgba8`] take less memory,
/// and so does [`Still::decode_rows`] for the samples as they are stored.
///
/// A file that declares a picture past `limits` is refused before anything is
/// decoded; see [`DecodeLimits`]. One thread does the work: the caller's.
/// [`Still::with_threads`] followed by [`Still::decode`] uses more.
///
/// ```
/// use avif_turbo::{AlphaOutput, DecodeLimits, EncodeOptions, decode, encode_rgba8};
///
/// let file = encode_rgba8(&[90; 40 * 30 * 4], 40, 30, &EncodeOptions::new(8, 80))?;
/// let picture = decode(&file, DecodeLimits::default())?;
/// assert_eq!((picture.width(), picture.height()), (40, 30));
/// let rgba = picture.to_rgba8(AlphaOutput::Straight)?;
/// assert_eq!(rgba.len(), 40 * 30 * 4);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// Refuses a file that is not AVIF, is damaged, is over the limit or needs
/// something out of scope, each with its own [`DecodeError`].
pub fn decode(bytes: &[u8], limits: impl Into<DecodeLimits>) -> Result<Picture, DecodeError> {
    read(bytes, limits)?.decode()
}

/// Checks the declared sizes of an image, and of the AV1 data in it, against
/// the limits, and that its tiles are alike. Returns the first tile's
/// sequence header.
fn check(image: &Image<'_>, limits: DecodeLimits) -> Result<SequenceHeader, DecodeError> {
    let within = |width: u64, height: u64| {
        if !limits.allow(width, height) {
            let side = |side: u64| u32::try_from(side).unwrap_or(u32::MAX);
            return Err(DecodeError::TooLarge {
                width: side(width),
                height: side(height),
                limits,
            });
        }
        Ok(())
    };
    let (width, height) = image.canvas();
    within(width, height)?;
    let mut first: Option<SequenceHeader> = None;
    for coded in &image.coded {
        let header = SequenceHeader::find_in(coded.data.pieces())?;
        within(header.width.into(), header.height.into())?;
        if header.layered {
            return Err(Unsupported::Layered.into());
        }
        if coded.depths.iter().any(|&depth| depth != header.bit_depth) {
            return Err(Malformed::BitDepth.into());
        }
        match &first {
            None => first = Some(header),
            Some(first) => {
                let kind = |h: &SequenceHeader| (h.bit_depth, h.monochrome, h.subsampling, h.cicp);
                if kind(first) != kind(&header) {
                    return Err(Malformed::GridTiles.into());
                }
            }
        }
    }
    first.ok_or(Malformed::GridCells.into())
}

/// The decoded colour or alpha of a picture: one still, or a grid of them.
struct Layer {
    header: SequenceHeader,
    width: usize,
    height: usize,
    columns: usize,
    tile_width: usize,
    tile_height: usize,
    /// The distinct stills, and for each cell the one it shows.
    stills: Vec<Planar>,
    cells: Vec<usize>,
}

impl Layer {
    fn decode(image: Image<'_>, header: SequenceHeader, threads: u16) -> Result<Self, DecodeError> {
        let (tile_width, tile_height) = image
            .coded
            .first()
            .map_or((0, 0), |tile| (tile.width as usize, tile.height as usize));
        let stills = image
            .coded
            .iter()
            .map(|still| decode_av1(still, threads))
            .collect::<Result<Vec<_>, _>>()?;
        for still in &stills {
            check_planes(&Planes::of(still)?, still.bit_depth(), &header)?;
        }
        Ok(Self {
            header,
            width: image.width as usize,
            height: image.height as usize,
            columns: image.columns as usize,
            tile_width,
            tile_height,
            stills,
            cells: image.cells,
        })
    }

    fn planes(&self) -> Result<Vec<Planes<'_>>, DecodeError> {
        self.stills.iter().map(Planes::of).collect()
    }

    /// Calls `convert` for each tile that row `y` crosses, with the tile's
    /// planes, the row inside it, and the part of `row` it covers.
    fn row<T>(
        &self,
        planes: &[Planes<'_>],
        y: usize,
        row: &mut [T],
        convert: impl Fn(&Planes<'_>, usize, &mut [T]),
    ) {
        let cells = &self.cells[y / self.tile_height * self.columns..];
        for (part, &cell) in row.chunks_mut(self.tile_width * 4).zip(cells) {
            convert(&planes[cell], y % self.tile_height, part);
        }
    }
}

/// Holds what the decoder made to the header that was checked. A later one in
/// the same data could differ from it.
fn check_planes(
    planes: &Planes<'_>,
    bit_depth: usize,
    header: &SequenceHeader,
) -> Result<(), DecodeError> {
    if bit_depth != usize::from(header.bit_depth) {
        return Err(Malformed::BitDepth.into());
    }
    if planes.subsampling() != (!header.monochrome).then_some(header.subsampling) {
        return Err(Av1Error::Bitstream.into());
    }
    Ok(())
}

/// One AV1 still through the decoder.
fn decode_av1(image: &CodedImage<'_>, threads: u16) -> Result<Planar, DecodeError> {
    let data = image.data.joined()?;
    let picture = crate::av1::dec::decode_picture(&data, &settings_for(image, threads)?)
        .map_err(av1_failed)?;
    if (picture.width(), picture.height()) != (image.width, image.height) {
        return Err(Malformed::ImageSize.into());
    }
    Ok(picture)
}

/// The decoder's settings for a still of the size the container declares.
fn settings_for(image: &CodedImage<'_>, threads: u16) -> Result<Settings, DecodeError> {
    let mut settings = Settings::new();
    // The decoder takes 0 for one per processor, and 256 at most.
    let threads = threads.clamp(1, 256);
    settings.set_n_threads(threads.into()).map_err(av1_failed)?;
    // The picture must be that size, so nothing larger is worth decoding.
    // The limit on the size was checked before this.
    let pixels = u64::from(image.width) * u64::from(image.height);
    settings.set_frame_size_limit(u32::try_from(pixels).unwrap_or(u32::MAX));
    // Another shape of as many pixels is refused at the frame's header too.
    settings.set_frame_size(image.width, image.height);
    Ok(settings)
}

fn av1_failed(error: Rav1dError) -> DecodeError {
    match error {
        Rav1dError::OutOfMemory => DecodeError::OutOfMemory,
        // A frame that predicts from another is not a still picture.
        Rav1dError::UnsupportedBitstream | Rav1dError::NeedsReference => Unsupported::Av1.into(),
        Rav1dError::OutOfRange => Malformed::ImageSize.into(),
        Rav1dError::TryAgain => Av1Error::NoPicture.into(),
        _ => Av1Error::Bitstream.into(),
    }
}

/// What to do to the colour of a picture with alpha, once that is in place.
fn adjustment<T: Output>(stored_premultiplied: bool, output: AlphaOutput) -> Option<fn(&mut [T])> {
    match (stored_premultiplied, output) {
        (true, AlphaOutput::Straight) => Some(demultiply),
        (false, AlphaOutput::Premultiplied) => Some(premultiply),
        (true, AlphaOutput::Premultiplied) | (false, AlphaOutput::Straight) => None,
    }
}

/// A picture's planes with everything needed to convert a row of them.
struct Source<'a, T> {
    color: &'a Layer,
    planes: Vec<Planes<'a>>,
    conversion: Conversion<T>,
    alpha: Option<(&'a Layer, Vec<Planes<'a>>, AlphaScale)>,
    /// What to do to the colour once its alpha is in place.
    adjust: Option<fn(&mut [T])>,
}

impl<'a, T: Output> Source<'a, T> {
    fn new(picture: &'a Picture, output: AlphaOutput) -> Result<Self, DecodeError> {
        let color = &picture.color;
        let alpha = picture
            .alpha
            .as_ref()
            .map(|alpha| {
                let scale = AlphaScale::new(alpha.header.bit_depth, alpha.header.cicp.full_range);
                Ok::<_, DecodeError>((alpha, alpha.planes()?, scale))
            })
            .transpose()?;
        let adjust = alpha
            .as_ref()
            .and_then(|_| adjustment(picture.alpha_premultiplied, output));
        Ok(Self {
            color,
            planes: color.planes()?,
            conversion: Conversion::of(
                color.header.bit_depth,
                picture.cicp.full_range,
                picture.matrix,
            ),
            alpha,
            adjust,
        })
    }

    /// Row `y` of the picture as coded, before any crop or rotation.
    fn row(&self, y: usize, out: &mut [T]) {
        self.color.row(&self.planes, y, out, |planes, y, part| {
            T::convert_row(planes, &self.conversion, y, part);
        });
        if let Some((layer, planes, scale)) = &self.alpha {
            layer.row(planes, y, out, |planes, y, part| {
                planes.alpha_row(scale, y, part);
            });
        }
        if let Some(adjust) = self.adjust {
            adjust(out);
        }
    }
}
