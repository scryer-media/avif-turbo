//! AVIF decoding: the container is taken apart, the AV1 decoder decodes each
//! still, and the YUV planes are converted straight into a buffer the caller
//! owns. The decoder's planes are the only other full-size copy, and can be
//! read as they are.

mod convert;
mod planes;
#[cfg(test)]
mod reference_tests;
#[cfg(test)]
mod tests;
mod view;

use rav1d::{Decoder, Picture as Planar, Rav1dError, Settings};

pub use self::planes::{CodedPlane, CodedPlanes};
use self::{
    convert::{AlphaScale, Conversion, Matrix, Output, Planes, demultiply, premultiply},
    view::View,
};
use crate::{
    av1::SequenceHeader,
    container::{self, Cicp, CodedImage, Image, Transform, exif_tiff},
    error::{Av1Error, DecodeError, Malformed, Unsupported},
};

/// How alpha lands in the output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AlphaOutput {
    /// Colour not multiplied by alpha.
    Straight,
    /// Colour multiplied by alpha.
    Premultiplied,
}

/// A decoded AVIF still: the decoder's YUV planes, not yet converted.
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
    /// [`Self::write_rgba`] fills and the `u16`s [`Self::write_rgba16`]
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

    /// True when the picture is luma only.
    pub fn is_monochrome(&self) -> bool {
        self.color.header.monochrome
    }

    /// The colour description: the container's when it has one, else the AV1
    /// data's. [`Self::write_rgba`] applies its matrix and range; primaries
    /// and transfer are left to the caller.
    pub fn cicp(&self) -> Cicp {
        self.cicp
    }

    /// The ICC profile, when the file has one.
    pub fn icc_profile(&self) -> Option<&[u8]> {
        self.icc.as_deref()
    }

    /// The Exif metadata as a TIFF block, when the file has any that can be
    /// read. Its orientation tag is not applied; the file's own rotation is.
    pub fn exif(&self) -> Option<&[u8]> {
        self.exif.as_deref()
    }

    /// The XMP metadata, when the file has any that can be read.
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
    pub fn write_rgba(&self, out: &mut [u8], alpha: AlphaOutput) -> Result<(), DecodeError> {
        self.write(out, alpha)
    }

    /// Converts the picture into `out` as RGBA of 16-bit samples in native
    /// byte order, [`Self::rgba_len`] of them. Otherwise the same as
    /// [`Self::write_rgba`].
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

/// Reads and decodes an AVIF still.
///
/// A file that declares more than `max_pixels` for its picture, for a coded
/// image or for all the tiles of a grid together is refused before anything
/// is decoded. Colour and alpha are each held to the limit on their own. One
/// thread does the work: the caller's.
///
/// # Errors
///
/// Refuses a file that is not AVIF, is damaged, is over the limit or needs
/// something out of scope, each with its own [`DecodeError`].
pub fn decode(bytes: &[u8], max_pixels: u64) -> Result<Picture, DecodeError> {
    let file = container::read(bytes)?;
    // Every size is checked before the first picture is decoded.
    let color_header = check(&file.color, max_pixels)?;
    let alpha = file
        .alpha
        .map(|image| Ok::<_, DecodeError>((check(&image, max_pixels)?, image)))
        .transpose()?;
    // The container's colour description takes precedence.
    let cicp = file.cicp.unwrap_or(color_header.cicp);
    let matrix = if color_header.monochrome {
        // Without chroma there is only the luma scale, whatever the matrix.
        Matrix::BT601
    } else {
        Matrix::from_code(cicp.matrix)?
    };
    let subsampled = !color_header.monochrome && color_header.subsampling != (false, false);
    if matrix == Matrix::Identity && subsampled {
        return Err(Malformed::IdentityMatrix.into());
    }
    let view = View::new(
        file.color.width as usize,
        file.color.height as usize,
        &file.transforms,
    );
    let owned = |bytes: Option<&[u8]>| bytes.map(<[u8]>::to_vec);
    Ok(Picture {
        icc: owned(file.icc),
        exif: owned(file.exif.as_deref().and_then(exif_tiff)),
        xmp: owned(file.xmp.as_deref()),
        color: Layer::decode(file.color, color_header)?,
        alpha: alpha
            .map(|(header, image)| Layer::decode(image, header))
            .transpose()?,
        alpha_premultiplied: file.premultiplied,
        cicp,
        matrix,
        transforms: file.transforms,
        view,
    })
}

/// Checks the declared sizes of an image, and of the AV1 data in it, against
/// the limit, and that its tiles are alike. Returns the first tile's
/// sequence header.
fn check(image: &Image<'_>, max_pixels: u64) -> Result<SequenceHeader, DecodeError> {
    // The RGBA8 output must fit this machine's address space as well.
    let most = max_pixels.min(isize::MAX as u64 / 4);
    let within = |width: u64, height: u64| {
        if width.saturating_mul(height) > most {
            let side = |side: u64| u32::try_from(side).unwrap_or(u32::MAX);
            return Err(DecodeError::TooLarge {
                width: side(width),
                height: side(height),
                max_pixels,
            });
        }
        Ok(())
    };
    let (width, height) = image.canvas();
    within(width, height)?;
    let mut first: Option<SequenceHeader> = None;
    for coded in &image.coded {
        let header = SequenceHeader::find(&coded.data.joined()?)?;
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
    fn decode(image: Image<'_>, header: SequenceHeader) -> Result<Self, DecodeError> {
        let (tile_width, tile_height) = image
            .coded
            .first()
            .map_or((0, 0), |tile| (tile.width as usize, tile.height as usize));
        let stills = image
            .coded
            .into_iter()
            .map(decode_av1)
            .collect::<Result<Vec<_>, _>>()?;
        for still in &stills {
            // A later sequence header could differ from the one checked.
            if still.bit_depth() != usize::from(header.bit_depth) {
                return Err(Malformed::BitDepth.into());
            }
            let planes = Planes::of(still)?;
            if planes.subsampling() != (!header.monochrome).then_some(header.subsampling) {
                return Err(Av1Error::Bitstream.into());
            }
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

/// One AV1 still through the decoder, on this thread.
fn decode_av1(image: CodedImage<'_>) -> Result<Planar, DecodeError> {
    let mut settings = Settings::new();
    settings.set_n_threads(1).map_err(av1_failed)?;
    // The picture must be the size the container declares, so nothing larger
    // is worth decoding. The limit on that size was checked before this.
    let pixels = u64::from(image.width) * u64::from(image.height);
    settings.set_frame_size_limit(u32::try_from(pixels).unwrap_or(u32::MAX));
    let mut decoder = Decoder::with_settings(&settings).map_err(|error| match error {
        Rav1dError::OutOfMemory => DecodeError::OutOfMemory,
        _ => Av1Error::Decoder.into(),
    })?;
    let data = image.data.copied()?.into_boxed_slice();
    let mut pending = match decoder.send_data(data) {
        Ok(()) => false,
        Err(Rav1dError::TryAgain) => true,
        Err(error) => return Err(av1_failed(error)),
    };
    // A still is one frame; the bound only stops a stream that never yields
    // one.
    for _ in 0..16 {
        match decoder.get_picture() {
            Ok(picture) => {
                if (picture.width(), picture.height()) != (image.width, image.height) {
                    return Err(Malformed::ImageSize.into());
                }
                return Ok(picture);
            }
            Err(Rav1dError::TryAgain) if pending => match decoder.send_pending_data() {
                Ok(()) => pending = false,
                Err(Rav1dError::TryAgain) => {}
                Err(error) => return Err(av1_failed(error)),
            },
            Err(Rav1dError::TryAgain) => {}
            Err(error) => return Err(av1_failed(error)),
        }
    }
    Err(Av1Error::NoPicture.into())
}

fn av1_failed(error: Rav1dError) -> DecodeError {
    match error {
        Rav1dError::OutOfMemory => DecodeError::OutOfMemory,
        // A frame that predicts from another is not a still picture.
        Rav1dError::UnsupportedBitstream | Rav1dError::NeedsReference => Unsupported::Av1.into(),
        Rav1dError::OutOfRange => Malformed::ImageSize.into(),
        _ => Av1Error::Bitstream.into(),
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
        let adjust: Option<fn(&mut [T])> = match (picture.alpha_premultiplied, output) {
            _ if alpha.is_none() => None,
            (true, AlphaOutput::Straight) => Some(demultiply),
            (false, AlphaOutput::Premultiplied) => Some(premultiply),
            (true, AlphaOutput::Premultiplied) | (false, AlphaOutput::Straight) => None,
        };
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
