//! A file that is read but not decoded. Its pixels are converted while the
//! AV1 decoder works, a few rows at a time, so that the planes are never
//! there in full.

use std::{
    ops::Range,
    sync::{Mutex, MutexGuard, PoisonError},
    thread,
};

use crate::av1::dec::{FrameMemory, Rav1dError, RowDecoder, Rows, Scratch};

use super::{
    AlphaOutput, CodedRows, DecodeLimits, Layer, Picture, adjustment, av1_failed, bands, check,
    check_planes,
    convert::{AlphaScale, Conversion, Matrix, Output, Planes},
    memory::{self, DecodeOutput},
    pixels::{self, PixelRows},
    planes::Format,
    settings_for,
    view::View,
    zeroed,
};
use crate::{
    av1::SequenceHeader,
    container::{self, Cicp, CodedImage, Container, Image, Transform, exif_tiff},
    error::{DecodeError, Malformed},
    plane::Layout,
};

/// An AVIF still whose container is read and checked, and whose pixels are
/// not decoded yet.
///
/// [`Self::write_rgba8`] decodes and converts in one go. It holds only a few
/// rows of the picture at a time, where [`Self::decode`] followed by
/// [`Picture::write_rgba8`] holds all of its planes, and writes the same
/// pixels.
///
/// It borrows the file and nothing else, keeps no state between calls, and is
/// `Send` and `Sync`.
pub struct Still<'a> {
    pub(super) file: Container<'a>,
    pub(super) color: SequenceHeader,
    pub(super) alpha: Option<SequenceHeader>,
    pub(super) cicp: Cicp,
    pub(super) matrix: Matrix,
    pub(super) view: View,
    limits: DecodeLimits,
    pub(super) threads: u16,
}

/// Reads the container of an AVIF still, without decoding the picture.
///
/// Everything the file says about the picture can be asked for then: its size,
/// bit depth, layout and colour description, and its metadata. A file that
/// declares a picture past `limits` is refused; see [`DecodeLimits`].
///
/// ```
/// use avif_turbo::{AlphaOutput, Cicp, DecodeLimits, EncodeOptions, Layout, encode_rgba8, read};
///
/// let file = encode_rgba8(&[90; 40 * 30 * 4], 40, 30, &EncodeOptions::new(8, 80))?;
/// let still = read(&file, DecodeLimits::default())?;
/// assert_eq!((still.width(), still.height()), (40, 30));
/// assert_eq!((still.bit_depth(), still.layout()), (8, Layout::I444));
/// assert_eq!(still.cicp(), Cicp::SRGB);
///
/// // Decoded straight into a buffer that the caller has.
/// let mut rgba = vec![0; still.rgba_len()];
/// still.with_threads(2).write_rgba8(&mut rgba, AlphaOutput::Straight)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// Refuses a file that is not AVIF, is damaged, is over the limit or needs
/// something out of scope, each with its own [`DecodeError`]. Damage in the
/// AV1 data shows only when that is decoded.
pub fn read(bytes: &[u8], limits: impl Into<DecodeLimits>) -> Result<Still<'_>, DecodeError> {
    let limits = limits.into();
    let file = container::read(bytes)?;
    // Every size is checked before the first picture is decoded.
    let color = check(&file.color, limits)?;
    let alpha = file
        .alpha
        .as_ref()
        .map(|image| check(image, limits))
        .transpose()?;
    // The container's colour description takes precedence.
    let cicp = file.cicp.unwrap_or(color.cicp);
    let matrix = if color.monochrome {
        // Without chroma there is only the luma scale, whatever the matrix.
        Matrix::BT601
    } else {
        Matrix::from_code(cicp.matrix)?
    };
    let subsampled = !color.monochrome && color.subsampling != (false, false);
    if matrix == Matrix::Identity && subsampled {
        return Err(Malformed::IdentityMatrix.into());
    }
    let view = View::new(
        file.color.width as usize,
        file.color.height as usize,
        &file.transforms,
    );
    let still = Still {
        file,
        color,
        alpha,
        cicp,
        matrix,
        view,
        limits,
        threads: 1,
    };
    still.check_least_memory()?;
    Ok(still)
}

impl Still<'_> {
    /// Decodes on up to `threads` threads, the caller's included, from 1, which
    /// is the default and what 0 means too, to 256. The others are started for
    /// each call that decodes and end with it.
    ///
    /// The pixels are the same for any number. The tiles of a picture are
    /// decoded at the same time, and two more threads than there are tiles
    /// find work in the filters and the conversion. The stills of a grid are
    /// decoded at the same time too. Alpha comes after the colour.
    ///
    /// The second thread takes more memory, for the rows of about two rows of
    /// tiles, and each one after it very little. On pictures of 2000x3000
    /// and 3840x2160 with 4:4:4 colour and 8 bits, the second took 6 and 9 MB
    /// when they had several tiles and 3 and 5 MB when they had one. All
    /// threads from the third to the eighth took half a megabyte together.
    /// One thread takes 30 and 40 MB for them, the RGBA pixels included.
    /// Each thread that decodes a still of a grid took less than a megabyte with
    /// stills of 512x512, 4:4:4 and 10 bits.
    ///
    /// On WebAssembly without threads any number is taken for 1.
    #[must_use]
    pub fn with_threads(mut self, threads: u16) -> Self {
        self.threads = if crate::HAS_THREADS { threads } else { 1 };
        self
    }

    /// The most bytes that decoding the picture to `output` takes, on the
    /// threads that [`Self::with_threads`] set.
    ///
    /// It is worked out from the headers of the file, and nothing is decoded.
    /// [`DecodeLimits::with_max_memory`] holds a decode to it.
    ///
    /// Counted is what this crate has allocated at one time during the call,
    /// what the call returns included. Not counted are the caller's buffers,
    /// the bytes of the file, what [`read`] keeps in this `Still`, the stacks of
    /// threads, and what the allocator adds to an allocation.
    ///
    /// It is an estimate, made to be no less than what is taken. That is tested
    /// with pictures of each layout and bit depth, with alpha, in grids and with
    /// each filter, on one and on four threads. The estimates were at most twice
    /// what those took, and 1 MiB.
    ///
    /// ```
    /// use avif_turbo::{DecodeLimits, DecodeOutput, EncodeOptions, encode_rgba8, read};
    ///
    /// let pixels = vec![90; 640 * 480 * 4];
    /// let file = encode_rgba8(&pixels, 640, 480, &EncodeOptions::new(9, 80))?;
    /// let still = read(&file, DecodeLimits::default())?;
    /// let rows = still.memory_estimate(DecodeOutput::WriteRgba8)?;
    /// let planes = still.memory_estimate(DecodeOutput::Planes)?;
    /// assert!(rows < planes);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Refuses AV1 data whose headers are damaged or need something out of
    /// scope.
    pub fn memory_estimate(&self, output: DecodeOutput) -> Result<u64, DecodeError> {
        memory::estimate(self, output, self.threads)
    }

    /// Holds a decode to `output` to the limit on memory.
    fn check_memory(&self, output: DecodeOutput) -> Result<(), DecodeError> {
        if self.limits.max_memory() == u64::MAX {
            return Ok(());
        }
        self.check_copies()?;
        self.within_memory(self.memory_estimate(output)?)
    }

    /// Refuses a still whose data, which is copied together when it is in
    /// pieces, is over the limit on its own. The estimates need that copy
    /// themselves, so this comes first.
    fn check_copies(&self) -> Result<(), DecodeError> {
        let images = std::iter::once(&self.file.color).chain(&self.file.alpha);
        let copies = images.flat_map(|image| &image.coded);
        let most = copies.map(|still| still.data.copy_len() as u64).max();
        self.within_memory(most.unwrap_or(0))
    }

    /// Refuses a picture that is over the limit whatever it is decoded to.
    fn check_least_memory(&self) -> Result<(), DecodeError> {
        if self.limits.max_memory() == u64::MAX {
            return Ok(());
        }
        self.check_copies()?;
        // None of the others takes less than each of these.
        let outputs = [
            DecodeOutput::WriteRgba8,
            DecodeOutput::Planes,
            DecodeOutput::Rows,
        ];
        // What is wrong with the AV1 data shows when it is decoded.
        let estimates = outputs.map(|output| memory::estimate(self, output, 1).ok());
        let least = estimates.into_iter().flatten().min();
        least.map_or(Ok(()), |least| self.within_memory(least))
    }

    fn within_memory(&self, estimate: u64) -> Result<(), DecodeError> {
        if estimate <= self.limits.max_memory() {
            return Ok(());
        }
        Err(DecodeError::TooMuchMemory {
            estimate,
            limits: self.limits,
        })
    }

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
        self.color.bit_depth
    }

    /// True when the picture carries an alpha plane.
    pub fn has_alpha(&self) -> bool {
        self.alpha.is_some()
    }

    /// True when the file's colour is stored multiplied by its alpha. The
    /// converted pixels come out as asked for either way.
    pub fn is_alpha_premultiplied(&self) -> bool {
        self.file.premultiplied && self.has_alpha()
    }

    /// The planes the colour has and how its chroma is subsampled.
    pub fn layout(&self) -> Layout {
        Format::color(&self.color, self.cicp.full_range).layout
    }

    /// True when the picture is luma only.
    pub fn is_monochrome(&self) -> bool {
        self.color.monochrome
    }

    /// The colour description, as [`Picture::cicp`] gives it.
    pub fn cicp(&self) -> Cicp {
        self.cicp
    }

    /// The ICC profile, when the file has one that is not empty.
    pub fn icc_profile(&self) -> Option<&[u8]> {
        self.file.icc
    }

    /// The Exif metadata, as [`Picture::exif`] gives it.
    pub fn exif(&self) -> Option<&[u8]> {
        self.file.exif.as_deref().and_then(exif_tiff)
    }

    /// The XMP metadata, when the file has any that can be read and is not
    /// empty.
    pub fn xmp(&self) -> Option<&[u8]> {
        self.file.xmp.as_deref()
    }

    /// The changes, in the order they apply, that make the shown picture out
    /// of the coded one. The converted pixels have them applied.
    pub fn transforms(&self) -> &[Transform] {
        &self.file.transforms
    }

    /// Decodes the picture and keeps its planes, to convert it more than once
    /// or to read the samples as they are stored.
    ///
    /// # Errors
    ///
    /// Refuses AV1 data that is damaged, is not what the container declares
    /// or needs something out of scope, and a picture that is over the limit on
    /// memory.
    pub fn decode(self) -> Result<Picture, DecodeError> {
        self.check_memory(DecodeOutput::Planes)?;
        let owned = |bytes: Option<&[u8]>| bytes.map(<[u8]>::to_vec);
        Ok(Picture {
            icc: owned(self.icc_profile()),
            exif: owned(self.exif()),
            xmp: owned(self.xmp()),
            color: Layer::decode(self.file.color, self.color, self.threads)?,
            alpha: self
                .file
                .alpha
                .zip(self.alpha)
                .map(|(image, header)| Layer::decode(image, header, self.threads))
                .transpose()?,
            alpha_premultiplied: self.file.premultiplied,
            cicp: self.cicp,
            matrix: self.matrix,
            transforms: self.file.transforms,
            view: self.view,
        })
    }

    /// Decodes the picture into `out` as RGBA8, [`Self::rgba_len`] bytes, the
    /// same as [`Picture::write_rgba8`] writes.
    ///
    /// # Errors
    ///
    /// Refuses a buffer that is not [`Self::rgba_len`] bytes, and what
    /// [`Self::decode`] refuses. Part of the picture may be in `out` then.
    pub fn write_rgba8(&self, out: &mut [u8], alpha: AlphaOutput) -> Result<(), DecodeError> {
        self.write(out, alpha, Some(DecodeOutput::WriteRgba8))
    }

    /// Decodes the picture into `out` as RGBA of 16-bit samples in native byte
    /// order, [`Self::rgba_len`] of them, the same as
    /// [`Picture::write_rgba16`] writes.
    ///
    /// # Errors
    ///
    /// Refuses a buffer that is not [`Self::rgba_len`] samples, and what
    /// [`Self::decode`] refuses. Part of the picture may be in `out` then.
    pub fn write_rgba16(&self, out: &mut [u16], alpha: AlphaOutput) -> Result<(), DecodeError> {
        self.write(out, alpha, Some(DecodeOutput::WriteRgba16))
    }

    /// Decodes the picture as RGBA8, as [`Self::write_rgba8`] writes it, in a
    /// buffer of its own.
    ///
    /// # Errors
    ///
    /// Refuses what [`Self::decode`] refuses, and gives
    /// [`DecodeError::OutOfMemory`] when there is no memory for the buffer.
    pub fn to_rgba8(&self, alpha: AlphaOutput) -> Result<Vec<u8>, DecodeError> {
        self.check_memory(DecodeOutput::ToRgba8)?;
        let mut out = zeroed(self.rgba_len())?;
        self.write::<u8>(&mut out, alpha, None)?;
        Ok(out)
    }

    /// Decodes the picture as RGBA of 16-bit samples, as
    /// [`Self::write_rgba16`] writes it, in a buffer of its own.
    ///
    /// # Errors
    ///
    /// Refuses what [`Self::decode`] refuses, and gives
    /// [`DecodeError::OutOfMemory`] when there is no memory for the buffer.
    pub fn to_rgba16(&self, alpha: AlphaOutput) -> Result<Vec<u16>, DecodeError> {
        self.check_memory(DecodeOutput::ToRgba16)?;
        let mut out = zeroed(self.rgba_len())?;
        self.write::<u16>(&mut out, alpha, None)?;
        Ok(out)
    }

    /// Decodes the picture and hands `take` its samples as the file stores
    /// them, a few rows of every plane at a time, so that the planes need not
    /// be there in full. `take` is called on the caller's thread.
    ///
    /// The rows of the colour come first, from the top down and each once,
    /// then those of the alpha in the same way when there is any
    /// ([`CodedRows::is_alpha`]), as the two are coded apart. They are the
    /// rows of [`Picture::color_planes`] and [`Picture::alpha_plane`]:
    /// [`Self::cicp`] says what the samples mean, and [`Self::transforms`],
    /// which are not applied, how to cut and turn them for show.
    ///
    /// How many rows come at a time is up to the decoder and may change from
    /// one call to the next. It is mostly one superblock row, 64 or 128 rows
    /// of luma. A picture coded with intra block copy is
    /// decoded in full first, and its rows then come at once. Of a grid
    /// with tiles side by side, the tiles of a row are decoded in turns, a
    /// few rows of each, or if that takes no less memory one after the other,
    /// and then a row of them is held at a time. `take` need not tell these
    /// apart.
    ///
    /// ```
    /// use avif_turbo::{Channel, DecodeError, EncodeOptions, Samples, encode_rgba8, read};
    ///
    /// let file = encode_rgba8(&[90; 40 * 30 * 4], 40, 30, &EncodeOptions::new(8, 80))?;
    /// let still = read(&file, 1_000_000)?;
    /// let mut total = 0;
    /// still.decode_rows(|rows| {
    ///     let Some(luma) = rows.plane(Channel::Luma) else {
    ///         return Ok(());
    ///     };
    ///     for y in luma.rows() {
    ///         match luma.row(y) {
    ///             Some(Samples::U8(row)) => total += row.len(),
    ///             _ => unreachable!("the file has 8 bits"),
    ///         }
    ///     }
    ///     Ok::<_, DecodeError>(())
    /// })?;
    /// assert_eq!(total, 40 * 30);
    ///
    /// /// The caller's own error, which has to take in this crate's.
    /// #[derive(Debug, PartialEq)]
    /// enum Error {
    ///     Decode(DecodeError),
    ///     Enough,
    /// }
    /// impl From<DecodeError> for Error {
    ///     fn from(error: DecodeError) -> Self {
    ///         Self::Decode(error)
    ///     }
    /// }
    /// let stopped = still.decode_rows(|_| Err(Error::Enough));
    /// assert_eq!(stopped, Err(Error::Enough));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Refuses what [`Self::decode`] refuses, some of it only after rows were
    /// handed out, and a grid whose tiles cut through chroma samples. When
    /// `take` fails it is not called again, and its error comes back.
    pub fn decode_rows<E: From<DecodeError>>(
        &self,
        mut take: impl FnMut(&CodedRows<'_>) -> Result<(), E>,
    ) -> Result<(), E> {
        let mut reason = None;
        let result = self.hand_out(&mut |rows| {
            take(rows).map_err(|error| {
                reason = Some(error);
                bands::refused()
            })
        });
        match reason {
            Some(error) => Err(error),
            None => Ok(result?),
        }
    }

    fn hand_out(
        &self,
        take: &mut dyn FnMut(&CodedRows<'_>) -> Result<(), DecodeError>,
    ) -> Result<(), DecodeError> {
        self.check_memory(DecodeOutput::Rows)?;
        let format = Format::color(&self.color, self.cicp.full_range);
        bands::hand_out(&self.file.color, &self.color, format, self.threads, take)?;
        if let (Some(image), Some(header)) = (&self.file.alpha, &self.alpha) {
            bands::hand_out(image, header, Format::alpha(header), self.threads, take)?;
        }
        Ok(())
    }

    /// Decodes the picture and hands `take` its pixels as RGBA8, a few rows at
    /// a time. Joined they are the bytes that [`Self::to_rgba8`] gives, on any
    /// number of threads. `take` is called on the caller's thread.
    ///
    /// The rows are those of the shown picture, after the file's crop, rotation
    /// and mirroring. They come from the top down and each once. How many come
    /// at a time may change from one call to the next; there are never more
    /// than 16.
    ///
    /// What is held besides the rows that are handed out depends on the file:
    ///
    /// - An opaque picture is converted while it is decoded, and only the rows
    ///   that the decoder works on are held, as in [`Self::decode_rows`]. A crop
    ///   and a mirroring from left to right change nothing about that.
    /// - Alpha is decoded before the colour, and held as one byte for each pixel
    ///   of the shown picture.
    /// - A picture that is turned, by a quarter, a half or three quarters, or
    ///   mirrored from top to bottom has its first row decoded late. All of its
    ///   RGBA8 pixels are made first, as [`Self::to_rgba8`] makes them, and then
    ///   handed out. So are those of a grid whose tiles cut through chroma
    ///   samples.
    ///
    /// [`Self::memory_estimate`] tells these apart.
    ///
    /// ```
    /// use avif_turbo::{AlphaOutput, DecodeError, EncodeOptions, encode_rgba8, read};
    ///
    /// let file = encode_rgba8(&[90; 40 * 30 * 4], 40, 30, &EncodeOptions::new(8, 80))?;
    /// let still = read(&file, 1_000_000)?;
    /// let mut joined = Vec::new();
    /// still.decode_pixel_rows(AlphaOutput::Straight, |rows| {
    ///     assert_eq!(rows.pixels().len(), rows.rows().len() * 40 * 4);
    ///     joined.extend_from_slice(rows.pixels());
    ///     Ok::<_, DecodeError>(())
    /// })?;
    /// assert_eq!(joined, still.to_rgba8(AlphaOutput::Straight)?);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Refuses what [`Self::write_rgba8`] refuses in a file, some of it only
    /// after rows were handed out, and gives [`DecodeError::OutOfMemory`] when
    /// there is no memory for what is held. When `take` fails it is not called
    /// again, and its error comes back.
    pub fn decode_pixel_rows<E: From<DecodeError>>(
        &self,
        alpha: AlphaOutput,
        mut take: impl FnMut(&PixelRows<'_>) -> Result<(), E>,
    ) -> Result<(), E> {
        let mut reason = None;
        let result = self.hand_out_pixels(alpha, &mut |rows| {
            take(rows).map_err(|error| {
                reason = Some(error);
                bands::refused()
            })
        });
        match reason {
            Some(error) => Err(error),
            None => Ok(result?),
        }
    }

    fn hand_out_pixels(
        &self,
        alpha: AlphaOutput,
        take: &mut pixels::Take<'_>,
    ) -> Result<(), DecodeError> {
        self.check_memory(DecodeOutput::PixelRows)?;
        if pixels::come_in_order(self) {
            return pixels::hand_out(self, alpha, take);
        }
        let mut out = zeroed(self.rgba_len())?;
        self.write::<u8>(&mut out, alpha, None)?;
        pixels::hand_out_whole(&self.view, &out, take)
    }

    /// Holds the decode to the limit on memory as `counted`, unless that was
    /// done.
    fn write<T: Output>(
        &self,
        out: &mut [T],
        output: AlphaOutput,
        counted: Option<DecodeOutput>,
    ) -> Result<(), DecodeError> {
        if out.len() != self.rgba_len() {
            return Err(DecodeError::BufferLength {
                expected: self.rgba_len(),
                actual: out.len(),
            });
        }
        if let Some(counted) = counted {
            self.check_memory(counted)?;
        }
        let image = &self.file.color;
        let mut canvas = Canvas::new(self.view, image.width as usize, out);
        let conversion = Conversion::of(self.color.bit_depth, self.cicp.full_range, self.matrix);
        let color = Writer {
            image,
            header: &self.color,
            load: false,
            convert: &|planes, y, row| T::convert_row(planes, &conversion, y, row),
        };
        color.write(self.threads, &mut canvas)?;
        // The colour is all there, so the alpha can be multiplied in as it
        // comes.
        if let (Some(image), Some(header)) = (&self.file.alpha, &self.alpha) {
            let scale = AlphaScale::new(header.bit_depth, header.cicp.full_range);
            let adjust = adjustment(self.file.premultiplied, output);
            let alpha = Writer {
                image,
                header,
                load: true,
                convert: &|planes, y, row| {
                    planes.alpha_row(&scale, y, row);
                    if let Some(adjust) = adjust {
                        adjust(row);
                    }
                },
            };
            alpha.write(self.threads, &mut canvas)?;
        }
        Ok(())
    }
}

impl std::fmt::Debug for Still<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Still")
            .field("width", &self.width())
            .field("height", &self.height())
            .field("bit_depth", &self.bit_depth())
            .field("has_alpha", &self.has_alpha())
            .field("cicp", &self.cicp)
            .finish_non_exhaustive()
    }
}

/// Pixels of the coded picture that lie side by side.
#[derive(Clone, Copy)]
pub(super) struct Span {
    pub x: usize,
    pub y: usize,
    pub len: usize,
}

/// How the colour or the alpha of a picture gets to the caller's buffer.
struct Writer<'a, T> {
    image: &'a Image<'a>,
    header: &'a SequenceHeader,
    /// Whether `convert` needs the pixels that are there.
    load: bool,
    /// Works on some pixels of a row, given planes and a row in those.
    convert: &'a (dyn Fn(&Planes<'_>, usize, &mut [T]) + Sync),
}

/// A still, and the cells of the grid that show it.
struct Shown<'a, 'o, T> {
    still: &'a CodedImage<'a>,
    cells: &'a [usize],
    /// For each of `cells` the pixels it shows, row by row. Empty when the
    /// canvas has to find the place of each pixel.
    places: Vec<Vec<&'o mut [T]>>,
}

impl<T: Output> Writer<'_, T> {
    /// Decodes the stills and converts their rows onto `canvas`.
    fn write(&self, threads: u16, canvas: &mut Canvas<'_, T>) -> Result<(), DecodeError> {
        // The cells, sorted by the still they show.
        let mut sorted: Vec<usize> = (0..self.image.cells.len()).collect();
        sorted.sort_by_key(|&cell| self.image.cells[cell]);
        let mut rest = sorted.as_slice();
        let mut stills = self.image.coded.iter().enumerate().map(|(index, still)| {
            let count = rest.partition_point(|&cell| self.image.cells[cell] == index);
            let (cells, others) = rest.split_at(count);
            rest = others;
            (still, cells)
        });
        // What is wrong with a still shows when it is decoded.
        let at_once = stills_at_once(self.image, threads, || {
            let first = self.image.coded.first()?;
            let settings = settings_for(first, 1).ok()?;
            let frame = FrameMemory::new(&first.data.joined().ok()?, &settings);
            Some(frame.ok()?.n_tiles())
        });
        if at_once > 1 {
            return self.write_at_once(at_once, &mut stills, canvas);
        }
        let mut streams = Streams::new(self.image, threads);
        for (still, cells) in stills {
            streams.decode(still, |rows| self.put(rows, cells, canvas))?;
        }
        Ok(())
    }

    /// Has `threads` threads decode a still each until none is left.
    fn write_at_once<'i>(
        &self,
        threads: usize,
        stills: &mut dyn Iterator<Item = (&'i CodedImage<'i>, &'i [usize])>,
        canvas: &mut Canvas<'_, T>,
    ) -> Result<(), DecodeError> {
        fn lock<T>(of: &Mutex<T>) -> MutexGuard<'_, T> {
            of.lock().unwrap_or_else(PoisonError::into_inner)
        }
        // Where the picture is not turned or cut each still gets its places in
        // the caller's buffer, else they share the canvas.
        let (mut places, mut shared) = (Vec::new(), None);
        if canvas.scratch.is_empty() {
            places = self.places(canvas.out);
        } else {
            shared = Some(Mutex::new(canvas));
        }
        let mut of = |&cell: &usize| places.get_mut(cell).map(std::mem::take);
        let stills: Vec<Shown<'_, '_, T>> = stills
            .map(|(still, cells)| Shown {
                still,
                cells,
                places: cells.iter().filter_map(&mut of).collect(),
            })
            .collect();
        let stills = Mutex::new(stills.into_iter().enumerate());
        // The first still that is wrong, and what is.
        let failed: Mutex<Option<(usize, DecodeError)>> = Mutex::new(None);
        let work = || {
            let mut streams = Streams::new(self.image, 1);
            // Those before one that is wrong are taken already, and one of
            // them may be wrong too.
            while lock(&failed).is_none()
                && let Some((index, mut shown)) = { lock(&stills).next() }
            {
                let result = streams.decode(shown.still, |rows| match &shared {
                    Some(canvas) => self.put(rows, shown.cells, &mut lock(canvas)),
                    None => self.put_in_places(rows, &mut shown.places),
                });
                if let Err(error) = result {
                    let mut failed = lock(&failed);
                    if failed.as_ref().is_none_or(|&(first, _)| index < first) {
                        *failed = Some((index, error));
                    }
                }
            }
        };
        thread::scope(|scope| {
            for _ in 1..threads {
                // Without the thread to help, the others do all of it.
                if thread::Builder::new().spawn_scoped(scope, work).is_err() {
                    break;
                }
            }
            work();
        });
        match failed.into_inner().unwrap_or_else(PoisonError::into_inner) {
            Some((_, error)) => Err(error),
            None => Ok(()),
        }
    }

    /// Splits `out`, which is laid out like the picture, into the rows of each
    /// cell of the grid.
    fn places<'o>(&self, out: &'o mut [T]) -> Vec<Vec<&'o mut [T]>> {
        let mut places: Vec<Vec<_>> = self.image.cells.iter().map(|_| Vec::new()).collect();
        let Some(still) = self.image.coded.first() else {
            return places;
        };
        let (tile_width, tile_height) = (still.width as usize, still.height as usize);
        let (width, height) = (self.image.width as usize, self.image.height as usize);
        for (y, row) in out.chunks_mut(width * 4).enumerate() {
            let left = y / tile_height * self.image.columns as usize;
            for (column, part) in row.chunks_mut(tile_width * 4).enumerate() {
                if let Some(rows) = places.get_mut(left + column) {
                    if rows.is_empty() {
                        rows.reserve_exact(tile_height.min(height - y));
                    }
                    rows.push(part);
                }
            }
        }
        places
    }

    /// Converts `rows` of a still to each of its `places`.
    fn put_in_places(
        &self,
        rows: &Rows<'_>,
        places: &mut [Vec<&mut [T]>],
    ) -> Result<(), DecodeError> {
        let planes = Planes::of_rows(rows)?;
        check_planes(&planes, rows.bit_depth(), self.header)?;
        for (index, y) in rows.rows().enumerate() {
            for place in &mut *places {
                // The picture is cut from the grid.
                if let Some(row) = place.get_mut(y as usize) {
                    (self.convert)(&planes, index, row);
                }
            }
        }
        Ok(())
    }

    /// Converts `rows` of a still to each of the `cells` that show it.
    fn put(
        &self,
        rows: &Rows<'_>,
        cells: &[usize],
        canvas: &mut Canvas<'_, T>,
    ) -> Result<(), DecodeError> {
        let (width, height) = (self.image.width as usize, self.image.height as usize);
        let columns = self.image.columns as usize;
        let (tile_width, tile_height) = (rows.width() as usize, rows.height() as usize);
        let planes = Planes::of_rows(rows)?;
        check_planes(&planes, rows.bit_depth(), self.header)?;
        for (index, y) in rows.rows().enumerate() {
            for &cell in cells {
                let at = Span {
                    x: cell % columns * tile_width,
                    y: cell / columns * tile_height + y as usize,
                    len: tile_width,
                };
                // The picture is cut from the grid.
                if at.x < width && at.y < height {
                    let len = at.len.min(width - at.x);
                    canvas.with(Span { len, ..at }, self.load, |row| {
                        (self.convert)(&planes, index, row);
                    });
                }
            }
        }
        Ok(())
    }
}

/// How many of the stills of `image` are to be decoded at the same time, each by
/// a thread. `tiles` finds how many tiles the first one has.
pub(super) fn stills_at_once(
    image: &Image<'_>,
    threads: u16,
    tiles: impl FnOnce() -> Option<usize>,
) -> usize {
    /// The rows of narrower ones are not worth a list of their own.
    const NARROWEST: u32 = 64;
    let threads = threads.clamp(1, 256).into();
    let stills = image.coded.len();
    let at_once = stills.min(threads);
    if image
        .coded
        .first()
        .is_none_or(|still| still.width < NARROWEST)
    {
        return 1;
    }
    // More threads may find work in the tiles of one still.
    if at_once == threads || tiles().is_some_and(|tiles| tiles <= stills) {
        at_once
    } else {
        1
    }
}

/// Decodes the stills of an image one after the other.
pub(super) struct Streams {
    threads: u16,
    /// There is more than one still.
    many: bool,
    /// What one thread needs for a still, kept for the next one.
    scratch: Option<Scratch>,
}

impl Streams {
    pub(super) fn new(image: &Image<'_>, threads: u16) -> Self {
        Self {
            threads,
            many: image.coded.len() > 1,
            scratch: None,
        }
    }

    /// Decodes one still and calls `give` with its rows from the top down,
    /// until that fails.
    pub(super) fn decode(
        &mut self,
        still: &CodedImage<'_>,
        mut give: impl FnMut(&Rows<'_>) -> Result<(), DecodeError>,
    ) -> Result<(), DecodeError> {
        let data = still.data.joined()?;
        let settings = settings_for(still, self.threads)?;
        if self.threads > 1 || !self.many {
            return rows_of(still, &mut give, |sink| {
                crate::av1::dec::decode_rows(&data, &settings, sink)
            });
        }
        let scratch = match &mut self.scratch {
            Some(scratch) => scratch,
            None => self.scratch.insert(Scratch::new().map_err(av1_failed)?),
        };
        let mut decoder = RowDecoder::new(&data, &settings).map_err(av1_failed)?;
        rows_of(still, &mut give, |sink| {
            while decoder.step(scratch, sink)? {}
            Ok(())
        })
    }
}

/// Has `decode` give rows of `still` to `give`, until that fails.
pub(super) fn rows_of<T>(
    still: &CodedImage<'_>,
    give: &mut dyn FnMut(&Rows<'_>) -> Result<(), DecodeError>,
    decode: impl FnOnce(&mut dyn FnMut(&Rows<'_>) -> bool) -> Result<T, Rav1dError>,
) -> Result<T, DecodeError> {
    let mut refused = None;
    let result = decode(&mut |rows| {
        refused = if (rows.width(), rows.height()) == (still.width, still.height) {
            give(rows).err()
        } else {
            Some(Malformed::ImageSize.into())
        };
        refused.is_none()
    });
    match refused {
        Some(error) => Err(error),
        None => result.map_err(av1_failed),
    }
}

/// The caller's buffer, addressed by the pixels of the coded picture.
pub(super) struct Canvas<'a, T> {
    view: View,
    out: &'a mut [T],
    /// One row of the coded picture; empty when `out` is laid out like it.
    scratch: Vec<T>,
}

impl<'a, T: Output> Canvas<'a, T> {
    /// `width` is that of the coded picture.
    pub fn new(view: View, width: usize, out: &'a mut [T]) -> Self {
        let scratch = if view.is_whole(width) {
            Vec::new()
        } else {
            vec![T::default(); width * 4]
        };
        Self { view, out, scratch }
    }

    /// Has `write` work on the pixels at `at`, which has to set every sample
    /// unless they are to `load`.
    pub fn with(&mut self, at: Span, load: bool, write: impl FnOnce(&mut [T])) {
        if self.scratch.is_empty() {
            let start = (at.y * self.view.width + at.x) * 4;
            write(&mut self.out[start..][..at.len * 4]);
            return;
        }
        let (shown, start, step) = self.view.shown(at.x, at.y, at.len);
        if shown.is_empty() {
            return;
        }
        let row = &mut self.scratch[..at.len * 4];
        let out = self.out.as_chunks_mut::<4>().0;
        let places =
            |shown: Range<usize>| shown.map(move |i| (i, (start + step * i as isize) as usize));
        if load {
            let pixels = row.as_chunks_mut::<4>().0;
            for (i, place) in places(shown.clone()) {
                pixels[i] = out[place];
            }
        }
        write(row);
        let pixels = row.as_chunks::<4>().0;
        for (i, place) in places(shown) {
            out[place] = pixels[i];
        }
    }
}
