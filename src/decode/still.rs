//! A file that is read but not decoded. Its pixels are converted while the
//! AV1 decoder works, a few rows at a time, so that the planes are never
//! there in full.

use std::ops::Range;

use rav1d::{Rav1dError, RowDecoder, Rows, Scratch};

use super::{
    AlphaOutput, CodedRows, Layer, Picture, adjustment, av1_failed, bands, check, check_planes,
    convert::{AlphaScale, Conversion, Matrix, Output, Planes},
    planes::Format,
    settings_for,
    view::View,
};
use crate::{
    av1::SequenceHeader,
    container::{self, Cicp, CodedImage, Container, Image, Transform, exif_tiff},
    error::{DecodeError, Malformed, Stop},
};

/// An AVIF still whose container is read and checked, and whose pixels are
/// not decoded yet.
///
/// [`Self::write_rgba`] decodes and converts in one go. It holds only a few
/// rows of the picture at a time, where [`Self::decode`] followed by
/// [`Picture::write_rgba`] holds all of its planes, and writes the same
/// pixels.
pub struct Still<'a> {
    file: Container<'a>,
    color: SequenceHeader,
    alpha: Option<SequenceHeader>,
    cicp: Cicp,
    matrix: Matrix,
    view: View,
    threads: u16,
}

/// Reads the container of an AVIF still, without decoding the picture.
///
/// A file that declares more than `max_pixels` for its picture, for a coded
/// image or for all the tiles of a grid together is refused. Colour and alpha
/// are each held to the limit on their own.
///
/// # Errors
///
/// Refuses a file that is not AVIF, is damaged, is over the limit or needs
/// something out of scope, each with its own [`DecodeError`]. Damage in the
/// AV1 data shows only when that is decoded.
pub fn read(bytes: &[u8], max_pixels: u64) -> Result<Still<'_>, DecodeError> {
    let file = container::read(bytes)?;
    // Every size is checked before the first picture is decoded.
    let color = check(&file.color, max_pixels)?;
    let alpha = file
        .alpha
        .as_ref()
        .map(|image| check(image, max_pixels))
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
    Ok(Still {
        file,
        color,
        alpha,
        cicp,
        matrix,
        view,
        threads: 1,
    })
}

impl Still<'_> {
    /// Decodes on up to `threads` threads, the caller's included, from 1, which
    /// is the default and what 0 means too, to 256. The others are started for
    /// each call that decodes and end with it.
    ///
    /// The pixels are the same for any number. The tiles of a picture are
    /// decoded at the same time, and two more threads than there are tiles
    /// find work in the filters and the conversion. The stills of a grid, and
    /// colour and alpha, come one after the other.
    ///
    /// The second thread takes more memory, for the rows of about two rows of
    /// tiles, and each one after it very little. On pictures of 2000x3000
    /// and 3840x2160 with 4:4:4 colour and 8 bits, the second took 6 and 9 MB
    /// when they had several tiles and 3 and 5 MB when they had one. All
    /// threads from the third to the eighth took half a megabyte together.
    /// One thread takes 30 and 40 MB for them, the RGBA pixels included.
    #[must_use]
    pub fn with_threads(mut self, threads: u16) -> Self {
        self.threads = threads;
        self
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
    /// [`Self::write_rgba`] fills and the `u16`s [`Self::write_rgba16`]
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

    /// True when the picture is luma only.
    pub fn is_monochrome(&self) -> bool {
        self.color.monochrome
    }

    /// The colour description, as [`Picture::cicp`] gives it.
    pub fn cicp(&self) -> Cicp {
        self.cicp
    }

    /// The ICC profile, when the file has one.
    pub fn icc_profile(&self) -> Option<&[u8]> {
        self.file.icc
    }

    /// The Exif metadata, as [`Picture::exif`] gives it.
    pub fn exif(&self) -> Option<&[u8]> {
        self.file.exif.as_deref().and_then(exif_tiff)
    }

    /// The XMP metadata, when the file has any that can be read.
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
    /// or needs something out of scope.
    pub fn decode(self) -> Result<Picture, DecodeError> {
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
    /// same as [`Picture::write_rgba`] writes.
    ///
    /// # Errors
    ///
    /// Refuses a buffer that is not [`Self::rgba_len`] bytes, and what
    /// [`Self::decode`] refuses. Part of the picture may be in `out` then.
    pub fn write_rgba(&self, out: &mut [u8], alpha: AlphaOutput) -> Result<(), DecodeError> {
        self.write(out, alpha)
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
        self.write(out, alpha)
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
    /// use dav1fe::{Channel, DecodeError, EncodeOptions, Samples, Stop, encode_rgba8, read};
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
    ///             _ => return Err(Stop(1)),
    ///         }
    ///     }
    ///     Ok(())
    /// })?;
    /// assert_eq!(total, 40 * 30);
    ///
    /// let stopped = still.decode_rows(|_| Err(Stop(7)));
    /// assert_eq!(stopped, Err(DecodeError::Stopped(Stop(7))));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Refuses what [`Self::decode`] refuses, some of it only after rows were
    /// handed out, and a grid whose tiles cut through chroma samples. When
    /// `take` fails it is not called again, and its [`Stop`] comes back in
    /// [`DecodeError::Stopped`].
    pub fn decode_rows(
        &self,
        mut take: impl FnMut(&CodedRows<'_>) -> Result<(), Stop>,
    ) -> Result<(), DecodeError> {
        let format = Format::color(&self.color, self.cicp.full_range);
        bands::hand_out(
            &self.file.color,
            &self.color,
            format,
            self.threads,
            &mut take,
        )?;
        if let (Some(image), Some(header)) = (&self.file.alpha, &self.alpha) {
            bands::hand_out(
                image,
                header,
                Format::alpha(header),
                self.threads,
                &mut take,
            )?;
        }
        Ok(())
    }

    fn write<T: Output>(&self, out: &mut [T], output: AlphaOutput) -> Result<(), DecodeError> {
        if out.len() != self.rgba_len() {
            return Err(DecodeError::BufferLength {
                expected: self.rgba_len(),
                actual: out.len(),
            });
        }
        let image = &self.file.color;
        let mut canvas = Canvas::new(self.view, image.width as usize, out);
        let conversion = Conversion::of(self.color.bit_depth, self.cicp.full_range, self.matrix);
        each_row(image, &self.color, self.threads, |planes, y, at| {
            canvas.replace(at, |row| T::convert_row(planes, &conversion, y, row));
        })?;
        // The colour is all there, so the alpha can be multiplied in as it
        // comes.
        if let (Some(image), Some(header)) = (&self.file.alpha, &self.alpha) {
            let scale = AlphaScale::new(header.bit_depth, header.cicp.full_range);
            let adjust = adjustment(self.file.premultiplied, output);
            each_row(image, header, self.threads, |planes, y, at| {
                canvas.change(at, |row| {
                    planes.alpha_row(&scale, y, row);
                    if let Some(adjust) = adjust {
                        adjust(row);
                    }
                });
            })?;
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
struct Span {
    x: usize,
    y: usize,
    len: usize,
}

/// Decodes the stills of `image` one after the other. Calls `convert` with
/// each of their rows, as planes and a row in those, for each place in the
/// picture that shows it.
fn each_row(
    image: &Image<'_>,
    header: &SequenceHeader,
    threads: u16,
    mut convert: impl FnMut(&Planes<'_>, usize, Span),
) -> Result<(), DecodeError> {
    let (width, height) = (image.width as usize, image.height as usize);
    let columns = image.columns as usize;
    // The cells, sorted by the still they show.
    let mut cells: Vec<usize> = (0..image.cells.len()).collect();
    cells.sort_by_key(|&cell| image.cells[cell]);
    let mut cells = cells.as_slice();
    let mut streams = Streams::new(image, threads);
    for (index, still) in image.coded.iter().enumerate() {
        let (tile_width, tile_height) = (still.width as usize, still.height as usize);
        let count = cells.partition_point(|&cell| image.cells[cell] == index);
        let (showing, others) = cells.split_at(count);
        cells = others;
        streams.decode(still, |rows| {
            let planes = Planes::of_rows(rows)?;
            check_planes(&planes, rows.bit_depth(), header)?;
            let first = rows.rows().start as usize;
            for y in rows.rows() {
                let y = y as usize;
                for &cell in showing {
                    let at = Span {
                        x: cell % columns * tile_width,
                        y: cell / columns * tile_height + y,
                        len: tile_width,
                    };
                    // The picture is cut from the grid.
                    if at.x < width && at.y < height {
                        let len = at.len.min(width - at.x);
                        convert(&planes, y - first, Span { len, ..at });
                    }
                }
            }
            Ok(())
        })?;
    }
    Ok(())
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
                rav1d::decode_rows(&data, &settings, sink)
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
struct Canvas<'a, T> {
    view: View,
    out: &'a mut [T],
    /// One row of the coded picture; empty when `out` is laid out like it.
    scratch: Vec<T>,
}

impl<'a, T: Output> Canvas<'a, T> {
    /// `width` is that of the coded picture.
    fn new(view: View, width: usize, out: &'a mut [T]) -> Self {
        let scratch = if view.is_whole(width) {
            Vec::new()
        } else {
            vec![T::default(); width * 4]
        };
        Self { view, out, scratch }
    }

    /// Has `write` set every sample of the pixels at `at`.
    fn replace(&mut self, at: Span, write: impl FnOnce(&mut [T])) {
        self.with(at, false, write);
    }

    /// Has `change` work on the pixels at `at`.
    fn change(&mut self, at: Span, change: impl FnOnce(&mut [T])) {
        self.with(at, true, change);
    }

    fn with(&mut self, at: Span, load: bool, write: impl FnOnce(&mut [T])) {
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
