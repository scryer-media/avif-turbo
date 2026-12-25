//! dav1d, the reference AV1 decoder, built from C and behind safe calls.
//!
//! AV1 decoding is exact, so for a still this crate decodes, the decoder in
//! this repository has to give the same samples. Only tests, fuzzing and the
//! benchmark use this crate. It is never published, and the `avif-turbo` crate
//! never depends on it.
//!
//! ```no_run
//! # let obus: Vec<u8> = Vec::new();
//! let picture = dav1d_oracle::decode(&obus, &dav1d_oracle::Options::default())?;
//! let luma = picture.plane(0).expect("every picture has luma");
//! let first_row = luma.row(0);
//! # Ok::<(), dav1d_oracle::Error>(())
//! ```
//!
//! # The dav1d it holds
//!
//! `vendor/` holds the C sources and headers of dav1d as they are at one
//! commit, with the assembly for 64-bit Arm and x86, without the tools and
//! tests. `vendor/SOURCE` records the
//! version and the commit; [`VERSION`] and [`COMMIT`] give them to programs.
//! `build.rs` compiles the portable C with the `cc` crate, which is all that
//! correctness needs: **times measured with this build are those of dav1d
//! without its assembly**, not of dav1d as it is shipped. The `asm` feature
//! adds the assembly, and is for measuring; [`has_assembly`] tells which build
//! this is.
//!
//! To move to another commit, in a dav1d checkout that has it:
//!
//! 1. Empty `vendor/` and unpack the same files again:
//!
//!    ```sh
//!    git -C <dav1d> archive <commit> COPYING \
//!        ':(glob)include/common/*.h' ':(glob)include/dav1d/*.h' \
//!        ':(glob)include/compat/gcc/*.h' ':(glob)src/*.c' ':(glob)src/*.h' \
//!        ':(glob)src/arm/*' ':(glob)src/arm/64/*.S' ':(glob)src/x86/*' \
//!        src/ext/x86/x86inc.asm src/win32/thread.c | tar -x -C tools/dav1d-oracle/vendor
//!    ```
//!
//! 2. Write `vendor/SOURCE`: the full commit id, and the version in the
//!    `project()` call of dav1d's `meson.build`.
//! 3. Compare the file lists in `build.rs` with `src/meson.build`, and
//!    `csrc/config.h` with the names `meson.build` defines.
//! 4. Run `cargo nextest run --locked -p dav1d-oracle`, and again with
//!    `--features asm`.
//!
//! Never edit a file under `vendor/`.

use std::{
    ffi::{CStr, c_char, c_int, c_uint, c_void},
    fmt,
    marker::PhantomData,
    ptr::{self, NonNull},
    slice,
};

/// The dav1d release the vendored commit belongs to.
pub const VERSION: &str = env!("DAV1D_ORACLE_VERSION");
/// The dav1d commit the vendored sources are taken from.
pub const COMMIT: &str = env!("DAV1D_ORACLE_COMMIT");

/// The version the compiled library itself reports.
pub fn library_version() -> &'static str {
    // SAFETY: takes nothing, and returns a string literal.
    let version = unsafe { CStr::from_ptr(dav1d_oracle_version()) };
    version.to_str().unwrap_or("not UTF-8")
}

/// Whether dav1d was compiled with its assembly, as the `asm` feature asks.
pub fn has_assembly() -> bool {
    // SAFETY: takes nothing and only returns a constant.
    unsafe { dav1d_oracle_shim_has_assembly() != 0 }
}

/// Mirrors `OraclePicture` in `csrc/shim.c`.
#[repr(C)]
struct RawPicture {
    handle: *mut c_void,
    data: [*const u8; 3],
    stride: [isize; 2],
    width: i32,
    height: i32,
    layout: i32,
    bit_depth: i32,
    primaries: i32,
    transfer: i32,
    matrix: i32,
    full_range: i32,
    tiles: [i32; 2],
    tiles_log2: [i32; 2],
}

unsafe extern "C" {
    fn dav1d_oracle_version() -> *const c_char;
    fn dav1d_oracle_shim_decode(
        data: *const u8,
        size: usize,
        threads: c_int,
        apply_grain: c_int,
        frame_size_limit: c_uint,
        out: *mut RawPicture,
    ) -> c_int;
    fn dav1d_oracle_shim_has_assembly() -> c_int;
    fn dav1d_oracle_shim_release(picture: *mut c_void);
}

/// How to decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    /// Decoder threads, 1 to 256.
    pub threads: u16,
    /// Add the film grain the stream asks for.
    pub apply_grain: bool,
    /// The most pixels a frame may have; 0 is no limit.
    pub frame_size_limit: u32,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            threads: 1,
            apply_grain: true,
            frame_size_limit: 0,
        }
    }
}

/// Why dav1d gave no picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The number of threads is not 1 to 256.
    Threads(u16),
    /// The stream is well formed as far as it goes but shows no picture.
    NoPicture,
    /// The stream breaks a rule of the format.
    Invalid,
    /// An allocation failed.
    OutOfMemory,
    /// The frame has more pixels than [`Options::frame_size_limit`].
    TooLarge,
    /// The stream uses something dav1d does not implement.
    Unsupported,
    /// dav1d reports another error, or a picture this crate cannot describe.
    Other,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Threads(threads) => write!(f, "{threads} threads, not 1 to 256"),
            Error::NoPicture => f.write_str("the AV1 data shows no picture"),
            Error::Invalid => f.write_str("the AV1 data is invalid"),
            Error::OutOfMemory => f.write_str("dav1d ran out of memory"),
            Error::TooLarge => f.write_str("the frame is larger than the limit"),
            Error::Unsupported => f.write_str("dav1d does not support the AV1 data"),
            Error::Other => f.write_str("dav1d failed"),
        }
    }
}

impl std::error::Error for Error {}

/// Which planes a picture has and how its chroma is subsampled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// Luma only.
    I400,
    /// Chroma halved both ways.
    I420,
    /// Chroma halved across.
    I422,
    /// Chroma at full size.
    I444,
}

impl Layout {
    /// The number of planes.
    pub fn planes(self) -> usize {
        match self {
            Layout::I400 => 1,
            Layout::I420 | Layout::I422 | Layout::I444 => 3,
        }
    }

    /// How far right to shift a luma width and height to get those of chroma.
    fn chroma_shift(self) -> (u32, u32) {
        match self {
            Layout::I420 => (1, 1),
            Layout::I422 => (1, 0),
            Layout::I400 | Layout::I444 => (0, 0),
        }
    }
}

/// The colour description of the sequence header, as the numbers the AV1
/// specification gives them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Color {
    pub primaries: i32,
    pub transfer: i32,
    pub matrix: i32,
    pub full_range: bool,
}

/// How the frame is divided into tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tiles {
    /// Columns and rows of tiles.
    pub columns: i32,
    pub rows: i32,
    /// The powers of two an encoder has to ask for to get as many. A picture
    /// whose size is no multiple of the tiles' has fewer than their value.
    pub columns_log2: i32,
    pub rows_log2: i32,
}

/// A decoded picture, in the memory dav1d decoded it to.
pub struct Picture {
    raw: RawPicture,
    layout: Layout,
    width: usize,
    height: usize,
}

/// One plane of a [`Picture`].
#[derive(Clone, Copy)]
pub struct Plane<'a> {
    data: *const u8,
    stride: usize,
    row_bytes: usize,
    height: usize,
    bytes_per_sample: usize,
    picture: PhantomData<&'a Picture>,
}

/// Decodes the first picture an AV1 stream shows. `obus` is what an AVIF
/// image item holds: OBUs with their size fields.
///
/// # Errors
///
/// When dav1d refuses the stream, or there is no picture in it.
pub fn decode(obus: &[u8], options: &Options) -> Result<Picture, Error> {
    if !(1..=256).contains(&options.threads) {
        return Err(Error::Threads(options.threads));
    }
    if obus.is_empty() {
        return Err(Error::NoPicture);
    }
    let mut raw = RawPicture {
        handle: ptr::null_mut(),
        data: [ptr::null(); 3],
        stride: [0; 2],
        width: 0,
        height: 0,
        layout: 0,
        bit_depth: 0,
        primaries: 0,
        transfer: 0,
        matrix: 0,
        full_range: 0,
        tiles: [0; 2],
        tiles_log2: [0; 2],
    };
    // SAFETY: the pointer and size are those of `obus`, which is borrowed for
    // the whole call and which the decoder no longer refers to when the call
    // returns; `raw` has the layout of `OraclePicture`.
    let status = unsafe {
        dav1d_oracle_shim_decode(
            obus.as_ptr(),
            obus.len(),
            c_int::from(options.threads),
            c_int::from(options.apply_grain),
            options.frame_size_limit,
            &mut raw,
        )
    };
    // The numbers are the `ORACLE_` ones of `csrc/shim.c`.
    match status {
        0 => Picture::new(raw),
        1 => Err(Error::NoPicture),
        2 => Err(Error::Invalid),
        3 => Err(Error::OutOfMemory),
        4 => Err(Error::TooLarge),
        5 => Err(Error::Unsupported),
        _ => Err(Error::Other),
    }
}

impl Picture {
    fn new(raw: RawPicture) -> Result<Self, Error> {
        let layout = match raw.layout {
            0 => Some(Layout::I400),
            1 => Some(Layout::I420),
            2 => Some(Layout::I422),
            3 => Some(Layout::I444),
            _ => None,
        };
        let size = (usize::try_from(raw.width), usize::try_from(raw.height));
        // Built first, so that dropping it releases the picture on any error.
        let picture = Self {
            raw,
            layout: layout.unwrap_or(Layout::I400),
            width: size.0.unwrap_or(0),
            height: size.1.unwrap_or(0),
        };
        let depth_known = matches!(picture.raw.bit_depth, 8 | 10 | 12);
        let planes_fit = (0..picture.layout.planes()).all(|index| picture.plane_fits(index));
        if layout.is_some() && depth_known && planes_fit {
            Ok(picture)
        } else {
            Err(Error::Other)
        }
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn layout(&self) -> Layout {
        self.layout
    }

    /// Bits per sample: 8, 10 or 12.
    pub fn bit_depth(&self) -> i32 {
        self.raw.bit_depth
    }

    pub fn color(&self) -> Color {
        Color {
            primaries: self.raw.primaries,
            transfer: self.raw.transfer,
            matrix: self.raw.matrix,
            full_range: self.raw.full_range != 0,
        }
    }

    pub fn tiles(&self) -> Tiles {
        let ([columns, rows], [columns_log2, rows_log2]) = (self.raw.tiles, self.raw.tiles_log2);
        Tiles {
            columns,
            rows,
            columns_log2,
            rows_log2,
        }
    }

    fn bytes_per_sample(&self) -> usize {
        if self.raw.bit_depth > 8 { 2 } else { 1 }
    }

    /// The samples in a row of a plane, and its rows.
    fn plane_size(&self, index: usize) -> (usize, usize) {
        let (across, down) = match index {
            0 => (0, 0),
            _ => self.layout.chroma_shift(),
        };
        (
            self.width.div_ceil(1 << across),
            self.height.div_ceil(1 << down),
        )
    }

    /// Distance between the rows of a plane, in bytes.
    fn stride(&self, index: usize) -> isize {
        self.raw.stride[usize::from(index != 0)]
    }

    fn plane_fits(&self, index: usize) -> bool {
        let (width, height) = self.plane_size(index);
        let row_bytes = width * self.bytes_per_sample();
        width != 0
            && height != 0
            && !self.raw.data[index].is_null()
            && usize::try_from(self.stride(index)).is_ok_and(|stride| stride >= row_bytes)
    }

    /// Luma is plane 0; chroma, where there is any, planes 1 and 2.
    pub fn plane(&self, index: usize) -> Option<Plane<'_>> {
        if index >= self.layout.planes() {
            return None;
        }
        let (width, height) = self.plane_size(index);
        Some(Plane {
            data: self.raw.data[index],
            // Not negative: `new` checked it.
            stride: self.stride(index).unsigned_abs(),
            row_bytes: width * self.bytes_per_sample(),
            height,
            bytes_per_sample: self.bytes_per_sample(),
            picture: PhantomData,
        })
    }
}

impl Drop for Picture {
    fn drop(&mut self) {
        if let Some(handle) = NonNull::new(self.raw.handle) {
            // SAFETY: `dav1d_oracle_shim_decode` gave this handle to the one
            // `Picture` that owns it, and nothing borrows from it any more.
            unsafe { dav1d_oracle_shim_release(handle.as_ptr()) }
        }
    }
}

impl fmt::Debug for Picture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Picture")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("layout", &self.layout)
            .field("bit_depth", &self.raw.bit_depth)
            .field("color", &self.color())
            .finish_non_exhaustive()
    }
}

impl<'a> Plane<'a> {
    /// Samples in a row.
    pub fn width(&self) -> usize {
        self.row_bytes / self.bytes_per_sample
    }

    /// Rows.
    pub fn height(&self) -> usize {
        self.height
    }

    /// The bytes of a row without its padding: a byte for each 8-bit sample,
    /// two in native order for a deeper one. `None` past the last row.
    pub fn row(&self, y: usize) -> Option<&'a [u8]> {
        if y >= self.height {
            return None;
        }
        // SAFETY: dav1d allocated `height` rows of `stride` bytes at `data`,
        // `y` is less than `height`, and `row_bytes` is at most `stride`.
        // Nothing writes to a picture once it is returned, and the row's
        // lifetime is that of the `Picture`, whose drop frees the memory.
        Some(unsafe { slice::from_raw_parts(self.data.add(y * self.stride), self.row_bytes) })
    }

    /// The samples of the plane, row after row.
    pub fn samples(&self) -> Vec<u16> {
        let mut samples = Vec::with_capacity(self.width() * self.height);
        for row in (0..self.height).filter_map(|y| self.row(y)) {
            if self.bytes_per_sample == 1 {
                samples.extend(row.iter().map(|&sample| u16::from(sample)));
            } else {
                let (pairs, _) = row.as_chunks::<2>();
                samples.extend(pairs.iter().map(|&pair| u16::from_ne_bytes(pair)));
            }
        }
        samples
    }
}
