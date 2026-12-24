//! libaom, the reference AV1 encoder, built from C and behind a safe call.
//!
//! The benchmark measures this repository's encoder beside it. Nothing else
//! uses this crate, it is never published, and the `dav1fe` crate never
//! depends on it.
//!
//! ```no_run
//! # let grey = vec![0_u8; 64 * 64];
//! let picture = aom_oracle::Picture {
//!     width: 64,
//!     height: 64,
//!     layout: aom_oracle::Layout::I400,
//!     samples: aom_oracle::Samples::Eight(&[&grey]),
//!     color: aom_oracle::Color::default(),
//! };
//! let obus = aom_oracle::encode(&picture, &aom_oracle::Options::default())?;
//! # Ok::<(), aom_oracle::Error>(())
//! ```
//!
//! # The configuration
//!
//! That of `aomenc --allintra` for one frame: `AOM_USAGE_ALL_INTRA`, constant
//! quality at a `cq-level`, a still-picture sequence header, and libaom's
//! defaults for everything [`Options`] does not name.
//!
//! # The libaom it builds
//!
//! The sources are not in this repository. `build.rs` builds them with CMake
//! (and Ninja, where there is one), from a git checkout named by an absolute
//! path in the environment variable `LIBAOM_SOURCE`:
//!
//! ```sh
//! LIBAOM_SOURCE=<libaom> cargo nextest run --locked -p aom-oracle
//! ```
//!
//! libaom also needs Perl, and NASM on x86-64. The checkout has to be at the
//! commit `SOURCE` records, without changes, and nothing is written to it.
//! The encoder is built optimized and with its assembly in every profile, so
//! **its times are those of libaom as it is shipped**.
//!
//! Without the variable the crate compiles but holds no encoder: [`BUILT`] is
//! `false` and [`encode`] gives [`Error::NotBuilt`].
//!
//! To move to another commit, write its full id and the version in the
//! `project()` call of its `CMakeLists.txt` to `SOURCE`, and run the tests.

use std::fmt;

/// The libaom release the commit belongs to.
pub const VERSION: &str = env!("AOM_ORACLE_VERSION");
/// The libaom commit this crate builds.
pub const COMMIT: &str = env!("AOM_ORACLE_COMMIT");
/// Whether this build holds the encoder.
pub const BUILT: bool = cfg!(libaom);

/// Which planes a picture has and how its chroma is subsampled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// Luma only.
    I400,
    /// Chroma halved both ways, rounded up.
    I420,
    /// Chroma at full size.
    I444,
}

impl Layout {
    /// The samples each plane has, luma first. `None` when that overflows.
    fn plane_sizes(self, width: u32, height: u32) -> Option<Vec<usize>> {
        let size = |width: u32, height: u32| {
            usize::try_from(width)
                .ok()?
                .checked_mul(usize::try_from(height).ok()?)
        };
        let luma = size(width, height)?;
        Some(match self {
            Layout::I400 => vec![luma],
            Layout::I420 => {
                let chroma = size(width.div_ceil(2), height.div_ceil(2))?;
                vec![luma, chroma, chroma]
            }
            Layout::I444 => vec![luma; 3],
        })
    }
}

/// The planes of a picture, luma first, each with its rows packed.
#[derive(Clone, Copy, Debug)]
pub enum Samples<'a> {
    /// 8 bits a sample.
    Eight(&'a [&'a [u8]]),
    /// 10 bits a sample, in the low bits.
    Ten(&'a [&'a [u16]]),
}

/// The colour description written to the sequence header, as the numbers the
/// AV1 specification gives them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Color {
    pub primaries: u8,
    pub transfer: u8,
    pub matrix: u8,
    pub full_range: bool,
}

/// Full range, and nothing said about the rest.
impl Default for Color {
    fn default() -> Self {
        Self {
            primaries: 2,
            transfer: 2,
            matrix: 2,
            full_range: true,
        }
    }
}

/// What to encode.
#[derive(Clone, Copy, Debug)]
pub struct Picture<'a> {
    pub width: u32,
    pub height: u32,
    pub layout: Layout,
    pub samples: Samples<'a>,
    pub color: Color,
}

/// How to encode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    /// Encoder threads, 1 to 64. More than one also shares out the rows of a
    /// tile.
    pub threads: u8,
    /// 0 (lossless) to 63 (worst).
    pub cq_level: u8,
    /// 0 (slowest) to 9.
    pub cpu_used: u8,
    /// Tile columns and rows as powers of two, 0 to 6; libaom writes fewer
    /// when the picture is too small for them.
    pub tile_columns_log2: u8,
    pub tile_rows_log2: u8,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            threads: 1,
            cq_level: 20,
            cpu_used: 6,
            tile_columns_log2: 0,
            tile_rows_log2: 0,
        }
    }
}

/// Why there is no encoded picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// This build holds no encoder.
    NotBuilt,
    /// A side is 0 or more than 65,536 samples.
    Size,
    /// The planes are not those of the size and layout.
    Planes,
    /// A 10-bit sample is larger than 1023.
    Sample,
    /// One of the [`Options`] is out of its range.
    Options,
    /// An allocation failed.
    OutOfMemory,
    /// libaom refused the settings.
    Refused,
    /// libaom failed.
    Failed,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::NotBuilt => "this build holds no libaom; set LIBAOM_SOURCE and build again",
            Error::Size => "a side is not 1 to 65,536 samples",
            Error::Planes => "the planes do not fit the size and layout",
            Error::Sample => "a sample has more than 10 bits",
            Error::Options => "an encoder setting is out of range",
            Error::OutOfMemory => "libaom ran out of memory",
            Error::Refused => "libaom refused the settings",
            Error::Failed => "libaom failed",
        })
    }
}

impl std::error::Error for Error {}

/// Encodes a still. The result is what an AVIF image item holds: OBUs with
/// their size fields.
///
/// # Errors
///
/// When the picture or the options break a rule stated on them, or libaom
/// gives no picture.
pub fn encode(picture: &Picture<'_>, options: &Options) -> Result<Vec<u8>, Error> {
    check(picture, options)?;
    library::encode(picture, options)
}

/// Checks everything the C side takes for granted.
fn check(picture: &Picture<'_>, options: &Options) -> Result<(), Error> {
    let sides = 1..=65_536;
    if !sides.contains(&picture.width) || !sides.contains(&picture.height) {
        return Err(Error::Size);
    }
    let sizes = picture
        .layout
        .plane_sizes(picture.width, picture.height)
        .ok_or(Error::Size)?;
    let fits = match picture.samples {
        Samples::Eight(planes) => planes.iter().map(|plane| plane.len()).eq(sizes),
        Samples::Ten(planes) => planes.iter().map(|plane| plane.len()).eq(sizes),
    };
    if !fits {
        return Err(Error::Planes);
    }
    if let Samples::Ten(planes) = picture.samples
        && planes
            .iter()
            .any(|plane| plane.iter().any(|&sample| sample > 1023))
    {
        return Err(Error::Sample);
    }
    let in_range = (1..=64).contains(&options.threads)
        && options.cq_level <= 63
        && options.cpu_used <= 9
        && options.tile_columns_log2 <= 6
        && options.tile_rows_log2 <= 6;
    if in_range {
        Ok(())
    } else {
        Err(Error::Options)
    }
}

/// The version the compiled library itself reports; `None` without one.
pub fn library_version() -> Option<&'static str> {
    library::version()
}

#[cfg(not(libaom))]
mod library {
    use super::{Error, Options, Picture};

    pub fn version() -> Option<&'static str> {
        None
    }

    pub fn encode(_: &Picture<'_>, _: &Options) -> Result<Vec<u8>, Error> {
        Err(Error::NotBuilt)
    }
}

#[cfg(libaom)]
mod library {
    use std::{
        ffi::{CStr, c_char, c_int, c_void},
        ptr, slice,
    };

    use super::{Error, Layout, Options, Picture, Samples};

    /// Mirrors `OracleInput` in `csrc/shim.c`.
    #[repr(C)]
    struct RawInput {
        planes: [*const c_void; 3],
        width: u32,
        height: u32,
        bit_depth: u32,
        layout: u32,
        primaries: i32,
        transfer: i32,
        matrix: i32,
        full_range: i32,
        threads: u32,
        cq_level: u32,
        cpu_used: i32,
        tile_columns_log2: u32,
        tile_rows_log2: u32,
    }

    unsafe extern "C" {
        fn aom_oracle_shim_version() -> *const c_char;
        fn aom_oracle_shim_encode(
            input: *const RawInput,
            data: *mut *mut u8,
            size: *mut usize,
        ) -> c_int;
        fn aom_oracle_shim_free(data: *mut u8);
    }

    pub fn version() -> Option<&'static str> {
        // SAFETY: takes nothing, and returns a string literal.
        unsafe { CStr::from_ptr(aom_oracle_shim_version()) }
            .to_str()
            .ok()
    }

    /// `picture` and `options` have passed `check`.
    pub fn encode(picture: &Picture<'_>, options: &Options) -> Result<Vec<u8>, Error> {
        let mut planes = [ptr::null(); 3];
        let bit_depth = match picture.samples {
            Samples::Eight(samples) => {
                for (plane, samples) in planes.iter_mut().zip(samples) {
                    *plane = samples.as_ptr().cast();
                }
                8
            }
            Samples::Ten(samples) => {
                for (plane, samples) in planes.iter_mut().zip(samples) {
                    *plane = samples.as_ptr().cast();
                }
                10
            }
        };
        let input = RawInput {
            planes,
            width: picture.width,
            height: picture.height,
            bit_depth,
            layout: match picture.layout {
                Layout::I400 => 0,
                Layout::I420 => 1,
                Layout::I444 => 2,
            },
            primaries: picture.color.primaries.into(),
            transfer: picture.color.transfer.into(),
            matrix: picture.color.matrix.into(),
            full_range: picture.color.full_range.into(),
            threads: options.threads.into(),
            cq_level: options.cq_level.into(),
            cpu_used: options.cpu_used.into(),
            tile_columns_log2: options.tile_columns_log2.into(),
            tile_rows_log2: options.tile_rows_log2.into(),
        };
        let mut data = ptr::null_mut();
        let mut size = 0;
        // SAFETY: `input` has the layout of `OracleInput`. Its planes are
        // borrowed for the whole call, and `check` has made sure that each
        // holds the samples its size, layout and depth call for; the encoder
        // only reads them, and is destroyed before the call returns. `data`
        // and `size` are written before the call returns.
        let status = unsafe { aom_oracle_shim_encode(&input, &mut data, &mut size) };
        // The numbers are the `ORACLE_` ones of `csrc/shim.c`.
        match status {
            0 => {
                // SAFETY: on success `data` points to `size` initialized
                // bytes that belong to this function until they are freed.
                let encoded = unsafe { slice::from_raw_parts(data, size) }.to_vec();
                // SAFETY: `data` came from the shim and is not used again.
                unsafe { aom_oracle_shim_free(data) };
                Ok(encoded)
            }
            1 => Err(Error::OutOfMemory),
            2 => Err(Error::Refused),
            _ => Err(Error::Failed),
        }
    }
}
