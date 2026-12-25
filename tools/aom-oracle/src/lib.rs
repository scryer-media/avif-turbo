//! libaom, the reference AV1 encoder, built from C and behind a safe call.
//!
//! The benchmark measures this repository's encoder beside it, and
//! `tests/streams.rs` writes the streams the decoder is tested with. Nothing
//! else uses this crate, it is never published, and the `avif-turbo` crate never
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
//! defaults for everything [`Options`] does not name. [`encode_with`] also
//! takes [`Tools`], which steer the coding tools one by one.
//!
//! # What a stream holds
//!
//! Allowing a tool does not make the encoder use it. With the feature
//! `inspect`, libaom is built with its decoder and bitstream inspection as
//! well, and [`inspect`] tells what a stream really uses, down to its blocks.
//! It is a feature because the benchmark measures libaom without them.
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
    /// Chroma halved horizontally, rounded up.
    I422,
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
            Layout::I422 => {
                let chroma = size(width.div_ceil(2), height)?;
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
    /// 12 bits a sample, in the low bits.
    Twelve(&'a [&'a [u16]]),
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

/// The size of the squares a picture is divided into first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Superblock {
    Sixty4,
    OneTwentyEight,
}

/// What the encoder is tuned for. Without one, it is libaom's own default,
/// `AOM_TUNE_PSNR`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tune {
    /// `AOM_TUNE_SSIM`.
    Ssim,
    /// `AOM_TUNE_IQ`, for stills: with it come quantizer matrices, a quantizer
    /// for each superblock and quantizers of their own for chroma, unless
    /// [`Tools`] says otherwise.
    Iq,
    /// `AOM_TUNE_SSIMULACRA2`: as `Iq`, fitted to the SSIMULACRA 2 score.
    Ssimulacra2,
}

/// Which coding tools to steer. `None` and `false` leave a tool to libaom.
/// `Some(true)` only allows a tool: whether it is used depends on the picture
/// and on `cpu_used`, and [`inspect`] tells.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tools<'a> {
    pub tune: Option<Tune>,
    /// Codes every sample exactly, whatever the `cq_level`.
    pub lossless: bool,
    /// Treats the picture as text and graphics, which is what palettes and
    /// intra block copies are for.
    pub screen_content: bool,
    pub palette: Option<bool>,
    pub intra_block_copy: Option<bool>,
    pub filter_intra: Option<bool>,
    pub chroma_from_luma: Option<bool>,
    pub cdef: Option<bool>,
    pub loop_restoration: Option<bool>,
    pub superblock: Option<Superblock>,
    /// Codes a picture this many eighths narrower, 9 to 16, that the decoder
    /// widens again.
    pub superres_denominator: Option<u8>,
    /// One of libaom's film grain test vectors, 1 to 16.
    pub film_grain: Option<u8>,
    /// Segments with a quantizer of their own, by the variance of the blocks.
    /// libaom only makes them in the second of two passes, so this encodes
    /// for `AOM_USAGE_GOOD_QUALITY` instead, in two.
    pub segmentation: bool,
    /// A quantizer for each superblock ("variance boost").
    pub delta_q: bool,
    /// Deblocking levels that follow `delta_q`.
    pub delta_loop_filter: bool,
    /// Quantizers of their own for the chroma planes.
    pub chroma_delta_q: bool,
    pub quantizer_matrices: bool,
    /// Leaves the symbol probabilities as they are at the start of a tile.
    pub fixed_probabilities: bool,
    /// The sequence header of a video, not the reduced one of a still.
    pub full_header: bool,
    /// Writes the tiles in up to this many groups, at least 1.
    pub tile_groups: Option<u8>,
    /// Tile sizes in superblocks, at most 64 of each and none 0, instead of
    /// tiles of one size. libaom starts again at the first when they do not
    /// reach the end of the picture.
    pub tile_widths: &'a [u8],
    pub tile_heights: &'a [u8],
}

/// What a stream uses, as libaom's decoder found it. The areas count the
/// luma blocks of 4x4 samples that are coded that way.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Inspection {
    pub reduced_header: u32,
    pub superblock_size: u32,
    pub tile_columns: u32,
    pub tile_rows: u32,
    /// The tiles are all of one size.
    pub uniform_tiles: u32,
    pub tile_groups: u32,
    pub base_quantizer: u32,
    /// Every sample is coded exactly.
    pub lossless: u32,
    /// The width that is coded, before super-resolution.
    pub coded_width: u32,
    /// 8 without super-resolution.
    pub superres_denominator: u32,
    pub screen_content_allowed: u32,
    pub intra_block_copy_allowed: u32,
    pub fixed_probabilities: u32,
    pub quantizer_matrices: u32,
    /// Chroma has quantizers of its own.
    pub chroma_delta_q: u32,
    pub delta_q: u32,
    pub delta_loop_filter: u32,
    pub segmentation: u32,
    /// The deblocking levels of vertical and horizontal luma edges.
    pub deblock: [u32; 2],
    /// The CDEF strengths that are not 0.
    pub cdef_strengths: u32,
    /// Those with only the primary filter, only the secondary, and both.
    pub cdef_kinds: [u32; 3],
    /// The restoration units of all planes, by filter.
    pub wiener_units: u32,
    pub self_guided_units: u32,
    /// Those with only the 3x3 box, only the 5x5, and both.
    pub self_guided_kinds: [u32; 3],
    /// The size of a restoration unit of luma and of chroma, 0 without any.
    pub restoration_unit_sizes: [u32; 2],
    pub film_grain: u32,
    pub grain_luma_points: u32,
    /// Of both chroma planes.
    pub grain_chroma_points: u32,
    pub grain_chroma_from_luma: u32,
    pub grain_overlap: u32,
    pub area: u32,
    pub palette_area: u32,
    pub chroma_palette_area: u32,
    pub intra_block_copy_area: u32,
    /// The part of it whose chroma is copied from halfway between two columns,
    /// two rows, and both.
    pub halfway_block_copies: [u32; 3],
    pub filter_intra_area: u32,
    pub chroma_from_luma_area: u32,
    /// Different segments that blocks belong to.
    pub segments: u32,
    /// Different quantizers that blocks are coded with.
    pub quantizers: u32,
    /// Different changes to the deblocking level.
    pub loop_filter_deltas: u32,
}

/// Why there is no encoded picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// This build holds no encoder, or cannot inspect.
    NotBuilt,
    /// A side is 0 or more than 65,536 samples.
    Size,
    /// The planes are not those of the size and layout.
    Planes,
    /// A 10-bit sample is larger than 1023, or a 12-bit one than 4095.
    Sample,
    /// One of the [`Options`] or [`Tools`] is out of its range.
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
            Error::NotBuilt => {
                "this build holds no such part of libaom; set LIBAOM_SOURCE and build again"
            }
            Error::Size => "a side is not 1 to 65,536 samples",
            Error::Planes => "the planes do not fit the size and layout",
            Error::Sample => "a sample is larger than its bit depth allows",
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
    encode_with(picture, options, &Tools::default())
}

/// Encodes a still as [`encode`] does, with a hand on the coding tools.
///
/// # Errors
///
/// As [`encode`], and when the tools break a rule stated on them or libaom
/// refuses them together.
pub fn encode_with(
    picture: &Picture<'_>,
    options: &Options,
    tools: &Tools<'_>,
) -> Result<Vec<u8>, Error> {
    check(picture, options)?;
    check_tools(tools)?;
    library::encode(picture, options, tools)
}

/// Tells what the one picture of a stream uses. Needs the feature `inspect`.
///
/// # Errors
///
/// When this build cannot inspect, or libaom does not decode the stream.
pub fn inspect(obus: &[u8]) -> Result<Inspection, Error> {
    library::inspect(obus)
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
        Samples::Ten(planes) | Samples::Twelve(planes) => {
            planes.iter().map(|plane| plane.len()).eq(sizes)
        }
    };
    if !fits {
        return Err(Error::Planes);
    }
    let most = match picture.samples {
        Samples::Eight(_) => None,
        Samples::Ten(planes) => Some((planes, 1023)),
        Samples::Twelve(planes) => Some((planes, 4095)),
    };
    if let Some((planes, most)) = most
        && planes
            .iter()
            .any(|plane| plane.iter().any(|&sample| sample > most))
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

/// Checks the ranges the C side takes for granted.
fn check_tools(tools: &Tools<'_>) -> Result<(), Error> {
    let sizes = |sizes: &[u8]| sizes.len() <= 64 && !sizes.contains(&0);
    let in_range = tools
        .superres_denominator
        .is_none_or(|denominator| (9..=16).contains(&denominator))
        && tools
            .film_grain
            .is_none_or(|vector| (1..=16).contains(&vector))
        && tools.tile_groups != Some(0)
        && sizes(tools.tile_widths)
        && sizes(tools.tile_heights);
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
    use super::{Error, Inspection, Options, Picture, Tools};

    pub fn version() -> Option<&'static str> {
        None
    }

    pub fn encode(_: &Picture<'_>, _: &Options, _: &Tools<'_>) -> Result<Vec<u8>, Error> {
        Err(Error::NotBuilt)
    }

    pub fn inspect(_: &[u8]) -> Result<Inspection, Error> {
        Err(Error::NotBuilt)
    }
}

#[cfg(libaom)]
mod library {
    use std::{
        ffi::{CStr, c_char, c_int, c_void},
        ptr, slice,
    };

    use super::{Error, Inspection, Layout, Options, Picture, Samples, Superblock, Tools, Tune};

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
        tune: i32,
        lossless: i32,
        content: i32,
        palette: i32,
        intrabc: i32,
        filter_intra: i32,
        cfl: i32,
        cdef: i32,
        restoration: i32,
        superblock_size: i32,
        aq_mode: i32,
        deltaq_mode: i32,
        deltalf_mode: i32,
        chroma_deltaq: i32,
        qm: i32,
        cdf_update_mode: i32,
        tile_groups: i32,
        film_grain_test_vector: i32,
        superres_denominator: u32,
        full_header: u32,
        two_passes: u32,
        tile_widths: *const i32,
        tile_heights: *const i32,
        tile_width_count: u32,
        tile_height_count: u32,
    }

    /// Leaves a control as libaom sets it.
    const KEEP: i32 = -1;

    /// `value` when the tool is asked for.
    fn when(asked: bool, value: i32) -> i32 {
        if asked { value } else { KEEP }
    }

    unsafe extern "C" {
        fn aom_oracle_shim_version() -> *const c_char;
        fn aom_oracle_shim_encode(
            input: *const RawInput,
            data: *mut *mut u8,
            size: *mut usize,
        ) -> c_int;
        fn aom_oracle_shim_free(data: *mut u8);
        #[cfg(libaom_inspect)]
        fn aom_oracle_shim_inspect(data: *const u8, size: usize, out: *mut Inspection) -> c_int;
    }

    /// The numbers are the `ORACLE_` ones of `csrc/shim.c`.
    fn result(status: c_int) -> Result<(), Error> {
        match status {
            0 => Ok(()),
            1 => Err(Error::OutOfMemory),
            2 => Err(Error::Refused),
            _ => Err(Error::Failed),
        }
    }

    #[cfg(not(libaom_inspect))]
    pub fn inspect(_: &[u8]) -> Result<Inspection, Error> {
        Err(Error::NotBuilt)
    }

    #[cfg(libaom_inspect)]
    pub fn inspect(obus: &[u8]) -> Result<Inspection, Error> {
        let mut found = Inspection::default();
        // SAFETY: `obus` is borrowed for the whole call, which only reads its
        // bytes. `found` has the layout of `OracleInspection` in
        // `csrc/inspect.c`: both hold nothing but 32-bit numbers, in the same
        // order. The decoder is destroyed before the call returns.
        let status = unsafe { aom_oracle_shim_inspect(obus.as_ptr(), obus.len(), &mut found) };
        result(status).map(|()| found)
    }

    pub fn version() -> Option<&'static str> {
        // SAFETY: takes nothing, and returns a string literal.
        unsafe { CStr::from_ptr(aom_oracle_shim_version()) }
            .to_str()
            .ok()
    }

    /// `picture` and `options` have passed `check`, and `tools`
    /// `check_tools`.
    pub fn encode(
        picture: &Picture<'_>,
        options: &Options,
        tools: &Tools<'_>,
    ) -> Result<Vec<u8>, Error> {
        let sizes = |sizes: &[u8]| -> Vec<i32> { sizes.iter().map(|&size| size.into()).collect() };
        let tile_widths = sizes(tools.tile_widths);
        let tile_heights = sizes(tools.tile_heights);
        let allowed = |tool: Option<bool>| tool.map_or(KEEP, i32::from);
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
            Samples::Twelve(samples) => {
                for (plane, samples) in planes.iter_mut().zip(samples) {
                    *plane = samples.as_ptr().cast();
                }
                12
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
                Layout::I422 => 3,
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
            tune: match tools.tune {
                None => KEEP,
                Some(Tune::Ssim) => 1,
                Some(Tune::Iq) => 10,
                Some(Tune::Ssimulacra2) => 11,
            },
            lossless: when(tools.lossless, 1),
            content: when(tools.screen_content, 1),
            palette: allowed(tools.palette),
            intrabc: allowed(tools.intra_block_copy),
            filter_intra: allowed(tools.filter_intra),
            cfl: allowed(tools.chroma_from_luma),
            cdef: allowed(tools.cdef),
            restoration: allowed(tools.loop_restoration),
            superblock_size: match tools.superblock {
                None => KEEP,
                Some(Superblock::Sixty4) => 0,
                Some(Superblock::OneTwentyEight) => 1,
            },
            aq_mode: when(tools.segmentation, 1),
            deltaq_mode: when(tools.delta_q, 6),
            deltalf_mode: when(tools.delta_loop_filter, 1),
            chroma_deltaq: when(tools.chroma_delta_q, 1),
            qm: when(tools.quantizer_matrices, 1),
            cdf_update_mode: when(tools.fixed_probabilities, 0),
            tile_groups: tools.tile_groups.map_or(KEEP, i32::from),
            film_grain_test_vector: tools.film_grain.map_or(KEEP, i32::from),
            superres_denominator: tools.superres_denominator.map_or(0, u32::from),
            full_header: tools.full_header.into(),
            two_passes: tools.segmentation.into(),
            tile_widths: tile_widths.as_ptr(),
            tile_heights: tile_heights.as_ptr(),
            tile_width_count: tile_widths.len() as u32,
            tile_height_count: tile_heights.len() as u32,
        };
        let mut data = ptr::null_mut();
        let mut size = 0;
        // SAFETY: `input` has the layout of `OracleInput`. Its planes are
        // borrowed for the whole call, and `check` has made sure that each
        // holds the samples its size, layout and depth call for; the encoder
        // only reads them, and is destroyed before the call returns. The tile
        // sizes are vectors of this function, with their lengths beside them.
        // `data` and `size` are written before the call returns.
        let status = unsafe { aom_oracle_shim_encode(&input, &mut data, &mut size) };
        result(status)?;
        // SAFETY: on success `data` points to `size` initialized bytes that
        // belong to this function until they are freed.
        let encoded = unsafe { slice::from_raw_parts(data, size) }.to_vec();
        // SAFETY: `data` came from the shim and is not used again.
        unsafe { aom_oracle_shim_free(data) };
        Ok(encoded)
    }
}
