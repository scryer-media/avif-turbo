//! AVIF still pictures: encode and decode.
//!
//! [`encode_rgba8`] turns RGBA8 pixels into an AVIF file, and [`read`] opens
//! one:
//!
//! ```
//! use avif_turbo::{AlphaOutput, DecodeLimits, EncodeOptions, encode_rgba8, read};
//!
//! let pixels = [200, 40, 40, 255].repeat(16 * 16);
//! let file = encode_rgba8(&pixels, 16, 16, &EncodeOptions::new(8, 80))?;
//!
//! let still = read(&file, DecodeLimits::default())?;
//! assert_eq!((still.width(), still.height()), (16, 16));
//! let rgba = still.to_rgba8(AlphaOutput::Straight)?;
//! assert_eq!(rgba.len(), pixels.len());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Decoding
//!
//! [`read`] looks at the container and the AV1 headers and decodes nothing. The
//! [`Still`] it returns has the size, the [`Layout`], the colour description
//! ([`Cicp`]), the ICC profile, Exif and XMP. Its methods then decode:
//!
//! - [`Still::to_rgba8`] and [`Still::to_rgba16`] into a new buffer, and
//!   [`Still::write_rgba8`] and [`Still::write_rgba16`] into the caller's. The
//!   crop, rotation and mirroring that the file asks for are applied. The
//!   planes are converted while they are decoded, and are not held whole
//!   beside the pixels unless the picture is coded with intra block copy.
//! - [`Still::decode_pixel_rows`] hands out the same pixels as RGBA8, a few rows
//!   at a time. The picture is not held whole unless it is turned or mirrored
//!   from top to bottom; of one with alpha, the alpha is.
//! - [`Still::decode_rows`] hands out the planes as they are stored, a few rows
//!   at a time.
//! - [`Still::decode`] keeps all planes in a [`Picture`], which can be converted
//!   more than once and whose planes [`Picture::color_planes`] and
//!   [`Picture::alpha_plane`] lend. [`decode`] is [`read`] and this in one.
//!
//! //! # Which function to encode with
//!
//! All of them write the same file for the same picture and options. They
//! differ in how the picture reaches the encoder, and so in how much of it is
//! in memory at once:
//!
//! | The caller has | Function | 3840x2160 | 1000x1500 |
//! | --- | --- | --: | --: |
//! | rows it can make twice | [`encode_rgba8_reread`] | 12 MB | 7 MB |
//! | rows it can make once | [`encode_rgba8_rows`] | 33 MB | 11 MB |
//! | a buffer it can give away | [`encode_rgba8`] with a `Vec` | 41 MB | 10 MB |
//! | a buffer it has to keep | [`encode_rgba8`] with a slice | 44 MB | 13 MB |
//! | 4:2:0 planes it can make twice | [`encode_planes_reread`] | 9 MB | 6 MB |
//! | 4:2:0 planes it can make once | [`encode_planes_rows`] | 20 MB | 8 MB |
//! | 4:2:0 planes in memory | [`encode_planes`] | 21 MB | 9 MB |
//!
//! The figures are the most memory the whole process had resident, the
//! caller's picture and about 4 MB of any process included, for one opaque
//! photograph of each size at speed 7 and quality 80, with one thread on an
//! AArch64 Mac. Each further thread adds the tiles it works on. Speed 1
//! holds a colour picture whole while it encodes it, whichever function it
//! comes through.
//!
//! - Rows that can be made twice, such as those of a resize from a smaller
//!   picture or of a file that can be read again, take the least memory. The
//!   caller makes them twice, or three times when there is alpha, and that is
//!   the price.
//! - A source that calls out with its rows, such as a decoder or a resize, hands
//!   them to a [`RowEncoder`]. It takes the memory of [`encode_rgba8_rows`] and does
//!   the encoding once the last row is there.
//! - A caller that has all of the picture in a buffer gains nothing from the
//!   functions that ask for rows. It gives the buffer to [`encode_rgba8`], which
//!   converts an opaque picture inside it.
//! - For a picture with one row of tiles, and at speed 1, the functions that
//!   read twice read once and take the memory of those that do.
//!
//! # Threads
//!
//! Every function works on the thread it is called on and no other, unless
//! [`EncodeOptions::with_threads`] or [`Still::with_threads`] asks for more. The
//! number of threads never changes a file or a picture. The types that hold a
//! picture or lend one are `Send` and `Sync`.
//!
//! # WebAssembly
//!
//! The crate builds for `wasm32-unknown-unknown` and `wasm32-wasip1`. A module
//! has vector kernels when it is built with `-C target-feature=+simd128`, which
//! every engine that is to run it must then support; files and pictures are the
//! same with and without. Without threads there is only the calling one, and
//! any number that is asked for is taken for 1.
//!
//! # Files that are not trusted
//!
//! [`DecodeLimits`] bounds the size of the picture a file may ask for, and is
//! held before memory is taken for it. What else a file declares is held to the
//! bytes it has and to fixed limits ([`Limit`]). A file that breaks its format
//! gives a [`DecodeError`]. [`DecodeLimits::with_max_memory`] also bounds the
//! memory of a decode, by an estimate made from the headers.
//! [`Still::memory_estimate`] gives that estimate for each form of output.
//!
//! # What is read
//!
//! Only stills are read and written: one AV1 intra frame for the colour, one
//! for the alpha, and grids of them. An image sequence is read for its
//! primary still; one without a still, and a layered picture, are refused
//! with an error that says so.
//!
//! This crate is a fork of two projects, cut down to what a still picture
//! needs: the [rav1e](https://github.com/xiph/rav1e) AV1 encoder and the
//! [rav1d](https://github.com/memorysafety/rav1d) AV1 decoder. Both are
//! private modules of this crate.

#![deny(missing_docs)]

mod av1;
mod container;
mod decode;
mod encode;
mod error;
mod plane;
#[cfg(test)]
mod testing;

/// The encoder and the decoder by themselves, for the tests, the tools and the
/// fuzz targets of the repository. They are not there in the published crate.
#[cfg(repository)]
#[doc(hidden)]
pub use av1::{dec, enc};

/// How the tools have a picture coded for the least squared error. This is not
/// there in the published crate either.
#[cfg(repository)]
#[doc(hidden)]
pub use encode::for_error;

/// Whether this target can start threads. Where it cannot, any number that is
/// asked for is one.
const HAS_THREADS: bool = cfg!(any(not(target_family = "wasm"), target_feature = "atomics"));

/// The examples of the README, which are tested with those here.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

pub use container::{Cicp, Rotation, Transform};
pub use decode::{
    AlphaOutput, CodedPlane, CodedPlanes, CodedRows, DecodeLimits, DecodeOutput, Picture,
    PixelRows, PlaneRows, Still, decode, read,
};
pub use encode::{
    EncodeOptions, InputPlane, InputPlaneRows, InputRows, MAX_DIMENSION, MAX_PIXELS, PlanarFormat,
    PlanarImage, RowEncoder, encode_planes, encode_planes_reread, encode_planes_rows, encode_rgba8,
    encode_rgba8_reread, encode_rgba8_rows,
};
pub use error::{Av1Error, DecodeError, EncodeError, FourCc, Limit, Malformed, Unsupported};
pub use plane::{Channel, Layout, Samples, SamplesMut};

/// Whether this build encodes and decodes with assembly or vector kernels on
/// this processor.
///
/// False on a processor that is neither x86-64 nor AArch64, in a WebAssembly
/// module built without `simd128`, and when the environment variable
/// `RAV1E_CPU_TARGET` turns the encoder's kernels off.
/// Files and pictures are the same either way; only the time differs.
pub fn uses_assembly() -> bool {
    use av1::enc::config::CpuFeatureLevel;
    CpuFeatureLevel::default() != CpuFeatureLevel::RUST && av1::dec::uses_assembly()
}

/// The types a caller may keep or move to another thread.
#[cfg(test)]
const _: () = {
    const fn shared<T: Send + Sync>() {}
    shared::<Picture>();
    shared::<Still<'_>>();
    shared::<CodedPlanes<'_>>();
    shared::<CodedRows<'_>>();
    shared::<PixelRows<'_>>();
    shared::<EncodeOptions<'_>>();
    shared::<PlanarImage<'_>>();
    shared::<InputRows<'_>>();
    shared::<RowEncoder<'_>>();
    shared::<EncodeError>();
    shared::<DecodeError>();
};

/// Every x86-64 and AArch64 processor has at least SSE2 or NEON, so only a
/// build that left the assembly out answers false there.
#[test]
fn the_build_uses_assembly_where_there_is_some() {
    if std::env::var_os("RAV1E_CPU_TARGET").is_some() {
        return;
    }
    let expected = cfg!(all(
        any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        ),
        not(any(avif_turbo_portable, miri))
    ));
    assert_eq!(uses_assembly(), expected);
}
