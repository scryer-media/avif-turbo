//! AVIF still pictures: encode and decode.
//!
//! [`encode_rgba8`] turns RGBA8 pixels into an AVIF file and [`decode`] reads
//! one back:
//!
//! ```
//! use dav1fe::{AlphaOutput, EncodeOptions, decode, encode_rgba8};
//!
//! let pixels = [200, 40, 40, 255].repeat(16 * 16);
//! let file = encode_rgba8(&pixels, 16, 16, &EncodeOptions::new(8, 80))?;
//!
//! let picture = decode(&file, 1_000_000)?;
//! assert_eq!((picture.width(), picture.height()), (16, 16));
//! let mut out = vec![0; picture.rgba_len()];
//! picture.write_rgba(&mut out, AlphaOutput::Straight)?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! [`encode_planes`] takes planes of 8, 10 or 12 bits in any AV1 layout, with
//! their colour description, and [`Picture::color_planes`] gives them back.
//! [`Picture::write_rgba16`] converts with all the precision a file has.
//!
//! [`decode`] keeps the planes of the picture. [`read`] stops after the
//! container, and [`Still::write_rgba`] and [`Still::decode_rows`] then give
//! the pixels or the planes while they are decoded, in much less memory.
//!
//! # Which function to encode with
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
//! AArch64 Mac. Each further thread adds the tiles it works on.
//!
//! - Rows that can be made twice, such as those of a resize from a smaller
//!   picture or of a file that can be read again, take the least memory. The
//!   caller makes them twice, or three times when there is alpha, and that is
//!   the price.
//! - A caller that has all of the picture in a buffer gains nothing from the
//!   functions that ask for rows. It gives the buffer to [`encode_rgba8`], which
//!   converts an opaque picture inside it.
//! - At speeds 1 and 2 with a quality above 55, and for a picture with one row of
//!   tiles, the functions that read twice read once and take the memory of those
//!   that do.
//!
//! Only stills are read and written: one AV1 intra frame for the colour, one
//! for the alpha, and grids of them. An image sequence is read for its
//! primary still; one without a still, and a layered picture, are refused
//! with an error that says so.
//!
//! This crate is a fork of two projects, cut down to what a still picture
//! needs: the [rav1e](https://github.com/xiph/rav1e) AV1 encoder and the
//! [rav1d](https://github.com/memorysafety/rav1d) AV1 decoder. Both are in
//! this repository under `enc/` and `dec/`, and are built as dependencies of
//! this crate while their code is reduced and folded in.

#![warn(missing_docs)]

mod av1;
mod container;
mod decode;
mod encode;
mod error;
mod plane;
#[cfg(test)]
mod testing;

pub use container::{Cicp, Transform};
pub use decode::{
    AlphaOutput, CodedPlane, CodedPlanes, CodedRows, Picture, PlaneRows, Still, decode, read,
};
pub use encode::{
    EncodeOptions, InputPlane, InputPlaneRows, InputRows, MAX_DIMENSION, MAX_PIXELS, PlanarFormat,
    PlanarImage, encode_planes, encode_planes_reread, encode_planes_rows, encode_rgba8,
    encode_rgba8_reread, encode_rgba8_rows,
};
pub use error::{Av1Error, DecodeError, EncodeError, FourCc, Limit, Malformed, Stop, Unsupported};
pub use plane::{Channel, Layout, Samples, SamplesMut};

/// Whether this build encodes and decodes with assembly kernels on this
/// processor.
///
/// False on a processor that is neither x86-64 nor AArch64, and when the
/// environment variable `RAV1E_CPU_TARGET` turns the encoder's kernels off.
/// Files and pictures are the same either way; only the time differs.
pub fn uses_assembly() -> bool {
    use rav1e::config::CpuFeatureLevel;
    CpuFeatureLevel::default() != CpuFeatureLevel::RUST && rav1d::uses_assembly()
}

/// Every x86-64 and AArch64 processor has at least SSE2 or NEON, so only a
/// build that left the assembly out answers false there.
#[test]
fn the_build_uses_assembly_where_there_is_some() {
    if std::env::var_os("RAV1E_CPU_TARGET").is_some() {
        return;
    }
    let expected = cfg!(any(target_arch = "x86_64", target_arch = "aarch64"));
    assert_eq!(uses_assembly(), expected);
}
