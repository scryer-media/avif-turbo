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
pub use decode::{AlphaOutput, CodedPlane, CodedPlanes, Picture, decode};
pub use encode::{
    EncodeOptions, InputPlane, MAX_DIMENSION, MAX_PIXELS, PlanarImage, encode_planes, encode_rgba8,
};
pub use error::{Av1Error, DecodeError, EncodeError, FourCc, Limit, Malformed, Unsupported};
pub use plane::{Channel, Layout, Samples};
