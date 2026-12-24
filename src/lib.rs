//! AVIF still pictures: encode and decode.
//!
//! This crate is a fork of two projects, cut down to what a still picture
//! needs: the [rav1e](https://github.com/xiph/rav1e) AV1 encoder and the
//! [rav1d](https://github.com/memorysafety/rav1d) AV1 decoder. Both are in
//! this repository as imported, under `enc/` and `dec/`, and are built as
//! dependencies of this crate while their code is reduced and folded in.
//!
//! Nothing is public yet. The encode and decode calls arrive with the AVIF
//! container; `CHANGELOG.md` records what has landed.

// Keep both codecs in the build until this crate calls them.
use rav1d as _;
use rav1e as _;
