# dav1fe

[![ci](https://github.com/scryer-media/dav1fe/actions/workflows/ci.yml/badge.svg)](https://github.com/scryer-media/dav1fe/actions/workflows/ci.yml)

AVIF still pictures for Rust: encode and decode, with no C in the build.

It needs Rust 1.97.1 or newer, NASM on x86-64, and clang on ARM64.

## Status

Not usable yet. The repository holds the encoder and the decoder as they were
imported, building in one workspace. The `dav1fe` crate has no public API
until the AVIF container lands; the [changelog](CHANGELOG.md) records what
has.

## Why a fork?

`dav1fe` is a fork of two projects:

- **[rav1e](https://github.com/xiph/rav1e)**, the AV1 encoder (BSD 2-Clause),
  taken at `d37e52a0`, in [`enc/`](enc).
- **[rav1d](https://github.com/memorysafety/rav1d)**, the Rust port of the
  dav1d AV1 decoder (BSD 2-Clause), taken at `570ea3be`, in [`dec/`](dec).

Both are video codecs. An AVIF still is a single AV1 intra frame, and needs
none of what a codec carries for the frames in between: motion search and
compensation, reference frames, rate control, lookahead, frame threading.
`dav1fe` removes all of it, along with the command-line tools and C
interfaces, and tunes what is left for still pictures.

It is a hard fork: it is not rebased onto either project, nothing is sent
back, and the code will diverge. Both histories are kept.

What it will not do: video, image sequences (animated AVIF) beyond their
primary still, and layered or progressive AVIF.

## Licence

[BSD 2-Clause](LICENSE), as rav1e, rav1d and dav1d are. The Alliance for Open
Media's patent licence for AV1 is in [PATENTS](PATENTS).

[CONTRIBUTORS.md](CONTRIBUTORS.md) names the people whose work this is.
