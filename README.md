# dav1fe

[![ci](https://github.com/scryer-media/dav1fe/actions/workflows/ci.yml/badge.svg)](https://github.com/scryer-media/dav1fe/actions/workflows/ci.yml)

AVIF still pictures for Rust: encode and decode, with no C in the build.

It needs Rust 1.97.1 or newer, NASM on x86-64, and clang on ARM64.

## Status

Not released yet. The `dav1fe` crate encodes RGBA8 to AVIF and decodes AVIF
stills, on top of the encoder and the decoder as they were imported; cutting
those two down is under way. The [changelog](CHANGELOG.md) records what has
landed.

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

`BSD-2-Clause AND BSD-3-Clause`.

- Nearly all of the code is under the [BSD 2-Clause licence](LICENSE), as
  rav1e, rav1d and dav1d are.
- The still-picture encoder settings and the clean-up of colour under
  transparent pixels come from [ravif](https://github.com/kornelski/cavif-rs)
  by Kornel, under the [BSD 3-Clause licence](LICENSE-BSD-3-Clause). Each
  file that holds such code says so in its header.

To use the crate you comply with both: keep the copyright notices, and do not
use the authors' names to endorse a product. None of it is copyleft. The
Alliance for Open Media's patent licence for AV1 is in [PATENTS](PATENTS).

[CONTRIBUTORS.md](CONTRIBUTORS.md) names the people whose work this is.
