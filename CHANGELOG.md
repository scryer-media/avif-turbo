# Changelog

## Fork

How this crate differs from the two projects it was taken from:
[rav1e](https://github.com/xiph/rav1e) at `d37e52a0` (0.8.1, plus the
changes that lower its memory use on still pictures), under `enc/`, and
[rav1d](https://github.com/memorysafety/rav1d) at `570ea3be` (1.1.1), under
`dec/`.

- Both are members of one Cargo workspace. Their own workspace and profile
  sections, lock files, continuous integration files and toolchain pins are
  removed; the repository root has one of each.
- The encoder in `enc/` codes one still picture and nothing else: a single
  key frame. Rate control, two-pass, scene detection, lookahead, motion
  search and compensation, the command-line program and the C interface are
  removed, with the assembly only they used. `still_picture` defaults to
  true and a configuration that turns it off, or asks for a bitrate, is
  refused. The bytes it writes for a still are unchanged.
- The decoder in `dec/` decodes intra frames only. A frame that predicts
  from another frame is refused with `Rav1dError::NeedsReference`. Inter
  prediction, frame threading, the C interface, the C sources, the
  command-line tools and the 32-bit Arm, RISC-V, LoongArch and PowerPC code
  are removed, with the assembly only they used. Tiles still decode in
  parallel. The samples it returns for an intra frame are unchanged.
- The encoder's video-only settings, statuses and packet fields are removed.
  `EncoderConfig::reconstruction` is new: when off, the encoder skips the
  filtering that only finishes the decoded picture and `Packet::rec` is
  `None`. Planes no longer carry a motion-search margin.
- The decoder returns an error where broken input could make it panic or
  abort, including when memory for a frame cannot be had. Its layer and
  compliance settings and the 32-bit x86 assembly are removed; it always
  decodes operating point 0.
- The encoder's loop restoration, quantizer, dequantizer, coefficient
  context derivation and deblocking filter run through NEON on AArch64, and
  its CDEF through assembly at high bit depths on x86-64. Self-guided
  restoration filters each parameter set once. Views into a tile are bounds
  checked. None of this changes the bytes written.
- The encoder no longer counts estimated rates about 3% high. This changes
  the bytes written where rates are estimated in the transform domain, which
  `encode_rgba8` asks for at speed 10 only.
- Three encoder tools are new and off unless asked for:
  `transform.coeff_rate_tables` (coefficient rates from cost tables),
  `EncoderConfig::quant_matrices` (quantization matrices, with libaom's
  all-intra level rule) and `EncoderConfig::palette` (palette search).
- The decoder's AArch64 kernels are those of dav1d 1.5.5, and it skips the
  loop filter where no edge needs it. The samples it returns are unchanged.
- The licence is `BSD-2-Clause AND BSD-3-Clause`. The still-picture encoder
  settings come from the ravif crate, whose `LICENSE-BSD-3-Clause` ships
  beside the BSD 2-Clause text.
- The minimum Rust version of the `dav1fe` crate is 1.97.1 and its edition is
  2024.

## 0.1.0 (unreleased)

- `encode_planes`: encode planes of 8, 10 or 12 bits in 4:4:4, 4:2:2, 4:2:0
  or 4:0:0, with an optional alpha plane, a colour description and optional
  ICC, Exif and XMP data.
- `Picture::color_planes` and `Picture::alpha_plane`: the decoded planes as
  the file stores them, with `Picture::transforms` listing the crop, turn
  and mirror to apply.
- `Picture::write_rgba16`: RGBA with 16-bit samples at the file's precision.
- `EncodeOptions::with_icc_profile` and `EncodeOptions::with_xmp`.

The first version of the fork.

- `encode_rgba8` writes an AVIF still from RGBA8 pixels, with an alpha item
  when the picture is translucent and an optional Exif item.
- `decode` reads an AVIF still, including grids, crop, rotation and mirror,
  ICC profiles, Exif and XMP, and writes RGBA8 with straight or premultiplied
  alpha. It converts by the colour matrix the file names (identity, BT.709,
  FCC, BT.601, SMPTE 240M, YCgCo, BT.2020 non-constant luminance) and
  refuses, as `Unsupported::Matrix`, one that a per-pixel matrix cannot
  express.
