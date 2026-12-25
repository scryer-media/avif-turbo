# Changelog

## Fork

How this crate differs from the two projects it was taken from:
[rav1e](https://github.com/xiph/rav1e) at `d37e52a0` (0.8.1, plus the
changes that lower its memory use on still pictures), under `src/av1/enc/`, and
[rav1d](https://github.com/memorysafety/rav1d) at `570ea3be` (1.1.1), under
`src/av1/dec/`.

- The crate is named `avif-turbo` and its library `avif_turbo`. It was `dav1fe`
  before its first release.
- Both are private modules of this crate. Their manifests, build scripts, lock
  files, continuous integration files and toolchain pins are removed; the
  repository has one of each. `build.rs` assembles the kernels of both.
- Their features are gone. The crate always codes 8, 10 and 12 bits, and is
  built with its assembly wherever there is some. For tests, `RUSTFLAGS` takes
  `--cfg avif_turbo_portable`, `--cfg avif_turbo_cpu_target` and
  `--cfg avif_turbo_check_asm` where there were the features `asm`, `cpu-target`
  and `check_asm`.
- The encoder's benchmarks and its `version` module are removed.
- `docs/unsafe.md` lists the `unsafe` code and what checks it, and tests run
  in Miri and with AddressSanitizer.
- The view of a tile's blocks takes its pointer from the blocks of the frame,
  not from the first of the tile.
- The encoder in `src/av1/enc/` codes one still picture and nothing else: a single
  key frame. Rate control, two-pass, scene detection, lookahead, motion
  search and compensation, the command-line program and the C interface are
  removed, with the assembly only they used. `still_picture` defaults to
  true and a configuration that turns it off, or asks for a bitrate, is
  refused. The bytes it writes for a still are unchanged.
- The decoder in `src/av1/dec/` decodes intra frames only. A frame that predicts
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
- Three encoder tools are new: `transform.coeff_rate_tables` (coefficient
  rates from cost tables), which the `avif-turbo` crate uses at speeds 4 to 9,
  and two that are off unless asked for, `EncoderConfig::quant_matrices` (quantization matrices, with libaom's
  all-intra level rule) and `EncoderConfig::palette` (palette search).
- The decoder's AArch64 kernels are those of dav1d 1.5.5, and it skips the
  loop filter where no edge needs it. The samples it returns are unchanged.
- The decoder can hand out a picture a few rows at a time
  (`decode_rows`, `Rows`), stopping with `Rav1dError::Stopped` when
  the caller asks, and `decode_picture` decodes one picture from
  borrowed data. Pictures that use intra block copy, super-resolution, film
  grain or several threads are still held whole.
- The encoder holds the reconstruction of one tile at a time, turns an owned
  opaque picture into planes inside its own buffer, records a tile's symbols
  in exact-size buffers at four bytes a symbol, and sizes its restoration
  buffers and CDF log by the picture. None of this changes the bytes written.
- The block search stops weighing a candidate once it cannot win, and reuses
  transform decisions, luma and chroma costs and the first transform block's
  prediction. The loop filter decision runs CDEF and the restoration search
  once each, the AArch64 restoration search shares its box sums between
  filter sets, and loop filters are skipped when neither a restoration
  search nor the reconstruction needs them. None of this changes the bytes
  written.
- New encoder setting: `prune_tx_search` (prunes the transform search,
  ported from libaom at `ff56526e`).
- The encoder has two searches of its own. The screened search ranks every
  mode by the SATD of its residual and the cost of its syntax, transforms
  only the few that rank first and keeps the coefficients of its choice. The
  direct search decides blocks and modes from the source. The top-down
  partition search, the whole-frame CDEF strength search and loop restoration
  are removed from the encoder, with their settings; the decoder keeps both
  filters.
- The encoder can weight its quantizer with the AV1 quantization matrices,
  quantize the DC of chroma as finely as that of luma, and fit the quantizer
  to the texture of the picture (`EncoderConfig::fit_quantizer`, `Texture`).
  The matrix levels follow libaom at `ff56526e`, with chroma two levels
  flatter. The quantizer, level choice and error kernels take the matrices in
  NEON, SSE4.1 and AVX2 code.
- The encoder does not code the winning block a second time, writes
  superblocks as they are coded, keeps block data per tile, chooses levels
  from running sums and reprices cost tables only where the CDFs moved. None
  of this changes the bytes written.
- The decoder decodes in a window of rows at every thread count, with the
  loop filters, CDEF, loop restoration, super-resolution and film grain in the
  row schedule, and hands finished rows out (`decode_rows`, `Rows`,
  `RowDecoder`). A free thread goes on with the tile furthest behind.
- `FrameMemory` works out from the headers of a picture how much memory
  each way to decode it takes.
- Decoder fixes: 10 and 12-bit intra block copy with subsampled chroma read
  two constants as full vectors on x86-64 without AVX2 and gave wrong chroma;
  a picture of 16 columns or fewer that asks for super-resolution was treated
  as scaled; the portable loop filter borrowed a row it only reads; intra
  predictors reached before a pointer made from part of the edge.
- `cargo xtask ci test-levels` runs the tests at each x86-64 level the CPU
  has. Reference streams made with libaom
  cover every coding tool of an intra frame, and damaged streams and files
  are decoded through every entry point at one and four threads.
- On x86-64 the encoder's quantizer, dequantizer, forward transforms, SATD,
  weighted squared error, CDEF distortion, 8-bit CDEF filter, deblocking
  edge filter and level search, and self-guided restoration rows have SSE4.1
  kernels where they had none, and AVX2 kernels for the quantizer, the
  high-bit-depth dequantizer, weighted squared error and box statistics, and
  the deblocking edges. They write the same bytes as the portable code.
- `StreamedEncoder` in `src/av1/enc/` codes a picture a row of tiles at a time, from
  rows its caller gives it twice: once for the quantizer, then for the tiles.
  Finished tiles go straight into the buffer the file is made in, the borders
  between tiles are freed once both sides are there, and the activity of each
  8x8 block takes two bytes.
- `EncoderConfig::serial` codes the tiles of a picture on the calling thread
  without Rayon, and `StreamedEncoder::encode` takes the pool to code them on.
- The encoder and the decoder build for WebAssembly and have `simd128`
  kernels there, chosen when a module is built. In the encoder: SATD, the
  forward and inverse transforms, 8-bit intra prediction, the quantizers
  and the dequantizer with matrices. In the decoder: CDEF, the loop filter and loop restoration.
  They write the same bytes and samples as the portable code.
- The encoder uses Rayon itself in place of `maybe-rayon`, and its `threading`
  feature is gone. Where a pool cannot be started it codes on the calling
  thread.
- The decoder checks the size a tile declares against the address space.
- The decoder's film grain tables have a fixed order, with the scaling table
  after the grain patterns and spare bytes after it. The x86 grain kernels
  load a few bytes around the entry they want, which reached outside the
  tables when they were allocated on their own.
- `EncodeOptions::with_exif` leaves an empty payload out. ravif 0.13.0, whose
  `Encoder::with_exif` it stands in for, hands any payload it is given to its
  container writer, an empty one too. The container writer here is not
  ravif's.
- The licence is `BSD-2-Clause AND BSD-3-Clause`. The still-picture encoder
  settings come from the ravif crate, whose `LICENSE-BSD-3-Clause` ships
  beside the BSD 2-Clause text.
- The minimum Rust version of the `avif-turbo` crate is 1.94 and its edition is
  2024.

## 0.1.0 (unreleased)

- The crate is renamed from `dav1fe` to `avif-turbo`; code uses `avif_turbo`.
- `read` opens an AVIF still without decoding it and returns a `Still`.
  `Still::write_rgba8` and `Still::write_rgba16` decode straight into the
  caller's buffer a few rows at a time, so the full-size planes never exist
  beside the RGBA. `Still::decode` gives the planes as before, and
  `Still::decode_rows` hands them out in bands (`CodedRows`, `PlaneRows`,
  `Samples`); an error its closure returns ends the decode and comes back.
- `Still::decode_pixel_rows` hands out the RGBA8 pixels of the shown picture a
  few rows at a time while it is decoded (`PixelRows`). They are the bytes of
  `Still::to_rgba8`. Alpha is held whole, a byte a pixel, and so are the
  pixels of a picture that is turned or mirrored from top to bottom.
  `DecodeOutput::PixelRows` is its memory estimate.
- `decode` no longer copies the AV1 data out of the file.
- The conversion to RGBA has NEON kernels for 4:2:0 and 4:2:2, and SSE4.1
  and AVX2 kernels on x86-64.
- The speeds are set anew and every file changes. Speeds 3 to 7 use the
  screened search, speeds 8 to 10 the direct one; speed 2 weighs every mode
  and transform, and speed 1 is the same as speed 2. Speed 3 divides
  blocks further than speed 4 (smaller transforms, and halves of 8x8 and
  16x16 blocks): files are 1% to 5% smaller at the same score.
- Every speed weights the quantizer with quantization matrices and fits it to
  the detail and the film grain in the picture, so that a quality number gives about the same
  SSIMULACRA 2 score as before in a smaller file. Alpha is not weighted.
- A mask has a finer quantizer than its picture at speeds 3 to 10, which
  bounds the error at the edges of a logo.
- The crate builds for `wasm32-unknown-unknown` and `wasm32-wasip1`. With
  `-C target-feature=+simd128` it has vector kernels there, those of the
  encoder and the decoder and its own for the conversion from and to RGBA.
  Without threads any number of them that is asked for is taken for one.
- `Still::with_threads`: decode on several threads. `Still::write_rgba8` and
  `Still::write_rgba16` decode the stills of a grid at the same time.
- Fixed: 10 and 12-bit pictures that use intra block copy with subsampled
  chroma decoded with wrong chroma on x86-64 CPUs without AVX2, and pictures
  of 16 columns or fewer that ask for super-resolution now decode as dav1d
  decodes them.

- `encode_planes`: encode planes of 8, 10 or 12 bits in 4:4:4, 4:2:2, 4:2:0
  or 4:0:0, with an optional alpha plane, a colour description and optional
  ICC, Exif and XMP data.
- `encode_rgba8_rows` and `encode_planes_rows`: encode a picture whose rows
  are asked for a few at a time, so that the caller need not hold all of
  it. The files are those of `encode_rgba8` and `encode_planes`.
- `RowEncoder`: encode a picture whose rows are handed over as they are made,
  any number at a time, for a source that calls out with its rows. It takes
  RGBA8, or RGB8 for a source without alpha, holds what `encode_rgba8_rows`
  holds and writes the file of `encode_rgba8`.
- `EncodeError::RowLength` and `EncodeError::RowCount`, which `RowEncoder`
  gives for rows that are not whole and for too many or too few of them.
- `DecodeError` gives the `Malformed`, `Unsupported` or `Av1Error` inside it
  as its `source`, and leaves it out of its own message.
- `AlphaOutput` can be matched without a wildcard, and its default is
  `Straight`.
- Fixed: `encode_rgba8` and `encode_rgba8_reread` counted the opaque rows above
  the first transparent pixel twice when they fitted the quantizer of a picture
  with several rows of tiles, so that some translucent pictures had another
  file than `encode_rgba8_rows` gives.
- `encode_rgba8_reread`: as `encode_rgba8_rows`, but the rows are asked for
  two or three times, and at speeds 4 to 10 only the planes of the tiles being
  coded are held. `encode_planes_reread` does the same for planes. `encode_rgba8`
  with borrowed or translucent pixels and `encode_planes` hold no more either,
  besides the pixels of the caller.
- The clean-up of colour under transparent pixels takes less time.
- RGBA8 is turned into planes by NEON code, and by SSE4.1 and AVX2 code on
  x86-64. The bytes written are the same.
- `Picture::color_planes` and `Picture::alpha_plane`: the decoded planes as
  the file stores them, with `Picture::transforms` listing the crop, turn
  and mirror to apply.
- `Picture::write_rgba16`: RGBA with 16-bit samples at the file's precision.
- `EncodeOptions::with_icc_profile` and `EncodeOptions::with_xmp`.
- `EncodeOptions::with_threads`: encode on several threads. The default is
  one, the caller's, where the encode used the current Rayon pool or the
  global one before. When asked for more on a thread of a Rayon pool, the
  encode uses that pool.
- `read` and `decode` take `DecodeLimits`, which bound the pixels, the width
  and the height, in place of a number of pixels. A `u64` still converts.
  `DecodeError::TooLarge` holds `limits` in place of `max_pixels`.
- `Still::decode_rows` returns the error type of its closure, which is any
  that is made from a `DecodeError`, as the functions that encode rows do.
  `Stop` and `DecodeError::Stopped` are removed.
- `Transform::Rotate` holds a `Rotation` in place of a number, and `Transform`
  may gain variants.
- `Av1Error::Decoder`, which nothing returned, is removed.
- `to_rgba8` and `to_rgba16` on `Still` and `Picture` return the pixels in a
  buffer of their own. `layout` on both gives the chroma layout.
- `Cicp::SRGB`, `Cicp::DISPLAY_P3`, `Cicp::BT2100_PQ` and `Cicp::BT2100_HLG`.
- `DecodeLimits::with_max_memory` bounds the memory of a decode, and
  `Still::memory_estimate` says how much one takes at most for each
  `DecodeOutput`, on the threads that are set. Both go by an estimate made
  from the headers. A decode over the limit is refused with
  `DecodeError::TooMuchMemory`. There is no such limit by default.
- An empty Exif payload is left out of the file, as an empty ICC profile and
  an empty XMP packet are. Files made with an empty Exif change: they had an
  Exif item with nothing but its four-byte offset. When a file is read, an
  empty ICC profile gives `None`, as Exif and XMP without a payload do.
- `Malformed`, `Unsupported` and `Av1Error` implement `std::error::Error`,
  `PlanarFormat` has getters, `SamplesMut` has `len` and `is_empty`, slices
  convert to `Samples`, and the small value types implement `Hash`.

The first version of the fork.

- `encode_rgba8` writes an AVIF still from RGBA8 pixels, with an alpha item
  when the picture is translucent and an optional Exif item.
- `decode` reads an AVIF still, including grids, crop, rotation and mirror,
  ICC profiles, Exif and XMP, and writes RGBA8 with straight or premultiplied
  alpha. It converts by the colour matrix the file names (identity, BT.709,
  FCC, BT.601, SMPTE 240M, YCgCo, BT.2020 non-constant luminance) and
  refuses, as `Unsupported::Matrix`, one that a per-pixel matrix cannot
  express.
