# Changelog

## Fork

How this crate differs from the two projects it was taken from:
[rav1e](https://github.com/xiph/rav1e) at `d37e52a0` (0.8.1, plus the
changes that lower its memory use on still pictures), under `src/av1/enc/`, and
[rav1d](https://github.com/memorysafety/rav1d) at `570ea3be` (1.1.1), under
`src/av1/dec/`.

- The crate is named `avif-turbo` and its library `avif_turbo`.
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
  partition search, rav1e's whole-frame CDEF strength search and loop
  restoration are removed from the encoder, with their settings; the decoder
  keeps both filters.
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
- The decoder can be given the width and height a frame must have, and
  refuses any other at the frame header, before memory is taken for the
  picture. It also refuses a frame size larger than its sequence header
  allows, as dav1d does.
- The decoder's film grain tables have a fixed order, with the scaling table
  after the grain patterns and spare bytes after it. The x86 grain kernels
  load a few bytes around the entry they want, which reached outside the
  tables when they were allocated on their own.
- `EncodeOptions::with_exif` leaves an empty payload out. ravif 0.13.0, whose
  `Encoder::with_exif` it stands in for, hands any payload it is given to its
  container writer, an empty one too. The container writer here is not
  ravif's.
- The licence is `BSD-2-Clause AND BSD-3-Clause AND BSD-3-Clause-Clear`. The
  still-picture encoder settings come from the ravif crate, whose
  `LICENSE-BSD-3-Clause` ships beside the BSD 2-Clause text, and encoder
  decisions tuned for how a picture looks come from SVT-AV1-HDR at
  `22f52ae62`, whose `LICENSE-BSD-3-Clause-Clear` ships there too.
- The minimum Rust version of the `avif-turbo` crate is 1.94 and its edition is
  2024.
- The encoder can write filter intra prediction, which rav1e does not have:
  the five recursive filters of luma, in blocks of up to 32x32. The tables,
  the syntax and the order of the search are from scryer-rav1e at `45c14b07`,
  a later commit of rav1e's line. `PredictionSpeedSettings::filter_intra`
  turns it on; no preset of rav1e's does.
- The encoder's full search can choose each level by what it costs and what
  it saves. `TransformSpeedSettings::level_choice` is the weight of a bit;
  zero, the default, only rounds the levels.
- The texture term of the distortion, noise normalisation, the deblocking
  sharpness and the chroma quantizer offsets are derived from
  SVT-AV1-HDR at `22f52ae62`, the first two and the form of the last by way
  of scryer-rav1e at `45c14b07`. They are in `src/av1/enc/svt/`, under
  BSD-3-Clause-Clear. The deblocking filter and its level search take a
  sharpness.
- The encoder can give each superblock a quantizer of its own, which rav1e
  does not write. `SpeedSettings::variance_boost` makes it finer where luma
  varies little, as SVT-AV1-HDR at `22f52ae62` does for still pictures; here
  the boost starts from a coarser quantizer, so the mean stays where the
  quality put it, and a block is still weighed by its activity.
  `TransformSpeedSettings::sharp_levels` and `SpeedSettings::still_lambda`
  are derived from it too, and no speed uses them.
- The encoder can choose the strengths of CDEF by the error each leaves
  (`SpeedSettings::cdef_search`), divide blocks of 16x16 to 64x64 in the six
  shapes of AV1 that rav1e leaves out (`PartitionSpeedSettings::extended`),
  and give each transform block of a block its own transform type
  (`TransformSpeedSettings::tx_type_per_block`). The searches are derived
  from SVT-AV1-HDR at `22f52ae62`, and the contexts of the partition shapes
  are from scryer-rav1e at `45c14b07`. A picture whose CDEF is searched is
  held whole while it is encoded, not a row of tiles at a time.
- Where the extended partitions are on, a block the search leaves without
  coefficients is written with the transform size the search weighed it at.
  rav1e chooses a size again, and a long block predicted whole can be far
  from what was weighed.
- The encoder's full search can leave out what libaom leaves out at its
  slowest setting for still pictures. Directional modes go by a model of the
  gradients of the source (`PredictionSpeedSettings::prune_modes_by_gradient`),
  modes and filters that predict far worse than others go before they are
  transformed (`prune_modes_by_model`), the smaller transforms are searched
  with the types that go with the prediction
  (`TransformSpeedSettings::reduced_intra_types`), square blocks with two
  transform sizes (`fewer_square_sizes`), a transform size is given up once
  its blocks cost too much (`bound_tx_blocks`), and the levels of a transform
  block whose prediction is far off are only rounded (`plain_levels_far_off`).
  The rules, the model and the tables are ported from libaom at `ff56526e`.
  Speeds 1 and 2 use them for colour, and like libaom have no blocks below 8x8 in a
  picture whose sides are both 2160 samples or more.
- The search for a transform type for each transform block predicts it once,
  keeps the levels and samples of the best type instead of coding it again,
  and takes over the rate that the choice of levels works out. The texture of
  the source is worked out once for a block. None of this changes the bytes
  written.
- The full search can weigh every luma mode at every angle, by what luma
  costs, and then every chroma mode at every angle with the luma it chose
  (`PredictionSpeedSettings::wide_mode_search`). rav1e weighs up to seven luma
  modes, chroma only with the mode of luma or DC prediction, and the angles of
  the best pair. The order and what is left out are ported from libaom at
  `ff56526e`. Speeds 1 and 2 use it for colour. Each angle
  of luma can have the transform that goes with its own prediction
  (`PredictionSpeedSettings::angle_transforms`), which they use too.
- The encoder can count a bit against the squared error as libaom does in a key
  frame that it tunes for that error (`SpeedSettings::key_frame_lambda`),
  between modes and between levels. This is ported from libaom at `ff56526e`.
  Speeds 1 and 2 use it for colour, with a coarser quantizer for each quality number
  to make up for the larger files it gives at the same quantizer. Where a
  picture is coded for how it looks, a bit counts one and a half times that
  between modes, which is fitted here, and as in libaom between levels.
- The full search can weigh how much of its luma a chroma plane is predicted
  from by what coding it costs (`PredictionSpeedSettings::cfl_by_cost`), where
  rav1e takes what leaves the least error in the prediction. This is ported
  from libaom at `ff56526e`. Speeds 1 and 2 use it for colour.
- The encoder can give the DC and the AC of every plane one quantizer index
  (`EncoderConfig::one_quantizer_index`). `Tune::Psnr` has every speed use
  this and code colour for the least squared error, without what is done for
  looks: the texture term, the quantizer matrices, the quantizers that differ
  between planes and between superblocks, and the fit of the quantizer to the
  picture.
- The encoder has loop restoration again, off unless
  `SpeedSettings::loop_restoration` asks for it. The filters and the syntax
  are those of rav1e at `d37e52a0`, in portable Rust only. The search is new:
  it is ported from libaom at `ff56526e2` and runs once the whole frame is
  deblocked and through CDEF, not block by block. Each unit has no filter, a
  Wiener filter solved from its samples, which rav1e could write but never
  chose, or a self-guided one, by the error each leaves and the bits it takes.
  Units of 64, 128 and 256 samples are tried. The error of each step of the
  solver follows from the statistics of the unit, where libaom filters it
  again.
- The encoder's full search can rank choices before it weighs them, by rules
  written for this crate. Chroma modes are ranked by what their prediction
  leaves of the source and by their bits, and only the best few are coded
  (`PredictionSpeedSettings::rank_chroma_modes`). The unit size of loop
  restoration is chosen from the statistics of the units, and only units of
  that size are filtered (`SpeedSettings::restoration_by_stats`). Speeds 1 and
  2 rank chroma so for colour, and speed 1 restores.
- The encoder's full search can stop earlier when it divides a block. Each part
  is searched with what is left of the best partition so far, and given up once
  it costs more (`PartitionSpeedSettings::bounded_blocks`). The quarters are
  weighed before the other shapes, which are left out where the costs so far
  speak against them (`PartitionSpeedSettings::prune_by_costs`), by the rules
  and the two models of libaom at `ff56526e`. Speeds 1 and 2 use both for
  colour.

## 0.1.2 (unreleased)

Writing:

- Speed 1 does much more for a colour picture. It weighs every level by what
  it costs and what it saves, in every mode it tries, and predicts luma by
  AV1's recursive filters too. It searches every angle of every luma mode, and
  a chroma mode that need not be that of luma. It counts the texture a block
  loses or gains, raises a level where a block comes out too smooth, sharpens
  the deblocking filter at fine quantizers, and sets the chroma quantizers for
  still pictures. It divides blocks in all ten shapes of AV1, gives each
  transform block its own transform type, chooses the strengths of CDEF by the
  error they leave, and gives the superblocks whose luma varies little a finer
  quantizer. After CDEF it restores the picture with Wiener and self-guided
  filters, chosen for each part of it. Its files change and it takes longer:
  on 48 pictures of 0.4 to 8.3 megapixels they are 7.7% smaller at equal
  SSIMULACRA 2, for 2.3 times the processor time. Against libaom 3.15.3 at
  `cpu-used` 0 with its `iq` tune they are the same size at equal
  SSIMULACRA 2 and 6.2% smaller at equal PSNR, in 24% less processor time
  and with 84 MB at the peak on average where libaom takes 245. The picture
  is held whole while it is encoded.
- Speed 2 is a faster speed 1 and no longer the old search. For a colour
  picture it leaves out what libaom leaves out, weighs a bit as libaom does,
  searches every angle of every luma and chroma mode, gives each transform
  block its own transform type and counts the texture a block loses, as
  speed 1 does. It does not choose levels by cost, predict by filters,
  divide blocks in the six further shapes, search CDEF or restore. On the
  same pictures its files are 4.6% smaller at equal SSIMULACRA 2 in a third
  less processor time, with the same memory, and 3.3% larger than those of
  speed 1 in 29% of its time.
- Every speed sets the chroma quantizers of a colour picture for stills, and
  speeds 1 to 5 give the superblocks whose luma varies little a finer
  quantizer. Neither takes time. Files are 2.3% smaller at equal
  SSIMULACRA 2 at speed 4 and 1% smaller at speeds 6 and 9. The quantizer of
  a quality number is moved at speeds 1 to 5 so that the number stands for
  the score it stood for; files at a quality number are up to 7% smaller
  on average at speeds 2 to 10.
- `EncodeOptions::with_tune` chooses what a colour picture is coded for.
  `Tune::Perception`, the default, is how it looks. `Tune::Psnr` is the least
  squared error, at any speed: against the default the files are 3% to 8%
  smaller at equal PSNR and 10% to 14% larger at equal SSIMULACRA 2. At speed
  1, against libaom at `cpu-used` 0 with its `psnr` tune, they are 0.5%
  smaller at equal PSNR in 42% less processor time. Alpha is coded the same
  for either.

Testing:

- The test that holds the rows of every conformance stream to its picture is
  eight tests that run side by side. As one it set how long a test run took.
- `cargo xtask ci` has `test-scalar-encoder` and `test-scalar-portable`, the
  halves of `test-scalar`, and CI runs each in a job of its own.
- CI runs the tests on an Intel Mac for `main` and for a run started by hand,
  not for a pull request.

Releasing:

- A release is one run of the `release` workflow, started from the Actions
  tab on `main` by the release owner; the jobs are skipped for any other
  account. It takes its version from `Cargo.toml`, is refused when that is
  below the newest version on crates.io, waits for the reviewer of the
  `crates-io` environment, and creates the tag itself. A pushed tag starts
  nothing.
- `cargo xtask release` only checks, with `--dry-run`. It does not tag, push
  or publish.

## 0.1.1

Reading:

- A frame whose size is not the one the file declares for its item is
  refused as `Malformed::ImageSize` at its frame header, before memory is
  taken for it. Before, it was refused after it was decoded, and a frame of
  the same area and another shape could take memory beyond the limits on
  width and height.
- The sequence header of an item whose data is in several extents is read
  without joining the item. It is read from the first 512 bytes of its
  payload.
- Items of a grid that have the same data, size and bit depths are one coded
  image: it is inspected and decoded once. The data of a grid's distinct
  images together may not be longer than the file; one that is longer is
  refused as `Malformed::ItemData`.
- With `DecodeLimits::with_max_memory`, an item in several extents that is
  larger than the limit is refused as `DecodeError::TooMuchMemory` before it
  is copied.
- `Still::decode_rows` and `Still::decode_pixel_rows` no longer join the
  data of every still of a grid row before choosing how to decode the row.
  Stills side by side are decoded in turns only when the copies of their
  data together are at most 16 MiB.
- Each auxiliary item is classified once, however many references name it,
  and its type is compared over the length of the alpha types only.

Writing:

- The sizes of a file are added up with checks before memory is reserved for
  it. Metadata that cannot fit is refused as `EncodeError::TooLarge`, and
  memory that cannot be had is `EncodeError::OutOfMemory`, which is new.
  Before, very large metadata could panic on 32-bit targets.

Tools:

- `avif-bench` makes its temporary files readable by their owner only.

## 0.1.0

The first release.

Reading:

- `read` opens an AVIF still without decoding it and returns a `Still`;
  `decode` reads and decodes in one call. Both read grids, crop, rotation and
  mirror, ICC profiles, Exif and XMP, in 8, 10 and 12 bits and in 4:4:4,
  4:2:2, 4:2:0 and monochrome. An image sequence gives its primary still. A
  file that needs frames predicted from other frames is refused with an
  error that says so.
- `Still::write_rgba8` and `Still::write_rgba16` decode straight into the
  caller's buffer a few rows at a time, with straight or premultiplied alpha
  (`AlphaOutput`), so the full-size planes never exist beside the RGBA.
  `Still::to_rgba8` and `Still::to_rgba16` return the pixels in a buffer of
  their own.
- `Still::decode_pixel_rows` hands out the RGBA8 pixels of the shown picture
  a few rows at a time while it is decoded (`PixelRows`).
- `Still::decode` gives the planes as the file stores them (`Picture`,
  `Picture::color_planes`, `Picture::alpha_plane`), with
  `Picture::transforms` listing the crop, turn and mirror to apply.
  `Still::decode_rows` hands the planes out in bands (`CodedRows`,
  `PlaneRows`, `Samples`); an error its closure returns ends the decode and
  comes back.
- Colour is converted by the matrix the file names (identity, BT.709, FCC,
  BT.601, SMPTE 240M, YCgCo, BT.2020 non-constant luminance). One that a
  per-pixel matrix cannot express is refused as `Unsupported::Matrix`.
- `DecodeLimits` bounds the pixels, the width and the height of a picture,
  and `DecodeLimits::with_max_memory` the memory of a decode.
  `Still::memory_estimate` says how much a decode takes at most for each
  `DecodeOutput`, from the headers alone. A decode over the limit is refused
  with `DecodeError::TooMuchMemory`.
- `Still::with_threads` decodes on several threads. The default is one.

Writing:

- `encode_rgba8` writes an AVIF still from RGBA8 pixels, with an alpha item
  when the picture is translucent. `encode_planes` takes planes of 8, 10 or
  12 bits in 4:4:4, 4:2:2, 4:2:0 or 4:0:0, with an optional alpha plane and a
  colour description (`PlanarImage`, `PlanarFormat`, `Cicp`).
- `encode_rgba8_rows` and `encode_planes_rows` ask for the rows of a picture
  a few at a time, so that the caller need not hold all of it.
  `encode_rgba8_reread` and `encode_planes_reread` ask for them two or three
  times and at speeds 4 to 10 hold only the planes of the tiles being coded.
  `RowEncoder` takes RGBA8 or RGB8 rows as its caller makes them, any number
  at a time. All of them write the file that `encode_rgba8` or
  `encode_planes` writes.
- Speeds run from 1, the smallest files, to 10, the fastest. Every speed
  weights the quantizer with quantization matrices and fits it to the detail
  and the film grain in the picture. A mask has a finer quantizer than its
  picture at speeds 3 to 10, which bounds the error at the edges of a logo.
- `EncodeOptions::with_icc_profile`, `with_exif` and `with_xmp` add
  metadata; an empty payload is left out of the file.
  `EncodeOptions::with_threads` encodes on several threads. The default is
  one.
- Colour under fully transparent pixels is cleaned up before it is coded.

Both:

- NEON kernels on AArch64, SSE4.1 and AVX2 kernels on x86-64, chosen when
  the program runs, in the codec and in the conversion from and to RGBA. The
  portable code gives the same bytes and samples. `uses_assembly` says
  whether a build has kernels.
- The crate builds for `wasm32-unknown-unknown` and `wasm32-wasip1`, with
  `simd128` kernels when built with `-C target-feature=+simd128`. Without
  threads any number of them that is asked for is taken for one.
- Errors are `DecodeError` and `EncodeError`. A `DecodeError` gives the
  `Malformed`, `Unsupported` or `Av1Error` inside it as its `source`.
- The minimum Rust version is 1.94.
