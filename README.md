# avif-turbo

[![ci](https://github.com/scryer-media/avif-turbo/actions/workflows/ci.yml/badge.svg)](https://github.com/scryer-media/avif-turbo/actions/workflows/ci.yml)

AVIF still pictures for Rust: encode and decode, with no C in the build.

- Encodes 8-bit RGBA, and planes of 8, 10 or 12 bits in 4:4:4, 4:2:2, 4:2:0
  or luma only, with or without alpha.
- Decodes AVIF stills and grids of them to RGBA of 8 or 16 bits, or to the
  planes as they are stored.
- Reads and writes the colour description (CICP), ICC profiles, Exif and XMP.
- Takes or hands out a picture a few rows at a time, for little memory.

It is for stills only. An image sequence (animated AVIF) is read for its
primary still. A sequence without one, and a layered or progressive picture,
are refused with an error that says so.

## Use

```toml
[dependencies]
avif-turbo = "0.1"
```

The build needs Rust 1.94 or newer, NASM 2.14 or newer on x86-64, and clang
on ARM64, for the assembly. There are no feature flags.

Encode:

```rust
use avif_turbo::{EncodeOptions, encode_rgba8};

// 64x48 pixels of RGBA, row by row.
let pixels = [200, 40, 40, 255].repeat(64 * 48);
let options = EncodeOptions::new(6, 85); // speed 1 to 10, quality 1 to 100
let file: Vec<u8> = encode_rgba8(pixels, 64, 48, &options)?;
# Ok::<(), avif_turbo::EncodeError>(())
```

Decode:

```rust
use avif_turbo::{AlphaOutput, DecodeLimits, read};

# let file = avif_turbo::encode_rgba8(&[9; 64 * 48 * 4], 64, 48, &avif_turbo::EncodeOptions::new(9, 80))?;
let still = read(&file, DecodeLimits::default())?;
println!("{}x{}, {} bits", still.width(), still.height(), still.bit_depth());
let rgba: Vec<u8> = still.to_rgba8(AlphaOutput::Straight)?;
# assert_eq!(rgba.len(), 64 * 48 * 4);
# Ok::<(), Box<dyn std::error::Error>>(())
```

`read` looks at the container and the AV1 headers and decodes nothing, so the
size, the colour description and the metadata are there before any of that work
is done.

## Which function to use

All functions for one kind of input write the same file for the same picture
and options. They differ in how much of the picture is in memory at once.

| To encode | Function |
| --- | --- |
| an RGBA8 buffer | `encode_rgba8`; give it the `Vec` if you can, and it converts the picture inside it |
| RGBA8 rows you can make once | `encode_rgba8_rows` |
| RGBA8 or RGB8 rows that a decoder or a resize hands you | `RowEncoder` |
| RGBA8 rows you can make again, as from a resize | `encode_rgba8_reread`, which takes the least memory |
| YUV planes in memory | `encode_planes` |
| rows of planes you can make once | `encode_planes_rows` |
| rows of planes you can make again | `encode_planes_reread`, which takes the least memory |

| To decode | Function |
| --- | --- |
| to a new RGBA buffer | `Still::to_rgba8`, `Still::to_rgba16` |
| into your own buffer | `Still::write_rgba8`, `Still::write_rgba16` |
| a few rows of RGBA8 at a time | `Still::decode_pixel_rows` |
| a few rows of planes at a time | `Still::decode_rows` |
| to planes that stay in memory | `decode` or `Still::decode`, then `Picture::color_planes` and `Picture::alpha_plane` |

The crate documentation has the memory each way to encode takes.

## Speed and quality

Speed runs from 1, the slowest with the smallest files, to 10. Speeds 1 and 2
weigh every mode in full, and for a colour picture every angle of it, and
count the texture a block loses. Speed 1 also weighs every level, predicts
luma by filters, divides blocks in every shape and restores the picture after
its filters; speeds 3 to 7 rank the modes and try the best few; speeds 8 to
10 decide from the source.
Quality runs from 1 to 100, the best.

A colour picture is coded for how it looks. `EncodeOptions::with_tune` with
`Tune::Psnr` codes it for the least squared error instead, at any speed: the
file is smaller at the same PSNR and larger at the same SSIMULACRA 2 score.

## Threads

Encoding and decoding use one thread, the caller's, unless
`EncodeOptions::with_threads` or `Still::with_threads` asks for more. The
number of threads never changes a file or a picture. On WebAssembly without
threads the number is always one, whatever is asked for.

## Untrusted files

A file can declare any size. `DecodeLimits` bounds the pixels, the width and the
height, and a larger picture is refused before memory is taken for it. The
default allows 100 million pixels. The number of items and boxes, and every
offset and length, are checked against fixed limits and the bytes that are
there. A damaged file gives a `DecodeError`.
`DecodeLimits::with_max_memory` also bounds the memory of a decode, by an
estimate made from the headers before anything is decoded.
`Still::memory_estimate` gives that estimate for each form of output.

See [SECURITY.md](SECURITY.md) for how to report a vulnerability.

## Processors

The portable Rust code is complete on its own. On AArch64 there are NEON
kernels, and on x86-64 kernels from SSE2 to AVX2, and AVX-512 where the
processor has it. They are chosen at run time and give the same files and
pictures as the portable code.

On WebAssembly the crate builds for `wasm32-unknown-unknown` and
`wasm32-wasip1`. A module cannot ask what its engine supports, so its vector
kernels are chosen when it is built:

```sh
RUSTFLAGS="-C target-feature=+simd128" \
    cargo build --release --target wasm32-unknown-unknown
```

Without the flag the portable code is built. Files and pictures are the same
either way. [docs/webassembly.md](docs/webassembly.md) has timings.

## Benchmarks

Against [libaom](https://aomedia.googlesource.com/aom) 3.15.3 in its all-intra
mode with `tune=iq`, its setting for stills, and with its quality matched to
each `avif-turbo` file on SSIMULACRA 2. One thread, 8 pictures a set. CPU time and
file size are summed over the set, and peak memory is the largest.

| Pictures | avif-turbo | libaom | CPU s, avif-turbo | CPU s, libaom | Peak MB, avif-turbo | Peak MB, libaom | kB, avif-turbo | kB, libaom |
| --- | --- | --- | --: | --: | --: | --: | --: | --: |
| posters, 250 wide | speed 4, quality 85 | cpu-used 4 | 0.204 | 1.455 | 5.5 | 15.3 | 113.3 | 107.1 |
| thumbnails, 70 wide | speed 4, quality 85 | cpu-used 4 | 0.025 | 0.172 | 4.8 | 9.4 | 15.67 | 15.38 |
| backgrounds, 1280 wide | speed 7, quality 80 | cpu-used 6 | 0.456 | 1.454 | 8.6 | 46.8 | 539.5 | 510.4 |
| backdrops, 3840x2160 | speed 7, quality 80 | cpu-used 6 | 3.186 | 8.314 | 41.5 | 242.3 | 3702 | 3634 |
| posters, 2000x3000 | speed 4, quality 85 | cpu-used 4 | 4.855 | 38.82 | 30.5 | 313.5 | 3250 | 3099 |
| posters, 2000x3000 | speed 6, quality 85 | cpu-used 6 | 2.453 | 5.014 | 29.7 | 180.3 | 3304 | 3305 |
| backdrops, 3840x2160 | speed 10, quality 80 | cpu-used 9 | 0.959 | 1.219 | 41.8 | 241.0 | 3964 | 4085 |

`avif-turbo` takes less CPU time and memory in every row. At speeds 4 and 7
libaom's files are 2% to 5% smaller; at speed 6 the two are the same size, and
at speed 10 those of `avif-turbo` are 3% smaller.

Decoding to RGBA8, one thread, against
[dav1d](https://code.videolan.org/videolan/dav1d), the C library with its
assembly:

| Pictures | CPU s, avif-turbo | CPU s, dav1d | Peak MB, avif-turbo | Peak MB, dav1d |
| --- | --: | --: | --: | --: |
| posters, 2000x3000 | 0.287 | 0.317 | 29.9 | 51.7 |
| backdrops, 3840x2160 | 0.441 | 0.476 | 39.9 | 68.6 |

The machine, an Apple M-series Mac, was doing other work at the time, so the
ratios are more reliable than the seconds. Eight pictures are a small sample.
[docs/benchmarks.md](docs/benchmarks.md) has the method, the commands and the
comparison with libaom's default tuning.

## Where the code comes from

`avif-turbo` is a hard fork of two projects:

- **[rav1e](https://github.com/xiph/rav1e)**, the AV1 encoder (BSD 2-Clause),
  taken at `d37e52a0`, in [`src/av1/enc/`](src/av1/enc).
- **[rav1d](https://github.com/memorysafety/rav1d)**, the Rust port of the
  dav1d AV1 decoder (BSD 2-Clause), taken at `570ea3be`, in
  [`src/av1/dec/`](src/av1/dec).

Both are video codecs. An AVIF still is a single AV1 intra frame, and needs
none of what a codec carries for the frames in between: motion search and
compensation, reference frames, rate control, lookahead, frame threading.
`avif-turbo` removes all of it, along with the command-line tools and C
interfaces, and tunes what is left for still pictures. It is not rebased onto
either project. Both histories are kept.

The still-picture encoder settings started from those of
[ravif](https://github.com/kornelski/cavif-rs) 0.13.0. The
[changelog](CHANGELOG.md) records how the code differs from the projects it was
taken from.

## Licence

`BSD-2-Clause AND BSD-3-Clause AND BSD-3-Clause-Clear`.

- Nearly all of the code is under the [BSD 2-Clause licence](LICENSE), as
  rav1e, rav1d and dav1d are.
- The still-picture encoder settings and the clean-up of colour under
  transparent pixels come from ravif by Kornel, under the
  [BSD 3-Clause licence](LICENSE-BSD-3-Clause). Each file that holds such code
  says so in its header.
- Encoder decisions tuned for how a picture looks come from
  [SVT-AV1-HDR](https://github.com/juliobbv-p/svt-av1-hdr), under the
  [BSD 3-Clause Clear licence](LICENSE-BSD-3-Clause-Clear). Each file that
  holds such code says so in its header.

To use the crate you comply with all three: keep the copyright notices, and do
not use the authors' names to endorse a product. None of it is copyleft. The
Alliance for Open Media's patent licence for AV1 is in [PATENTS](PATENTS).

[CONTRIBUTORS.md](CONTRIBUTORS.md) names the people whose work this is.
