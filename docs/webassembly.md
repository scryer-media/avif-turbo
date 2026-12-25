# WebAssembly

What the vector kernels for WebAssembly are and what they save, measured on
2026-12-24.

## Building

The crate builds for `wasm32-unknown-unknown` and `wasm32-wasip1`. The kernels
are there when the target has `simd128`:

```sh
RUSTFLAGS="-C target-feature=+simd128" \
    cargo build --release --target wasm32-unknown-unknown
```

An engine without that feature does not load such a module. A program that has
to run on one ships a second module, built without the flag. Both write the
same files and pictures.

## What has a kernel

| | |
| --- | --- |
| Decoder, 8 to 12 bits | CDEF and its direction search, the loop filter, the Wiener filter |
| Decoder, 8 bits | self-guided restoration over boxes of 5, and of 5 and 3 |
| Encoder | SATD, the forward and inverse transforms, the quantizers, the dequantizer with a matrix, 8-bit intra prediction |
| RGBA | the conversion of rows from and to planes |

The rest is the portable code, of which the compiler makes some vectors
itself. It does so well for the plain dequantizer and for self-guided
restoration over boxes of 3, which therefore have no kernel. The transforms
and the intra prediction of the decoder have none yet.

## Timings

Milliseconds for one picture on one thread, the median of five runs that took
turns, in wasmtime 47.0.3 on an Apple M-series Mac that was doing other work;
the ratios are more reliable than the times. "Portable" is built without
`simd128`. "Compiler" is the portable code built with it, so that the compiler
alone uses vectors. "Native" is AArch64 with its NEON code.

The pictures are a poster of 2000x3000 and a backdrop of 3840x2160 from TMDB,
which are not in this repository.

Decoding to RGBA8, from 8-bit 4:2:0 files of about 0.34 to 1.1 MB:

| File | Portable | Compiler | Kernels | Native |
| --- | --: | --: | --: | --: |
| poster, by libaom | 254 | 236 | 107 | 42 |
| backdrop, by libaom | 416 | 388 | 188 | 87 |
| poster, by `avif-turbo` | 204 | 182 | 98 | 41 |
| backdrop, by `avif-turbo` | 355 | 346 | 179 | 81 |

The files by libaom use loop restoration, those by `avif-turbo` do not.

Encoding RGBA8 at quality 80:

| Picture | Portable | Compiler | Kernels | Native |
| --- | --: | --: | --: | --: |
| poster, speed 4 | 4071 | 3603 | 1656 | 784 |
| poster, speed 7 | 2262 | 2042 | 743 | 346 |
| poster, speed 10 | 1098 | 1026 | 271 | 110 |
| backdrop, speed 4 | 8420 | 7699 | 2794 | 1451 |
| backdrop, speed 7 | 3305 | 2967 | 1331 | 574 |
| backdrop, speed 10 | 1777 | 1671 | 485 | 196 |

All four write the same bytes.

## Memory

The kernels do not change what is held, and it is what a native build holds.
Beside the input, and for a decode with the RGBA it returns, the most held at
once was 25 MB to decode the poster, 35 MB for the backdrop, 4.5 MB to encode
the poster and 10 MB for the backdrop. With the input the memory of the module
grew to 27, 37, 31 and 45 MB.
