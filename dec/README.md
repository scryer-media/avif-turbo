# The decoder of dav1fe

This directory holds the crate `rav1d`: the part of [rav1d], a Rust port of
[dav1d], that decodes AV1 still images. The `dav1fe` crate calls it; it is not
published.

It decodes key frames and intra-only frames of 8, 10 and 12 bits per sample, in
4:0:0, 4:2:0, 4:2:2 and 4:4:4, with every tool such frames can use: palettes,
intra block copy, filter intra, chroma from luma, segmentation, quantizer
matrices, the deblocking, CDEF and restoration filters, super-resolution and
film grain. A frame that is predicted from another one gives
`Rav1dError::NeedsReference`.

A stream with several operating points is decoded at the first one, and each
frame it shows is returned in the order of the stream.

## Use

`src/rust_api.rs` is the whole API: give a `Decoder` the OBUs of an image with
`send_data` and take the `Picture` with `get_picture`. `Settings` holds the
number of threads, the switch for film grain and the largest frame to accept.
The threads decode the tiles of a frame; an image with one tile uses one
thread.

## Build

`cargo build` is enough on aarch64. On x86-64 the assembly needs [NASM]. Other
targets build without assembly.

| Feature       | Default | Effect                          |
| ------------- | ------- | ------------------------------- |
| `asm`         | on      | assembly for x86-64 and aarch64 |
| `bitdepth_8`  | on      | 8 bits per sample               |
| `bitdepth_16` | on      | 10 and 12 bits per sample       |

## Test

`cargo test -p rav1d` decodes the intra frames of dav1d's conformance streams
in `tests/dav1d-test-data` and compares the samples with those of dav1d 1.5.3.

## Licence

BSD 2-Clause, as rav1d and dav1d. See `COPYING`.

[dav1d]: https://code.videolan.org/videolan/dav1d
[NASM]: https://nasm.us/
[rav1d]: https://github.com/memorysafety/rav1d
