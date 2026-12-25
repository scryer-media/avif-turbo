# Fuzzing

The targets run with [cargo-fuzz](https://github.com/rust-fuzz/cargo-fuzz) on
the nightly compiler `rust-toolchain.toml` pins. Run the commands in this
directory, so that the pin applies:

```sh
cargo fuzz build
cargo fuzz run decode_av1 -- -max_total_time=60
```

| Target | Input | What fails |
|---|---|---|
| `decode_av1` | the AV1 data of an image item | a panic, a hang, or a memory error |
| `decode_avif` | a whole AVIF file, through the public decode call | a panic, a hang, a memory error, or an output that is not the declared size |
| `decode_av1_like_dav1d` | the AV1 data of an image item | a stream dav1d decodes and this decoder does not, or decodes to other samples |

`corpus/` and `artifacts/` are not tracked. The AV1 data of any small still is
a useful first input; frames over 2^20 pixels are refused to keep inputs fast.
An input that finds a bug becomes a regression test with the fix.

## Files

`decode_avif` refuses pictures over 2^16 pixels, so that it spends its time on
the container. Its first inputs are written by the crate's own encoder: opaque,
with alpha, with Exif, and a grid with a crop, a rotation and a mirror:

```sh
cargo run --bin avif_seeds -- corpus/decode_avif
cargo fuzz run decode_avif -- -max_total_time=60 -malloc_limit_mb=256
```

A target for the container alone, which would not spend time on AV1 data,
needs a public call that stops after the container.
