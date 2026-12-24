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
| `decode_av1_like_dav1d` | the same | a stream dav1d decodes and this decoder does not, or decodes to other samples |

`corpus/` and `artifacts/` are not tracked. The AV1 data of any small still is
a useful first input; frames over 2^20 pixels are refused to keep inputs fast.
An input that finds a bug becomes a regression test with the fix.

## The container

There is no target for AVIF files yet, because the `dav1fe` crate has no call
that reads one. When it has, two targets cover it:

- `decode_avif`: the whole file through the public decode call, with its
  default limits lowered to 2^20 pixels. It fails on a panic, a hang, a memory
  error, or an allocation beyond what the limits allow (`-malloc_limit_mb`).
  Its seeds are small files the crate's own encoder writes: opaque, with
  alpha, and a grid.
- `read_avif`: the container only, without decoding the AV1 data, so that the
  fuzzer spends its time on box sizes, item counts, extents and grid
  dimensions. It needs a call that stops after the container, such as one that
  reads the size and format. It also checks that every item the reader returns
  lies in the file and that the items are no longer than the file together.
