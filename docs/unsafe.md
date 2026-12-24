# Unsafe code

What kinds of `unsafe` code there are, where, how many, and what checks each.

## How many

Counted in the source text of `src/`, comments left out, tests and the code of
every architecture included. "Blocks" are `unsafe {`, "functions" are
`unsafe fn` and `unsafe extern "C" fn` with a name, and "impls" are
`unsafe impl`. Macros count once, however often they are used.

| Where | Blocks | Functions | Impls |
| --- | --: | --: | --: |
| Encoder, x86-64 kernels (`enc/asm/x86`, `enc/deblock/x86.rs`) | 44 | 205 | 0 |
| Encoder, AArch64 kernels (`enc/asm/aarch64`, `enc/deblock/neon.rs`) | 33 | 129 | 0 |
| Encoder, WebAssembly kernels (`enc/asm/wasm32`) | 12 | 55 | 0 |
| Encoder, shared by the kernels (`enc/asm/shared`) | 12 | 1 | 0 |
| Encoder, the rest | 72 | 32 | 6 |
| Decoder, WebAssembly kernels (`simd128.rs`, `dec/wasm.rs`) | 22 | 7 | 1 |
| Decoder, the rest | 165 | 89 | 15 |
| Container, colour conversion and the public interface | 26 | 1 | 0 |
| **All** | **386** | **519** | **22** |

The folders are those in `src/av1/`. `src/container*`, `src/lib.rs` and
`src/plane.rs` have none. In the decoder the modules that read a stream's
headers and apply filters to a picture (`obu`, `cdf`, `levels`, `itx_1d`,
`cdef_apply`, `lr_apply`, `fg_apply`, `asm_borrows`, `data`, `memory`) refuse
`unsafe` code by a lint.

## What kinds, and what checks each

**Calls into assembly.** The encoder's go through tables in `enc/asm/x86` and
`enc/asm/aarch64`, the decoder's through `wrap_fn_ptr!` (`dec/wrap_fn_ptr.rs`)
and three `extern` blocks in `dec/msac.rs`. The compiler checks neither the
signature nor what the assembly reads and writes.

- Tests give each kernel and the portable code the same input and compare.
- The reference streams are decoded with the assembly and compared with
  dav1d; the encoder's files are compared with recorded ones.
- `cargo xtask ci test-levels` repeats that at each CPU level.
- With debug assertions the decoder checks the size and the borrow of every
  buffer before the assembly gets it.
- The encoder's `abi` tests check that kernels keep the registers they must.

**Vector kernels in Rust.** Intrinsics in `enc/asm`, `enc/deblock`, the
`simd128.rs` files of the decoder and the two `convert.rs` files. A kernel may
run only on a CPU that has its features, and loads and stores through
pointers.

- The same comparisons with the portable code, at each CPU level.
- AddressSanitizer sees every load and store.

**Views of planes by raw pointer.** `PlaneRegion`, `PlaneRegionMut` and their
row iterators (`enc/tiling/plane_region.rs`), `TileBlocks`
(`enc/tiling/tile_blocks.rs`) and the tiles of a frame (`enc/tiling/tiler.rs`),
which several threads write to at a time.

- Making a view checks its rectangle against the storage, and a row against
  the view, in every build.
- Tests give each constructor a rectangle that does not fit.
- Miri and AddressSanitizer.

**Shared buffers of the decoder.** `DisjointMut` (`dec/disjoint_mut.rs`) hands
out mutable parts of one buffer to several threads. That the parts do not
overlap is up to the caller.

- With debug assertions every borrow is recorded and compared with the others.
  The tests are built that way, those on damaged files and on several threads
  included.
- Miri runs the tests of the type.

**Buffers that are not filled yet.** `MaybeUninit` and `Aligned::uninit_array`
in the encoder: 34 calls of `assume_init`, `slice_assume_init` and `set_len`
outside the kernels, for coefficients, predictions and the log of CDF changes.

- Miri, for the paths a small picture takes. AddressSanitizer does not see a
  read of memory that was not written.

**Numbers taken as enums.** Five `transmute` calls make a `TxSize` or a
`TxType` from an index, all in tests (`enc/transform/mod.rs`, `enc/context`).
One more makes non-zero numbers of a checked table (`enc/quantize/tables.rs`).

- The table is made by the compiler, which refuses a value that is not valid.

**Indexing without a check.** 17 `get_unchecked` calls, in the encoder's
`ec.rs`, `util/kmeans.rs`, `context/coeff_rate.rs` and `asm/shared`, and the
decoder's `intra_edge.rs`.

- The standard library checks them in a build with debug assertions, which is
  how the tests run; so do Miri and AddressSanitizer.

**`Send` and `Sync`.** 14 impls: `DisjointMut`, the decoder's picture buffers
and symbol decoder, and in the encoder the views above, `CodedPlanes` and
`Unit`.

- Tests compare the result on several threads with that on one, and Miri
  runs one of them, a small picture on two threads, to look for data races.

## The lanes

| Command | What runs | What it does not see |
| --- | --- | --- |
| `cargo xtask ci miri` | tests of the sequence header, the entropy coder, the tiles, the allocations and `DisjointMut`, and a small picture through the encoder and the decoder, on one thread and on two | assembly and vector kernels; a picture of several tiles; leaks in the test on threads |
| `cargo xtask ci asan` | all tests but those that count allocations, once with portable code only and once with the kernels | what assembly reads and writes |
| `cargo xtask ci fuzz` | builds the fuzz targets, which run with AddressSanitizer | |

They use the nightly compiler that `fuzz/rust-toolchain.toml` names.

Miri's model of borrows is Stacked Borrows, except for `test_tile_write`, which
writes to several tiles of a frame. The planes of a tile are made from a borrow
of the whole frame while other tiles are in use, which Stacked Borrows forbids
and Tree Borrows, the model used there, allows.

The test on two threads also runs under Tree Borrows, and without Miri's check
for leaks. Rayon's `crossbeam-epoch` breaks Stacked Borrows, and Miri reports
what it still holds when the program ends as leaked. Every other test keeps
the check for leaks.
