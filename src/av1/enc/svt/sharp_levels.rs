// SPDX-License-Identifier: BSD-3-Clause-Clear
//
// Derived from SVT-AV1-HDR at 22f52ae62
// (https://github.com/juliobbv-p/svt-av1-hdr):
//
// - `Source/Lib/Codec/full_loop.c`: the part of `svt_av1_optimize_b` that
//   `sharp_tx` turns on.
//   Copyright(c) 2019 Intel Corporation
//   Copyright (c) 2016, Alliance for Open Media. All rights reserved
//
// The Rust form follows that of scryer-rav1e at 45c14b07,
// `src/sah_tune/mod.rs` and `src/quantize/optimize.rs`.
// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// Changes made here:
// - Written in Rust. There a rate that weighs nothing leaves each level at
//   the nearer of two, and the end of the block and the block itself where
//   they were. The levels here start out as the nearest, so only the
//   condition is left.

//! Luma whose levels are not lowered to save bits.

/// Whether a plane keeps the levels nearest to its coefficients. `delta_q`
/// is whether the superblocks have quantizers of their own.
pub(crate) const fn keeps_nearest(plane: usize, delta_q: bool) -> bool {
  plane == 0 && delta_q
}

#[cfg(test)]
mod test {
  use super::keeps_nearest;

  #[test]
  fn only_luma_with_superblock_quantizers_is_sharp() {
    assert!(keeps_nearest(0, true));
    assert!(!keeps_nearest(0, false));
    assert!(!keeps_nearest(1, true) && !keeps_nearest(2, true));
  }
}
