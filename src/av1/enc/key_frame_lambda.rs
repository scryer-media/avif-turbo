// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.
//
// Ported from libaom at commit ff56526e29ed6ce585eae92e0987090bcff33d36, under
// the same licenses, from:
//   av1/encoder/intra_mode_search.h (set_y_mode_and_delta_angle)
//   av1/encoder/rd.c (def_kf_rd_multiplier,
//   av1_compute_rd_mult_based_on_qindex)
//   av1/encoder/rd.h (RDCOST)
//   av1/encoder/encodetxb.h (plane_rd_mult_chroma)
//   av1/encoder/txb_rdopt.c (get_txb_rdmult)
// Copyright (c) 2016, 2017, 2021, Alliance for Open Media. All rights reserved.
//
// Changed here: written in Rust, for key frames without a sharpness and
// without the image quality tunings. The multiplier is a factor of the squared
// error of samples at their own depth, in floating point, where libaom has
// integers and scales both sides to 8 bits. `FOR_LOOKS` is written here.

//! What a bit counts against the squared error in a key frame.

use crate::av1::enc::quantize::dc_q;

/// The squared error that is worth one bit, at the quantizer index of the
/// frame.
// libaom: av1_compute_rd_mult_based_on_qindex, KF_UPDATE
pub(crate) fn lambda(base_q_idx: u8, bit_depth: usize) -> f64 {
  let q = f64::from(dc_q(base_q_idx, 0, bit_depth).get());
  // RDCOST: a bit costs the multiplier, and a squared error of one 16 << 7.
  0.0015f64.mul_add(q, 3.3) * q * q / 2048.
}

/// How much more a bit counts between modes, partitions and transforms where
/// a picture is coded for how it looks and not for the least squared error.
/// Between levels it counts what it does in libaom either way. Fitted to
/// SSIMULACRA 2 on four pictures of 6 to 8 megapixels: libaom's own
/// multiplier made two of them 2% smaller at equal score and two up to 6%
/// larger than what the encoder weighed with before, and this value made none
/// larger.
pub(crate) const FOR_LOOKS: f64 = 1.5;

/// What a bit counts when the levels of a plane are chosen, as a factor of
/// the squared error that is worth one bit. `for_looks` says that this is
/// `FOR_LOOKS` times `lambda`.
// libaom: get_txb_rdmult, whose errors are four times those of RDCOST
pub(crate) const fn level_weight(plane: usize, for_looks: bool) -> f32 {
  let weight = if plane == 0 { 17. / 16. } else { 13. / 16. };
  if for_looks {
    weight / FOR_LOOKS as f32
  } else {
    weight
  }
}

#[cfg(test)]
mod test {
  use super::*;

  #[test]
  fn a_bit_is_worth_the_multiplier_of_the_quantizer() {
    // The DC step of index 120 is 123, in eighths of a sample.
    let expected = (3.3 + 0.0015 * 123.) * 123. * 123. / 2048.;
    assert!((lambda(120, 8) - expected).abs() < 1e-9);
    for depth in [8, 10, 12] {
      let all = (1..=255).map(|index| lambda(index, depth));
      assert!(all.is_sorted(), "{depth} bits");
    }
    // An error at 10 bits is 16 times that at 8.
    let deeper = lambda(120, 10) / lambda(120, 8);
    assert!((14. ..20.).contains(&deeper), "{deeper}");
  }
}
