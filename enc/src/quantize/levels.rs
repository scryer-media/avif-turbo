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
//   av1/common/quant_common.h
//   av1/encoder/av1_quantize.c
// Copyright (c) 2016, Alliance for Open Media. All rights reserved.
//
// Changed here: one function for the three planes, with the level bounds of
// the all intra mode fixed.

/// The level that stands for no matrix.
pub(crate) const QM_LEVEL_FLAT: u8 = 15;

/// The matrix level of a plane, from its AC quantizer index. Levels run from
/// 0, the steepest, to 15, and stills use 4 to 10 of them: the coarser the
/// quantizer, the steeper the matrix.
// libaom: aom_get_qmlevel_allintra
const fn level(qindex: u8) -> u8 {
  match qindex {
    0..=40 => 10,
    41..=100 => 9,
    101..=160 => 8,
    161..=200 => 7,
    201..=220 => 6,
    221..=240 => 5,
    241..=255 => 4,
  }
}

/// The matrix levels of Y, U and V.
// libaom: av1_set_quantizer
pub(crate) fn quant_matrix_levels(
  base_q_idx: u8, ac_delta_q: [i8; 3], enabled: bool,
) -> [u8; 3] {
  if !enabled {
    return [QM_LEVEL_FLAT; 3];
  }
  ac_delta_q.map(|delta| level(base_q_idx.saturating_add_signed(delta)))
}

#[cfg(test)]
mod test {
  use super::*;

  #[test]
  fn quant_matrix_levels_follow_the_plane_quantizers() {
    for (q, delta, expected) in [
      (1, [0; 3], [10; 3]),
      (40, [0, 1, -40], [10, 9, 10]),
      (100, [0, 1, 61], [9, 8, 7]),
      (200, [0, 1, 21], [7, 6, 5]),
      (240, [0, 1, 127], [5, 4, 4]),
      (255, [0, -128, 0], [4, 8, 4]),
    ] {
      assert_eq!(quant_matrix_levels(q, delta, true), expected, "q {q}");
      assert_eq!(quant_matrix_levels(q, delta, false), [15; 3]);
    }
  }
}
