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
// the all intra mode fixed. At 4:4:4 chroma takes the levels libaom gives it
// when it tunes for image quality, two levels flatter.

use crate::av1::enc::api::ChromaSampling;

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

/// The matrix level of a chroma plane at 4:4:4, where the plane holds finer
/// detail than the eye sees and takes a steeper matrix than luma.
// libaom: aom_get_qmlevel_444_chroma
const fn level_444_chroma(qindex: u8) -> u8 {
  match qindex {
    0..=12 => 10,
    13..=24 => 9,
    25..=32 => 8,
    33..=36 => 7,
    37..=44 => 6,
    45..=48 => 5,
    49..=56 => 4,
    57..=88 => 3,
    89..=255 => 2,
  }
}

/// How many levels flatter than libaom's the matrices of chroma are at 4:4:4.
/// Two give saturated colour 0.15 dB of Cb and Cr back at the same size, for
/// 0.04 points of SSIMULACRA2, and more would take it from luma.
const FLATTER_CHROMA: u8 = 2;

/// The matrix levels of Y, U and V, with those of chroma at 4:4:4 another
/// `flatter` levels flatter.
// libaom: av1_set_quantizer
pub(crate) fn quant_matrix_levels(
  base_q_idx: u8, ac_delta_q: [i8; 3], chroma_sampling: ChromaSampling,
  flatter: u8, enabled: bool,
) -> [u8; 3] {
  if !enabled {
    return [QM_LEVEL_FLAT; 3];
  }
  let [y, u, v] =
    ac_delta_q.map(|delta| base_q_idx.saturating_add_signed(delta));
  if chroma_sampling == ChromaSampling::Cs444 {
    let chroma = |qindex| {
      (level_444_chroma(qindex) + FLATTER_CHROMA)
        .saturating_add(flatter)
        .min(QM_LEVEL_FLAT)
    };
    [level(y), chroma(u), chroma(v)]
  } else {
    [level(y), level(u), level(v)]
  }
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
      let levels =
        |sampling, on| quant_matrix_levels(q, delta, sampling, 2, on);
      assert_eq!(levels(ChromaSampling::Cs420, true), expected, "q {q}");
      assert_eq!(levels(ChromaSampling::Cs420, false), [15; 3]);
      assert_eq!(levels(ChromaSampling::Cs444, false), [15; 3]);
    }
  }

  #[test]
  fn chroma_at_444_takes_steeper_levels() {
    for (q, delta, expected) in [
      (12, [0, 0, 1], [10, 12, 11]),
      (32, [0, 0, 1], [10, 10, 9]),
      (44, [0, 0, 5], [9, 8, 6]),
      (48, [0, 0, 9], [9, 7, 5]),
      (88, [0, 0, 1], [9, 5, 4]),
      (255, [0; 3], [4, 4, 4]),
    ] {
      let levels = |flatter| {
        quant_matrix_levels(q, delta, ChromaSampling::Cs444, flatter, true)
      };
      assert_eq!(levels(0), expected, "q {q}");
      let [y, u, v] = expected;
      assert_eq!(levels(2), [y, u + 2, v + 2], "q {q}");
      assert_eq!(levels(u8::MAX), [y, 15, 15], "q {q}");
    }
  }
}
