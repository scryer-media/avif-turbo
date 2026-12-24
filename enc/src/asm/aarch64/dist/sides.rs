// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! The transformed differences that the predictions from one side leave.
//!
//! The Hadamard transform is linear, and what the DC, V and H predictions take
//! from a block is in few of its coefficients: the first, those of the first
//! row and those of the first column. The first row is the transform of the
//! sums of the columns, and the first column that of the sums of the rows. So
//! one transform of the source gives the sums of magnitudes for all three:
//! that of the source, with the part of a row or column replaced.
//!
//! Sums of magnitudes are halved: those of a + b and a - b add up to twice the
//! larger of the two, which stands in for the last butterflies.

use std::arch::aarch64::*;

/// The butterflies of an 8 point transform across vectors. The sum of all
/// comes first.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn hadamard8(r: &mut [int16x8_t; 8]) {
  for step in [4, 2, 1] {
    for i in (0..8).filter(|i| i & step == 0) {
      let (a, b) = (r[i], r[i + step]);
      r[i] = vaddq_s16(a, b);
      r[i + step] = vsubq_s16(a, b);
    }
  }
}

/// Transforms both vectors, and returns the larger magnitudes of the last
/// pairs: two of `a`, two of `b`, and the same again.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn half_magnitudes(a: int16x8_t, b: int16x8_t) -> uint16x8_t {
  let (a, b) = (vreinterpretq_s64_s16(a), vreinterpretq_s64_s16(b));
  let low = vreinterpretq_s16_s64(vtrn1q_s64(a, b));
  let high = vreinterpretq_s16_s64(vtrn2q_s64(a, b));
  let a = vreinterpretq_s32_s16(vaddq_s16(low, high));
  let b = vreinterpretq_s32_s16(vsubq_s16(low, high));
  let low = vreinterpretq_s16_s32(vtrn1q_s32(a, b));
  let high = vreinterpretq_s16_s32(vtrn2q_s32(a, b));
  let a = vreinterpretq_u16_s16(vabsq_s16(vaddq_s16(low, high)));
  let b = vreinterpretq_u16_s16(vabsq_s16(vsubq_s16(low, high)));
  vpmaxq_u16(a, b)
}

/// Half the sum of the magnitudes of the transform of each vector
#[inline]
#[target_feature(enable = "neon")]
unsafe fn half_sums(a: int16x8_t, b: int16x8_t) -> uint32x2_t {
  let sums = vpaddlq_u16(half_magnitudes(a, b));
  vadd_u32(vget_low_u32(sums), vget_high_u32(sums))
}

/// The sums of the magnitudes of the coefficients that DC, V and H leave.
///
/// # Safety
///
/// `src` has `h` rows of `w` samples, `stride` apart, `above` has `w` samples
/// and there are `h` before `left_end`. Both sizes are multiples of 8, and at
/// most 128.
#[target_feature(enable = "neon")]
pub(super) unsafe fn satd_of_sides(
  src: *const u8, stride: isize, above: *const u8, left_end: *const u8,
  dc: u8, w: usize, h: usize,
) -> [u32; 3] {
  let dc = 64 * i32::from(dc);
  // Half the sum of all magnitudes, and of those of the first row and column
  // before and after the prediction
  let mut all = 0;
  let mut row = vdup_n_u32(0);
  let mut column = vdup_n_u32(0);
  // The first coefficients, before and after
  let mut first = 0;
  let mut first_left = 0;

  for y in (0..h).step_by(8) {
    let left = vrev64_u8(vld1_u8(left_end.sub(y + 8)));
    let left = vreinterpretq_s16_u16(vshll_n_u8::<3>(left));
    for x in (0..w).step_by(8) {
      let mut r = [vdupq_n_s16(0); 8];
      for (i, r) in r.iter_mut().enumerate() {
        let samples = vld1_u8(src.offset((y + i) as isize * stride).add(x));
        *r = vreinterpretq_s16_u16(vmovl_u8(samples));
      }
      let rows = vpaddq_s16(
        vpaddq_s16(vpaddq_s16(r[0], r[1]), vpaddq_s16(r[2], r[3])),
        vpaddq_s16(vpaddq_s16(r[4], r[5]), vpaddq_s16(r[6], r[7])),
      );
      hadamard8(&mut r);
      let columns = r[0];

      // Of samples of 8 bits, the four are at most 32640 in a lane.
      let sum = vaddq_u16(
        vaddq_u16(half_magnitudes(r[0], r[1]), half_magnitudes(r[2], r[3])),
        vaddq_u16(half_magnitudes(r[4], r[5]), half_magnitudes(r[6], r[7])),
      );
      all += vaddlvq_u16(sum);

      let above =
        vreinterpretq_s16_u16(vshll_n_u8::<3>(vld1_u8(above.add(x))));
      row = vadd_u32(row, half_sums(columns, vsubq_s16(columns, above)));
      column = vadd_u32(column, half_sums(rows, vsubq_s16(rows, left)));
      let sum = i32::from(vaddvq_s16(columns));
      first += sum as u32;
      first_left += sum.abs_diff(dc);
    }
  }
  [
    2 * all - first + first_left,
    2 * (all - vget_lane_u32::<0>(row) + vget_lane_u32::<1>(row)),
    2 * (all - vget_lane_u32::<0>(column) + vget_lane_u32::<1>(column)),
  ]
}
