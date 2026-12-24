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

use std::arch::x86_64::*;

/// The butterflies of an 8 point transform across vectors. The sum of all
/// comes first.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hadamard8(r: &mut [__m256i; 8]) {
  for step in [4, 2, 1] {
    for i in (0..8).filter(|i| i & step == 0) {
      let (a, b) = (r[i], r[i + step]);
      r[i] = _mm256_add_epi16(a, b);
      r[i + step] = _mm256_sub_epi16(a, b);
    }
  }
}

/// Transforms what `a` and `b` have in each half, and returns the larger
/// magnitudes of the last pairs, in 32 bits and added up by twos: two sums of
/// `a`, then two of `b`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn half_magnitudes(a: __m256i, b: __m256i) -> __m256i {
  let low = _mm256_unpacklo_epi64(a, b);
  let high = _mm256_unpackhi_epi64(a, b);
  let a = _mm256_add_epi16(low, high);
  let b = _mm256_sub_epi16(low, high);
  let low = _mm256_blend_epi32::<0b1010_1010>(a, _mm256_slli_epi64::<32>(b));
  let high = _mm256_blend_epi32::<0b1010_1010>(_mm256_srli_epi64::<32>(a), b);
  let a = _mm256_abs_epi16(_mm256_add_epi16(low, high));
  let b = _mm256_abs_epi16(_mm256_sub_epi16(low, high));
  let a = _mm256_max_epi16(a, _mm256_srli_epi32::<16>(a));
  let b = _mm256_max_epi16(b, _mm256_srli_epi32::<16>(b));
  let low = _mm256_set1_epi32(0xffff);
  _mm256_add_epi32(_mm256_and_si256(a, low), _mm256_and_si256(b, low))
}

/// 8 samples from `a` and 8 from `b`
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load(a: *const u8, b: *const u8) -> __m128i {
  _mm_unpacklo_epi64(_mm_loadl_epi64(a.cast()), _mm_loadl_epi64(b.cast()))
}

/// The sums of the magnitudes of the coefficients that DC, V and H leave.
///
/// # Safety
///
/// `src` has `h` rows of `w` samples, `stride` apart, `above` has `w` samples
/// and there are `h` before `left_end`. Both sizes are multiples of 8, and at
/// most 128, and the CPU has AVX2.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn satd_of_sides(
  src: *const u8, stride: isize, above: *const u8, left_end: *const u8,
  dc: u8, w: usize, h: usize,
) -> [u32; 3] {
  // Two transforms at a time, side by side or one below the other. There is
  // one only in 8x8, which counts twice.
  let (right, below) = match (w, h) {
    (8, 8) => (0, 0),
    (8, _) => (0, 8),
    _ => (8, 0),
  };
  let dc = _mm256_set1_epi32(64 * i32::from(dc));
  let ones = _mm256_set1_epi16(1);
  let reverse =
    _mm_setr_epi8(7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8);
  let zero = _mm256_setzero_si256();
  // Half the sums of all magnitudes, and of those of the first row and column
  // before and after the prediction
  let (mut all, mut row, mut column) = (zero, zero, zero);
  // The first coefficients, before and after
  let (mut first, mut first_left) = (zero, zero);

  for y in (0..h).step_by(8 + below) {
    let left_end = left_end.sub(y + 8);
    let left = _mm_shuffle_epi8(load(left_end, left_end.sub(below)), reverse);
    let left = _mm256_slli_epi16::<3>(_mm256_cvtepu8_epi16(left));
    for x in (0..w).step_by(8 + right) {
      let mut r = [zero; 8];
      for (i, r) in r.iter_mut().enumerate() {
        let a = src.offset((y + i) as isize * stride).add(x);
        let b = a.add(right).offset(below as isize * stride);
        *r = _mm256_cvtepu8_epi16(load(a, b));
      }
      let rows = _mm256_hadd_epi16(
        _mm256_hadd_epi16(
          _mm256_hadd_epi16(r[0], r[1]),
          _mm256_hadd_epi16(r[2], r[3]),
        ),
        _mm256_hadd_epi16(
          _mm256_hadd_epi16(r[4], r[5]),
          _mm256_hadd_epi16(r[6], r[7]),
        ),
      );
      hadamard8(&mut r);
      let columns = r[0];

      for r in r.chunks_exact(2) {
        all = _mm256_add_epi32(all, half_magnitudes(r[0], r[1]));
      }

      let above = above.add(x);
      let above = _mm256_cvtepu8_epi16(load(above, above.add(right)));
      let above = _mm256_slli_epi16::<3>(above);
      let parts = half_magnitudes(columns, _mm256_sub_epi16(columns, above));
      row = _mm256_add_epi32(row, parts);
      let parts = half_magnitudes(rows, _mm256_sub_epi16(rows, left));
      column = _mm256_add_epi32(column, parts);

      // Each lane gets the sum of its half.
      let sum = _mm256_madd_epi16(columns, ones);
      let sum = _mm256_add_epi32(sum, _mm256_shuffle_epi32::<0x4e>(sum));
      let sum = _mm256_add_epi32(sum, _mm256_shuffle_epi32::<0xb1>(sum));
      first = _mm256_add_epi32(first, sum);
      let left = _mm256_abs_epi32(_mm256_sub_epi32(sum, dc));
      first_left = _mm256_add_epi32(first_left, left);
    }
  }

  let halves = |v: __m256i| {
    _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v))
  };
  // The sums of the lower and of the upper two lanes
  let pairs = |v: __m256i| {
    let v = halves(v);
    let v = _mm_add_epi32(v, _mm_shuffle_epi32::<0xb1>(v));
    (_mm_cvtsi128_si32(v) as u32, _mm_extract_epi32::<2>(v) as u32)
  };
  let (a, b) = pairs(all);
  let all = a + b;
  let (row, row_left) = pairs(row);
  let (column, column_left) = pairs(column);
  let first = _mm_cvtsi128_si32(halves(first)) as u32;
  let first_left = _mm_cvtsi128_si32(halves(first_left)) as u32;
  [
    2 * all - first + first_left,
    2 * (all - row + row_left),
    2 * (all - column + column_left),
  ]
  .map(|sum| if (w, h) == (8, 8) { sum / 2 } else { sum })
}
