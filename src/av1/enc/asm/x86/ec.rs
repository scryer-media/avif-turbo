// Copyright (c) 2019-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use crate::av1::enc::ec::rust;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[inline(always)]
pub fn update_cdf<const N: usize>(cdf: &mut [u16; N], val: u32) {
  if cdf.len() == 4 {
    // SAFETY: Calls Assembly code, which is only valid when the length of
    // `cdf` is 4.
    return unsafe {
      update_cdf_4_sse2(cdf, val);
    };
  }

  if (5..=16).contains(&N) {
    // SAFETY: SSE2 is part of the target, and `cdf` has at least four
    // probabilities and at most 15 before the count.
    return unsafe { update_cdf_wide_sse2(cdf, val) };
  }

  rust::update_cdf(cdf, val);
}

/// What each of 16 probabilities is compared with the symbol as.
static INDICES: [i16; 16] =
  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// # Safety
///
/// `N` is from 5 to 16.
#[target_feature(enable = "sse2")]
#[inline]
unsafe fn update_cdf_wide_sse2<const N: usize>(cdf: &mut [u16; N], val: u32) {
  let count = cdf[N - 1];
  let rate = _mm_cvtsi32_si128(5 + i32::from(count >> 4));
  cdf[N - 1] = count + 1 - (count >> 5);
  let val = _mm_set1_epi16(val as i16);
  // The steps of `update_cdf_4_sse2`
  let update = |v: __m128i, indices: __m128i| {
    let up = _mm_cmplt_epi16(indices, val);
    let k = _mm_avg_epu16(up, _mm_setzero_si128());
    let negated = _mm_sub_epi16(up, _mm_sub_epi16(k, v));
    let step = _mm_sub_epi16(_mm_sra_epi16(negated, rate), up);
    _mm_sub_epi16(v, step)
  };
  // The first lanes and the last, which may share some: both are read before
  // either is written, and what they share comes out the same.
  let cdf = cdf.as_mut_ptr();
  let indices = INDICES.as_ptr();
  if N > 8 {
    let last = N - 9;
    let low =
      update(_mm_loadu_si128(cdf.cast()), _mm_loadu_si128(indices.cast()));
    let high = update(
      _mm_loadu_si128(cdf.add(last).cast()),
      _mm_loadu_si128(indices.add(last).cast()),
    );
    _mm_storeu_si128(cdf.cast(), low);
    _mm_storeu_si128(cdf.add(last).cast(), high);
  } else {
    let last = N - 5;
    let low = _mm_loadl_epi64(cdf.cast());
    let high = _mm_loadl_epi64(cdf.add(last).cast());
    let low_indices = _mm_loadl_epi64(indices.cast());
    let high_indices = _mm_loadl_epi64(indices.add(last).cast());
    let v = update(
      _mm_unpacklo_epi64(low, high),
      _mm_unpacklo_epi64(low_indices, high_indices),
    );
    _mm_storel_epi64(cdf.cast(), v);
    _mm_storel_epi64(cdf.add(last).cast(), _mm_unpackhi_epi64(v, v));
  }
}

#[target_feature(enable = "sse2")]
#[inline]
unsafe fn update_cdf_4_sse2(cdf: &mut [u16], val: u32) {
  let nsymbs = 4;
  let rate = 5 + (cdf[nsymbs - 1] >> 4) as usize;
  let count = cdf[nsymbs - 1] + (cdf[nsymbs - 1] < 32) as u16;

  // A bit of explanation of what is happening down here. First of all, let's look at the simple
  // implementation:
  //
  // ```
  // if i as u32 >= val {
  //   *v -= *v >> rate;
  // } else {
  //   *v += (32768 - *v) >> rate;
  // }
  // ```
  //
  // We want to perform the same arithmetic operation in the two branches, therefore we can
  // transform in something like:
  //
  // ```
  // if i as u32 >= val {
  //   *v -= *v >> rate;
  // } else {
  //   *v -= -((32768 - *v) >> rate);
  // }
  // ```
  //
  // It is possible to bring the "minus" for the second branch logically before the right shift
  // using the following rule:
  // -(x >> y) = (-1 - x) >> y + 1
  // So we obtain
  //
  // ```
  // if i as u32 >= val {
  //   *v -= *v >> rate;
  // } else {
  //   *v -= (-1 - (32768 - *v)) >> rate + 1;
  // }
  // ```
  //
  // Good. A range `0..4` can be compared against `val` in order to have a starting point to work
  // in different ways on the two branches. `cmplt` returns `-1` if `lhs < rhs`, 0 otherwise.
  // It is possible to use the `avg` SIMD operator, which performs `(lhs + rhs + 1) >> 1`. This is
  // useful because `avg` treats numbers as unsigned, `-1 = 0xFFFF`, therefore `(0xFFFF + 0 + 1) >>
  // 1 = 0x8000 = 32768`. Obviously `(0 + 0 + 1) >> 1 = 0`.
  //
  // Now the result of `cmplt` can be used along with the result from `avg` and the data in `cdf`
  // in order to obtain the right hand side of the subtraction from `cdf`.

  let val_splat = _mm_set1_epi16(val as i16);
  let indices = _mm_set_epi16(0, 0, 0, 0, 3, 2, 1, 0);
  let index_lt_val = _mm_cmplt_epi16(indices, val_splat);
  let k = _mm_avg_epu16(index_lt_val, _mm_setzero_si128());
  let cdf_simd = _mm_loadl_epi64(cdf.as_mut_ptr() as *const __m128i);
  let k_minus_v = _mm_sub_epi16(k, cdf_simd);
  let negated_if_lt_val = _mm_sub_epi16(index_lt_val, k_minus_v);
  let shifted =
    _mm_sra_epi16(negated_if_lt_val, _mm_set_epi32(0, 0, 0, rate as i32));
  let fixed_if_lt_val = _mm_sub_epi16(shifted, index_lt_val);
  let result = _mm_sub_epi16(cdf_simd, fixed_if_lt_val);
  // One store, so that reading all four back does not wait for two
  let result = _mm_insert_epi16::<3>(result, i32::from(count));

  _mm_storel_epi64(cdf.as_mut_ptr() as *mut __m128i, result);
}

#[cfg(test)]
mod test {
  use crate::av1::enc::ec::rust;
  use rand::{Rng, SeedableRng};
  use rand_chacha::ChaChaRng;

  fn matches_the_portable_code<const N: usize>() {
    let mut rng = ChaChaRng::seed_from_u64(N as u64);
    for _ in 0..4_000 {
      let mut cdf: [u16; N] =
        std::array::from_fn(|_| rng.random_range(1..=32767));
      cdf[..N - 1].sort_unstable_by(|a, b| b.cmp(a));
      cdf[N - 1] = rng.random_range(0..=32);
      let mut other = cdf;
      for _ in 0..4 {
        let val = rng.random_range(0..N as u32);
        super::update_cdf(&mut cdf, val);
        rust::update_cdf(&mut other, val);
        assert_eq!(cdf, other);
      }
    }
  }

  #[test]
  fn update_cdf_matches_the_portable_code() {
    matches_the_portable_code::<2>();
    matches_the_portable_code::<3>();
    matches_the_portable_code::<4>();
    matches_the_portable_code::<5>();
    matches_the_portable_code::<6>();
    matches_the_portable_code::<7>();
    matches_the_portable_code::<8>();
    matches_the_portable_code::<9>();
    matches_the_portable_code::<10>();
    matches_the_portable_code::<11>();
    matches_the_portable_code::<13>();
    matches_the_portable_code::<14>();
    matches_the_portable_code::<16>();
  }

  #[test]
  fn update_cdf_4_sse2() {
    let mut cdf = [7296, 3819, 1616, 0];
    let mut cdf2 = [7296, 3819, 1616, 0];
    for i in 0..4 {
      rust::update_cdf(&mut cdf, i);
      // SAFETY: We are only testing on cdfs of size 4
      unsafe {
        super::update_cdf_4_sse2(&mut cdf2, i);
      }
      assert_eq!(cdf, cdf2);
    }

    let mut cdf = [7297, 3820, 1617, 0];
    let mut cdf2 = cdf;
    for i in 0..4 {
      rust::update_cdf(&mut cdf, i);
      // SAFETY: We are only testing on cdfs of size 4
      unsafe {
        super::update_cdf_4_sse2(&mut cdf2, i);
      }
      assert_eq!(cdf, cdf2);
    }
  }
}
