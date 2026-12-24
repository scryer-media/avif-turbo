// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use crate::av1::enc::ec::rust;
use std::arch::aarch64::*;

#[inline(always)]
pub fn update_cdf<const N: usize>(cdf: &mut [u16; N], val: u32) {
  if N == 4 {
    // SAFETY: NEON is part of the target, and `cdf` has four elements.
    unsafe { update_cdf_4_neon(cdf.as_mut_ptr(), val) }
  } else if (9..=16).contains(&N) {
    // SAFETY: NEON is part of the target, and `cdf` has at least eight
    // probabilities and at most 15 before the count.
    unsafe { update_cdf_wide_neon(cdf, val) }
  } else if (5..=8).contains(&N) {
    // SAFETY: NEON is part of the target, and `cdf` has at least four
    // probabilities and at most seven before the count.
    unsafe { update_cdf_middle_neon(cdf, val) }
  } else {
    rust::update_cdf(cdf, val);
  }
}

/// # Safety
///
/// `cdf` points to three probabilities and their count.
#[inline(always)]
unsafe fn update_cdf_4_neon(cdf: *mut u16, val: u32) {
  let count = *cdf.add(3);
  let shift = vdup_n_s16(-(5 + (count >> 4) as i16));
  let v = vld1_u16(cdf);
  // Values before the symbol move towards 32768, the others towards zero.
  let up =
    vclt_u16(vcreate_u16(0x0003_0002_0001_0000), vdup_n_u16(val as u16));
  let distance = vbsl_u16(up, vsub_u16(vdup_n_u16(32768), v), v);
  let step = vshl_u16(distance, shift);
  let v = vbsl_u16(up, vadd_u16(v, step), vsub_u16(v, step));
  // One store, so that reading all four back does not wait for two
  vst1_u16(cdf, vset_lane_u16::<3>(count + 1 - (count >> 5), v));
}

/// What each of 16 probabilities is compared with the symbol as.
static INDICES: [u16; 16] =
  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// Counts the symbol, and returns the shift to the left that the
/// probabilities adapt by.
#[inline(always)]
fn count_symbol(count: &mut u16) -> i16 {
  let shift = -(5 + (*count >> 4) as i16);
  *count += 1 - (*count >> 5);
  shift
}

/// # Safety
///
/// `N` is from 9 to 16.
#[inline(always)]
unsafe fn update_cdf_wide_neon<const N: usize>(cdf: &mut [u16; N], val: u32) {
  let shift = vdupq_n_s16(count_symbol(&mut cdf[N - 1]));
  let val = vdupq_n_u16(val as u16);
  let update = |v, indices| {
    let up = vcltq_u16(indices, val);
    let distance = vbslq_u16(up, vsubq_u16(vdupq_n_u16(32768), v), v);
    let step = vshlq_u16(distance, shift);
    vbslq_u16(up, vaddq_u16(v, step), vsubq_u16(v, step))
  };
  // The first eight and the last eight, which may share some: both are read
  // before either is written, and what they share comes out the same.
  let last = N - 9;
  let cdf = cdf.as_mut_ptr();
  let low = update(vld1q_u16(cdf), vld1q_u16(INDICES.as_ptr()));
  let high =
    update(vld1q_u16(cdf.add(last)), vld1q_u16(INDICES.as_ptr().add(last)));
  vst1q_u16(cdf, low);
  vst1q_u16(cdf.add(last), high);
}

/// # Safety
///
/// `N` is from 5 to 8.
#[inline(always)]
unsafe fn update_cdf_middle_neon<const N: usize>(
  cdf: &mut [u16; N], val: u32,
) {
  let shift = vdupq_n_s16(count_symbol(&mut cdf[N - 1]));
  // The first four and the last four, as in `update_cdf_wide_neon`
  let last = N - 5;
  let cdf = cdf.as_mut_ptr();
  let v = vcombine_u16(vld1_u16(cdf), vld1_u16(cdf.add(last)));
  let indices = INDICES.as_ptr();
  let indices = vcombine_u16(vld1_u16(indices), vld1_u16(indices.add(last)));
  let up = vcltq_u16(indices, vdupq_n_u16(val as u16));
  let distance = vbslq_u16(up, vsubq_u16(vdupq_n_u16(32768), v), v);
  let step = vshlq_u16(distance, shift);
  let v = vbslq_u16(up, vaddq_u16(v, step), vsubq_u16(v, step));
  vst1_u16(cdf, vget_low_u16(v));
  vst1_u16(cdf.add(last), vget_high_u16(v));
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
        std::array::from_fn(|_| rng.random_range(0..=32768));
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
}
