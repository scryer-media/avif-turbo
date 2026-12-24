// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use crate::ec::rust;
use std::arch::aarch64::*;

#[inline(always)]
pub fn update_cdf<const N: usize>(cdf: &mut [u16; N], val: u32) {
  if N == 4 {
    // SAFETY: NEON is part of the target, and `cdf` has four elements.
    unsafe { update_cdf_4_neon(cdf.as_mut_ptr(), val) }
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

#[cfg(test)]
mod test {
  use crate::ec::rust;
  use rand::{Rng, SeedableRng};
  use rand_chacha::ChaChaRng;

  #[test]
  fn update_cdf_4_matches_the_portable_code() {
    let mut rng = ChaChaRng::seed_from_u64(4);
    for _ in 0..10_000 {
      let mut cdf: [u16; 4] =
        std::array::from_fn(|_| rng.random_range(0..32768));
      cdf[..3].sort_unstable_by(|a, b| b.cmp(a));
      cdf[3] = rng.random_range(0..=32);
      let mut other = cdf;
      for _ in 0..4 {
        let val = rng.random_range(0..4);
        super::update_cdf(&mut cdf, val);
        rust::update_cdf(&mut other, val);
        assert_eq!(cdf, other);
      }
    }
  }
}
