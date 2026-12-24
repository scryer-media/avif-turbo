// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! The 8-bit CDEF filter on SSE4.1, for processors without AVX2.

use std::arch::x86_64::*;

/// Row and column of the two taps of each direction, on one side of the
/// pixel. The other side mirrors them.
const DIRECTIONS: [[(isize, isize); 2]; 8] = [
  [(-1, 1), (-2, 2)],
  [(0, 1), (-1, 2)],
  [(0, 1), (0, 2)],
  [(0, 1), (1, 2)],
  [(1, 1), (2, 2)],
  [(1, 0), (2, 1)],
  [(1, 0), (2, 0)],
  [(1, 0), (2, -1)],
];

/// A strength, with the shift that `damping` gives it.
#[derive(Clone, Copy)]
struct Strength {
  threshold: __m128i,
  shift: __m128i,
}

impl Strength {
  /// # Safety
  ///
  /// The CPU has SSE4.1.
  #[target_feature(enable = "sse4.1")]
  #[inline]
  unsafe fn new(strength: i32, damping: i32) -> Self {
    let shift = match strength {
      0 => 0,
      _ => (damping - strength.ilog2() as i32).max(0),
    };
    Strength {
      threshold: _mm_set1_epi16(strength as i16),
      shift: _mm_cvtsi32_si128(shift),
    }
  }
}

/// What the taps read so far add up to, for eight pixels.
#[derive(Clone, Copy)]
struct Taps {
  px: __m128i,
  min: __m128i,
  max: __m128i,
}

impl Taps {
  /// Takes in the two taps `at` away from the pixels at `p`, and returns the
  /// sum of their constrained differences.
  ///
  /// # Safety
  ///
  /// As for `load`, at `p + at` and `p - at`, and the CPU has SSE4.1.
  #[target_feature(enable = "sse4.1")]
  #[inline]
  unsafe fn pair<const W: usize>(
    &mut self, p: *const u16, stride: isize, at: isize, by: Strength,
  ) -> __m128i {
    let a = load::<W>(p.offset(at), stride);
    let b = load::<W>(p.offset(-at), stride);
    // A missing sample is 0x8000: the largest unsigned value there is, and
    // negative as a signed one. Neither comparison picks it.
    self.min = _mm_min_epu16(self.min, _mm_min_epu16(a, b));
    self.max = _mm_max_epi16(self.max, _mm_max_epi16(a, b));
    _mm_add_epi16(constrain(a, self.px, by), constrain(b, self.px, by))
  }
}

/// Scalar: `constrain`, of `tap - px`.
///
/// # Safety
///
/// The CPU has SSE4.1.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn constrain(tap: __m128i, px: __m128i, by: Strength) -> __m128i {
  let size = _mm_or_si128(_mm_subs_epu16(tap, px), _mm_subs_epu16(px, tap));
  // Zero for a missing sample, which is at least 0x8000 - 255 away.
  let left = _mm_subs_epu16(by.threshold, _mm_srl_epi16(size, by.shift));
  _mm_sign_epi16(_mm_min_epu16(left, size), _mm_sub_epi16(tap, px))
}

/// Eight samples: a row of eight, or two rows of four.
///
/// # Safety
///
/// The samples are readable, and the CPU has SSE4.1.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn load<const W: usize>(p: *const u16, stride: isize) -> __m128i {
  if W == 8 {
    _mm_loadu_si128(p.cast())
  } else {
    let (low, high) = (p.cast(), p.offset(stride).cast());
    _mm_unpacklo_epi64(_mm_loadl_epi64(low), _mm_loadl_epi64(high))
  }
}

/// Filters a block of `W` by `H` pixels. `tmp_stride` counts samples.
///
/// # Safety
///
/// `W` is 4 or 8, and `H` is even. `tmp` points to a block of that size with
/// two samples around it on every side, each at most 255 or, where there is
/// none, `CDEF_VERY_LARGE`. `dst` holds a block of that size. The strengths
/// are no more than 63 and not negative, and the CPU has SSE4.1.
#[target_feature(enable = "sse4.1")]
pub(super) unsafe extern fn filter<const W: usize, const H: usize>(
  dst: *mut u8, dst_stride: isize, tmp: *const u16, tmp_stride: isize,
  pri_strength: i32, sec_strength: i32, dir: i32, damping: i32,
) {
  let pri = Strength::new(pri_strength, damping);
  let sec = Strength::new(sec_strength, damping);
  let pri_taps = if pri_strength & 1 == 0 { [4, 2] } else { [3, 3] };
  let at = |turn: i32, k: usize| {
    let (y, x) = DIRECTIONS[((dir + turn) & 7) as usize][k];
    y * tmp_stride + x
  };
  let taps =
    [0, 1].map(|k| (at(0, k), at(2, k), at(6, k), pri_taps[k], 2 - k as i16));

  let rows = if W == 8 { 1 } else { 2 };
  let mut y = 0;
  while y < H as isize {
    let p = tmp.offset(y * tmp_stride);
    let px = load::<W>(p, tmp_stride);
    let mut t = Taps { px, min: px, max: px };
    let mut sum = _mm_setzero_si128();
    for &(pri_at, sec_at, sec_at2, pri_tap, sec_tap) in &taps {
      let along = t.pair::<W>(p, tmp_stride, pri_at, pri);
      let across = _mm_add_epi16(
        t.pair::<W>(p, tmp_stride, sec_at, sec),
        t.pair::<W>(p, tmp_stride, sec_at2, sec),
      );
      let along = _mm_mullo_epi16(along, _mm_set1_epi16(pri_tap));
      let across = _mm_mullo_epi16(across, _mm_set1_epi16(sec_tap));
      sum = _mm_add_epi16(sum, _mm_add_epi16(along, across));
    }
    // (8 + sum - (sum < 0)) >> 4
    let sum = _mm_add_epi16(sum, _mm_srai_epi16::<15>(sum));
    let sum = _mm_srai_epi16::<4>(_mm_add_epi16(sum, _mm_set1_epi16(8)));
    let v = _mm_add_epi16(px, sum);
    let v = _mm_max_epi16(_mm_min_epi16(v, t.max), t.min);
    let v = _mm_packus_epi16(v, v);

    let out = dst.offset(y * dst_stride);
    if W == 8 {
      _mm_storel_epi64(out.cast(), v);
    } else {
      out.cast::<i32>().write_unaligned(_mm_cvtsi128_si32(v));
      let out = out.offset(dst_stride).cast::<i32>();
      out.write_unaligned(_mm_extract_epi32::<1>(v));
    }
    y += rows;
  }
}
