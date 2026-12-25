// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! The forward transforms in 16-bit lanes, for SSE4.1 and up.

use crate::av1::enc::asm::shared::transform::forward_narrow::*;
use crate::av1::enc::transform::forward_shared::*;
use crate::av1::enc::transform::*;
use crate::av1::enc::util::*;
use std::arch::x86_64::*;
use std::mem::MaybeUninit;

#[derive(Clone, Copy)]
#[repr(transparent)]
struct I16X8(__m128i);

type TxfmFunc = unsafe fn(&mut [I16X8]);

impl_1d_tx!(target_feature(enable = "sse4.1"), unsafe);

impl TxOperations for I16X8 {
  #[target_feature(enable = "sse4.1")]
  #[inline]
  unsafe fn zero() -> Self {
    Self(_mm_setzero_si128())
  }

  #[target_feature(enable = "sse4.1")]
  #[inline]
  unsafe fn tx_mul<const SHIFT: i32>(self, mul: i32) -> Self {
    let (whole, rest) = split_factor(mul, SHIFT);
    let v = _mm_mulhrs_epi16(self.0, _mm_set1_epi16(rest));
    Self(match whole {
      0 => v,
      1 => _mm_add_epi16(v, self.0),
      _ => _mm_add_epi16(v, _mm_mullo_epi16(self.0, _mm_set1_epi16(whole))),
    })
  }

  #[target_feature(enable = "sse4.1")]
  #[inline]
  unsafe fn rshift1(self) -> Self {
    // The sign bit, moved down, adds one to the negative lanes.
    let sign = _mm_srli_epi16::<15>(self.0);
    Self(_mm_srai_epi16::<1>(_mm_add_epi16(self.0, sign)))
  }

  #[target_feature(enable = "sse4.1")]
  #[inline]
  unsafe fn add(self, b: Self) -> Self {
    Self(_mm_add_epi16(self.0, b.0))
  }

  #[target_feature(enable = "sse4.1")]
  #[inline]
  unsafe fn sub(self, b: Self) -> Self {
    Self(_mm_sub_epi16(self.0, b.0))
  }

  // The limits on the input keep the sum and the difference in 16 bits too.

  #[target_feature(enable = "sse4.1")]
  #[inline]
  unsafe fn add_avg(self, b: Self) -> Self {
    Self(_mm_srai_epi16::<1>(_mm_add_epi16(self.0, b.0)))
  }

  #[target_feature(enable = "sse4.1")]
  #[inline]
  unsafe fn sub_avg(self, b: Self) -> Self {
    Self(_mm_srai_epi16::<1>(_mm_sub_epi16(self.0, b.0)))
  }
}

#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn load8(from: *const i16) -> I16X8 {
  I16X8(_mm_loadu_si128(from.cast()))
}

#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn load4(from: *const i16) -> I16X8 {
  I16X8(_mm_loadl_epi64(from.cast()))
}

#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn store8<T: Coefficient>(to: *mut MaybeUninit<T>, v: I16X8, left: i8) {
  let to: *mut __m128i = to.cast();
  match T::Pixel::type_enum() {
    PixelType::U8 => _mm_storeu_si128(to, v.0),
    PixelType::U16 => {
      let left = _mm_cvtsi32_si128(left.into());
      let lo = _mm_cvtepi16_epi32(v.0);
      let hi = _mm_cvtepi16_epi32(_mm_srli_si128::<8>(v.0));
      _mm_storeu_si128(to, _mm_sll_epi32(lo, left));
      _mm_storeu_si128(to.add(1), _mm_sll_epi32(hi, left));
    }
  }
}

#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn store4<T: Coefficient>(to: *mut MaybeUninit<T>, v: I16X8, left: i8) {
  let to: *mut __m128i = to.cast();
  match T::Pixel::type_enum() {
    PixelType::U8 => _mm_storel_epi64(to, v.0),
    PixelType::U16 => {
      let left = _mm_cvtsi32_si128(left.into());
      _mm_storeu_si128(to, _mm_sll_epi32(_mm_cvtepi16_epi32(v.0), left));
    }
  }
}

#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn shift_left(v: I16X8, by: i8) -> I16X8 {
  I16X8(_mm_sll_epi16(v.0, _mm_cvtsi32_si128(by.into())))
}

/// `by` is at least one.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn round_shift_right(v: I16X8, by: i8) -> I16X8 {
  I16X8(_mm_mulhrs_epi16(v.0, _mm_set1_epi16(1 << (15 - by))))
}

#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn max_magnitude(peak: I16X8, v: I16X8) -> I16X8 {
  I16X8(_mm_max_epu16(peak.0, _mm_abs_epi16(v.0)))
}

#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn max_lane(v: I16X8) -> u16 {
  // The smallest of the complements
  let flipped = _mm_xor_si128(v.0, _mm_set1_epi16(-1));
  !(_mm_cvtsi128_si32(_mm_minpos_epu16(flipped)) as u16)
}

#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn transpose(rows: &[I16X8; 8]) -> [I16X8; 8] {
  let [r0, r1, r2, r3, r4, r5, r6, r7] = *rows;
  let a0 = _mm_unpacklo_epi16(r0.0, r1.0);
  let a1 = _mm_unpacklo_epi16(r2.0, r3.0);
  let a2 = _mm_unpacklo_epi16(r4.0, r5.0);
  let a3 = _mm_unpacklo_epi16(r6.0, r7.0);
  let a4 = _mm_unpackhi_epi16(r0.0, r1.0);
  let a5 = _mm_unpackhi_epi16(r2.0, r3.0);
  let a6 = _mm_unpackhi_epi16(r4.0, r5.0);
  let a7 = _mm_unpackhi_epi16(r6.0, r7.0);
  let b0 = _mm_unpacklo_epi32(a0, a1);
  let b1 = _mm_unpackhi_epi32(a0, a1);
  let b2 = _mm_unpacklo_epi32(a2, a3);
  let b3 = _mm_unpackhi_epi32(a2, a3);
  let b4 = _mm_unpacklo_epi32(a4, a5);
  let b5 = _mm_unpackhi_epi32(a4, a5);
  let b6 = _mm_unpacklo_epi32(a6, a7);
  let b7 = _mm_unpackhi_epi32(a6, a7);
  [
    I16X8(_mm_unpacklo_epi64(b0, b2)),
    I16X8(_mm_unpackhi_epi64(b0, b2)),
    I16X8(_mm_unpacklo_epi64(b1, b3)),
    I16X8(_mm_unpackhi_epi64(b1, b3)),
    I16X8(_mm_unpacklo_epi64(b4, b6)),
    I16X8(_mm_unpackhi_epi64(b4, b6)),
    I16X8(_mm_unpacklo_epi64(b5, b7)),
    I16X8(_mm_unpackhi_epi64(b5, b7)),
  ]
}

impl_forward_narrow!(target_feature(enable = "sse4.1"));
