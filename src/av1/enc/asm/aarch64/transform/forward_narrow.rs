// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! The forward transforms in 16-bit lanes, for NEON.

use crate::av1::enc::asm::shared::transform::forward_narrow::*;
use crate::av1::enc::transform::forward_shared::*;
use crate::av1::enc::transform::*;
use crate::av1::enc::util::*;
use std::arch::aarch64::*;
use std::mem::MaybeUninit;

#[derive(Clone, Copy)]
#[repr(transparent)]
struct I16X8(int16x8_t);

type TxfmFunc = unsafe fn(&mut [I16X8]);

impl_1d_tx!(allow(unused_attributes), unsafe);

impl TxOperations for I16X8 {
  #[inline]
  unsafe fn zero() -> Self {
    Self(vdupq_n_s16(0))
  }

  #[inline(always)]
  unsafe fn tx_mul<const SHIFT: i32>(self, mul: i32) -> Self {
    let (whole, rest) = split_factor(mul, SHIFT);
    let v = vqrdmulhq_n_s16(self.0, rest);
    Self(match whole {
      0 => v,
      1 => vaddq_s16(v, self.0),
      _ => vmlaq_n_s16(v, self.0, whole),
    })
  }

  #[inline]
  unsafe fn rshift1(self) -> Self {
    // Subtracting the sign mask adds one to the negative lanes.
    Self(vhsubq_s16(self.0, vreinterpretq_s16_u16(vcltzq_s16(self.0))))
  }

  #[inline]
  unsafe fn add(self, b: Self) -> Self {
    Self(vaddq_s16(self.0, b.0))
  }

  #[inline]
  unsafe fn sub(self, b: Self) -> Self {
    Self(vsubq_s16(self.0, b.0))
  }

  #[inline]
  unsafe fn add_avg(self, b: Self) -> Self {
    Self(vhaddq_s16(self.0, b.0))
  }

  #[inline]
  unsafe fn sub_avg(self, b: Self) -> Self {
    Self(vhsubq_s16(self.0, b.0))
  }
}

#[inline]
unsafe fn load8(from: *const i16) -> I16X8 {
  I16X8(vld1q_s16(from))
}

#[inline]
unsafe fn load4(from: *const i16) -> I16X8 {
  I16X8(vcombine_s16(vld1_s16(from), vdup_n_s16(0)))
}

#[inline]
unsafe fn store8<T: Coefficient>(to: *mut MaybeUninit<T>, v: I16X8, left: i8) {
  match T::Pixel::type_enum() {
    PixelType::U8 => vst1q_s16(to.cast(), v.0),
    PixelType::U16 => {
      let left = vdupq_n_s32(left.into());
      let lo = vshlq_s32(vmovl_s16(vget_low_s16(v.0)), left);
      let hi = vshlq_s32(vmovl_high_s16(v.0), left);
      vst1q_s32_x2(to.cast(), int32x4x2_t(lo, hi));
    }
  }
}

#[inline]
unsafe fn store4<T: Coefficient>(to: *mut MaybeUninit<T>, v: I16X8, left: i8) {
  let v = vget_low_s16(v.0);
  match T::Pixel::type_enum() {
    PixelType::U8 => vst1_s16(to.cast(), v),
    PixelType::U16 => {
      vst1q_s32(to.cast(), vshlq_s32(vmovl_s16(v), vdupq_n_s32(left.into())))
    }
  }
}

#[inline]
unsafe fn shift_left(v: I16X8, by: i8) -> I16X8 {
  I16X8(vshlq_s16(v.0, vdupq_n_s16(by.into())))
}

#[inline]
unsafe fn round_shift_right(v: I16X8, by: i8) -> I16X8 {
  I16X8(vrshlq_s16(v.0, vdupq_n_s16(-i16::from(by))))
}

#[inline]
unsafe fn max_magnitude(peak: I16X8, v: I16X8) -> I16X8 {
  I16X8(vreinterpretq_s16_u16(vmaxq_u16(
    vreinterpretq_u16_s16(peak.0),
    vreinterpretq_u16_s16(vabsq_s16(v.0)),
  )))
}

#[inline]
unsafe fn max_lane(v: I16X8) -> u16 {
  vmaxvq_u16(vreinterpretq_u16_s16(v.0))
}

#[inline]
unsafe fn transpose(rows: &[I16X8; 8]) -> [I16X8; 8] {
  let r = rows.map(|v| v.0);
  // Pairs of rows, then of pairs, then of halves
  let a = [
    vtrnq_s16(r[0], r[1]),
    vtrnq_s16(r[2], r[3]),
    vtrnq_s16(r[4], r[5]),
    vtrnq_s16(r[6], r[7]),
  ]
  .map(|p| (vreinterpretq_s32_s16(p.0), vreinterpretq_s32_s16(p.1)));
  let even = (vtrnq_s32(a[0].0, a[1].0), vtrnq_s32(a[2].0, a[3].0));
  let odd = (vtrnq_s32(a[0].1, a[1].1), vtrnq_s32(a[2].1, a[3].1));
  let low = |a, b| {
    let (a, b) = (vreinterpretq_s64_s32(a), vreinterpretq_s64_s32(b));
    I16X8(vreinterpretq_s16_s64(vtrn1q_s64(a, b)))
  };
  let high = |a, b| {
    let (a, b) = (vreinterpretq_s64_s32(a), vreinterpretq_s64_s32(b));
    I16X8(vreinterpretq_s16_s64(vtrn2q_s64(a, b)))
  };
  [
    low(even.0 .0, even.1 .0),
    low(odd.0 .0, odd.1 .0),
    low(even.0 .1, even.1 .1),
    low(odd.0 .1, odd.1 .1),
    high(even.0 .0, even.1 .0),
    high(odd.0 .0, odd.1 .0),
    high(even.0 .1, even.1 .1),
    high(odd.0 .1, odd.1 .1),
  ]
}

impl_forward_narrow!(allow(clippy::missing_safety_doc));
