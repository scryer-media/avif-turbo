// Copyright (c) 2026, The avif-turbo contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! The forward transforms in 16-bit lanes. A block that does not fit them is
//! left to the portable code.

use crate::av1::enc::asm::shared::transform::forward_narrow::*;
use crate::av1::enc::asm::wasm32::{max_lane_u16, transpose8x8};
use crate::av1::enc::cpu_features::CpuFeatureLevel;
use crate::av1::enc::transform::forward::rust;
use crate::av1::enc::transform::forward_shared::*;
use crate::av1::enc::transform::*;
use crate::av1::enc::util::*;
use std::arch::wasm32::*;
use std::mem::MaybeUninit;

#[derive(Clone, Copy)]
#[repr(transparent)]
struct I16X8(v128);

type TxfmFunc = unsafe fn(&mut [I16X8]);

impl_1d_tx!(allow(unused_attributes), unsafe);

impl TxOperations for I16X8 {
  #[inline(always)]
  unsafe fn zero() -> Self {
    Self(i16x8_splat(0))
  }

  #[inline(always)]
  unsafe fn tx_mul<const SHIFT: i32>(self, mul: i32) -> Self {
    let (whole, rest) = split_factor(mul, SHIFT);
    let v = i16x8_q15mulr_sat(self.0, i16x8_splat(rest));
    Self(match whole {
      0 => v,
      1 => i16x8_add(v, self.0),
      _ => i16x8_add(v, i16x8_mul(self.0, i16x8_splat(whole))),
    })
  }

  #[inline(always)]
  unsafe fn rshift1(self) -> Self {
    // Subtracting the sign mask adds one to the negative lanes.
    Self(i16x8_shr(i16x8_sub(self.0, i16x8_shr(self.0, 15)), 1))
  }

  #[inline(always)]
  unsafe fn add(self, b: Self) -> Self {
    Self(i16x8_add(self.0, b.0))
  }

  #[inline(always)]
  unsafe fn sub(self, b: Self) -> Self {
    Self(i16x8_sub(self.0, b.0))
  }

  // The limits of the inputs keep the sums that are halved in 16 bits too.

  #[inline(always)]
  unsafe fn add_avg(self, b: Self) -> Self {
    Self(i16x8_shr(i16x8_add(self.0, b.0), 1))
  }

  #[inline(always)]
  unsafe fn sub_avg(self, b: Self) -> Self {
    Self(i16x8_shr(i16x8_sub(self.0, b.0), 1))
  }
}

#[inline(always)]
unsafe fn load8(from: *const i16) -> I16X8 {
  I16X8(v128_load(from.cast()))
}

#[inline(always)]
unsafe fn load4(from: *const i16) -> I16X8 {
  I16X8(v128_load64_zero(from.cast()))
}

#[inline(always)]
unsafe fn store8<T: Coefficient>(to: *mut MaybeUninit<T>, v: I16X8, left: i8) {
  match T::Pixel::type_enum() {
    PixelType::U8 => v128_store(to.cast(), v.0),
    PixelType::U16 => {
      let left = left as u32;
      let to: *mut v128 = to.cast();
      v128_store(to, i32x4_shl(i32x4_extend_low_i16x8(v.0), left));
      v128_store(to.add(1), i32x4_shl(i32x4_extend_high_i16x8(v.0), left));
    }
  }
}

#[inline(always)]
unsafe fn store4<T: Coefficient>(to: *mut MaybeUninit<T>, v: I16X8, left: i8) {
  match T::Pixel::type_enum() {
    PixelType::U8 => v128_store64_lane::<0>(v.0, to.cast()),
    PixelType::U16 => v128_store(
      to.cast(),
      i32x4_shl(i32x4_extend_low_i16x8(v.0), left as u32),
    ),
  }
}

#[inline(always)]
unsafe fn shift_left(v: I16X8, by: i8) -> I16X8 {
  I16X8(i16x8_shl(v.0, by as u32))
}

#[inline(always)]
unsafe fn round_shift_right(v: I16X8, by: i8) -> I16X8 {
  // Shifting by one less first keeps the rounding in 16 bits.
  let one = i16x8_splat(1);
  I16X8(i16x8_shr(i16x8_add(i16x8_shr(v.0, by as u32 - 1), one), 1))
}

#[inline(always)]
unsafe fn max_magnitude(peak: I16X8, v: I16X8) -> I16X8 {
  I16X8(u16x8_max(peak.0, i16x8_abs(v.0)))
}

#[inline(always)]
unsafe fn max_lane(v: I16X8) -> u16 {
  max_lane_u16(v.0)
}

#[inline(always)]
unsafe fn transpose(rows: &[I16X8; 8]) -> [I16X8; 8] {
  transpose8x8(rows.map(|v| v.0)).map(I16X8)
}

impl_forward_narrow!(allow(clippy::missing_safety_doc));

/// # Panics
///
/// - If called with an invalid combination of `tx_size` and `tx_type`
#[inline]
pub fn forward_transform<T: Coefficient>(
  input: &[i16], output: &mut [MaybeUninit<T>], stride: usize,
  tx_size: TxSize, tx_type: TxType, bd: usize, cpu: CpuFeatureLevel,
) {
  assert!(valid_av1_transform(tx_size, tx_type));
  if cpu >= CpuFeatureLevel::SIMD128 {
    // SAFETY: the target has the vectors and the transform is valid. The
    // kernel checks the lengths of `input` and `output`.
    let done = unsafe {
      forward_transform_narrow(input, output, stride, tx_size, tx_type, bd)
    };
    if done {
      return;
    }
  }
  rust::forward_transform(input, output, stride, tx_size, tx_type, bd, cpu);
}
