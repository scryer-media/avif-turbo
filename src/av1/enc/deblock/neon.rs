// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! The lane operations of the edge filters on NEON.

use super::{edge_sse_rust, edges, filter_edge_rust, Tally};
use crate::av1::enc::cpu_features::CpuFeatureLevel;
use crate::av1::enc::tiling::{PlaneRegion, PlaneRegionMut};
use crate::av1::enc::util::Pixel;
use std::arch::aarch64::*;
use std::mem::size_of;

/// Four samples, or a mask of them.
pub(super) type U16x4 = uint16x4_t;
/// Four sums of squares, or a mask of them.
pub(super) type U32x4 = uint32x4_t;

pub(super) fn filter_edge<T: Pixel>(
  rec: &mut PlaneRegionMut<'_, T>, size: usize, vertical: bool, level: usize,
  bd: usize, cpu: CpuFeatureLevel,
) {
  if cpu < CpuFeatureLevel::NEON {
    return filter_edge_rust(rec, size, vertical, level, bd, cpu);
  }
  // SAFETY: NEON is part of the AArch64 baseline.
  unsafe { edges::filter(rec, size, vertical, level, bd) }
}

pub(super) fn edge_sse<T: Pixel>(
  rec: &PlaneRegion<'_, T>, src: &PlaneRegion<'_, T>, tally: &mut Tally,
  size: usize, vertical: bool, bd: usize, cpu: CpuFeatureLevel,
) {
  if cpu < CpuFeatureLevel::NEON {
    return edge_sse_rust(rec, src, tally, size, vertical, bd, cpu);
  }
  // SAFETY: NEON is part of the AArch64 baseline.
  unsafe { edges::sse(rec, src, tally, size, vertical, bd) }
}

/// Reads four pixels at `ptr`.
#[inline(always)]
pub(super) unsafe fn load4<T: Pixel>(ptr: *const T) -> U16x4 {
  if size_of::<T>() == 1 {
    let bits = ptr.cast::<u32>().read_unaligned();
    vget_low_u16(vmovl_u8(vcreate_u8(u64::from(bits))))
  } else {
    vld1_u16(ptr.cast())
  }
}

/// Writes four pixels at `ptr`.
#[inline(always)]
pub(super) unsafe fn store4<T: Pixel>(ptr: *mut T, v: U16x4) {
  if size_of::<T>() == 1 {
    let bytes = vmovn_u16(vcombine_u16(v, v));
    let bits = vget_lane_u32::<0>(vreinterpret_u32_u8(bytes));
    ptr.cast::<u32>().write_unaligned(bits);
  } else {
    vst1_u16(ptr.cast(), v);
  }
}

#[inline(always)]
pub(super) unsafe fn transpose([a, b, c, d]: [U16x4; 4]) -> [U16x4; 4] {
  let ab = vtrn_u16(a, b);
  let cd = vtrn_u16(c, d);
  let even = vtrn_u32(vreinterpret_u32_u16(ab.0), vreinterpret_u32_u16(cd.0));
  let odd = vtrn_u32(vreinterpret_u32_u16(ab.1), vreinterpret_u32_u16(cd.1));
  [
    vreinterpret_u16_u32(even.0),
    vreinterpret_u16_u32(odd.0),
    vreinterpret_u16_u32(even.1),
    vreinterpret_u16_u32(odd.1),
  ]
}

#[inline(always)]
pub(super) unsafe fn splat(v: u16) -> U16x4 {
  vdup_n_u16(v)
}

#[inline(always)]
pub(super) unsafe fn add(a: U16x4, b: U16x4) -> U16x4 {
  vadd_u16(a, b)
}

#[inline(always)]
pub(super) unsafe fn sub(a: U16x4, b: U16x4) -> U16x4 {
  vsub_u16(a, b)
}

#[inline(always)]
pub(super) unsafe fn sub_saturating(a: U16x4, b: U16x4) -> U16x4 {
  vqsub_u16(a, b)
}

#[inline(always)]
pub(super) unsafe fn abs_diff(a: U16x4, b: U16x4) -> U16x4 {
  vabd_u16(a, b)
}

#[inline(always)]
pub(super) unsafe fn min(a: U16x4, b: U16x4) -> U16x4 {
  vmin_u16(a, b)
}

#[inline(always)]
pub(super) unsafe fn max(a: U16x4, b: U16x4) -> U16x4 {
  vmax_u16(a, b)
}

/// Mask of `a <= b`.
#[inline(always)]
pub(super) unsafe fn at_most(a: U16x4, b: U16x4) -> U16x4 {
  vcle_u16(a, b)
}

/// Mask of `a > b`.
#[inline(always)]
pub(super) unsafe fn above(a: U16x4, b: U16x4) -> U16x4 {
  vcgt_u16(a, b)
}

#[inline(always)]
pub(super) unsafe fn and(a: U16x4, b: U16x4) -> U16x4 {
  vand_u16(a, b)
}

/// `a & !b`
#[inline(always)]
pub(super) unsafe fn and_not(a: U16x4, b: U16x4) -> U16x4 {
  vbic_u16(a, b)
}

#[inline(always)]
pub(super) unsafe fn shl<const S: i32>(v: U16x4) -> U16x4 {
  vshl_n_u16::<S>(v)
}

#[inline(always)]
pub(super) unsafe fn shr<const S: i32>(v: U16x4) -> U16x4 {
  vshr_n_u16::<S>(v)
}

/// Shifts right by `S`, to nearest. The sum with the rounding bit fits 16 bits.
#[inline(always)]
pub(super) unsafe fn round_shr<const S: i32>(v: U16x4) -> U16x4 {
  vrshr_n_u16::<S>(v)
}

#[inline(always)]
pub(super) unsafe fn shr_by(v: U16x4, shift: usize) -> U16x4 {
  vshl_u16(v, vdup_n_s16(-(shift as i16)))
}

/// The high half of the product.
#[inline(always)]
pub(super) unsafe fn high_product(a: U16x4, b: u16) -> U16x4 {
  vshrn_n_u32::<16>(vmull_n_u16(a, b))
}

/// Clamps signed lanes.
#[inline(always)]
pub(super) unsafe fn clamp_signed(v: U16x4, low: i16, high: i16) -> U16x4 {
  let v = vmax_s16(vreinterpret_s16_u16(v), vdup_n_s16(low));
  vreinterpret_u16_s16(vmin_s16(v, vdup_n_s16(high)))
}

/// Shifts signed lanes right.
#[inline(always)]
pub(super) unsafe fn shr_signed<const S: i32>(v: U16x4) -> U16x4 {
  vreinterpret_u16_s16(vshr_n_s16::<S>(vreinterpret_s16_u16(v)))
}

/// Halves signed lanes, with halves rounded up.
#[inline(always)]
pub(super) unsafe fn round_halve_signed(v: U16x4) -> U16x4 {
  vreinterpret_u16_s16(vrshr_n_s16::<1>(vreinterpret_s16_u16(v)))
}

/// `a + 3 * b`
#[inline(always)]
pub(super) unsafe fn add_triple(a: U16x4, b: U16x4) -> U16x4 {
  vmla_n_u16(a, b, 3)
}

/// `a` where `mask` is set, `b` elsewhere.
#[inline(always)]
pub(super) unsafe fn select_lanes(mask: U16x4, a: U16x4, b: U16x4) -> U16x4 {
  vbsl_u16(mask, a, b)
}

#[inline(always)]
pub(super) unsafe fn any(mask: U16x4) -> bool {
  vget_lane_u64::<0>(vreinterpret_u64_u16(mask)) != 0
}

#[inline(always)]
pub(super) unsafe fn all(mask: U16x4) -> bool {
  vget_lane_u64::<0>(vreinterpret_u64_u16(mask)) == u64::MAX
}

#[inline(always)]
pub(super) unsafe fn lanes(v: U16x4) -> [u16; 4] {
  let mut out = [0; 4];
  vst1_u16(out.as_mut_ptr(), v);
  out
}

#[inline(always)]
pub(super) unsafe fn zero_wide() -> U32x4 {
  vdupq_n_u32(0)
}

/// Adds the square of `d` to `sum`.
#[inline(always)]
pub(super) unsafe fn add_square(sum: U32x4, d: U16x4) -> U32x4 {
  vmlal_u16(sum, d, d)
}

#[inline(always)]
pub(super) unsafe fn widen_mask(mask: U16x4) -> U32x4 {
  vreinterpretq_u32_s32(vmovl_s16(vreinterpret_s16_u16(mask)))
}

/// `a` where `mask` is set, `b` elsewhere.
#[inline(always)]
pub(super) unsafe fn select_wide(mask: U32x4, a: U32x4, b: U32x4) -> U32x4 {
  vbslq_u32(mask, a, b)
}

#[inline(always)]
pub(super) unsafe fn wide_lanes(v: U32x4) -> [u32; 4] {
  let mut out = [0; 4];
  vst1q_u32(out.as_mut_ptr(), v);
  out
}
