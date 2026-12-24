// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! The lane operations of the edge filters on SSE4.1.
//!
//! Four lanes fill the low half of a register; the high half holds nothing
//! of use, and nothing reads it. An edge has no more lanes for AVX2 to work
//! on, so that entry point is the same code in the three-operand encoding,
//! which saves the register copies.
//!
//! The operations carry no `target_feature` of their own, so that they can be
//! `inline(always)`. They are called only from the entry points, which do.

use super::{edge_sse_rust, edges, filter_edge_rust, Tally};
use crate::av1::enc::cpu_features::CpuFeatureLevel;
use crate::av1::enc::tiling::{PlaneRegion, PlaneRegionMut};
use crate::av1::enc::util::Pixel;
use std::arch::x86_64::*;
use std::mem::size_of;

/// Four samples, or a mask of them, in the low half.
pub(super) type U16x4 = __m128i;
/// Four sums of squares, or a mask of them.
pub(super) type U32x4 = __m128i;

pub(super) fn filter_edge<T: Pixel>(
  rec: &mut PlaneRegionMut<'_, T>, size: usize, vertical: bool, level: usize,
  bd: usize, cpu: CpuFeatureLevel,
) {
  if cpu >= CpuFeatureLevel::AVX2 {
    // SAFETY: The CPU has AVX2, and so SSE4.1.
    unsafe { filter_edge_avx2(rec, size, vertical, level, bd) }
  } else if cpu >= CpuFeatureLevel::SSE4_1 {
    // SAFETY: The CPU has SSE4.1.
    unsafe { filter_edge_sse4(rec, size, vertical, level, bd) }
  } else {
    filter_edge_rust(rec, size, vertical, level, bd, cpu)
  }
}

/// # Safety
///
/// The CPU has AVX2.
#[target_feature(enable = "avx2")]
unsafe fn filter_edge_avx2<T: Pixel>(
  rec: &mut PlaneRegionMut<'_, T>, size: usize, vertical: bool, level: usize,
  bd: usize,
) {
  edges::filter(rec, size, vertical, level, bd)
}

/// # Safety
///
/// The CPU has SSE4.1.
#[target_feature(enable = "sse4.1")]
unsafe fn filter_edge_sse4<T: Pixel>(
  rec: &mut PlaneRegionMut<'_, T>, size: usize, vertical: bool, level: usize,
  bd: usize,
) {
  edges::filter(rec, size, vertical, level, bd)
}

pub(super) fn edge_sse<T: Pixel>(
  rec: &PlaneRegion<'_, T>, src: &PlaneRegion<'_, T>, tally: &mut Tally,
  size: usize, vertical: bool, bd: usize, cpu: CpuFeatureLevel,
) {
  if cpu >= CpuFeatureLevel::AVX2 {
    // SAFETY: The CPU has AVX2, and so SSE4.1.
    unsafe { edge_sse_avx2(rec, src, tally, size, vertical, bd) }
  } else if cpu >= CpuFeatureLevel::SSE4_1 {
    // SAFETY: The CPU has SSE4.1.
    unsafe { edge_sse_sse4(rec, src, tally, size, vertical, bd) }
  } else {
    edge_sse_rust(rec, src, tally, size, vertical, bd, cpu)
  }
}

/// # Safety
///
/// The CPU has AVX2.
#[target_feature(enable = "avx2")]
unsafe fn edge_sse_avx2<T: Pixel>(
  rec: &PlaneRegion<'_, T>, src: &PlaneRegion<'_, T>, tally: &mut Tally,
  size: usize, vertical: bool, bd: usize,
) {
  edges::sse(rec, src, tally, size, vertical, bd)
}

/// # Safety
///
/// The CPU has SSE4.1.
#[target_feature(enable = "sse4.1")]
unsafe fn edge_sse_sse4<T: Pixel>(
  rec: &PlaneRegion<'_, T>, src: &PlaneRegion<'_, T>, tally: &mut Tally,
  size: usize, vertical: bool, bd: usize,
) {
  edges::sse(rec, src, tally, size, vertical, bd)
}

/// Reads four pixels at `ptr`.
#[inline(always)]
pub(super) unsafe fn load4<T: Pixel>(ptr: *const T) -> U16x4 {
  if size_of::<T>() == 1 {
    _mm_cvtepu8_epi16(_mm_cvtsi32_si128(ptr.cast::<i32>().read_unaligned()))
  } else {
    _mm_loadl_epi64(ptr.cast())
  }
}

/// Writes four pixels at `ptr`.
#[inline(always)]
pub(super) unsafe fn store4<T: Pixel>(ptr: *mut T, v: U16x4) {
  if size_of::<T>() == 1 {
    let bits = _mm_cvtsi128_si32(_mm_packus_epi16(v, v));
    ptr.cast::<i32>().write_unaligned(bits);
  } else {
    _mm_storel_epi64(ptr.cast(), v);
  }
}

#[inline(always)]
pub(super) unsafe fn transpose([a, b, c, d]: [U16x4; 4]) -> [U16x4; 4] {
  let ab = _mm_unpacklo_epi16(a, b);
  let cd = _mm_unpacklo_epi16(c, d);
  let low = _mm_unpacklo_epi32(ab, cd);
  let high = _mm_unpackhi_epi32(ab, cd);
  [low, _mm_srli_si128::<8>(low), high, _mm_srli_si128::<8>(high)]
}

#[inline(always)]
pub(super) unsafe fn splat(v: u16) -> U16x4 {
  _mm_set1_epi16(v as i16)
}

#[inline(always)]
pub(super) unsafe fn add(a: U16x4, b: U16x4) -> U16x4 {
  _mm_add_epi16(a, b)
}

#[inline(always)]
pub(super) unsafe fn sub(a: U16x4, b: U16x4) -> U16x4 {
  _mm_sub_epi16(a, b)
}

#[inline(always)]
pub(super) unsafe fn sub_saturating(a: U16x4, b: U16x4) -> U16x4 {
  _mm_subs_epu16(a, b)
}

#[inline(always)]
pub(super) unsafe fn abs_diff(a: U16x4, b: U16x4) -> U16x4 {
  _mm_or_si128(_mm_subs_epu16(a, b), _mm_subs_epu16(b, a))
}

#[inline(always)]
pub(super) unsafe fn min(a: U16x4, b: U16x4) -> U16x4 {
  _mm_min_epu16(a, b)
}

#[inline(always)]
pub(super) unsafe fn max(a: U16x4, b: U16x4) -> U16x4 {
  _mm_max_epu16(a, b)
}

/// Mask of `a <= b`.
#[inline(always)]
pub(super) unsafe fn at_most(a: U16x4, b: U16x4) -> U16x4 {
  _mm_cmpeq_epi16(_mm_subs_epu16(a, b), _mm_setzero_si128())
}

/// Mask of `a > b`.
#[inline(always)]
pub(super) unsafe fn above(a: U16x4, b: U16x4) -> U16x4 {
  _mm_xor_si128(at_most(a, b), _mm_set1_epi16(-1))
}

#[inline(always)]
pub(super) unsafe fn and(a: U16x4, b: U16x4) -> U16x4 {
  _mm_and_si128(a, b)
}

/// `a & !b`
#[inline(always)]
pub(super) unsafe fn and_not(a: U16x4, b: U16x4) -> U16x4 {
  _mm_andnot_si128(b, a)
}

#[inline(always)]
pub(super) unsafe fn shl<const S: i32>(v: U16x4) -> U16x4 {
  _mm_slli_epi16::<S>(v)
}

#[inline(always)]
pub(super) unsafe fn shr<const S: i32>(v: U16x4) -> U16x4 {
  _mm_srli_epi16::<S>(v)
}

/// Shifts right by `S`, to nearest. The sum with the rounding bit fits 16 bits.
#[inline(always)]
pub(super) unsafe fn round_shr<const S: i32>(v: U16x4) -> U16x4 {
  _mm_srli_epi16::<S>(_mm_add_epi16(v, _mm_set1_epi16(1 << (S - 1))))
}

#[inline(always)]
pub(super) unsafe fn shr_by(v: U16x4, shift: usize) -> U16x4 {
  _mm_srl_epi16(v, _mm_cvtsi32_si128(shift as i32))
}

/// The high half of the product.
#[inline(always)]
pub(super) unsafe fn high_product(a: U16x4, b: u16) -> U16x4 {
  _mm_mulhi_epu16(a, _mm_set1_epi16(b as i16))
}

/// Clamps signed lanes.
#[inline(always)]
pub(super) unsafe fn clamp_signed(v: U16x4, low: i16, high: i16) -> U16x4 {
  _mm_min_epi16(_mm_max_epi16(v, _mm_set1_epi16(low)), _mm_set1_epi16(high))
}

/// Shifts signed lanes right.
#[inline(always)]
pub(super) unsafe fn shr_signed<const S: i32>(v: U16x4) -> U16x4 {
  _mm_srai_epi16::<S>(v)
}

/// Halves signed lanes, with halves rounded up.
#[inline(always)]
pub(super) unsafe fn round_halve_signed(v: U16x4) -> U16x4 {
  _mm_srai_epi16::<1>(_mm_add_epi16(v, _mm_set1_epi16(1)))
}

/// `a + 3 * b`
#[inline(always)]
pub(super) unsafe fn add_triple(a: U16x4, b: U16x4) -> U16x4 {
  _mm_add_epi16(a, _mm_add_epi16(b, _mm_add_epi16(b, b)))
}

/// `a` where `mask` is set, `b` elsewhere.
#[inline(always)]
pub(super) unsafe fn select_lanes(mask: U16x4, a: U16x4, b: U16x4) -> U16x4 {
  _mm_blendv_epi8(b, a, mask)
}

#[inline(always)]
pub(super) unsafe fn any(mask: U16x4) -> bool {
  _mm_cvtsi128_si64(mask) != 0
}

#[inline(always)]
pub(super) unsafe fn all(mask: U16x4) -> bool {
  _mm_cvtsi128_si64(mask) == -1
}

#[inline(always)]
pub(super) unsafe fn lanes(v: U16x4) -> [u16; 4] {
  let mut out = [0; 4];
  _mm_storel_epi64(out.as_mut_ptr().cast(), v);
  out
}

#[inline(always)]
pub(super) unsafe fn zero_wide() -> U32x4 {
  _mm_setzero_si128()
}

/// Adds the square of `d` to `sum`.
#[inline(always)]
pub(super) unsafe fn add_square(sum: U32x4, d: U16x4) -> U32x4 {
  let (low, high) = (_mm_mullo_epi16(d, d), _mm_mulhi_epu16(d, d));
  _mm_add_epi32(sum, _mm_unpacklo_epi16(low, high))
}

#[inline(always)]
pub(super) unsafe fn widen_mask(mask: U16x4) -> U32x4 {
  _mm_unpacklo_epi16(mask, mask)
}

/// `a` where `mask` is set, `b` elsewhere.
#[inline(always)]
pub(super) unsafe fn select_wide(mask: U32x4, a: U32x4, b: U32x4) -> U32x4 {
  _mm_blendv_epi8(b, a, mask)
}

#[inline(always)]
pub(super) unsafe fn wide_lanes(v: U32x4) -> [u32; 4] {
  let mut out = [0; 4];
  _mm_storeu_si128(out.as_mut_ptr().cast(), v);
  out
}
