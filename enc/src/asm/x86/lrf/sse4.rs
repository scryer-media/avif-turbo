// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! The rows of the self-guided filter on SSE4.1, for processors without AVX2.
//!
//! Each kernel takes four pixels at a time and leaves the rest of its row to
//! the portable code.

use super::{rust, X_BY_XPLUS1};
use crate::frame::PlaneSlice;
use crate::lrf::{
  SGRPROJ_MTABLE_BITS, SGRPROJ_RECIP_BITS, SGRPROJ_RST_BITS, SGRPROJ_SGR_BITS,
};
use crate::util::Pixel;
use std::arch::x86_64::*;
use std::mem::size_of;

/// The four values from `x` on.
///
/// # Safety
///
/// The CPU has SSE4.1.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn load(row: &[u32], x: usize) -> __m128i {
  // SAFETY: The slice has the four values read.
  _mm_loadu_si128(row[x..x + 4].as_ptr().cast())
}

/// # Safety
///
/// The CPU has SSE4.1.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn store(row: &mut [u32], x: usize, v: __m128i) {
  // SAFETY: The slice has room for the four values written.
  _mm_storeu_si128(row[x..x + 4].as_mut_ptr().cast(), v);
}

/// The four samples from `x` on, in 32-bit lanes.
///
/// # Safety
///
/// The CPU has SSE4.1.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn load_samples<T: Pixel>(line: &[T], x: usize) -> __m128i {
  // SAFETY: The slice has the four samples read.
  let p = line[x..x + 4].as_ptr();
  if size_of::<T>() == 1 {
    _mm_cvtepu8_epi32(_mm_cvtsi32_si128(p.cast::<i32>().read_unaligned()))
  } else {
    _mm_cvtepu16_epi32(_mm_loadl_epi64(p.cast()))
  }
}

/// Shifts right by `S`, to nearest.
///
/// # Safety
///
/// The CPU has SSE4.1.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn round_shr<const S: i32>(v: __m128i) -> __m128i {
  _mm_srli_epi32::<S>(_mm_add_epi32(v, _mm_set1_epi32(1 << (S - 1))))
}

/// Shifts right by `shift`, which may be zero, to nearest.
///
/// # Safety
///
/// The CPU has SSE4.1.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn round_shr_by(v: __m128i, shift: usize) -> __m128i {
  let half = _mm_set1_epi32(1 << shift >> 1);
  _mm_srl_epi32(_mm_add_epi32(v, half), _mm_cvtsi32_si128(shift as i32))
}

/// Sums of the boxes of `d` by `d` samples at `x..x + 4`, from the corners
/// in the integral image: `top` is the row at the top of the boxes and
/// `bottom` the row `d` below it. The arithmetic wraps, as the image does.
///
/// # Safety
///
/// The CPU has SSE4.1.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn box_sums(
  top: &[u32], bottom: &[u32], x: usize, d: usize,
) -> __m128i {
  _mm_sub_epi32(
    _mm_add_epi32(load(top, x), load(bottom, x + d)),
    _mm_add_epi32(load(bottom, x), load(top, x + d)),
  )
}

/// Portable: `sgrproj_box_ab_internal`, for boxes of radius `r`.
///
/// # Safety
///
/// The CPU has SSE4.1.
#[target_feature(enable = "sse4.1")]
pub(super) unsafe fn box_ab<const BD: usize>(
  r: usize, af: &mut [u32], bf: &mut [u32], iimg: &[u32], iimg_sq: &[u32],
  iimg_stride: usize, y: usize, stripe_w: usize, s: u32,
) {
  let d = r * 2 + 1;
  let n = _mm_set1_epi32((d * d) as i32);
  let one_over_n = _mm_set1_epi32(if r == 1 { 455 } else { 164 });
  let width = stripe_w + 2;
  let row = |y: usize| y * iimg_stride..y * iimg_stride + width + d;
  let (top, bottom) = (&iimg[row(y)], &iimg[row(y + d)]);
  let (top_sq, bottom_sq) = (&iimg_sq[row(y)], &iimg_sq[row(y + d)]);

  let mut x = 0;
  while x + 4 <= width {
    let sum = box_sums(top, bottom, x, d);
    let ssq = box_sums(top_sq, bottom_sq, x, d);
    // At most 25 * 256, so its square is that of a signed 16-bit value.
    let scaled_sum = round_shr_by(sum, BD - 8);
    let scaled_ssq = round_shr_by(ssq, 2 * (BD - 8));
    let p = _mm_sub_epi32(
      _mm_mullo_epi32(scaled_ssq, n),
      _mm_madd_epi16(scaled_sum, scaled_sum),
    );
    let p = _mm_max_epi32(p, _mm_setzero_si128());
    let z = round_shr::<{ SGRPROJ_MTABLE_BITS as i32 }>(_mm_mullo_epi32(
      p,
      _mm_set1_epi32(s as i32),
    ));
    let z = _mm_min_epu32(z, _mm_set1_epi32(255));
    let a = _mm_setr_epi32(
      X_BY_XPLUS1[_mm_extract_epi32::<0>(z) as usize] as i32,
      X_BY_XPLUS1[_mm_extract_epi32::<1>(z) as usize] as i32,
      X_BY_XPLUS1[_mm_extract_epi32::<2>(z) as usize] as i32,
      X_BY_XPLUS1[_mm_extract_epi32::<3>(z) as usize] as i32,
    );
    let rest = _mm_sub_epi32(_mm_set1_epi32(1 << SGRPROJ_SGR_BITS), a);
    // Below 1 << 32 at 12 bits: 255 * 25 * 4095 * 164.
    let b = _mm_mullo_epi32(_mm_mullo_epi32(rest, sum), one_over_n);
    store(af, x, a);
    store(bf, x, round_shr::<{ SGRPROJ_RECIP_BITS as i32 }>(b));
    x += 4;
  }
  rust::sgrproj_box_ab_internal::<BD>(
    r,
    af,
    bf,
    iimg,
    iimg_sq,
    iimg_stride,
    x,
    y,
    stripe_w,
    s,
  );
}

/// # Safety
///
/// The CPU has SSE4.1.
#[target_feature(enable = "sse4.1")]
pub(super) unsafe fn box_f_r0<T: Pixel>(
  f: &mut [u32], y: usize, w: usize, cdeffed: &PlaneSlice<T>,
) {
  let line = &cdeffed.row(y)[..w];
  let mut x = 0;
  while x + 4 <= w {
    let px = load_samples(line, x);
    store(f, x, _mm_slli_epi32::<{ SGRPROJ_RST_BITS as i32 }>(px));
    x += 4;
  }
  rust::sgrproj_box_f_r0_internal(f, x, y, w, cdeffed);
}

/// Three rows weighted 3, 4, 3 / 4, 4, 4 / 3, 4, 3.
///
/// # Safety
///
/// The CPU has SSE4.1.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn weigh_r1(rows: &[&[u32]; 3], x: usize) -> __m128i {
  let [top, mid, bottom] = *rows;
  let corners = _mm_add_epi32(
    _mm_add_epi32(load(top, x), load(top, x + 2)),
    _mm_add_epi32(load(bottom, x), load(bottom, x + 2)),
  );
  let cross = _mm_add_epi32(
    _mm_add_epi32(load(top, x + 1), load(bottom, x + 1)),
    _mm_add_epi32(
      _mm_add_epi32(load(mid, x), load(mid, x + 2)),
      load(mid, x + 1),
    ),
  );
  let all = _mm_add_epi32(corners, cross);
  _mm_sub_epi32(_mm_slli_epi32::<2>(all), corners)
}

/// # Safety
///
/// The CPU has SSE4.1.
#[target_feature(enable = "sse4.1")]
pub(super) unsafe fn box_f_r1<T: Pixel>(
  af: &[&[u32]; 3], bf: &[&[u32]; 3], f: &mut [u32], y: usize, w: usize,
  cdeffed: &PlaneSlice<T>,
) {
  const SHIFT: i32 = (5 + SGRPROJ_SGR_BITS - SGRPROJ_RST_BITS) as i32;
  let line = &cdeffed.row(y)[..w];
  let mut x = 0;
  while x + 4 <= w {
    let v = _mm_mullo_epi32(weigh_r1(af, x), load_samples(line, x));
    store(f, x, round_shr::<SHIFT>(_mm_add_epi32(v, weigh_r1(bf, x))));
    x += 4;
  }
  rust::sgrproj_box_f_r1_internal(af, bf, f, x, y, w, cdeffed);
}

/// One row weighted 5, 6, 5.
///
/// # Safety
///
/// The CPU has SSE4.1.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn weigh_r2(row: &[u32], x: usize) -> __m128i {
  let mid = load(row, x + 1);
  let all = _mm_add_epi32(_mm_add_epi32(load(row, x), load(row, x + 2)), mid);
  _mm_add_epi32(_mm_add_epi32(_mm_slli_epi32::<2>(all), all), mid)
}

/// # Safety
///
/// The CPU has SSE4.1.
#[target_feature(enable = "sse4.1")]
pub(super) unsafe fn box_f_r2<T: Pixel>(
  af: &[&[u32]; 2], bf: &[&[u32]; 2], f0: &mut [u32], f1: &mut [u32],
  y: usize, w: usize, cdeffed: &PlaneSlice<T>,
) {
  const SHIFT: i32 = (5 + SGRPROJ_SGR_BITS - SGRPROJ_RST_BITS) as i32;
  let line0 = &cdeffed.row(y)[..w];
  let line1 = &cdeffed.row(y + 1)[..w];
  let mut x = 0;
  while x + 4 <= w {
    let (a0, a1) = (weigh_r2(af[0], x), weigh_r2(af[1], x));
    let (b0, b1) = (weigh_r2(bf[0], x), weigh_r2(bf[1], x));
    let v0 = _mm_mullo_epi32(_mm_add_epi32(a0, a1), load_samples(line0, x));
    let v0 = _mm_add_epi32(v0, _mm_add_epi32(b0, b1));
    let v1 = _mm_mullo_epi32(a1, load_samples(line1, x));
    let v1 = _mm_add_epi32(v1, b1);
    store(f0, x, round_shr::<SHIFT>(v0));
    store(f1, x, round_shr::<{ SHIFT - 1 }>(v1));
    x += 4;
  }
  rust::sgrproj_box_f_r2_internal(af, bf, f0, f1, x, y, w, cdeffed);
}
