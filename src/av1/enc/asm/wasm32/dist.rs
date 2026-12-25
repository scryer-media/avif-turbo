// Copyright (c) 2026, The avif-turbo contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! The sums of absolute transformed differences. After the SSE4.1 kernels in
//! `crate::av1::enc::asm::x86::dist`.

pub use crate::av1::enc::dist::rust::{
  cdef_dist_kernel, get_weighted_sse, satd_of_sides,
};

use super::{transpose8x8, zip16, zip32, zip64};
use crate::av1::enc::cpu_features::CpuFeatureLevel;
use crate::av1::enc::dist::rust;
use crate::av1::enc::tiling::PlaneRegion;
use crate::av1::enc::util::{Pixel, PixelType};
use std::arch::wasm32::*;

/// A sample the kernels read.
///
/// # Safety
///
/// `p` points to the four or eight samples read.
trait Sample: Copy {
  unsafe fn load4(p: *const Self) -> v128;
  unsafe fn load8(p: *const Self) -> v128;
}

impl Sample for u8 {
  #[inline(always)]
  unsafe fn load4(p: *const u8) -> v128 {
    u16x8_extend_low_u8x16(v128_load32_zero(p.cast()))
  }

  #[inline(always)]
  unsafe fn load8(p: *const u8) -> v128 {
    u16x8_load_extend_u8x8(p)
  }
}

impl Sample for u16 {
  #[inline(always)]
  unsafe fn load4(p: *const u16) -> v128 {
    v128_load64_zero(p.cast())
  }

  #[inline(always)]
  unsafe fn load8(p: *const u16) -> v128 {
    v128_load(p.cast())
  }
}

/// Two blocks to compare, with strides in samples.
#[derive(Clone, Copy)]
struct Pair<S> {
  src: *const S,
  src_stride: usize,
  dst: *const S,
  dst_stride: usize,
}

impl<S: Sample> Pair<S> {
  /// The differences of four samples from column `x` of row `y`, and zeros.
  ///
  /// # Safety
  ///
  /// Both blocks have those samples.
  #[inline(always)]
  unsafe fn diff4(self, x: usize, y: usize) -> v128 {
    i16x8_sub(
      S::load4(self.src.add(y * self.src_stride + x)),
      S::load4(self.dst.add(y * self.dst_stride + x)),
    )
  }

  /// The differences of eight samples from column `x` of row `y`.
  ///
  /// # Safety
  ///
  /// Both blocks have those samples.
  #[inline(always)]
  unsafe fn diff8(self, x: usize, y: usize) -> v128 {
    i16x8_sub(
      S::load8(self.src.add(y * self.src_stride + x)),
      S::load8(self.dst.add(y * self.dst_stride + x)),
    )
  }
}

#[inline(always)]
fn butterfly(a: v128, b: v128) -> (v128, v128) {
  (i16x8_add(a, b), i16x8_sub(a, b))
}

/// `(|a + b| + |a - b|) / 2`, which is the larger magnitude, summed by pairs
/// into 32-bit lanes. The sums themselves could leave 16 bits.
#[inline(always)]
fn last_stage(a: v128, b: v128) -> v128 {
  i32x4_extadd_pairwise_i16x8(i16x8_max(i16x8_abs(a), i16x8_abs(b)))
}

/// Half the sums of the magnitudes of two 4x4 transforms, one in each half of
/// the rows. Differences of 12-bit samples fit: 8 * 4095 is below 2^15.
#[inline(always)]
fn hadamard4x4x2(rows: [v128; 4]) -> v128 {
  let (a0, a1) = butterfly(rows[0], rows[1]);
  let (a2, a3) = butterfly(rows[2], rows[3]);
  let (b0, b2) = butterfly(a0, a2);
  let (b1, b3) = butterfly(a1, a3);

  let (lo01, hi01) = zip16(b0, b1);
  let (lo23, hi23) = zip16(b2, b3);
  // Two columns of one transform in each
  let (left01, left23) = zip32(lo01, lo23);
  let (right01, right23) = zip32(hi01, hi23);
  let (c0, c1) = zip64(left01, right01);
  let (c2, c3) = zip64(left23, right23);

  let (d0, d1) = butterfly(c0, c1);
  let (d2, d3) = butterfly(c2, c3);
  i32x4_add(last_stage(d0, d2), last_stage(d1, d3))
}

/// Half the sum of the magnitudes of an 8x8 transform. Differences of 10-bit
/// samples fit: 32 * 1023 is below 2^15.
#[inline(always)]
fn hadamard8x8(r: [v128; 8]) -> v128 {
  let first_stages = |r: [v128; 8]| {
    let (a0, a1) = butterfly(r[0], r[1]);
    let (a2, a3) = butterfly(r[2], r[3]);
    let (a4, a5) = butterfly(r[4], r[5]);
    let (a6, a7) = butterfly(r[6], r[7]);
    let (b0, b2) = butterfly(a0, a2);
    let (b1, b3) = butterfly(a1, a3);
    let (b4, b6) = butterfly(a4, a6);
    let (b5, b7) = butterfly(a5, a7);
    [(b0, b4), (b1, b5), (b2, b6), (b3, b7)]
  };
  let [(c0, c4), (c1, c5), (c2, c6), (c3, c7)] =
    first_stages(r).map(|(a, b)| butterfly(a, b));
  let columns = transpose8x8([c0, c1, c2, c3, c4, c5, c6, c7]);
  let [a, b, c, d] = first_stages(columns).map(|(a, b)| last_stage(a, b));
  i32x4_add(i32x4_add(a, b), i32x4_add(c, d))
}

/// `rust::get_satd` for a block whose sides are multiples of the transform's
/// size, of samples of at most ten bits, or twelve if a side is four long.
///
/// # Safety
///
/// Both blocks of `p` hold `w` by `h` samples.
#[inline(always)]
unsafe fn satd<S: Sample>(p: Pair<S>, w: usize, h: usize) -> u32 {
  // Half the sum: at most 2^18 for 64 samples of 10 bits, so 2^26 for the
  // largest block.
  let zero = i32x4_splat(0);
  let mut sum = zero;
  let log_size: u32 = if w == 4 {
    for y in (0..h).step_by(8) {
      let mut rows = [zero; 4];
      for (i, row) in rows.iter_mut().enumerate() {
        let below = if h > 4 { p.diff4(0, y + 4 + i) } else { zero };
        *row = i64x2_shuffle::<0, 2>(p.diff4(0, y + i), below);
      }
      sum = i32x4_add(sum, hadamard4x4x2(rows));
    }
    2
  } else if h == 4 {
    for x in (0..w).step_by(8) {
      let mut rows = [zero; 4];
      for (y, row) in rows.iter_mut().enumerate() {
        *row = p.diff8(x, y);
      }
      sum = i32x4_add(sum, hadamard4x4x2(rows));
    }
    2
  } else {
    for y in (0..h).step_by(8) {
      for x in (0..w).step_by(8) {
        let mut rows = [zero; 8];
        for (i, row) in rows.iter_mut().enumerate() {
          *row = p.diff8(x, y + i);
        }
        sum = i32x4_add(sum, hadamard8x8(rows));
      }
    }
    3
  };
  let sum = i32x4_add(sum, i64x2_shuffle::<1, 0>(sum, sum));
  let sum = i32x4_extract_lane::<0>(sum) + i32x4_extract_lane::<1>(sum);
  (2 * sum as u32 + (1 << log_size >> 1)) >> log_size
}

/// Sum of absolute transformed differences over a block of up to 128 by 128
/// samples.
///
/// # Panics
///
/// - If a region is smaller than the block
#[inline]
pub fn get_satd<T: Pixel>(
  plane_org: &PlaneRegion<'_, T>, plane_ref: &PlaneRegion<'_, T>, w: usize,
  h: usize, bit_depth: usize, cpu: CpuFeatureLevel,
) -> u32 {
  assert!(w <= 128 && h <= 128);
  assert!(plane_org.rect().width >= w && plane_org.rect().height >= h);
  assert!(plane_ref.rect().width >= w && plane_ref.rect().height >= h);

  let side = w.min(h);
  let whole = if side == 4 {
    (w == 4 || w % 8 == 0) && (h == 4 || h % 8 == 0)
  } else {
    side > 0 && w % 8 == 0 && h % 8 == 0 && bit_depth <= 10
  };
  if cpu < CpuFeatureLevel::SIMD128 || !whole {
    return rust::get_satd(plane_org, plane_ref, w, h, bit_depth, cpu);
  }

  let (src, src_stride) = (plane_org.data_ptr(), plane_org.plane_cfg.stride);
  let (dst, dst_stride) = (plane_ref.data_ptr(), plane_ref.plane_cfg.stride);
  // SAFETY: the pointers are to the first sample of regions checked above to
  // hold the block, whose rows are a stride apart, and `T` is the type its
  // pixel type names.
  unsafe {
    match T::type_enum() {
      PixelType::U8 => {
        let (src, dst) = (src.cast::<u8>(), dst.cast::<u8>());
        satd(Pair { src, src_stride, dst, dst_stride }, w, h)
      }
      PixelType::U16 => {
        let (src, dst) = (src.cast::<u16>(), dst.cast::<u16>());
        satd(Pair { src, src_stride, dst, dst_stride }, w, h)
      }
    }
  }
}
