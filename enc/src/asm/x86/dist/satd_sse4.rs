// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! The sums of absolute transformed differences on SSE4.1, for processors
//! without AVX2.

use std::arch::x86_64::*;

/// A sample the kernels read.
///
/// # Safety
///
/// `p` points to the four or eight samples read, and the CPU has SSE4.1.
trait Sample: Copy {
  unsafe fn load4(p: *const Self) -> __m128i;
  unsafe fn load8(p: *const Self) -> __m128i;
}

impl Sample for u8 {
  #[target_feature(enable = "sse4.1")]
  #[inline]
  unsafe fn load4(p: *const u8) -> __m128i {
    _mm_cvtepu8_epi16(_mm_cvtsi32_si128((p as *const i32).read_unaligned()))
  }

  #[target_feature(enable = "sse4.1")]
  #[inline]
  unsafe fn load8(p: *const u8) -> __m128i {
    _mm_cvtepu8_epi16(_mm_loadl_epi64(p as *const __m128i))
  }
}

impl Sample for u16 {
  #[target_feature(enable = "sse4.1")]
  #[inline]
  unsafe fn load4(p: *const u16) -> __m128i {
    _mm_loadl_epi64(p as *const __m128i)
  }

  #[target_feature(enable = "sse4.1")]
  #[inline]
  unsafe fn load8(p: *const u16) -> __m128i {
    _mm_loadu_si128(p as *const __m128i)
  }
}

/// Two blocks to compare, with strides in bytes.
#[derive(Clone, Copy)]
struct Pair<S> {
  src: *const S,
  src_stride: isize,
  dst: *const S,
  dst_stride: isize,
}

impl<S: Sample> Pair<S> {
  /// The pointers to column `x` of row `y`.
  ///
  /// # Safety
  ///
  /// Both blocks have that sample.
  #[inline(always)]
  unsafe fn at(self, x: usize, y: usize) -> (*const S, *const S) {
    let (src, dst) = (self.src as *const u8, self.dst as *const u8);
    (
      (src.offset(y as isize * self.src_stride) as *const S).add(x),
      (dst.offset(y as isize * self.dst_stride) as *const S).add(x),
    )
  }

  /// The differences of four samples from column `x` of row `y`, and zeros.
  ///
  /// # Safety
  ///
  /// Both blocks have those samples, and the CPU has SSE4.1.
  #[target_feature(enable = "sse4.1")]
  #[inline]
  unsafe fn diff4(self, x: usize, y: usize) -> __m128i {
    let (src, dst) = self.at(x, y);
    _mm_sub_epi16(S::load4(src), S::load4(dst))
  }

  /// The differences of eight samples from column `x` of row `y`.
  ///
  /// # Safety
  ///
  /// Both blocks have those samples, and the CPU has SSE4.1.
  #[target_feature(enable = "sse4.1")]
  #[inline]
  unsafe fn diff8(self, x: usize, y: usize) -> __m128i {
    let (src, dst) = self.at(x, y);
    _mm_sub_epi16(S::load8(src), S::load8(dst))
  }
}

#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn butterfly(a: __m128i, b: __m128i) -> (__m128i, __m128i) {
  (_mm_add_epi16(a, b), _mm_sub_epi16(a, b))
}

#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn butterfly32(a: __m128i, b: __m128i) -> (__m128i, __m128i) {
  (_mm_add_epi32(a, b), _mm_sub_epi32(a, b))
}

/// `(|a + b| + |a - b|) / 2`, which is the larger magnitude, summed by pairs
/// into 32-bit lanes. The sums themselves could leave 16 bits.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn last_stage(a: __m128i, b: __m128i) -> __m128i {
  let max = _mm_max_epi16(_mm_abs_epi16(a), _mm_abs_epi16(b));
  _mm_madd_epi16(max, _mm_set1_epi16(1))
}

/// `last_stage` on 32-bit lanes.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn last_stage32(a: __m128i, b: __m128i) -> __m128i {
  _mm_max_epi32(_mm_abs_epi32(a), _mm_abs_epi32(b))
}

/// Half the sums of the magnitudes of two 4x4 transforms, one in each half of
/// the rows. Differences of 12-bit samples fit: 8 * 4095 is below 2^15.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn hadamard4x4x2(rows: [__m128i; 4]) -> __m128i {
  let (a0, a1) = butterfly(rows[0], rows[1]);
  let (a2, a3) = butterfly(rows[2], rows[3]);
  let (b0, b2) = butterfly(a0, a2);
  let (b1, b3) = butterfly(a1, a3);

  let lo01 = _mm_unpacklo_epi16(b0, b1);
  let lo23 = _mm_unpacklo_epi16(b2, b3);
  let hi01 = _mm_unpackhi_epi16(b0, b1);
  let hi23 = _mm_unpackhi_epi16(b2, b3);
  // Two columns of one transform in each
  let left01 = _mm_unpacklo_epi32(lo01, lo23);
  let left23 = _mm_unpackhi_epi32(lo01, lo23);
  let right01 = _mm_unpacklo_epi32(hi01, hi23);
  let right23 = _mm_unpackhi_epi32(hi01, hi23);
  let c0 = _mm_unpacklo_epi64(left01, right01);
  let c1 = _mm_unpackhi_epi64(left01, right01);
  let c2 = _mm_unpacklo_epi64(left23, right23);
  let c3 = _mm_unpackhi_epi64(left23, right23);

  let (d0, d1) = butterfly(c0, c1);
  let (d2, d3) = butterfly(c2, c3);
  _mm_add_epi32(last_stage(d0, d2), last_stage(d1, d3))
}

/// The first pass of the 8x8 transform, and the transpose.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn hadamard8_columns(r: [__m128i; 8]) -> [__m128i; 8] {
  let (a0, a1) = butterfly(r[0], r[1]);
  let (a2, a3) = butterfly(r[2], r[3]);
  let (a4, a5) = butterfly(r[4], r[5]);
  let (a6, a7) = butterfly(r[6], r[7]);
  let (b0, b2) = butterfly(a0, a2);
  let (b1, b3) = butterfly(a1, a3);
  let (b4, b6) = butterfly(a4, a6);
  let (b5, b7) = butterfly(a5, a7);
  let (c0, c4) = butterfly(b0, b4);
  let (c1, c5) = butterfly(b1, b5);
  let (c2, c6) = butterfly(b2, b6);
  let (c3, c7) = butterfly(b3, b7);

  let lo01 = _mm_unpacklo_epi16(c0, c1);
  let hi01 = _mm_unpackhi_epi16(c0, c1);
  let lo23 = _mm_unpacklo_epi16(c2, c3);
  let hi23 = _mm_unpackhi_epi16(c2, c3);
  let lo45 = _mm_unpacklo_epi16(c4, c5);
  let hi45 = _mm_unpackhi_epi16(c4, c5);
  let lo67 = _mm_unpacklo_epi16(c6, c7);
  let hi67 = _mm_unpackhi_epi16(c6, c7);

  let top01 = _mm_unpacklo_epi32(lo01, lo23);
  let top23 = _mm_unpackhi_epi32(lo01, lo23);
  let top45 = _mm_unpacklo_epi32(hi01, hi23);
  let top67 = _mm_unpackhi_epi32(hi01, hi23);
  let bottom01 = _mm_unpacklo_epi32(lo45, lo67);
  let bottom23 = _mm_unpackhi_epi32(lo45, lo67);
  let bottom45 = _mm_unpacklo_epi32(hi45, hi67);
  let bottom67 = _mm_unpackhi_epi32(hi45, hi67);

  [
    _mm_unpacklo_epi64(top01, bottom01),
    _mm_unpackhi_epi64(top01, bottom01),
    _mm_unpacklo_epi64(top23, bottom23),
    _mm_unpackhi_epi64(top23, bottom23),
    _mm_unpacklo_epi64(top45, bottom45),
    _mm_unpackhi_epi64(top45, bottom45),
    _mm_unpacklo_epi64(top67, bottom67),
    _mm_unpackhi_epi64(top67, bottom67),
  ]
}

/// The second pass of the 8x8 transform: half the sum of the magnitudes.
/// Differences of 10-bit samples fit: 32 * 1023 is below 2^15.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn hadamard8_rows(c: [__m128i; 8]) -> __m128i {
  let (a0, a1) = butterfly(c[0], c[1]);
  let (a2, a3) = butterfly(c[2], c[3]);
  let (a4, a5) = butterfly(c[4], c[5]);
  let (a6, a7) = butterfly(c[6], c[7]);
  let (b0, b2) = butterfly(a0, a2);
  let (b1, b3) = butterfly(a1, a3);
  let (b4, b6) = butterfly(a4, a6);
  let (b5, b7) = butterfly(a5, a7);
  _mm_add_epi32(
    _mm_add_epi32(last_stage(b0, b4), last_stage(b1, b5)),
    _mm_add_epi32(last_stage(b2, b6), last_stage(b3, b7)),
  )
}

/// `hadamard8_rows` on the low half of each column, in 32-bit lanes for the
/// differences of 12-bit samples.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn hadamard8_rows32(c: [__m128i; 8]) -> __m128i {
  let (a0, a1) =
    butterfly32(_mm_cvtepi16_epi32(c[0]), _mm_cvtepi16_epi32(c[1]));
  let (a2, a3) =
    butterfly32(_mm_cvtepi16_epi32(c[2]), _mm_cvtepi16_epi32(c[3]));
  let (a4, a5) =
    butterfly32(_mm_cvtepi16_epi32(c[4]), _mm_cvtepi16_epi32(c[5]));
  let (a6, a7) =
    butterfly32(_mm_cvtepi16_epi32(c[6]), _mm_cvtepi16_epi32(c[7]));
  let (b0, b2) = butterfly32(a0, a2);
  let (b1, b3) = butterfly32(a1, a3);
  let (b4, b6) = butterfly32(a4, a6);
  let (b5, b7) = butterfly32(a5, a7);
  _mm_add_epi32(
    _mm_add_epi32(last_stage32(b0, b4), last_stage32(b1, b5)),
    _mm_add_epi32(last_stage32(b2, b6), last_stage32(b3, b7)),
  )
}

/// `rust::get_satd` for a block that is a multiple of the transform's size.
/// `DEEP` is set for samples of more than ten bits.
///
/// # Safety
///
/// Both blocks of `p` hold `w` by `h` samples, both are one of the block
/// sizes of AV1, and the CPU has SSE4.1.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn satd<S: Sample, const DEEP: bool>(
  p: Pair<S>, w: usize, h: usize,
) -> u32 {
  // Half the sum: at most 2^20 for 64 samples of 12 bits, so 2^28 for the
  // largest block.
  let mut sum = _mm_setzero_si128();
  let zero = _mm_setzero_si128();
  let log_size: u32 = if w.min(h) == 4 {
    if w == 4 {
      for y in (0..h).step_by(8) {
        let mut rows = [zero; 4];
        for (i, row) in rows.iter_mut().enumerate() {
          let below = if h > 4 { p.diff4(0, y + 4 + i) } else { zero };
          *row = _mm_unpacklo_epi64(p.diff4(0, y + i), below);
        }
        sum = _mm_add_epi32(sum, hadamard4x4x2(rows));
      }
    } else {
      for x in (0..w).step_by(8) {
        let mut rows = [zero; 4];
        for (y, row) in rows.iter_mut().enumerate() {
          *row = p.diff8(x, y);
        }
        sum = _mm_add_epi32(sum, hadamard4x4x2(rows));
      }
    }
    2
  } else {
    for y in (0..h).step_by(8) {
      for x in (0..w).step_by(8) {
        let mut rows = [zero; 8];
        for (i, row) in rows.iter_mut().enumerate() {
          *row = p.diff8(x, y + i);
        }
        let columns = hadamard8_columns(rows);
        if DEEP {
          let mut high = columns;
          for c in high.iter_mut() {
            *c = _mm_srli_si128::<8>(*c);
          }
          sum = _mm_add_epi32(sum, hadamard8_rows32(columns));
          sum = _mm_add_epi32(sum, hadamard8_rows32(high));
        } else {
          sum = _mm_add_epi32(sum, hadamard8_rows(columns));
        }
      }
    }
    3
  };
  let sum = _mm_add_epi32(sum, _mm_shuffle_epi32::<0b01_00_11_10>(sum));
  let sum = _mm_add_epi32(sum, _mm_shuffle_epi32::<0b10_11_00_01>(sum));
  let sum = 2 * _mm_cvtsi128_si32(sum) as u32;
  (sum + (1u32 << log_size >> 1)) >> log_size
}

/// # Safety
///
/// Both pointers are to `W` by `H` samples, a block size of AV1, with strides
/// in bytes, and the CPU has SSE4.1.
#[target_feature(enable = "sse4.1")]
pub(super) unsafe extern fn satd_sse4<const W: usize, const H: usize>(
  src: *const u8, src_stride: isize, dst: *const u8, dst_stride: isize,
) -> u32 {
  satd::<_, false>(Pair { src, src_stride, dst, dst_stride }, W, H)
}

/// # Safety
///
/// Both pointers are to `W` by `H` samples of at most `bdmax`, a block size of
/// AV1, with strides in bytes, and the CPU has SSE4.1.
#[target_feature(enable = "sse4.1")]
pub(super) unsafe extern fn satd_hbd_sse4<const W: usize, const H: usize>(
  src: *const u16, src_stride: isize, dst: *const u16, dst_stride: isize,
  bdmax: u32,
) -> u32 {
  let p = Pair { src, src_stride, dst, dst_stride };
  if bdmax < 1 << 10 {
    satd::<_, false>(p, W, H)
  } else {
    satd::<_, true>(p, W, H)
  }
}
