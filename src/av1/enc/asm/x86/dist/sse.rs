// Copyright (c) 2020-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use crate::av1::enc::cpu_features::CpuFeatureLevel;
use crate::av1::enc::dist::*;
use crate::av1::enc::encoder::IMPORTANCE_BLOCK_SIZE;
use crate::av1::enc::partition::BlockSize;
use crate::av1::enc::rdo::DistortionScale;
use crate::av1::enc::tiling::PlaneRegion;
use crate::av1::enc::util::*;
use std::arch::x86_64::*;

type WeightedSseFn = unsafe extern fn(
  src: *const u8,
  src_stride: isize,
  dst: *const u8,
  dst_stride: isize,
  scale: *const u32,
  scale_stride: isize,
) -> u64;

type WeightedSseHBDFn = unsafe extern fn(
  src: *const u16,
  src_stride: isize,
  dst: *const u16,
  dst_stride: isize,
  scale: *const u32,
  scale_stride: isize,
) -> u64;

macro_rules! declare_asm_sse_fn {
  ($($name: ident),+) => (
    $(
      unsafe extern { fn $name (
        src: *const u8, src_stride: isize, dst: *const u8, dst_stride: isize, scale: *const u32, scale_stride: isize
      ) -> u64; }
    )+
  )
}

macro_rules! declare_asm_hbd_sse_fn {
  ($($name: ident),+) => (
    $(
      unsafe extern { fn $name (
        src: *const u16, src_stride: isize, dst: *const u16, dst_stride: isize, scale: *const u32, scale_stride: isize
      ) -> u64; }
    )+
  )
}

declare_asm_sse_fn![
  // SSSE3
  rav1e_weighted_sse_4x4_ssse3,
  rav1e_weighted_sse_4x8_ssse3,
  rav1e_weighted_sse_4x16_ssse3,
  rav1e_weighted_sse_8x4_ssse3,
  rav1e_weighted_sse_8x8_ssse3,
  rav1e_weighted_sse_8x16_ssse3,
  rav1e_weighted_sse_8x32_ssse3,
  // AVX2
  rav1e_weighted_sse_16x4_avx2,
  rav1e_weighted_sse_16x8_avx2,
  rav1e_weighted_sse_16x16_avx2,
  rav1e_weighted_sse_16x32_avx2,
  rav1e_weighted_sse_16x64_avx2,
  rav1e_weighted_sse_32x8_avx2,
  rav1e_weighted_sse_32x16_avx2,
  rav1e_weighted_sse_32x32_avx2,
  rav1e_weighted_sse_32x64_avx2,
  rav1e_weighted_sse_64x16_avx2,
  rav1e_weighted_sse_64x32_avx2,
  rav1e_weighted_sse_64x64_avx2,
  rav1e_weighted_sse_64x128_avx2,
  rav1e_weighted_sse_128x64_avx2,
  rav1e_weighted_sse_128x128_avx2
];

declare_asm_hbd_sse_fn![
  // SSE2
  rav1e_weighted_sse_4x4_hbd_sse2
];

/// # Panics
///
/// - If in `check_asm` mode, panics on mismatch between native and ASM results.
#[inline(always)]
#[allow(clippy::let_and_return)]
pub fn get_weighted_sse<T: Pixel>(
  src: &PlaneRegion<'_, T>, dst: &PlaneRegion<'_, T>, scale: &[u32],
  scale_stride: usize, w: usize, h: usize, bit_depth: usize,
  cpu: CpuFeatureLevel,
) -> u64 {
  // Assembly breaks if imp block size changes.
  assert_eq!(IMPORTANCE_BLOCK_SIZE >> 1, 4);

  let bsize_opt = BlockSize::from_width_and_height_opt(w, h);

  let call_rust = || -> u64 {
    rust::get_weighted_sse(dst, src, scale, scale_stride, w, h, bit_depth, cpu)
  };

  #[cfg(avif_turbo_check_asm)]
  let ref_dist = call_rust();

  #[inline]
  const fn size_of_element<T: Sized>(_: &[T]) -> usize {
    std::mem::size_of::<T>()
  }

  let den =
    DistortionScale::new(1, 1 << rust::GET_WEIGHTED_SSE_SHIFT).0 as u64;
  let dist = match (bsize_opt, T::type_enum()) {
    (Err(_), _) => call_rust(),
    (Ok(bsize), PixelType::U8) => {
      match SSE_FNS[cpu.as_index()][to_index(bsize)] {
        // SAFETY: Calls Assembly code.
        Some(func) => unsafe {
          ((func)(
            src.data_ptr() as *const _,
            T::to_asm_stride(src.plane_cfg.stride),
            dst.data_ptr() as *const _,
            T::to_asm_stride(dst.plane_cfg.stride),
            scale.as_ptr(),
            (scale_stride * size_of_element(scale)) as isize,
          ) + (den >> 1))
            / den
        },
        None => call_rust(),
      }
    }
    (Ok(bsize), PixelType::U16) => {
      match SSE_HBD_FNS[cpu.as_index()][to_index(bsize)] {
        // SAFETY: Calls Assembly code.
        Some(func) => unsafe {
          ((func)(
            src.data_ptr() as *const _,
            T::to_asm_stride(src.plane_cfg.stride),
            dst.data_ptr() as *const _,
            T::to_asm_stride(dst.plane_cfg.stride),
            scale.as_ptr(),
            (scale_stride * size_of_element(scale)) as isize,
          ) + (den >> 1))
            / den
        },
        None => call_rust(),
      }
    }
  };

  #[cfg(avif_turbo_check_asm)]
  assert_eq!(
    dist, ref_dist,
    "Weighted SSE {:?}: Assembly doesn't match reference code.",
    bsize_opt
  );

  dist
}

/// The 8-bit blocks wider than eight, out of the kernels for blocks eight
/// wide. Each returns the sum over its 4x4 blocks before the last division,
/// and so does this.
///
/// # Safety
///
/// `src` and `dst` point to `W` by `H` samples, a block size of AV1, and
/// `scale` to the scale of every 4x4 block of them, all with strides in bytes.
/// The CPU has SSSE3.
unsafe extern fn weighted_sse_wide_ssse3<const W: usize, const H: usize>(
  src: *const u8, src_stride: isize, dst: *const u8, dst_stride: isize,
  scale: *const u32, scale_stride: isize,
) -> u64 {
  let strip = match H {
    4 => rav1e_weighted_sse_8x4_ssse3,
    8 => rav1e_weighted_sse_8x8_ssse3,
    16 => rav1e_weighted_sse_8x16_ssse3,
    _ => rav1e_weighted_sse_8x32_ssse3,
  };
  let mut sum = 0;
  for y in (0..H).step_by(32) {
    let src = src.offset(y as isize * src_stride);
    let dst = dst.offset(y as isize * dst_stride);
    let scale = (scale as *const u8).offset((y / 4) as isize * scale_stride)
      as *const u32;
    for x in (0..W).step_by(8) {
      sum += strip(
        src.add(x),
        src_stride,
        dst.add(x),
        dst_stride,
        scale.add(x / 4),
        scale_stride,
      );
    }
  }
  sum
}

/// High bit depth blocks, one or two 4x4 blocks at a time. Returns the sum
/// before the last division.
///
/// # Safety
///
/// `src` and `dst` point to `W` by `H` samples of at most 12 bits, a block
/// size of AV1, and `scale` to the scale of every 4x4 block of them, all with
/// strides in bytes. The CPU has SSE4.1.
#[target_feature(enable = "sse4.1")]
unsafe extern fn weighted_sse_hbd_sse4<const W: usize, const H: usize>(
  src: *const u16, src_stride: isize, dst: *const u16, dst_stride: isize,
  scale: *const u32, scale_stride: isize,
) -> u64 {
  let (src, dst) = (src as *const u8, dst as *const u8);
  let round = _mm_set1_epi64x(1 << rust::GET_WEIGHTED_SSE_SHIFT >> 1);
  let mut total = _mm_setzero_si128();
  for y in (0..H).step_by(4) {
    let scales = (scale as *const u8).offset((y / 4) as isize * scale_stride)
      as *const u32;
    for x in (0..W).step_by(8) {
      let mut sse = _mm_setzero_si128();
      for row in y as isize..y as isize + 4 {
        let s = (src.offset(row * src_stride) as *const u16).add(x);
        let d = (dst.offset(row * dst_stride) as *const u16).add(x);
        let (s, d) = (s as *const __m128i, d as *const __m128i);
        let diff = if W == 4 {
          _mm_sub_epi16(_mm_loadl_epi64(s), _mm_loadl_epi64(d))
        } else {
          _mm_sub_epi16(_mm_loadu_si128(s), _mm_loadu_si128(d))
        };
        sse = _mm_add_epi32(sse, _mm_madd_epi16(diff, diff));
      }
      let sse = _mm_add_epi32(sse, _mm_srli_epi64::<32>(sse));
      let scales = scales.add(x / 4);
      // The half a block four wide does not have is zero, and stays it.
      let scales = if W == 4 {
        _mm_cvtsi32_si128(*scales as i32)
      } else {
        _mm_cvtepu32_epi64(_mm_loadl_epi64(scales as *const __m128i))
      };
      let weighted = _mm_add_epi64(_mm_mul_epu32(sse, scales), round);
      let weighted =
        _mm_srli_epi64::<{ rust::GET_WEIGHTED_SSE_SHIFT as i32 }>(weighted);
      total = _mm_add_epi64(total, weighted);
    }
  }
  let total = _mm_add_epi64(total, _mm_unpackhi_epi64(total, total));
  _mm_cvtsi128_si64(total) as u64
}

/// `weighted_sse_hbd_sse4`, four 4x4 blocks at a time.
///
/// # Safety
///
/// As for `weighted_sse_hbd_sse4`, with `W` at least 16, and the CPU has AVX2.
#[target_feature(enable = "avx2")]
unsafe extern fn weighted_sse_hbd_avx2<const W: usize, const H: usize>(
  src: *const u16, src_stride: isize, dst: *const u16, dst_stride: isize,
  scale: *const u32, scale_stride: isize,
) -> u64 {
  let (src, dst) = (src as *const u8, dst as *const u8);
  let round = _mm256_set1_epi64x(1 << rust::GET_WEIGHTED_SSE_SHIFT >> 1);
  let mut total = _mm256_setzero_si256();
  for y in (0..H).step_by(4) {
    let scales = (scale as *const u8).offset((y / 4) as isize * scale_stride)
      as *const u32;
    for x in (0..W).step_by(16) {
      let mut sse = _mm256_setzero_si256();
      for row in y as isize..y as isize + 4 {
        let s = (src.offset(row * src_stride) as *const u16).add(x);
        let d = (dst.offset(row * dst_stride) as *const u16).add(x);
        let diff = _mm256_sub_epi16(
          _mm256_loadu_si256(s as *const __m256i),
          _mm256_loadu_si256(d as *const __m256i),
        );
        sse = _mm256_add_epi32(sse, _mm256_madd_epi16(diff, diff));
      }
      let sse = _mm256_add_epi32(sse, _mm256_srli_epi64::<32>(sse));
      let scales = _mm_loadu_si128(scales.add(x / 4) as *const __m128i);
      let scales = _mm256_cvtepu32_epi64(scales);
      let weighted = _mm256_add_epi64(_mm256_mul_epu32(sse, scales), round);
      let weighted =
        _mm256_srli_epi64::<{ rust::GET_WEIGHTED_SSE_SHIFT as i32 }>(weighted);
      total = _mm256_add_epi64(total, weighted);
    }
  }
  let total = _mm_add_epi64(
    _mm256_castsi256_si128(total),
    _mm256_extracti128_si256::<1>(total),
  );
  let total = _mm_add_epi64(total, _mm_unpackhi_epi64(total, total));
  _mm_cvtsi128_si64(total) as u64
}

static SSE_FNS_SSSE3: [Option<WeightedSseFn>; DIST_FNS_LENGTH] = {
  let mut out: [Option<WeightedSseFn>; DIST_FNS_LENGTH] =
    [None; DIST_FNS_LENGTH];

  use BlockSize::*;
  out[BLOCK_4X4 as usize] = Some(rav1e_weighted_sse_4x4_ssse3);
  out[BLOCK_4X8 as usize] = Some(rav1e_weighted_sse_4x8_ssse3);
  out[BLOCK_4X16 as usize] = Some(rav1e_weighted_sse_4x16_ssse3);
  out[BLOCK_8X4 as usize] = Some(rav1e_weighted_sse_8x4_ssse3);
  out[BLOCK_8X8 as usize] = Some(rav1e_weighted_sse_8x8_ssse3);
  out[BLOCK_8X16 as usize] = Some(rav1e_weighted_sse_8x16_ssse3);
  out[BLOCK_8X32 as usize] = Some(rav1e_weighted_sse_8x32_ssse3);
  out[BLOCK_16X16 as usize] = Some(weighted_sse_wide_ssse3::<16, 16>);
  out[BLOCK_32X32 as usize] = Some(weighted_sse_wide_ssse3::<32, 32>);
  out[BLOCK_64X64 as usize] = Some(weighted_sse_wide_ssse3::<64, 64>);
  out[BLOCK_128X128 as usize] = Some(weighted_sse_wide_ssse3::<128, 128>);
  out[BLOCK_16X8 as usize] = Some(weighted_sse_wide_ssse3::<16, 8>);
  out[BLOCK_16X32 as usize] = Some(weighted_sse_wide_ssse3::<16, 32>);
  out[BLOCK_32X16 as usize] = Some(weighted_sse_wide_ssse3::<32, 16>);
  out[BLOCK_32X64 as usize] = Some(weighted_sse_wide_ssse3::<32, 64>);
  out[BLOCK_64X32 as usize] = Some(weighted_sse_wide_ssse3::<64, 32>);
  out[BLOCK_64X128 as usize] = Some(weighted_sse_wide_ssse3::<64, 128>);
  out[BLOCK_128X64 as usize] = Some(weighted_sse_wide_ssse3::<128, 64>);
  out[BLOCK_16X4 as usize] = Some(weighted_sse_wide_ssse3::<16, 4>);
  out[BLOCK_32X8 as usize] = Some(weighted_sse_wide_ssse3::<32, 8>);
  out[BLOCK_16X64 as usize] = Some(weighted_sse_wide_ssse3::<16, 64>);
  out[BLOCK_64X16 as usize] = Some(weighted_sse_wide_ssse3::<64, 16>);

  out
};

static SSE_FNS_AVX2: [Option<WeightedSseFn>; DIST_FNS_LENGTH] = {
  let mut out: [Option<WeightedSseFn>; DIST_FNS_LENGTH] = SSE_FNS_SSSE3;

  use BlockSize::*;
  out[BLOCK_16X4 as usize] = Some(rav1e_weighted_sse_16x4_avx2);
  out[BLOCK_16X8 as usize] = Some(rav1e_weighted_sse_16x8_avx2);
  out[BLOCK_16X16 as usize] = Some(rav1e_weighted_sse_16x16_avx2);
  out[BLOCK_16X32 as usize] = Some(rav1e_weighted_sse_16x32_avx2);
  out[BLOCK_16X64 as usize] = Some(rav1e_weighted_sse_16x64_avx2);
  out[BLOCK_32X8 as usize] = Some(rav1e_weighted_sse_32x8_avx2);
  out[BLOCK_32X16 as usize] = Some(rav1e_weighted_sse_32x16_avx2);
  out[BLOCK_32X32 as usize] = Some(rav1e_weighted_sse_32x32_avx2);
  out[BLOCK_32X64 as usize] = Some(rav1e_weighted_sse_32x64_avx2);
  out[BLOCK_64X16 as usize] = Some(rav1e_weighted_sse_64x16_avx2);
  out[BLOCK_64X32 as usize] = Some(rav1e_weighted_sse_64x32_avx2);
  out[BLOCK_64X64 as usize] = Some(rav1e_weighted_sse_64x64_avx2);
  out[BLOCK_64X128 as usize] = Some(rav1e_weighted_sse_64x128_avx2);
  out[BLOCK_128X64 as usize] = Some(rav1e_weighted_sse_128x64_avx2);
  out[BLOCK_128X128 as usize] = Some(rav1e_weighted_sse_128x128_avx2);

  out
};

static SSE_HBD_FNS_SSE2: [Option<WeightedSseHBDFn>; DIST_FNS_LENGTH] = {
  let mut out: [Option<WeightedSseHBDFn>; DIST_FNS_LENGTH] =
    [None; DIST_FNS_LENGTH];

  use BlockSize::*;
  out[BLOCK_4X4 as usize] = Some(rav1e_weighted_sse_4x4_hbd_sse2);

  out
};

static SSE_HBD_FNS_SSE4_1: [Option<WeightedSseHBDFn>; DIST_FNS_LENGTH] = {
  let mut out: [Option<WeightedSseHBDFn>; DIST_FNS_LENGTH] = SSE_HBD_FNS_SSE2;

  use BlockSize::*;
  out[BLOCK_8X8 as usize] = Some(weighted_sse_hbd_sse4::<8, 8>);
  out[BLOCK_16X16 as usize] = Some(weighted_sse_hbd_sse4::<16, 16>);
  out[BLOCK_32X32 as usize] = Some(weighted_sse_hbd_sse4::<32, 32>);
  out[BLOCK_64X64 as usize] = Some(weighted_sse_hbd_sse4::<64, 64>);
  out[BLOCK_128X128 as usize] = Some(weighted_sse_hbd_sse4::<128, 128>);
  out[BLOCK_4X8 as usize] = Some(weighted_sse_hbd_sse4::<4, 8>);
  out[BLOCK_8X4 as usize] = Some(weighted_sse_hbd_sse4::<8, 4>);
  out[BLOCK_8X16 as usize] = Some(weighted_sse_hbd_sse4::<8, 16>);
  out[BLOCK_16X8 as usize] = Some(weighted_sse_hbd_sse4::<16, 8>);
  out[BLOCK_16X32 as usize] = Some(weighted_sse_hbd_sse4::<16, 32>);
  out[BLOCK_32X16 as usize] = Some(weighted_sse_hbd_sse4::<32, 16>);
  out[BLOCK_32X64 as usize] = Some(weighted_sse_hbd_sse4::<32, 64>);
  out[BLOCK_64X32 as usize] = Some(weighted_sse_hbd_sse4::<64, 32>);
  out[BLOCK_64X128 as usize] = Some(weighted_sse_hbd_sse4::<64, 128>);
  out[BLOCK_128X64 as usize] = Some(weighted_sse_hbd_sse4::<128, 64>);
  out[BLOCK_4X16 as usize] = Some(weighted_sse_hbd_sse4::<4, 16>);
  out[BLOCK_16X4 as usize] = Some(weighted_sse_hbd_sse4::<16, 4>);
  out[BLOCK_8X32 as usize] = Some(weighted_sse_hbd_sse4::<8, 32>);
  out[BLOCK_32X8 as usize] = Some(weighted_sse_hbd_sse4::<32, 8>);
  out[BLOCK_16X64 as usize] = Some(weighted_sse_hbd_sse4::<16, 64>);
  out[BLOCK_64X16 as usize] = Some(weighted_sse_hbd_sse4::<64, 16>);

  out
};

static SSE_HBD_FNS_AVX2: [Option<WeightedSseHBDFn>; DIST_FNS_LENGTH] = {
  let mut out: [Option<WeightedSseHBDFn>; DIST_FNS_LENGTH] =
    SSE_HBD_FNS_SSE4_1;

  use BlockSize::*;
  out[BLOCK_16X16 as usize] = Some(weighted_sse_hbd_avx2::<16, 16>);
  out[BLOCK_32X32 as usize] = Some(weighted_sse_hbd_avx2::<32, 32>);
  out[BLOCK_64X64 as usize] = Some(weighted_sse_hbd_avx2::<64, 64>);
  out[BLOCK_128X128 as usize] = Some(weighted_sse_hbd_avx2::<128, 128>);
  out[BLOCK_16X8 as usize] = Some(weighted_sse_hbd_avx2::<16, 8>);
  out[BLOCK_16X32 as usize] = Some(weighted_sse_hbd_avx2::<16, 32>);
  out[BLOCK_32X16 as usize] = Some(weighted_sse_hbd_avx2::<32, 16>);
  out[BLOCK_32X64 as usize] = Some(weighted_sse_hbd_avx2::<32, 64>);
  out[BLOCK_64X32 as usize] = Some(weighted_sse_hbd_avx2::<64, 32>);
  out[BLOCK_64X128 as usize] = Some(weighted_sse_hbd_avx2::<64, 128>);
  out[BLOCK_128X64 as usize] = Some(weighted_sse_hbd_avx2::<128, 64>);
  out[BLOCK_16X4 as usize] = Some(weighted_sse_hbd_avx2::<16, 4>);
  out[BLOCK_32X8 as usize] = Some(weighted_sse_hbd_avx2::<32, 8>);
  out[BLOCK_16X64 as usize] = Some(weighted_sse_hbd_avx2::<16, 64>);
  out[BLOCK_64X16 as usize] = Some(weighted_sse_hbd_avx2::<64, 16>);

  out
};

cpu_function_lookup_table!(
  SSE_FNS: [[Option<WeightedSseFn>; DIST_FNS_LENGTH]],
  default: [None; DIST_FNS_LENGTH],
  [SSSE3, AVX2]
);

cpu_function_lookup_table!(
  SSE_HBD_FNS: [[Option<WeightedSseHBDFn>; DIST_FNS_LENGTH]],
  default: [None; DIST_FNS_LENGTH],
  [SSE2, SSE4_1, AVX2]
);
