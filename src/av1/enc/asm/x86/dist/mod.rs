// Copyright (c) 2019-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

pub use self::cdef_dist::*;
pub use self::sse::*;
use crate::av1::enc::cpu_features::CpuFeatureLevel;
use crate::av1::enc::dist::*;
use crate::av1::enc::partition::BlockSize;
use crate::av1::enc::tiling::*;
use crate::av1::enc::util::*;
use satd_sse4::{satd_hbd_sse4, satd_sse4};

mod cdef_dist;
mod satd_sse4;
mod sides;
mod sse;

type SatdFn = unsafe extern fn(
  src: *const u8,
  src_stride: isize,
  dst: *const u8,
  dst_stride: isize,
) -> u32;

type SatdHBDFn = unsafe extern fn(
  src: *const u16,
  src_stride: isize,
  dst: *const u16,
  dst_stride: isize,
  bdmax: u32,
) -> u32;

macro_rules! declare_asm_dist_fn {
  ($(($name: ident, $T: ident)),+) => (
    $(
      unsafe extern { fn $name (
        src: *const $T, src_stride: isize, dst: *const $T, dst_stride: isize
      ) -> u32; }
    )+
  )
}

macro_rules! declare_asm_satd_hbd_fn {
  ($($name: ident),+) => (
    $(
      unsafe extern { pub(crate) fn $name (
        src: *const u16, src_stride: isize, dst: *const u16, dst_stride: isize, bdmax: u32
      ) -> u32; }
    )+
  )
}

declare_asm_dist_fn![
  // SSSE3
  (rav1e_satd_8x8_ssse3, u8),
  // SSE4
  (rav1e_satd_4x4_sse4, u8),
  // AVX
  (rav1e_satd_4x4_avx2, u8),
  (rav1e_satd_8x8_avx2, u8),
  (rav1e_satd_16x16_avx2, u8),
  (rav1e_satd_32x32_avx2, u8),
  (rav1e_satd_64x64_avx2, u8),
  (rav1e_satd_128x128_avx2, u8),
  (rav1e_satd_4x8_avx2, u8),
  (rav1e_satd_8x4_avx2, u8),
  (rav1e_satd_8x16_avx2, u8),
  (rav1e_satd_16x8_avx2, u8),
  (rav1e_satd_16x32_avx2, u8),
  (rav1e_satd_32x16_avx2, u8),
  (rav1e_satd_32x64_avx2, u8),
  (rav1e_satd_64x32_avx2, u8),
  (rav1e_satd_64x128_avx2, u8),
  (rav1e_satd_128x64_avx2, u8),
  (rav1e_satd_4x16_avx2, u8),
  (rav1e_satd_16x4_avx2, u8),
  (rav1e_satd_8x32_avx2, u8),
  (rav1e_satd_32x8_avx2, u8),
  (rav1e_satd_16x64_avx2, u8),
  (rav1e_satd_64x16_avx2, u8)
];

declare_asm_satd_hbd_fn![
  rav1e_satd_4x4_hbd_avx2,
  rav1e_satd_8x4_hbd_avx2,
  rav1e_satd_4x8_hbd_avx2,
  rav1e_satd_8x8_hbd_avx2,
  rav1e_satd_16x8_hbd_avx2,
  rav1e_satd_16x16_hbd_avx2,
  rav1e_satd_32x32_hbd_avx2,
  rav1e_satd_64x64_hbd_avx2,
  rav1e_satd_128x128_hbd_avx2,
  rav1e_satd_16x32_hbd_avx2,
  rav1e_satd_16x64_hbd_avx2,
  rav1e_satd_32x16_hbd_avx2,
  rav1e_satd_32x64_hbd_avx2,
  rav1e_satd_64x16_hbd_avx2,
  rav1e_satd_64x32_hbd_avx2,
  rav1e_satd_64x128_hbd_avx2,
  rav1e_satd_128x64_hbd_avx2,
  rav1e_satd_32x8_hbd_avx2,
  rav1e_satd_8x16_hbd_avx2,
  rav1e_satd_8x32_hbd_avx2,
  rav1e_satd_16x4_hbd_avx2,
  rav1e_satd_4x16_hbd_avx2
];

// BlockSize::BLOCK_SIZES.next_power_of_two();
pub(crate) const DIST_FNS_LENGTH: usize = 32;

#[inline]
pub(crate) const fn to_index(bsize: BlockSize) -> usize {
  bsize as usize & (DIST_FNS_LENGTH - 1)
}

/// What `get_satd` makes of `source` against the DC, V and H predictions from
/// its sides, for a block of 8x8 or more: `dc` is the sample of the first, and
/// `left` ends at the sample beside the first row. `None` where there is no
/// kernel for it.
///
/// # Panics
///
/// - If in `check_asm` mode, panics on mismatch between native and ASM results.
#[inline(always)]
#[allow(clippy::let_and_return)]
pub fn satd_of_sides<T: Pixel>(
  source: &PlaneRegion<'_, T>, above: &[T], left: &[T],
  dc: impl FnOnce() -> T, w: usize, h: usize, cpu: CpuFeatureLevel,
) -> Option<[u32; 3]> {
  if cpu < CpuFeatureLevel::AVX2
    || T::type_enum() != PixelType::U8
    || !w.is_multiple_of(8)
    || !h.is_multiple_of(8)
  {
    return None;
  }
  assert!(w <= 128 && h <= 128);
  assert!(source.rect().width >= w && source.rect().height >= h);
  assert!(above.len() >= w && left.len() >= h);
  // SAFETY: The CPU has the instructions and samples are bytes. The source has
  // `h` rows of `w` samples, and the sides have as many samples as that.
  let sums = unsafe {
    sides::satd_of_sides(
      source.data_ptr().cast(),
      source.plane_cfg.stride as isize,
      above.as_ptr().cast(),
      left.as_ptr().add(left.len()).cast(),
      u8::cast_from(dc()),
      w,
      h,
    )
  };
  // As in `get_satd`
  Some(sums.map(|sum| (sum + 4) >> 3))
}

pub fn get_satd<T: Pixel>(
  src: &PlaneRegion<'_, T>, dst: &PlaneRegion<'_, T>, w: usize, h: usize,
  bit_depth: usize, cpu: CpuFeatureLevel,
) -> u32 {
  let bsize_opt = BlockSize::from_width_and_height_opt(w, h);

  let call_rust = || -> u32 { rust::get_satd(dst, src, w, h, bit_depth, cpu) };

  #[cfg(avif_turbo_check_asm)]
  let ref_dist = call_rust();

  let dist = match (bsize_opt, T::type_enum()) {
    (Err(_), _) => call_rust(),
    (Ok(bsize), PixelType::U8) => {
      match SATD_FNS[cpu.as_index()][to_index(bsize)] {
        // SAFETY: Calls Assembly code.
        Some(func) => unsafe {
          (func)(
            src.data_ptr() as *const _,
            T::to_asm_stride(src.plane_cfg.stride),
            dst.data_ptr() as *const _,
            T::to_asm_stride(dst.plane_cfg.stride),
          )
        },
        None => call_rust(),
      }
    }
    (Ok(bsize), PixelType::U16) => {
      match SATD_HBD_FNS[cpu.as_index()][to_index(bsize)] {
        // SAFETY: Calls Assembly code.
        Some(func) => unsafe {
          (func)(
            src.data_ptr() as *const _,
            T::to_asm_stride(src.plane_cfg.stride),
            dst.data_ptr() as *const _,
            T::to_asm_stride(dst.plane_cfg.stride),
            (1 << bit_depth) - 1,
          )
        },
        None => call_rust(),
      }
    }
  };

  #[cfg(avif_turbo_check_asm)]
  assert_eq!(dist, ref_dist);

  dist
}

static SATD_FNS_SSSE3: [Option<SatdFn>; DIST_FNS_LENGTH] = {
  let mut out: [Option<SatdFn>; DIST_FNS_LENGTH] = [None; DIST_FNS_LENGTH];

  use BlockSize::*;

  out[BLOCK_8X8 as usize] = Some(rav1e_satd_8x8_ssse3);

  out
};

static SATD_FNS_SSE4_1: [Option<SatdFn>; DIST_FNS_LENGTH] = {
  let mut out: [Option<SatdFn>; DIST_FNS_LENGTH] = [None; DIST_FNS_LENGTH];

  use BlockSize::*;

  out[BLOCK_4X4 as usize] = Some(rav1e_satd_4x4_sse4);
  out[BLOCK_8X8 as usize] = Some(rav1e_satd_8x8_ssse3);
  out[BLOCK_16X16 as usize] = Some(satd_sse4::<16, 16>);
  out[BLOCK_32X32 as usize] = Some(satd_sse4::<32, 32>);
  out[BLOCK_64X64 as usize] = Some(satd_sse4::<64, 64>);
  out[BLOCK_128X128 as usize] = Some(satd_sse4::<128, 128>);
  out[BLOCK_4X8 as usize] = Some(satd_sse4::<4, 8>);
  out[BLOCK_8X4 as usize] = Some(satd_sse4::<8, 4>);
  out[BLOCK_8X16 as usize] = Some(satd_sse4::<8, 16>);
  out[BLOCK_16X8 as usize] = Some(satd_sse4::<16, 8>);
  out[BLOCK_16X32 as usize] = Some(satd_sse4::<16, 32>);
  out[BLOCK_32X16 as usize] = Some(satd_sse4::<32, 16>);
  out[BLOCK_32X64 as usize] = Some(satd_sse4::<32, 64>);
  out[BLOCK_64X32 as usize] = Some(satd_sse4::<64, 32>);
  out[BLOCK_64X128 as usize] = Some(satd_sse4::<64, 128>);
  out[BLOCK_128X64 as usize] = Some(satd_sse4::<128, 64>);
  out[BLOCK_4X16 as usize] = Some(satd_sse4::<4, 16>);
  out[BLOCK_16X4 as usize] = Some(satd_sse4::<16, 4>);
  out[BLOCK_8X32 as usize] = Some(satd_sse4::<8, 32>);
  out[BLOCK_32X8 as usize] = Some(satd_sse4::<32, 8>);
  out[BLOCK_16X64 as usize] = Some(satd_sse4::<16, 64>);
  out[BLOCK_64X16 as usize] = Some(satd_sse4::<64, 16>);

  out
};

static SATD_FNS_AVX2: [Option<SatdFn>; DIST_FNS_LENGTH] = {
  let mut out: [Option<SatdFn>; DIST_FNS_LENGTH] = [None; DIST_FNS_LENGTH];

  use BlockSize::*;

  out[BLOCK_4X4 as usize] = Some(rav1e_satd_4x4_avx2);
  out[BLOCK_8X8 as usize] = Some(rav1e_satd_8x8_avx2);
  out[BLOCK_16X16 as usize] = Some(rav1e_satd_16x16_avx2);
  out[BLOCK_32X32 as usize] = Some(rav1e_satd_32x32_avx2);
  out[BLOCK_64X64 as usize] = Some(rav1e_satd_64x64_avx2);
  out[BLOCK_128X128 as usize] = Some(rav1e_satd_128x128_avx2);

  out[BLOCK_4X8 as usize] = Some(rav1e_satd_4x8_avx2);
  out[BLOCK_8X4 as usize] = Some(rav1e_satd_8x4_avx2);
  out[BLOCK_8X16 as usize] = Some(rav1e_satd_8x16_avx2);
  out[BLOCK_16X8 as usize] = Some(rav1e_satd_16x8_avx2);
  out[BLOCK_16X32 as usize] = Some(rav1e_satd_16x32_avx2);
  out[BLOCK_32X16 as usize] = Some(rav1e_satd_32x16_avx2);
  out[BLOCK_32X64 as usize] = Some(rav1e_satd_32x64_avx2);
  out[BLOCK_64X32 as usize] = Some(rav1e_satd_64x32_avx2);
  out[BLOCK_64X128 as usize] = Some(rav1e_satd_64x128_avx2);
  out[BLOCK_128X64 as usize] = Some(rav1e_satd_128x64_avx2);

  out[BLOCK_4X16 as usize] = Some(rav1e_satd_4x16_avx2);
  out[BLOCK_16X4 as usize] = Some(rav1e_satd_16x4_avx2);
  out[BLOCK_8X32 as usize] = Some(rav1e_satd_8x32_avx2);
  out[BLOCK_32X8 as usize] = Some(rav1e_satd_32x8_avx2);
  out[BLOCK_16X64 as usize] = Some(rav1e_satd_16x64_avx2);
  out[BLOCK_64X16 as usize] = Some(rav1e_satd_64x16_avx2);

  out
};

cpu_function_lookup_table!(
  SATD_FNS: [[Option<SatdFn>; DIST_FNS_LENGTH]],
  default: [None; DIST_FNS_LENGTH],
  [SSSE3, SSE4_1, AVX2]
);

static SATD_HBD_FNS_SSE4_1: [Option<SatdHBDFn>; DIST_FNS_LENGTH] = {
  let mut out: [Option<SatdHBDFn>; DIST_FNS_LENGTH] = [None; DIST_FNS_LENGTH];

  use BlockSize::*;

  out[BLOCK_4X4 as usize] = Some(satd_hbd_sse4::<4, 4>);
  out[BLOCK_8X8 as usize] = Some(satd_hbd_sse4::<8, 8>);
  out[BLOCK_16X16 as usize] = Some(satd_hbd_sse4::<16, 16>);
  out[BLOCK_32X32 as usize] = Some(satd_hbd_sse4::<32, 32>);
  out[BLOCK_64X64 as usize] = Some(satd_hbd_sse4::<64, 64>);
  out[BLOCK_128X128 as usize] = Some(satd_hbd_sse4::<128, 128>);
  out[BLOCK_4X8 as usize] = Some(satd_hbd_sse4::<4, 8>);
  out[BLOCK_8X4 as usize] = Some(satd_hbd_sse4::<8, 4>);
  out[BLOCK_8X16 as usize] = Some(satd_hbd_sse4::<8, 16>);
  out[BLOCK_16X8 as usize] = Some(satd_hbd_sse4::<16, 8>);
  out[BLOCK_16X32 as usize] = Some(satd_hbd_sse4::<16, 32>);
  out[BLOCK_32X16 as usize] = Some(satd_hbd_sse4::<32, 16>);
  out[BLOCK_32X64 as usize] = Some(satd_hbd_sse4::<32, 64>);
  out[BLOCK_64X32 as usize] = Some(satd_hbd_sse4::<64, 32>);
  out[BLOCK_64X128 as usize] = Some(satd_hbd_sse4::<64, 128>);
  out[BLOCK_128X64 as usize] = Some(satd_hbd_sse4::<128, 64>);
  out[BLOCK_4X16 as usize] = Some(satd_hbd_sse4::<4, 16>);
  out[BLOCK_16X4 as usize] = Some(satd_hbd_sse4::<16, 4>);
  out[BLOCK_8X32 as usize] = Some(satd_hbd_sse4::<8, 32>);
  out[BLOCK_32X8 as usize] = Some(satd_hbd_sse4::<32, 8>);
  out[BLOCK_16X64 as usize] = Some(satd_hbd_sse4::<16, 64>);
  out[BLOCK_64X16 as usize] = Some(satd_hbd_sse4::<64, 16>);

  out
};

static SATD_HBD_FNS_AVX2: [Option<SatdHBDFn>; DIST_FNS_LENGTH] = {
  let mut out: [Option<SatdHBDFn>; DIST_FNS_LENGTH] = [None; DIST_FNS_LENGTH];

  use BlockSize::*;

  out[BLOCK_4X4 as usize] = Some(rav1e_satd_4x4_hbd_avx2);
  out[BLOCK_8X8 as usize] = Some(rav1e_satd_8x8_hbd_avx2);
  out[BLOCK_16X16 as usize] = Some(rav1e_satd_16x16_hbd_avx2);
  out[BLOCK_32X32 as usize] = Some(rav1e_satd_32x32_hbd_avx2);
  out[BLOCK_64X64 as usize] = Some(rav1e_satd_64x64_hbd_avx2);
  out[BLOCK_128X128 as usize] = Some(rav1e_satd_128x128_hbd_avx2);

  out[BLOCK_4X8 as usize] = Some(rav1e_satd_4x8_hbd_avx2);
  out[BLOCK_8X4 as usize] = Some(rav1e_satd_8x4_hbd_avx2);
  out[BLOCK_8X16 as usize] = Some(rav1e_satd_8x16_hbd_avx2);
  out[BLOCK_16X8 as usize] = Some(rav1e_satd_16x8_hbd_avx2);
  out[BLOCK_16X32 as usize] = Some(rav1e_satd_16x32_hbd_avx2);
  out[BLOCK_32X16 as usize] = Some(rav1e_satd_32x16_hbd_avx2);
  out[BLOCK_32X64 as usize] = Some(rav1e_satd_32x64_hbd_avx2);
  out[BLOCK_64X32 as usize] = Some(rav1e_satd_64x32_hbd_avx2);
  out[BLOCK_64X128 as usize] = Some(rav1e_satd_64x128_hbd_avx2);
  out[BLOCK_128X64 as usize] = Some(rav1e_satd_128x64_hbd_avx2);

  out[BLOCK_4X16 as usize] = Some(rav1e_satd_4x16_hbd_avx2);
  out[BLOCK_16X4 as usize] = Some(rav1e_satd_16x4_hbd_avx2);
  out[BLOCK_8X32 as usize] = Some(rav1e_satd_8x32_hbd_avx2);
  out[BLOCK_32X8 as usize] = Some(rav1e_satd_32x8_hbd_avx2);
  out[BLOCK_16X64 as usize] = Some(rav1e_satd_16x64_hbd_avx2);
  out[BLOCK_64X16 as usize] = Some(rav1e_satd_64x16_hbd_avx2);

  out
};

cpu_function_lookup_table!(
  SATD_HBD_FNS: [[Option<SatdHBDFn>; DIST_FNS_LENGTH]],
  default: [None; DIST_FNS_LENGTH],
  [SSE4_1, AVX2]
);
