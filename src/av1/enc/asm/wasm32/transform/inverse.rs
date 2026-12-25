// Copyright (c) 2026, The avif-turbo contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! The inverse transforms: those of `crate::av1::enc::transform::inverse`, on four rows
//! or columns at a time.

use crate::av1::enc::asm::wasm32::{zip32, zip64};
use crate::av1::enc::cpu_features::CpuFeatureLevel;
use crate::av1::enc::tiling::PlaneRegionMut;
use crate::av1::enc::transform::consts::{INV_SQRT2, SQRT2_BITS};
use crate::av1::enc::transform::inverse::rust::{
  self, INV_INTERMEDIATE_SHIFTS,
};
use crate::av1::enc::transform::inverse::{
  av1_idct4, inv_txfm_fns, InvTxfmFn, Lane,
};
use crate::av1::enc::transform::{get_1d_tx_types, TxSize, TxType};
use crate::av1::enc::util::*;
use std::arch::wasm32::*;
use std::mem::MaybeUninit;
use std::ops::{Add, Neg, Shr, Sub};

#[derive(Clone, Copy)]
#[repr(transparent)]
struct I32X4(v128);

impl Add for I32X4 {
  type Output = Self;
  #[inline(always)]
  fn add(self, b: Self) -> Self {
    Self(i32x4_add(self.0, b.0))
  }
}

impl Sub for I32X4 {
  type Output = Self;
  #[inline(always)]
  fn sub(self, b: Self) -> Self {
    Self(i32x4_sub(self.0, b.0))
  }
}

impl Neg for I32X4 {
  type Output = Self;
  #[inline(always)]
  fn neg(self) -> Self {
    Self(i32x4_neg(self.0))
  }
}

impl Shr<u32> for I32X4 {
  type Output = Self;
  #[inline(always)]
  fn shr(self, by: u32) -> Self {
    Self(i32x4_shr(self.0, by))
  }
}

impl Lane for I32X4 {
  const ZERO: Self = Self(i32x4(0, 0, 0, 0));

  #[inline(always)]
  fn times(self, by: i32) -> Self {
    Self(i32x4_mul(self.0, i32x4_splat(by)))
  }

  #[inline(always)]
  fn half_btf(w0: i32, in0: Self, w1: i32, in1: Self, bit: usize) -> Self {
    (in0.times(w0) + in1.times(w1)).round_shift(bit)
  }

  #[inline(always)]
  fn clamp_value(self, bit: usize) -> Self {
    let max = i32::MAX >> (32 - bit);
    let v = i32x4_min(self.0, i32x4_splat(max));
    Self(i32x4_max(v, i32x4_splat(!max)))
  }

  #[inline(always)]
  fn round_shift(self, bit: usize) -> Self {
    let half = Self(i32x4_splat(1 << bit >> 1));
    (self + half) >> bit as u32
  }
}

static TXFM_FNS: [[InvTxfmFn<I32X4>; 5]; 5] = inv_txfm_fns();

/// Four coefficients, as 32-bit lanes.
///
/// # Panics
///
/// - If `from` has fewer
#[inline(always)]
fn load4<T: Pixel>(from: &[T::Coeff]) -> v128 {
  let from = from[..4].as_ptr();
  // SAFETY: the slice holds four coefficients, of the type that goes with
  // the type of the samples.
  unsafe {
    match T::type_enum() {
      PixelType::U8 => i32x4_load_extend_i16x4(from.cast()),
      PixelType::U16 => v128_load(from.cast()),
    }
  }
}

/// The columns of four rows.
#[inline(always)]
fn transpose4(r: &[I32X4]) -> [I32X4; 4] {
  let (a0, a1) = zip32(r[0].0, r[1].0);
  let (b0, b1) = zip32(r[2].0, r[3].0);
  let (c0, c1) = zip64(a0, b0);
  let (c2, c3) = zip64(a1, b1);
  [I32X4(c0), I32X4(c1), I32X4(c2), I32X4(c3)]
}

/// Adds the last pass's values to the samples and limits them to `max`.
struct Adder<T> {
  dst: *mut T,
  stride: usize,
  max: i16,
}

impl<T: Pixel> Adder<T> {
  /// Adds `v` to eight samples, or to four if `narrow`.
  ///
  /// # Safety
  ///
  /// Row `y` has those samples from column `x` on, and may be written.
  #[inline(always)]
  unsafe fn add(&self, x: usize, y: usize, v: v128, narrow: bool) {
    let at = self.dst.add(y * self.stride + x);
    match T::type_enum() {
      PixelType::U8 => {
        let old = if narrow {
          v128_load32_zero(at.cast())
        } else {
          v128_load64_zero(at.cast())
        };
        let v = i16x8_add_sat(u16x8_extend_low_u8x16(old), v);
        let v = u8x16_narrow_i16x8(v, v);
        if narrow {
          v128_store32_lane::<0>(v, at.cast());
        } else {
          v128_store64_lane::<0>(v, at.cast());
        }
      }
      PixelType::U16 => {
        let old = if narrow {
          v128_load64_zero(at.cast())
        } else {
          v128_load(at.cast())
        };
        let v = i16x8_max(i16x8_add_sat(old, v), i16x8_splat(0));
        let v = i16x8_min(v, i16x8_splat(self.max));
        if narrow {
          v128_store64_lane::<0>(v, at.cast());
        } else {
          v128_store(at.cast(), v);
        }
      }
    }
  }
}

/// `rust::inverse_transform_add`
#[inline]
pub fn inverse_transform_add<T: Pixel>(
  input: &[T::Coeff], output: &mut PlaneRegionMut<'_, T>, eob: u16,
  tx_size: TxSize, tx_type: TxType, bd: usize, cpu: CpuFeatureLevel,
) {
  let (width, height) = (tx_size.width(), tx_size.height());
  let whole = output.rect().width >= width && output.rect().height >= height;
  if cpu < CpuFeatureLevel::SIMD128 || tx_type == TxType::WHT_WHT || !whole {
    return rust::inverse_transform_add(
      input, output, eob, tx_size, tx_type, bd, cpu,
    );
  }
  let to = Adder {
    dst: output.data_ptr_mut(),
    stride: output.plane_cfg.stride,
    max: ((1 << bd) - 1) as i16,
  };
  // SAFETY: the region holds the block and is borrowed for writing.
  unsafe {
    if tx_type == TxType::DCT_DCT && eob <= 1 {
      add_flat(i32::cast_from(input[0]), &to, tx_size, bd);
    } else {
      add_lanes(input, &to, tx_size, tx_type, bd);
    }
  }
}

/// Adds the transform of a block whose only coefficient is `dc`. Each pass
/// gives one value everywhere.
///
/// # Safety
///
/// `to` may write a block of the size.
unsafe fn add_flat<T: Pixel>(
  dc: i32, to: &Adder<T>, tx_size: TxSize, bd: usize,
) {
  let pass = |v: i32, range: usize| {
    let mut out = [0; 4];
    av1_idct4(&[Lane::clamp_value(v, range), 0, 0, 0], &mut out, range);
    out[0]
  };
  let dc = if tx_size.rect_ratio_log2().abs() == 1 {
    round_shift(dc * INV_SQRT2, SQRT2_BITS)
  } else {
    dc
  };
  let v = pass(dc, bd + 8);
  let v = round_shift(v, INV_INTERMEDIATE_SHIFTS[tx_size as usize]);
  let v = round_shift(pass(v, (bd + 6).max(16)), 4);
  let v = i16x8_splat(v.clamp(i16::MIN.into(), i16::MAX.into()) as i16);
  let width = tx_size.width();
  for y in 0..tx_size.height() {
    for x in (0..width).step_by(8) {
      to.add(x, y, v, width == 4);
    }
  }
}

/// `rust::inverse_transform_add` for the transforms that are not lossless.
///
/// # Safety
///
/// `to` may write a block of the size.
unsafe fn add_lanes<T: Pixel>(
  input: &[T::Coeff], to: &Adder<T>, tx_size: TxSize, tx_type: TxType,
  bd: usize,
) {
  let (width, height) = (tx_size.width(), tx_size.height());
  let (columns, rows) = (width.min(32), height.min(32));
  let input = &input[..columns * rows];
  let types = get_1d_tx_types(tx_type);

  // Every row of the first four columns, then of the next four. The rows a
  // transform of 64 does not code stay zero.
  let mut buffer = [MaybeUninit::uninit(); 64 * 64 / 4];
  let buffer =
    init_slice_repeat_mut(&mut buffer[..width * height / 4], I32X4::ZERO);

  let range = bd + 8;
  let rect = tx_size.rect_ratio_log2().abs() == 1;
  let transform = TXFM_FNS[types.1 as usize][tx_size.width_log2() - 2];
  // So do the last columns of one.
  let mut line = [I32X4::ZERO; 64];
  let mut out = [I32X4::ZERO; 64];
  for r in (0..rows).step_by(4) {
    let mut any = i32x4_splat(0);
    for (v, column) in line.iter_mut().zip(input.chunks_exact(rows)) {
      let raw = I32X4(load4::<T>(&column[r..]));
      any = v128_or(any, raw.0);
      *v =
        if rect { raw.times(INV_SQRT2).round_shift(SQRT2_BITS) } else { raw }
          .clamp_value(range);
    }
    // Rows of zeros stay that.
    if !v128_any_true(any) {
      continue;
    }
    transform(&line, &mut out, range);
    for (four, part) in
      out[..width].chunks_exact(4).zip(buffer.chunks_exact_mut(height))
    {
      part[r..r + 4].copy_from_slice(&transpose4(four));
    }
  }

  let range = (bd + 6).max(16);
  let shift = INV_INTERMEDIATE_SHIFTS[tx_size as usize];
  let transform = TXFM_FNS[types.0 as usize][tx_size.height_log2() - 2];
  let mut second = [I32X4::ZERO; 64];
  let mut pass = |part: &[I32X4], out: &mut [I32X4; 64]| {
    for (v, &raw) in line.iter_mut().zip(part) {
      *v = raw.round_shift(shift).clamp_value(range);
    }
    transform(&line, out, range);
  };
  for (i, parts) in buffer.chunks(2 * height).enumerate() {
    let (left, right) = parts.split_at(height);
    pass(left, &mut out);
    if !right.is_empty() {
      pass(right, &mut second);
    }
    for y in 0..height {
      let (a, b) = (out[y].round_shift(4), second[y].round_shift(4));
      to.add(8 * i, y, i16x8_narrow_i32x4(a.0, b.0), width == 4);
    }
  }
}
