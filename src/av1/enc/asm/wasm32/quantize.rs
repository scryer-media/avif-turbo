// Copyright (c) 2019-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Quantizers and dequantizers, after the SSE4.1 ones in
//! `crate::av1::enc::asm::x86::quantize`. Each returns the result of the scalar code in
//! `crate::av1::enc::quantize`, bit for bit.

use super::{max_lane_u16, zip16};
use crate::av1::enc::asm::shared::quantize::*;
use crate::av1::enc::cpu_features::CpuFeatureLevel;
use crate::av1::enc::quantize::*;
use crate::av1::enc::transform::TxSize;
use crate::av1::enc::util::*;
use std::arch::wasm32::*;
use std::mem::MaybeUninit;

/// The compiler makes as good vectors of this one itself.
pub use crate::av1::enc::quantize::rust::dequantize;

/// The lowest level that has a `quantize_ac`.
pub(crate) const QUANTIZE_AC_LEVEL: CpuFeatureLevel = CpuFeatureLevel::SIMD128;

/// Eight coefficients as 32-bit lanes.
///
/// # Safety
///
/// `p` points to eight coefficients.
trait Lanes: Copy {
  unsafe fn load(p: *const Self) -> (v128, v128);
  /// Narrows by truncation, as `CastFromPrimitive` does.
  unsafe fn store(p: *mut Self, v0: v128, v1: v128);
}

impl Lanes for i16 {
  #[inline(always)]
  unsafe fn load(p: *const i16) -> (v128, v128) {
    let v = v128_load(p.cast());
    (i32x4_extend_low_i16x8(v), i32x4_extend_high_i16x8(v))
  }

  #[inline(always)]
  unsafe fn store(p: *mut i16, v0: v128, v1: v128) {
    let v = i16x8_shuffle::<0, 2, 4, 6, 8, 10, 12, 14>(v0, v1);
    v128_store(p.cast(), v);
  }
}

impl Lanes for i32 {
  #[inline(always)]
  unsafe fn load(p: *const i32) -> (v128, v128) {
    (v128_load(p.cast()), v128_load(p.add(4).cast()))
  }

  #[inline(always)]
  unsafe fn store(p: *mut i32, v0: v128, v1: v128) {
    v128_store(p.cast(), v0);
    v128_store(p.add(4).cast(), v1);
  }
}

/// Zeroes `n` levels.
///
/// # Safety
///
/// `qcoeffs` points to `n` elements, and `n` is a multiple of eight.
#[inline(always)]
unsafe fn zero_levels<C: Lanes>(qcoeffs: *mut C, n: usize) {
  let zero = i32x4_splat(0);
  for i in (0..n).step_by(8) {
    C::store(qcoeffs.add(i), zero, zero);
  }
}

/// Negates the lanes of 32 bits whose `sign` is set.
#[inline(always)]
fn with_sign32(v: v128, sign: v128) -> v128 {
  i32x4_sub(v128_xor(v, sign), sign)
}

/// Negates the lanes of 16 bits whose `sign` is set.
#[inline(always)]
fn with_sign16(v: v128, sign: v128) -> v128 {
  i16x8_sub(v128_xor(v, sign), sign)
}

/// The high halves of the products of unsigned 16-bit lanes.
#[inline(always)]
fn mulhi_u16(a: v128, b: v128) -> v128 {
  i16x8_shuffle::<1, 3, 5, 7, 9, 11, 13, 15>(
    u32x4_extmul_low_u16x8(a, b),
    u32x4_extmul_high_u16x8(a, b),
  )
}

/// Quantizes the AC coefficients of a block whose DC level is already in
/// `qcoeffs[0]`, zeroes every level past the end of the block, and returns
/// the end of the block.
///
/// # Panics
///
/// - If `cpu` is below [`QUANTIZE_AC_LEVEL`]
pub(crate) fn quantize_ac<T: Coefficient>(
  qc: &AcQuant, coeffs: &[T], qcoeffs: &mut [T], scan: &[u16], iscan: &[u16],
  cpu: CpuFeatureLevel,
) -> u16 {
  assert!(cpu >= QUANTIZE_AC_LEVEL);
  let n = iscan.len();
  assert!(n % 8 == 0);
  assert!(coeffs.len() >= n && qcoeffs.len() >= n && scan.len() == n);
  let mut open: OpenLevels = [0; 128];
  assert!(n <= 8 * open.len());
  let dc = qcoeffs[0];
  let (src, dst, order) =
    (coeffs.as_ptr(), qcoeffs.as_mut_ptr(), iscan.as_ptr());
  // SAFETY: every load and store lies in the first `n` elements of slices
  // checked above to hold them, and `T` is the type its pixel type names.
  let (eob, any_open) = unsafe {
    let open = &mut open;
    match <T::Pixel as Pixel>::type_enum() {
      PixelType::U8 => {
        let (src, dst) = (src as *const i16, dst as *mut i16);
        let scale = qc.log_tx_scale;
        let narrow = qc.narrow().and_then(|narrow| {
          quantize_ac_narrow(&narrow, scale, src, dst, order, n, open)
        });
        match narrow {
          Some(done) => done,
          None => quantize_ac_wide(qc, src, dst, order, n, open),
        }
      }
      PixelType::U16 => {
        let (src, dst) = (src as *const i32, dst as *mut i32);
        quantize_ac_wide(qc, src, dst, order, n, open)
      }
    }
  };
  qcoeffs[0] = dc;
  if eob == 0 {
    return u16::from(dc != T::cast_from(0));
  }
  if any_open {
    settle_open_levels(&mut open, qcoeffs, scan, iscan, eob);
  }
  eob
}

/// The constants of `quantize_ac` in every lane.
#[derive(Clone, Copy)]
struct Level {
  quant: v128,
  mul: v128,
  add: v128,
  shift: u32,
  offset0: v128,
  offset1: v128,
}

impl Level {
  /// The signed levels of the magnitudes `abs` where `coded` is set, and the
  /// lanes among them that hang on the levels before them.
  #[inline(always)]
  fn level(self, sign: v128, abs: v128, coded: v128) -> (v128, v128) {
    // `divu_pair`
    let low = i64x2_add(u64x2_extmul_low_u32x4(abs, self.mul), self.add);
    let high = i64x2_add(u64x2_extmul_high_u32x4(abs, self.mul), self.add);
    let high = i32x4_shuffle::<1, 3, 5, 7>(low, high);
    let trunc = u32x4_shr(high, self.shift);

    let next = i32x4_add(i32x4_mul(trunc, self.quant), self.quant);
    let up0 = u32x4_ge(i32x4_add(abs, self.offset0), next);
    let up1 = u32x4_ge(i32x4_add(abs, self.offset1), next);
    let one = i32x4_splat(1);
    let up = v128_bitselect(up1, up0, i32x4_gt(trunc, one));
    let open =
      v128_and(v128_and(i32x4_eq(trunc, one), coded), v128_andnot(up1, up0));
    let level = v128_and(i32x4_sub(trunc, up), coded);
    (with_sign32(level, sign), open)
  }
}

/// Returns the end of the block, zero when no AC coefficient reaches the
/// dead zone, and whether some level hangs on the levels before it. Those are
/// marked in `open`.
///
/// # Safety
///
/// The pointers are to `n` elements each, and `n` is a multiple of eight.
unsafe fn quantize_ac_wide<C: Lanes>(
  qc: &AcQuant, coeffs: *const C, qcoeffs: *mut C, iscan: *const u16,
  n: usize, open: &mut OpenLevels,
) -> (u16, bool) {
  let zero = i32x4_splat(0);
  let below = i32x4_splat(qc.deadzone - 1);
  let mut last = zero;
  for i in (0..n).step_by(8) {
    let (c0, c1) = C::load(coeffs.add(i));
    let above = i16x8_narrow_i32x4(
      i32x4_gt(i32x4_abs(c0), below),
      i32x4_gt(i32x4_abs(c1), below),
    );
    let order = v128_load(iscan.add(i).cast());
    last = u16x8_max(last, v128_and(order, above));
  }
  let last = max_lane_u16(last);
  // The DC coefficient has scan index zero and its own quantizer.
  if last == 0 {
    zero_levels(qcoeffs, n);
    return (0, false);
  }

  let (mul, add, shift) = qc.mul_add;
  let q = Level {
    quant: u32x4_splat(qc.quant),
    mul: u32x4_splat(mul),
    add: u64x2_splat(u64::from(add)),
    shift,
    offset0: u32x4_splat(qc.offset0),
    offset1: u32x4_splat(qc.offset1),
  };
  let scale = qc.log_tx_scale as u32;
  // Smaller magnitudes round to zero under the bias for a level of zero.
  let least = u32x4_splat(qc.quant - qc.offset0);
  let end = u16x8_splat(last);
  let mut any_open = 0;
  for i in (0..n).step_by(8) {
    let (c0, c1) = C::load(coeffs.add(i));
    let (c0, c1) = (i32x4_shl(c0, scale), i32x4_shl(c1, scale));
    let (a0, a1) = (i32x4_abs(c0), i32x4_abs(c1));
    let order = v128_load(iscan.add(i).cast());
    let coded = v128_and(
      u16x8_le(order, end),
      i16x8_narrow_i32x4(u32x4_ge(a0, least), u32x4_ge(a1, least)),
    );
    if !v128_any_true(coded) {
      C::store(qcoeffs.add(i), zero, zero);
      continue;
    }
    let (coded0, coded1) = zip16(coded, coded);
    let (l0, open0) = q.level(i32x4_shr(c0, 31), a0, coded0);
    let (l1, open1) = q.level(i32x4_shr(c1, 31), a1, coded1);
    let hangs = i16x8_bitmask(i16x8_narrow_i32x4(open0, open1));
    any_open |= hangs;
    open[i / 8] = hangs;
    C::store(qcoeffs.add(i), l0, l1);
  }
  (last + 1, any_open != 0)
}

/// `quantize_ac_wide` in 16-bit lanes. Returns `None`, with nothing that
/// matters written, when a scaled magnitude takes more than 16 bits.
///
/// # Safety
///
/// The pointers are to `n` elements each, and `n` is a multiple of eight.
unsafe fn quantize_ac_narrow(
  qc: &NarrowQuant, log_tx_scale: usize, coeffs: *const i16,
  qcoeffs: *mut i16, iscan: *const u16, n: usize, open: &mut OpenLevels,
) -> Option<(u16, bool)> {
  let zero = i16x8_splat(0);
  let deadzone = u16x8_splat(qc.deadzone);
  let mut last = zero;
  let mut peak = zero;
  for i in (0..n).step_by(8) {
    let abs = i16x8_abs(v128_load(coeffs.add(i).cast()));
    let order = v128_load(iscan.add(i).cast());
    last = u16x8_max(last, v128_and(order, u16x8_ge(abs, deadzone)));
    peak = u16x8_max(peak, abs);
  }
  // The DC coefficient has scan index zero and its own quantizer.
  let last = max_lane_u16(last);
  if last == 0 {
    zero_levels(qcoeffs, n);
    return Some((0, false));
  }
  if u32::from(max_lane_u16(peak)) << log_tx_scale > 0xffff {
    return None;
  }

  let quant = u16x8_splat(qc.quant);
  let reciprocal = u16x8_splat(qc.reciprocal);
  let up0 = u16x8_splat(qc.up0);
  let up1 = u16x8_splat(qc.up1);
  let one = i16x8_splat(1);
  let end = u16x8_splat(last);
  let mut any_open = 0;
  for i in (0..n).step_by(8) {
    let c = v128_load(coeffs.add(i).cast());
    let abs = i16x8_shl(i16x8_abs(c), log_tx_scale as u32);
    let order = v128_load(iscan.add(i).cast());
    let inside = u16x8_le(order, end);

    let trunc = mulhi_u16(abs, reciprocal);
    let rest = i16x8_sub(abs, i16x8_mul(trunc, quant));
    let short = u16x8_ge(rest, quant);
    let trunc = i16x8_sub(trunc, short);
    let rest = i16x8_sub(rest, v128_and(short, quant));

    let round0 = u16x8_ge(rest, up0);
    let round1 = u16x8_ge(rest, up1);
    let round = v128_bitselect(round1, round0, u16x8_gt(trunc, one));
    let hangs = v128_and(
      v128_and(i16x8_eq(trunc, one), inside),
      v128_andnot(round1, round0),
    );
    let hangs = i16x8_bitmask(hangs);
    any_open |= hangs;
    open[i / 8] = hangs;
    let level = v128_and(i16x8_sub(trunc, round), inside);
    let level = with_sign16(level, i16x8_shr(c, 15));
    v128_store(qcoeffs.add(i).cast(), level);
  }
  Some((last + 1, any_open != 0))
}

/// `quantize_ac` with the step of each coefficient weighted by a matrix.
/// Returns `None`, with nothing written, when a magnitude is too large for
/// the kernels.
///
/// # Panics
///
/// - If `cpu` is below [`QUANTIZE_AC_LEVEL`]
pub(crate) fn quantize_ac_with_matrix<T: Coefficient>(
  qc: &MatrixQuant, coeffs: &[T], qcoeffs: &mut [T], scan: &[u16],
  iscan: &[u16], cpu: CpuFeatureLevel,
) -> Option<u16> {
  assert!(cpu >= QUANTIZE_AC_LEVEL);
  let n = iscan.len();
  assert!(n % 8 == 0);
  assert!(coeffs.len() >= n && qcoeffs.len() >= n && scan.len() == n);
  assert!(qc.weights.len() >= n);
  let mut open: OpenLevels = [0; 128];
  assert!(n <= 8 * open.len());
  let dc = qcoeffs[0];
  let (src, dst, order) =
    (coeffs.as_ptr(), qcoeffs.as_mut_ptr(), iscan.as_ptr());
  // SAFETY: every load and store lies in the first `n` elements of slices
  // checked above to hold them, and `T` is the type its pixel type names.
  let (eob, any_open) = unsafe {
    let open = &mut open;
    match <T::Pixel as Pixel>::type_enum() {
      PixelType::U8 => {
        let (src, dst) = (src as *const i16, dst as *mut i16);
        let narrow = if qc.is_narrow() {
          quantize_ac_with_matrix_narrow(qc, src, dst, order, n, open)
        } else {
          None
        };
        match narrow {
          Some(done) => done,
          None => quantize_ac_with_matrix_wide(qc, src, dst, order, n, open)?,
        }
      }
      PixelType::U16 => {
        let (src, dst) = (src as *const i32, dst as *mut i32);
        quantize_ac_with_matrix_wide(qc, src, dst, order, n, open)?
      }
    }
  };
  qcoeffs[0] = dc;
  if eob == 0 {
    return Some(u16::from(dc != T::cast_from(0)));
  }
  if any_open {
    settle_open_levels(&mut open, qcoeffs, scan, iscan, eob);
  }
  Some(eob)
}

/// `(quant * weight + 16) >> 5` for eight weights, where `quant8` is eight
/// times a quantizer below 2^12.
///
/// # Safety
///
/// `weights` points to eight weights.
#[inline(always)]
unsafe fn matrix_steps(weights: *const u8, quant8: v128) -> v128 {
  // The rounding multiply shifts right by fifteen, so the factors carry ten
  // more bits between them.
  i16x8_q15mulr_sat(i16x8_shl(u16x8_load_extend_u8x8(weights), 7), quant8)
}

/// `step - step * bias / 256`, where `bias` holds a bias times 256.
#[inline(always)]
fn round_up_from(step: v128, bias: v128) -> v128 {
  i16x8_sub(step, mulhi_u16(step, bias))
}

/// `a / b` for unsigned 16-bit lanes, in single precision.
#[inline(always)]
fn div_u16(a: v128, b: v128) -> v128 {
  let float_low = |v| f32x4_convert_i32x4(u32x4_extend_low_u16x8(v));
  let float_high = |v| f32x4_convert_i32x4(u32x4_extend_high_u16x8(v));
  u16x8_narrow_i32x4(
    i32x4_trunc_sat_f32x4(f32x4_div(float_low(a), float_low(b))),
    i32x4_trunc_sat_f32x4(f32x4_div(float_high(a), float_high(b))),
  )
}

/// `quantize_ac_with_matrix_wide` in 16-bit lanes. Returns `None`, with
/// nothing written, when a scaled magnitude takes more than 16 bits.
///
/// # Safety
///
/// The pointers, and the weights, are to `n` elements each, `n` is a multiple
/// of eight, and `qc.is_narrow()`.
unsafe fn quantize_ac_with_matrix_narrow(
  qc: &MatrixQuant, coeffs: *const i16, qcoeffs: *mut i16, iscan: *const u16,
  n: usize, open: &mut OpenLevels,
) -> Option<(u16, bool)> {
  let zero = i16x8_splat(0);
  let weights = qc.weights.as_ptr();
  let quant8 = u16x8_splat((qc.quant << 3) as u16);
  let scale = qc.log_tx_scale as u32;
  let bias_eob = u16x8_splat((AC_BIAS_EOB << 8) as u16);
  // What rounds a threshold up when it is divided by the scale
  let ceil = i16x8_splat((1 << scale) - 1);
  let mut last = zero;
  let mut peak = zero;
  for i in (0..n).step_by(8) {
    let abs = i16x8_abs(v128_load(coeffs.add(i).cast()));
    peak = u16x8_max(peak, abs);
    let step = matrix_steps(weights.add(i), quant8);
    let least = round_up_from(step, bias_eob);
    let least = u16x8_shr(i16x8_add(least, ceil), scale);
    let order = v128_load(iscan.add(i).cast());
    last = u16x8_max(last, v128_and(order, u16x8_ge(abs, least)));
  }
  if u32::from(max_lane_u16(peak)) << scale > 0xffff {
    return None;
  }
  // The DC coefficient has scan index zero and its own quantizer.
  let last = max_lane_u16(last);
  if last == 0 {
    zero_levels(qcoeffs, n);
    return Some((0, false));
  }

  let bias0 = u16x8_splat((AC_BIAS_SMALL << 8) as u16);
  let bias1 = u16x8_splat((AC_BIAS_LARGE << 8) as u16);
  let one = i16x8_splat(1);
  let end = u16x8_splat(last);
  let mut any_open = 0;
  for i in (0..n).step_by(8) {
    let c = v128_load(coeffs.add(i).cast());
    let abs = i16x8_shl(i16x8_abs(c), scale);
    let step = matrix_steps(weights.add(i), quant8);
    let up0 = round_up_from(step, bias0);
    let order = v128_load(iscan.add(i).cast());
    // Smaller magnitudes round to zero under the bias for a level of zero.
    let coded = v128_and(u16x8_le(order, end), u16x8_ge(abs, up0));
    if !v128_any_true(coded) {
      v128_store(qcoeffs.add(i).cast(), zero);
      continue;
    }

    let up1 = round_up_from(step, bias1);
    let trunc = div_u16(abs, step);
    let rest = i16x8_sub(abs, i16x8_mul(trunc, step));
    let round0 = u16x8_ge(rest, up0);
    let round1 = u16x8_ge(rest, up1);
    let round = v128_bitselect(round1, round0, u16x8_gt(trunc, one));
    let hangs = v128_and(
      v128_and(i16x8_eq(trunc, one), coded),
      v128_andnot(round1, round0),
    );
    let hangs = i16x8_bitmask(hangs);
    any_open |= hangs;
    open[i / 8] = hangs;
    let level = v128_and(i16x8_sub(trunc, round), coded);
    let level = with_sign16(level, i16x8_shr(c, 15));
    v128_store(qcoeffs.add(i).cast(), level);
  }
  Some((last + 1, any_open != 0))
}

/// `(quant * weight + 16) >> 5` for four weights.
///
/// # Safety
///
/// `weights` points to four weights.
#[inline(always)]
unsafe fn matrix_steps_wide(weights: *const u8, quant: v128) -> v128 {
  let weights = u16x8_extend_low_u8x16(v128_load32_zero(weights.cast()));
  let step = i32x4_mul(u32x4_extend_low_u16x8(weights), quant);
  u32x4_shr(i32x4_add(step, i32x4_splat(16)), 5)
}

/// `step - step * bias / 256`
#[inline(always)]
fn round_up_from_wide(step: v128, bias: u32) -> v128 {
  i32x4_sub(step, u32x4_shr(i32x4_mul(step, u32x4_splat(bias)), 8))
}

/// The signed levels of the scaled coefficients `c` where `coded` is set, and
/// the lanes among them that hang on the levels before them. `up0` is where a
/// remainder rounds up after a zero.
#[inline(always)]
fn matrix_level(c: v128, step: v128, up0: v128, coded: v128) -> (v128, v128) {
  let abs = i32x4_abs(c);
  let one = i32x4_splat(1);
  let trunc = i32x4_trunc_sat_f32x4(f32x4_div(
    f32x4_convert_i32x4(abs),
    f32x4_convert_i32x4(step),
  ));
  let rest = i32x4_sub(abs, i32x4_mul(trunc, step));
  let up1 = round_up_from_wide(step, AC_BIAS_LARGE);
  let round0 = u32x4_ge(rest, up0);
  let round1 = u32x4_ge(rest, up1);
  let round = v128_bitselect(round1, round0, i32x4_gt(trunc, one));
  let hangs = v128_and(
    v128_and(i32x4_eq(trunc, one), coded),
    v128_andnot(round1, round0),
  );
  let level = v128_and(i32x4_sub(trunc, round), coded);
  (with_sign32(level, i32x4_shr(c, 31)), hangs)
}

/// Returns what `quantize_ac_wide` does, or `None`, with nothing written,
/// when a scaled magnitude is not below 2^24.
///
/// # Safety
///
/// The pointers, and the weights, are to `n` elements each, and `n` is a
/// multiple of eight.
unsafe fn quantize_ac_with_matrix_wide<C: Lanes>(
  qc: &MatrixQuant, coeffs: *const C, qcoeffs: *mut C, iscan: *const u16,
  n: usize, open: &mut OpenLevels,
) -> Option<(u16, bool)> {
  let zero = i32x4_splat(0);
  let weights = qc.weights.as_ptr();
  let quant = u32x4_splat(qc.quant);
  let scale = qc.log_tx_scale as u32;
  let mut last = zero;
  let mut peak = zero;
  for i in (0..n).step_by(8) {
    let (c0, c1) = C::load(coeffs.add(i));
    let (a0, a1) = (i32x4_abs(c0), i32x4_abs(c1));
    // The bits of every magnitude
    peak = v128_or(peak, v128_or(a0, a1));
    let s0 = matrix_steps_wide(weights.add(i), quant);
    let s1 = matrix_steps_wide(weights.add(i + 4), quant);
    let above = i16x8_narrow_i32x4(
      u32x4_ge(i32x4_shl(a0, scale), round_up_from_wide(s0, AC_BIAS_EOB)),
      u32x4_ge(i32x4_shl(a1, scale), round_up_from_wide(s1, AC_BIAS_EOB)),
    );
    let order = v128_load(iscan.add(i).cast());
    last = u16x8_max(last, v128_and(order, above));
  }
  let large = i32x4_splat(!((1 << (24 - scale)) - 1));
  if v128_any_true(v128_and(peak, large)) {
    return None;
  }
  // The DC coefficient has scan index zero and its own quantizer.
  let last = max_lane_u16(last);
  if last == 0 {
    zero_levels(qcoeffs, n);
    return Some((0, false));
  }

  let end = u16x8_splat(last);
  let mut any_open = 0;
  for i in (0..n).step_by(8) {
    let (c0, c1) = C::load(coeffs.add(i));
    let (c0, c1) = (i32x4_shl(c0, scale), i32x4_shl(c1, scale));
    let s0 = matrix_steps_wide(weights.add(i), quant);
    let s1 = matrix_steps_wide(weights.add(i + 4), quant);
    let least0 = round_up_from_wide(s0, AC_BIAS_SMALL);
    let least1 = round_up_from_wide(s1, AC_BIAS_SMALL);
    let inside = u16x8_le(v128_load(iscan.add(i).cast()), end);
    let (inside0, inside1) = zip16(inside, inside);
    // Smaller magnitudes round to zero under the bias for a level of zero.
    let coded0 = v128_and(inside0, u32x4_ge(i32x4_abs(c0), least0));
    let coded1 = v128_and(inside1, u32x4_ge(i32x4_abs(c1), least1));
    if !v128_any_true(v128_or(coded0, coded1)) {
      C::store(qcoeffs.add(i), zero, zero);
      continue;
    }
    let (l0, open0) = matrix_level(c0, s0, least0, coded0);
    let (l1, open1) = matrix_level(c1, s1, least1, coded1);
    let hangs = i16x8_bitmask(i16x8_narrow_i32x4(open0, open1));
    any_open |= hangs;
    open[i / 8] = hangs;
    C::store(qcoeffs.add(i), l0, l1);
  }
  Some((last + 1, any_open != 0))
}

/// Rounds the coefficients of a block to the nearest levels under the steps
/// a matrix makes of the AC quantizer, and writes the magnitudes in steps.
/// Returns the largest place in the scan of a level that is not zero, or zero.
///
/// The quotient of a magnitude and a step is a half, or at least
/// `1 / (2 * step)` from it. Steps are below 2^18, so adding a half does not
/// round one below a half up to one.
pub(crate) fn round_ac_with_matrix<T: Coefficient>(
  qc: &MatrixQuant, coeffs: &[T], qcoeffs: &mut [T],
  magnitudes: &mut [MaybeUninit<f32>], iscan: &[u16], cpu: CpuFeatureLevel,
) -> u16 {
  assert!(cpu >= QUANTIZE_AC_LEVEL);
  let n = iscan.len();
  assert!(n % 8 == 0);
  assert!(coeffs.len() >= n && qcoeffs.len() >= n);
  assert!(magnitudes.len() >= n && qc.weights.len() >= n);
  let (src, dst) = (coeffs.as_ptr(), qcoeffs.as_mut_ptr());
  let steps = magnitudes.as_mut_ptr() as *mut f32;
  let order = iscan.as_ptr();
  // SAFETY: every load and store lies in the first `n` elements of slices
  // checked above to hold them, and `T` is the type its pixel type names.
  unsafe {
    match <T::Pixel as Pixel>::type_enum() {
      PixelType::U8 => {
        round_ac_lanes(qc, src as *const i16, dst as *mut i16, steps, order, n)
      }
      PixelType::U16 => {
        round_ac_lanes(qc, src as *const i32, dst as *mut i32, steps, order, n)
      }
    }
  }
}

/// The magnitudes of four coefficients in steps, their signed levels, and
/// which of those are not zero.
#[inline(always)]
fn round(c: v128, step: v128, scale: u32) -> (v128, v128, v128) {
  let half = f32x4_splat(0.5);
  let abs = i32x4_shl(i32x4_abs(c), scale);
  let step = f32x4_convert_i32x4(i32x4_max(step, i32x4_splat(1)));
  let x = f32x4_div(f32x4_convert_i32x4(abs), step);
  let level = i32x4_trunc_sat_f32x4(f32x4_add(x, half));
  (x, with_sign32(level, i32x4_shr(c, 31)), f32x4_ge(x, half))
}

/// # Safety
///
/// The pointers, and the weights, are to `n` elements each, and `n` is a
/// multiple of eight.
unsafe fn round_ac_lanes<C: Lanes>(
  qc: &MatrixQuant, coeffs: *const C, qcoeffs: *mut C, magnitudes: *mut f32,
  iscan: *const u16, n: usize,
) -> u16 {
  let weights = qc.weights.as_ptr();
  let quant = u32x4_splat(qc.quant);
  let scale = qc.log_tx_scale as u32;
  let mut last = i16x8_splat(0);
  for i in (0..n).step_by(8) {
    let (c0, c1) = C::load(coeffs.add(i));
    let s0 = matrix_steps_wide(weights.add(i), quant);
    let s1 = matrix_steps_wide(weights.add(i + 4), quant);
    let (x0, l0, coded0) = round(c0, s0, scale);
    let (x1, l1, coded1) = round(c1, s1, scale);
    v128_store(magnitudes.add(i).cast(), x0);
    v128_store(magnitudes.add(i + 4).cast(), x1);
    C::store(qcoeffs.add(i), l0, l1);
    let order = v128_load(iscan.add(i).cast());
    let coded = i16x8_narrow_i32x4(coded0, coded1);
    last = u16x8_max(last, v128_and(order, coded));
  }
  max_lane_u16(last)
}

/// `crate::av1::enc::quantize::rust::dequantize_with_matrix` in a kernel where one
/// runs.
#[inline(always)]
pub fn dequantize_with_matrix<T: Coefficient>(
  qindex: u8, coeffs: &[T], rcoeffs: &mut [MaybeUninit<T>], tx_size: TxSize,
  bit_depth: usize, dc_delta_q: i8, ac_delta_q: i8, matrix: &[u8],
  cpu: CpuFeatureLevel,
) {
  let n = coeffs.len().min(rcoeffs.len());
  let quants = [
    i32::from(dc_q(qindex, dc_delta_q, bit_depth).get()),
    i32::from(ac_q(qindex, ac_delta_q, bit_depth).get()),
  ];
  let pixel = <T::Pixel as Pixel>::type_enum();
  // The kernel for 16-bit coefficients finds the steps in 16-bit lanes.
  let too_wide =
    matches!(pixel, PixelType::U8) && quants[0].max(quants[1]) >= 1 << 12;
  if cpu < CpuFeatureLevel::SIMD128 || n % 8 != 0 || too_wide {
    return crate::av1::enc::quantize::rust::dequantize_with_matrix(
      qindex, coeffs, rcoeffs, tx_size, bit_depth, dc_delta_q, ac_delta_q,
      matrix, cpu,
    );
  }
  assert!(matrix.len() >= n);
  let scale = get_log_tx_scale(tx_size) as u32;
  let limit = 1 << (bit_depth + 7);
  let (src, dst) = (coeffs.as_ptr(), rcoeffs.as_mut_ptr());
  let weights = matrix.as_ptr();
  // SAFETY: every load and store lies in the first `n` elements of the
  // slices, `T` is the type its pixel type names, and the quantizers of the
  // 16-bit kernel are checked above.
  unsafe {
    match pixel {
      PixelType::U8 => {
        let (src, dst) = (src as *const i16, dst as *mut i16);
        dequantize_with_matrix_narrow(src, dst, weights, quants, scale, n);
      }
      PixelType::U16 => {
        let (src, dst) = (src as *const i32, dst as *mut i32);
        dequantize_with_matrix_wide(
          src, dst, weights, quants, scale, limit, n,
        );
      }
    }
  }
}

/// `dequantize_with_matrix` for the coefficients of 8-bit pictures, whose
/// limits are those of an `i16`.
///
/// # Safety
///
/// The pointers are to `n` elements each, `n` is a multiple of eight, and the
/// quantizers are below 2^12.
unsafe fn dequantize_with_matrix_narrow(
  coeffs: *const i16, rcoeffs: *mut i16, weights: *const u8, quants: [i32; 2],
  scale: u32, n: usize,
) {
  let low24 = i32x4_splat(0xff_ffff);
  let max = i16x8_splat(0x7fff);
  let ac = i16x8_splat((quants[1] << 3) as i16);
  let mut quant8 = i16x8_replace_lane::<0>(ac, (quants[0] << 3) as i16);
  for i in (0..n).step_by(8) {
    let c = v128_load(coeffs.add(i).cast());
    let abs = i16x8_abs(c);
    let step = matrix_steps(weights.add(i), quant8);
    let r0 = v128_and(u32x4_extmul_low_u16x8(abs, step), low24);
    let r1 = v128_and(u32x4_extmul_high_u16x8(abs, step), low24);
    let value = u16x8_narrow_i32x4(u32x4_shr(r0, scale), u32x4_shr(r1, scale));
    // A negative value reaches one further.
    let sign = i16x8_shr(c, 15);
    let value = u16x8_min(value, i16x8_sub(max, sign));
    v128_store(rcoeffs.add(i).cast(), with_sign16(value, sign));
    quant8 = ac;
  }
}

/// `dequantize_with_matrix` in 32-bit lanes, with levels limited to `limit`.
///
/// # Safety
///
/// The pointers are to `n` elements each, and `n` is a multiple of eight.
unsafe fn dequantize_with_matrix_wide(
  coeffs: *const i32, rcoeffs: *mut i32, weights: *const u8, quants: [i32; 2],
  scale: u32, limit: i32, n: usize,
) {
  let low24 = i32x4_splat(0xff_ffff);
  let (low, high) = (i32x4_splat(-limit), i32x4_splat(limit - 1));
  let ac = i32x4_splat(quants[1]);
  let mut quant = i32x4_replace_lane::<0>(ac, quants[0]);
  for i in (0..n).step_by(4) {
    let c = v128_load(coeffs.add(i).cast());
    let step = matrix_steps_wide(weights.add(i), quant);
    let value = i32x4_mul(i32x4_abs(c), step);
    let value = u32x4_shr(v128_and(value, low24), scale);
    let value = with_sign32(value, i32x4_shr(c, 31));
    let value = i32x4_max(i32x4_min(value, high), low);
    v128_store(rcoeffs.add(i).cast(), value);
    quant = ac;
  }
}
