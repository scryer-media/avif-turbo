// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! NEON quantizer and dequantizer. Each returns the result of the scalar code
//! in `crate::av1::enc::quantize`, bit for bit.

use crate::av1::enc::asm::shared::quantize::*;
use crate::av1::enc::cpu_features::CpuFeatureLevel;
use crate::av1::enc::quantize::*;
use crate::av1::enc::transform::TxSize;
use crate::av1::enc::util::*;
use core::arch::aarch64::*;
use std::mem::MaybeUninit;

/// The lowest level that has a `quantize_ac`.
pub(crate) const QUANTIZE_AC_LEVEL: CpuFeatureLevel = CpuFeatureLevel::NEON;

/// Eight coefficients as two vectors of 32-bit lanes.
trait Lanes: Copy {
  unsafe fn load(p: *const Self) -> (int32x4_t, int32x4_t);
  /// Narrows by truncation, as `CastFromPrimitive` does.
  unsafe fn store(p: *mut Self, v: (int32x4_t, int32x4_t));
}

impl Lanes for i16 {
  #[inline(always)]
  unsafe fn load(p: *const i16) -> (int32x4_t, int32x4_t) {
    let v = vld1q_s16(p);
    (vmovl_s16(vget_low_s16(v)), vmovl_high_s16(v))
  }
  #[inline(always)]
  unsafe fn store(p: *mut i16, v: (int32x4_t, int32x4_t)) {
    vst1q_s16(p, vmovn_high_s32(vmovn_s32(v.0), v.1));
  }
}

impl Lanes for i32 {
  #[inline(always)]
  unsafe fn load(p: *const i32) -> (int32x4_t, int32x4_t) {
    (vld1q_s32(p), vld1q_s32(p.add(4)))
  }
  #[inline(always)]
  unsafe fn store(p: *mut i32, v: (int32x4_t, int32x4_t)) {
    vst1q_s32(p, v.0);
    vst1q_s32(p.add(4), v.1);
  }
}

#[inline(always)]
unsafe fn dc_ac_s32(dc: i32, ac: i32) -> int32x4_t {
  vsetq_lane_s32::<0>(dc, vdupq_n_s32(ac))
}

/// Quantizes the AC coefficients of a block whose DC level is already in
/// `qcoeffs[0]`, zeroes every level past the end of the block, and returns
/// the end of the block.
pub(crate) fn quantize_ac<T: Coefficient>(
  qc: &AcQuant, coeffs: &[T], qcoeffs: &mut [T], scan: &[u16], iscan: &[u16],
  _cpu: CpuFeatureLevel,
) -> u16 {
  let n = iscan.len();
  assert!(n % 8 == 0);
  assert!(coeffs.len() >= n && qcoeffs.len() >= n && scan.len() == n);
  let mut open: OpenLevels = [0; 128];
  assert!(n <= 8 * open.len());
  let dc = qcoeffs[0];
  // SAFETY: every load and store lies in the first `n` elements of slices
  // checked above to hold them.
  let (eob, any_open) = unsafe {
    match <T::Pixel as Pixel>::type_enum() {
      PixelType::U8 => {
        let coeffs = coeffs.as_ptr() as *const i16;
        let qcoeffs = qcoeffs.as_mut_ptr() as *mut i16;
        let iscan = iscan.as_ptr();
        qc.narrow()
          .and_then(|narrow| {
            let scale = qc.log_tx_scale;
            quantize_ac_narrow_neon(
              &narrow, scale, coeffs, qcoeffs, iscan, n, &mut open,
            )
          })
          .unwrap_or_else(|| {
            quantize_ac_neon(qc, coeffs, qcoeffs, iscan, n, &mut open)
          })
      }
      PixelType::U16 => quantize_ac_neon(
        qc,
        coeffs.as_ptr() as *const i32,
        qcoeffs.as_mut_ptr() as *mut i32,
        iscan.as_ptr(),
        n,
        &mut open,
      ),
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

/// The lanes that are set, as the bits of a byte.
#[inline(always)]
unsafe fn lane_bits(mask: uint16x8_t) -> u8 {
  const BITS: [u16; 8] = [1, 2, 4, 8, 16, 32, 64, 128];
  vaddvq_u16(vandq_u16(mask, vld1q_u16(BITS.as_ptr()))) as u8
}

/// `quantize_ac_neon` in 16-bit lanes. Returns `None`, with nothing that
/// matters written, when a scaled magnitude takes more than 16 bits.
#[inline(always)]
unsafe fn quantize_ac_narrow_neon(
  qc: &NarrowQuant, log_tx_scale: usize, coeffs: *const i16,
  qcoeffs: *mut i16, iscan: *const u16, n: usize, open: &mut OpenLevels,
) -> Option<(u16, bool)> {
  let deadzone = vdupq_n_u16(qc.deadzone);
  let mut last = vdupq_n_u16(0);
  let mut peak = vdupq_n_u16(0);
  for i in (0..n).step_by(8) {
    let abs = vreinterpretq_u16_s16(vabsq_s16(vld1q_s16(coeffs.add(i))));
    let above = vcgeq_u16(abs, deadzone);
    last = vmaxq_u16(last, vandq_u16(vld1q_u16(iscan.add(i)), above));
    peak = vmaxq_u16(peak, abs);
  }
  // The DC coefficient has scan index zero and its own quantizer.
  let last = vmaxvq_u16(last);
  if last == 0 {
    for i in (0..n).step_by(8) {
      vst1q_s16(qcoeffs.add(i), vdupq_n_s16(0));
    }
    return Some((0, false));
  }
  if u32::from(vmaxvq_u16(peak)) << log_tx_scale > 0xffff {
    return None;
  }

  let scale = vdupq_n_s16(log_tx_scale as i16);
  let quant = vdupq_n_u16(qc.quant);
  let reciprocal = vdupq_n_u16(qc.reciprocal);
  let up0 = vdupq_n_u16(qc.up0);
  let up1 = vdupq_n_u16(qc.up1);
  let one = vdupq_n_u16(1);
  let end = vdupq_n_u16(last);
  let mut any_open = vdupq_n_u16(0);
  for i in (0..n).step_by(8) {
    let c = vld1q_s16(coeffs.add(i));
    let sign = vshrq_n_s16::<15>(c);
    let abs = vshlq_u16(vreinterpretq_u16_s16(vabsq_s16(c)), scale);
    let inside = vcleq_u16(vld1q_u16(iscan.add(i)), end);

    let trunc = vuzp2q_u16(
      vreinterpretq_u16_u32(vmull_u16(
        vget_low_u16(abs),
        vget_low_u16(reciprocal),
      )),
      vreinterpretq_u16_u32(vmull_high_u16(abs, reciprocal)),
    );
    let rest = vmlsq_u16(abs, trunc, quant);
    let short = vcgeq_u16(rest, quant);
    let trunc = vsubq_u16(trunc, short);
    let rest = vsubq_u16(rest, vandq_u16(short, quant));

    let round0 = vcgeq_u16(rest, up0);
    let round1 = vcgeq_u16(rest, up1);
    let round = vbslq_u16(vcgtq_u16(trunc, one), round1, round0);
    let hangs = vandq_u16(
      vandq_u16(vceqq_u16(trunc, one), inside),
      vbicq_u16(round1, round0),
    );
    any_open = vorrq_u16(any_open, hangs);
    open[i / 8] = lane_bits(hangs);
    let level =
      vreinterpretq_s16_u16(vandq_u16(vsubq_u16(trunc, round), inside));
    vst1q_s16(qcoeffs.add(i), vsubq_s16(veorq_s16(level, sign), sign));
  }
  Some((last + 1, vmaxvq_u16(any_open) != 0))
}

/// Returns the end of the block, zero when no AC coefficient reaches the
/// dead zone, and whether some level hangs on the levels before it. Those are
/// marked in `open`.
#[inline(always)]
unsafe fn quantize_ac_neon<C: Lanes>(
  qc: &AcQuant, coeffs: *const C, qcoeffs: *mut C, iscan: *const u16,
  n: usize, open: &mut OpenLevels,
) -> (u16, bool) {
  let deadzone = vdupq_n_s32(qc.deadzone);
  let mut last = vdupq_n_u16(0);
  for i in (0..n).step_by(8) {
    let (c0, c1) = C::load(coeffs.add(i));
    let above = vuzp1q_u16(
      vreinterpretq_u16_u32(vcgeq_s32(vabsq_s32(c0), deadzone)),
      vreinterpretq_u16_u32(vcgeq_s32(vabsq_s32(c1), deadzone)),
    );
    last = vmaxq_u16(last, vandq_u16(vld1q_u16(iscan.add(i)), above));
  }
  // The DC coefficient has scan index zero and its own quantizer.
  let last = vmaxvq_u16(last);
  let zero = vdupq_n_s32(0);
  if last == 0 {
    for i in (0..n).step_by(8) {
      C::store(qcoeffs.add(i), (zero, zero));
    }
    return (0, false);
  }

  let scale = vdupq_n_s32(qc.log_tx_scale as i32);
  let quant = vdupq_n_u32(qc.quant);
  let offset0 = vdupq_n_u32(qc.offset0);
  let offset1 = vdupq_n_u32(qc.offset1);
  let (mul, add, shift) = qc.mul_add;
  let mul = vdupq_n_u32(mul);
  let add = vdupq_n_u64(u64::from(add));
  let shift = vdupq_n_s32(-(shift as i32));
  let one = vdupq_n_u32(1);
  // Smaller magnitudes round to zero under the bias for a level of zero.
  let least = vdupq_n_u32(qc.quant - qc.offset0);
  let end = vdupq_n_u16(last);
  let mut any_open = vdupq_n_u16(0);
  for i in (0..n).step_by(8) {
    let (c0, c1) = C::load(coeffs.add(i));
    let inside = vcleq_u16(vld1q_u16(iscan.add(i)), end);
    let magnitude = |c: int32x4_t| {
      let c = vshlq_s32(c, scale);
      (vshrq_n_s32::<31>(c), vreinterpretq_u32_s32(vabsq_s32(c)))
    };
    let ((s0, a0), (s1, a1)) = (magnitude(c0), magnitude(c1));
    let coded = vandq_u16(
      inside,
      vuzp1q_u16(
        vreinterpretq_u16_u32(vcgeq_u32(a0, least)),
        vreinterpretq_u16_u32(vcgeq_u32(a1, least)),
      ),
    );
    if vmaxvq_u16(coded) == 0 {
      C::store(qcoeffs.add(i), (zero, zero));
      continue;
    }
    let level = |sign: int32x4_t, abs: uint32x4_t, coded: uint32x4_t| {
      // `divu_pair`
      let lo = vmlal_u32(add, vget_low_u32(abs), vget_low_u32(mul));
      let hi = vmlal_high_u32(add, abs, mul);
      let high =
        vuzp2q_u32(vreinterpretq_u32_u64(lo), vreinterpretq_u32_u64(hi));
      let trunc = vshlq_u32(high, shift);
      let next = vmlaq_u32(quant, trunc, quant);
      let up0 = vcgeq_u32(vaddq_u32(abs, offset0), next);
      let up1 = vcgeq_u32(vaddq_u32(abs, offset1), next);
      let up = vbslq_u32(vcgtq_u32(trunc, one), up1, up0);
      let hangs = vandq_u32(
        vandq_u32(vceqq_u32(trunc, one), coded),
        vbicq_u32(up1, up0),
      );
      let level = vandq_u32(vsubq_u32(trunc, up), coded);
      let level =
        vsubq_s32(veorq_s32(vreinterpretq_s32_u32(level), sign), sign);
      (level, vreinterpretq_u16_u32(hangs))
    };
    let coded = vreinterpretq_s16_u16(coded);
    let coded0 = vreinterpretq_u32_s32(vmovl_s16(vget_low_s16(coded)));
    let coded1 = vreinterpretq_u32_s32(vmovl_high_s16(coded));
    let ((l0, open0), (l1, open1)) =
      (level(s0, a0, coded0), level(s1, a1, coded1));
    let hangs = vuzp1q_u16(open0, open1);
    any_open = vorrq_u16(any_open, hangs);
    open[i / 8] = lane_bits(hangs);
    C::store(qcoeffs.add(i), (l0, l1));
  }
  (last + 1, vmaxvq_u16(any_open) != 0)
}

/// `quantize_ac` with the step of each coefficient weighted by a matrix.
/// Returns `None`, with nothing written, when a magnitude is too large for
/// the kernels.
pub(crate) fn quantize_ac_with_matrix<T: Coefficient>(
  qc: &MatrixQuant, coeffs: &[T], qcoeffs: &mut [T], scan: &[u16],
  iscan: &[u16], _cpu: CpuFeatureLevel,
) -> Option<u16> {
  let n = iscan.len();
  assert!(n % 8 == 0);
  assert!(coeffs.len() >= n && qcoeffs.len() >= n && scan.len() == n);
  assert!(qc.weights.len() >= n);
  let mut open: OpenLevels = [0; 128];
  assert!(n <= 8 * open.len());
  let dc = qcoeffs[0];
  let iscan_ptr = iscan.as_ptr();
  // SAFETY: every load and store lies in the first `n` elements of slices
  // checked above to hold them, and `T` is the type its pixel type names.
  let (eob, any_open) = unsafe {
    let open = &mut open;
    match <T::Pixel as Pixel>::type_enum() {
      PixelType::U8 => {
        let coeffs = coeffs.as_ptr() as *const i16;
        let qcoeffs = qcoeffs.as_mut_ptr() as *mut i16;
        let narrow = if qc.is_narrow() {
          quantize_ac_with_matrix_narrow_neon(
            qc, coeffs, qcoeffs, iscan_ptr, n, open,
          )
        } else {
          None
        };
        match narrow {
          Some(done) => done,
          None => quantize_ac_with_matrix_neon(
            qc, coeffs, qcoeffs, iscan_ptr, n, open,
          )?,
        }
      }
      PixelType::U16 => quantize_ac_with_matrix_neon(
        qc,
        coeffs.as_ptr() as *const i32,
        qcoeffs.as_mut_ptr() as *mut i32,
        iscan_ptr,
        n,
        open,
      )?,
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
#[inline(always)]
unsafe fn matrix_steps_neon(
  weights: *const u8, quant8: int16x8_t,
) -> uint16x8_t {
  // The rounding doubling multiply shifts right by fifteen, so the factors
  // carry ten more bits between them.
  let weights = vreinterpretq_s16_u16(vshll_n_u8::<7>(vld1_u8(weights)));
  vreinterpretq_u16_s16(vqrdmulhq_s16(weights, quant8))
}

/// `step * bias / 256`, where `bias` holds a bias times 128.
#[inline(always)]
unsafe fn bias_of(step: uint16x8_t, bias: int16x8_t) -> uint16x8_t {
  vreinterpretq_u16_s16(vqdmulhq_s16(vreinterpretq_s16_u16(step), bias))
}

/// `quantize_ac_with_matrix_neon` in 16-bit lanes. Returns `None`, with
/// nothing written, when a scaled magnitude takes more than 16 bits.
///
/// # Safety
///
/// The pointers, and the weights, are to `n` elements each, `n` is a multiple
/// of eight, and `qc.is_narrow()`.
#[inline(always)]
unsafe fn quantize_ac_with_matrix_narrow_neon(
  qc: &MatrixQuant, coeffs: *const i16, qcoeffs: *mut i16, iscan: *const u16,
  n: usize, open: &mut OpenLevels,
) -> Option<(u16, bool)> {
  let weights = qc.weights.as_ptr();
  let quant8 = vdupq_n_s16((qc.quant << 3) as i16);
  let scale = vdupq_n_s16(qc.log_tx_scale as i16);
  let bias_eob = vdupq_n_s16((AC_BIAS_EOB << 7) as i16);
  let mut last = vdupq_n_u16(0);
  let mut peak = vdupq_n_u16(0);
  for i in (0..n).step_by(8) {
    let abs = vreinterpretq_u16_s16(vabsq_s16(vld1q_s16(coeffs.add(i))));
    peak = vmaxq_u16(peak, abs);
    let step = matrix_steps_neon(weights.add(i), quant8);
    let least = vsubq_u16(step, bias_of(step, bias_eob));
    let above = vcgeq_u16(vqshlq_u16(abs, scale), least);
    last = vmaxq_u16(last, vandq_u16(vld1q_u16(iscan.add(i)), above));
  }
  if u32::from(vmaxvq_u16(peak)) << qc.log_tx_scale > 0xffff {
    return None;
  }
  // The DC coefficient has scan index zero and its own quantizer.
  let last = vmaxvq_u16(last);
  let zero = vdupq_n_s16(0);
  if last == 0 {
    for i in (0..n).step_by(8) {
      vst1q_s16(qcoeffs.add(i), zero);
    }
    return Some((0, false));
  }

  let bias0 = vdupq_n_s16((AC_BIAS_SMALL << 7) as i16);
  let bias1 = vdupq_n_s16((AC_BIAS_LARGE << 7) as i16);
  let one = vdupq_n_u16(1);
  let end = vdupq_n_u16(last);
  let mut any_open = vdupq_n_u16(0);
  for i in (0..n).step_by(8) {
    let c = vld1q_s16(coeffs.add(i));
    let sign = vshrq_n_s16::<15>(c);
    let abs = vshlq_u16(vreinterpretq_u16_s16(vabsq_s16(c)), scale);
    let step = matrix_steps_neon(weights.add(i), quant8);
    let up0 = vsubq_u16(step, bias_of(step, bias0));
    let up1 = vsubq_u16(step, bias_of(step, bias1));
    let inside = vcleq_u16(vld1q_u16(iscan.add(i)), end);
    // Smaller magnitudes round to zero under the bias for a level of zero.
    let coded = vandq_u16(inside, vcgeq_u16(abs, up0));
    if vmaxvq_u16(coded) == 0 {
      vst1q_s16(qcoeffs.add(i), zero);
      continue;
    }

    let lo = vdivq_f32(
      vcvtq_f32_u32(vmovl_u16(vget_low_u16(abs))),
      vcvtq_f32_u32(vmovl_u16(vget_low_u16(step))),
    );
    let hi = vdivq_f32(
      vcvtq_f32_u32(vmovl_high_u16(abs)),
      vcvtq_f32_u32(vmovl_high_u16(step)),
    );
    let trunc = vuzp1q_u16(
      vreinterpretq_u16_u32(vcvtq_u32_f32(lo)),
      vreinterpretq_u16_u32(vcvtq_u32_f32(hi)),
    );
    let rest = vmlsq_u16(abs, trunc, step);
    let round0 = vcgeq_u16(rest, up0);
    let round1 = vcgeq_u16(rest, up1);
    let round = vbslq_u16(vcgtq_u16(trunc, one), round1, round0);
    let hangs = vandq_u16(
      vandq_u16(vceqq_u16(trunc, one), coded),
      vbicq_u16(round1, round0),
    );
    any_open = vorrq_u16(any_open, hangs);
    open[i / 8] = lane_bits(hangs);
    let level =
      vreinterpretq_s16_u16(vandq_u16(vsubq_u16(trunc, round), coded));
    vst1q_s16(qcoeffs.add(i), vsubq_s16(veorq_s16(level, sign), sign));
  }
  Some((last + 1, vmaxvq_u16(any_open) != 0))
}

/// `(quant * weight + 16) >> 5` for eight weights.
#[inline(always)]
unsafe fn matrix_steps_wide_neon(
  weights: *const u8, quant: u32,
) -> (uint32x4_t, uint32x4_t) {
  let weights = vmovl_u8(vld1_u8(weights));
  let lo = vmulq_n_u32(vmovl_u16(vget_low_u16(weights)), quant);
  let hi = vmulq_n_u32(vmovl_high_u16(weights), quant);
  (vrshrq_n_u32::<5>(lo), vrshrq_n_u32::<5>(hi))
}

/// Returns what `quantize_ac_neon` does, or `None`, with nothing written,
/// when a scaled magnitude is not below 2^24.
///
/// # Safety
///
/// The pointers, and the weights, are to `n` elements each, and `n` is a
/// multiple of eight.
#[inline(always)]
unsafe fn quantize_ac_with_matrix_neon<C: Lanes>(
  qc: &MatrixQuant, coeffs: *const C, qcoeffs: *mut C, iscan: *const u16,
  n: usize, open: &mut OpenLevels,
) -> Option<(u16, bool)> {
  let weights = qc.weights.as_ptr();
  let scale = vdupq_n_s32(qc.log_tx_scale as i32);
  let mut last = vdupq_n_u16(0);
  let mut peak = vdupq_n_u32(0);
  for i in (0..n).step_by(8) {
    let (c0, c1) = C::load(coeffs.add(i));
    let a0 = vreinterpretq_u32_s32(vabsq_s32(c0));
    let a1 = vreinterpretq_u32_s32(vabsq_s32(c1));
    peak = vmaxq_u32(peak, vmaxq_u32(a0, a1));
    let (s0, s1) = matrix_steps_wide_neon(weights.add(i), qc.quant);
    let above = |abs: uint32x4_t, step: uint32x4_t| {
      let bias = vshrq_n_u32::<8>(vmulq_n_u32(step, AC_BIAS_EOB));
      vreinterpretq_u16_u32(vcgeq_u32(
        vshlq_u32(abs, scale),
        vsubq_u32(step, bias),
      ))
    };
    let above = vuzp1q_u16(above(a0, s0), above(a1, s1));
    last = vmaxq_u16(last, vandq_u16(vld1q_u16(iscan.add(i)), above));
  }
  if vmaxvq_u32(peak) >= 1 << (24 - qc.log_tx_scale) {
    return None;
  }
  // The DC coefficient has scan index zero and its own quantizer.
  let last = vmaxvq_u16(last);
  let zero = vdupq_n_s32(0);
  if last == 0 {
    for i in (0..n).step_by(8) {
      C::store(qcoeffs.add(i), (zero, zero));
    }
    return Some((0, false));
  }

  let one = vdupq_n_u32(1);
  let end = vdupq_n_u16(last);
  let mut any_open = vdupq_n_u16(0);
  for i in (0..n).step_by(8) {
    let (c0, c1) = C::load(coeffs.add(i));
    let inside = vcleq_u16(vld1q_u16(iscan.add(i)), end);
    let inside = vreinterpretq_s16_u16(inside);
    let inside0 = vreinterpretq_u32_s32(vmovl_s16(vget_low_s16(inside)));
    let inside1 = vreinterpretq_u32_s32(vmovl_high_s16(inside));
    let (s0, s1) = matrix_steps_wide_neon(weights.add(i), qc.quant);
    let up_from = |step: uint32x4_t, bias: u32| {
      vsubq_u32(step, vshrq_n_u32::<8>(vmulq_n_u32(step, bias)))
    };
    let magnitude =
      |c: int32x4_t| vshlq_u32(vreinterpretq_u32_s32(vabsq_s32(c)), scale);
    let (a0, a1) = (magnitude(c0), magnitude(c1));
    let (least0, least1) =
      (up_from(s0, AC_BIAS_SMALL), up_from(s1, AC_BIAS_SMALL));
    // Smaller magnitudes round to zero under the bias for a level of zero.
    let coded0 = vandq_u32(inside0, vcgeq_u32(a0, least0));
    let coded1 = vandq_u32(inside1, vcgeq_u32(a1, least1));
    if vmaxvq_u32(vorrq_u32(coded0, coded1)) == 0 {
      C::store(qcoeffs.add(i), (zero, zero));
      continue;
    }
    let level = |c: int32x4_t,
                 abs: uint32x4_t,
                 step: uint32x4_t,
                 up0: uint32x4_t,
                 coded: uint32x4_t| {
      let sign = vshrq_n_s32::<31>(c);
      let trunc =
        vcvtq_u32_f32(vdivq_f32(vcvtq_f32_u32(abs), vcvtq_f32_u32(step)));
      let rest = vmlsq_u32(abs, trunc, step);
      let round0 = vcgeq_u32(rest, up0);
      let round1 = vcgeq_u32(rest, up_from(step, AC_BIAS_LARGE));
      let round = vbslq_u32(vcgtq_u32(trunc, one), round1, round0);
      let hangs = vandq_u32(
        vandq_u32(vceqq_u32(trunc, one), coded),
        vbicq_u32(round1, round0),
      );
      let level =
        vreinterpretq_s32_u32(vandq_u32(vsubq_u32(trunc, round), coded));
      (vsubq_s32(veorq_s32(level, sign), sign), vreinterpretq_u16_u32(hangs))
    };
    let (l0, open0) = level(c0, a0, s0, least0, coded0);
    let (l1, open1) = level(c1, a1, s1, least1, coded1);
    let hangs = vuzp1q_u16(open0, open1);
    any_open = vorrq_u16(any_open, hangs);
    open[i / 8] = lane_bits(hangs);
    C::store(qcoeffs.add(i), (l0, l1));
  }
  Some((last + 1, vmaxvq_u16(any_open) != 0))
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
  magnitudes: &mut [MaybeUninit<f32>], iscan: &[u16], _cpu: CpuFeatureLevel,
) -> u16 {
  let n = iscan.len();
  assert!(n % 8 == 0);
  assert!(coeffs.len() >= n && qcoeffs.len() >= n);
  assert!(magnitudes.len() >= n && qc.weights.len() >= n);
  let (src, dst) = (coeffs.as_ptr(), qcoeffs.as_mut_ptr());
  let steps = magnitudes.as_mut_ptr() as *mut f32;
  let order = iscan.as_ptr();
  // SAFETY: every load and store lies in the first `n` elements of slices
  // checked above to hold them, `T` is the type its pixel type names, and NEON
  // is there on every CPU of this architecture.
  unsafe {
    match <T::Pixel as Pixel>::type_enum() {
      PixelType::U8 => {
        let (src, dst) = (src as *const i16, dst as *mut i16);
        round_ac_with_matrix_neon(qc, src, dst, steps, order, n)
      }
      PixelType::U16 => {
        let (src, dst) = (src as *const i32, dst as *mut i32);
        round_ac_with_matrix_neon(qc, src, dst, steps, order, n)
      }
    }
  }
}

/// # Safety
///
/// The pointers, and the weights, are to `n` elements each, and `n` is a
/// multiple of eight.
#[inline(always)]
unsafe fn round_ac_with_matrix_neon<C: Lanes>(
  qc: &MatrixQuant, coeffs: *const C, qcoeffs: *mut C, magnitudes: *mut f32,
  iscan: *const u16, n: usize,
) -> u16 {
  let weights = qc.weights.as_ptr();
  let scale = vdupq_n_s32(qc.log_tx_scale as i32);
  let (half, one) = (vdupq_n_f32(0.5), vdupq_n_u32(1));
  let round = |c: int32x4_t, step: uint32x4_t| {
    let abs = vshlq_u32(vreinterpretq_u32_s32(vabsq_s32(c)), scale);
    let step = vcvtq_f32_u32(vmaxq_u32(step, one));
    let x = vdivq_f32(vcvtq_f32_u32(abs), step);
    let level = vcvtq_s32_f32(vaddq_f32(x, half));
    let sign = vshrq_n_s32::<31>(c);
    (x, vsubq_s32(veorq_s32(level, sign), sign), vcgeq_f32(x, half))
  };
  let mut last = vdupq_n_u16(0);
  for i in (0..n).step_by(8) {
    let (c0, c1) = C::load(coeffs.add(i));
    let (s0, s1) = matrix_steps_wide_neon(weights.add(i), qc.quant);
    let (x0, l0, coded0) = round(c0, s0);
    let (x1, l1, coded1) = round(c1, s1);
    vst1q_f32(magnitudes.add(i), x0);
    vst1q_f32(magnitudes.add(i + 4), x1);
    C::store(qcoeffs.add(i), (l0, l1));
    let coded =
      vuzp1q_u16(vreinterpretq_u16_u32(coded0), vreinterpretq_u16_u32(coded1));
    last = vmaxq_u16(last, vandq_u16(vld1q_u16(iscan.add(i)), coded));
  }
  vmaxvq_u16(last)
}

/// `crate::av1::enc::quantize::rust::dequantize` in a kernel where one runs.
#[inline(always)]
pub fn dequantize<T: Coefficient>(
  qindex: u8, coeffs: &[T], eob: u16, rcoeffs: &mut [MaybeUninit<T>],
  tx_size: TxSize, bit_depth: usize, dc_delta_q: i8, ac_delta_q: i8,
  cpu: CpuFeatureLevel,
) {
  let n = coeffs.len().min(rcoeffs.len());
  let log_tx_scale = get_log_tx_scale(tx_size);
  if cpu < CpuFeatureLevel::NEON || n % 8 != 0 {
    return crate::av1::enc::quantize::rust::dequantize(
      qindex, coeffs, eob, rcoeffs, tx_size, bit_depth, dc_delta_q,
      ac_delta_q, cpu,
    );
  }
  let quants = [
    i32::from(dc_q(qindex, dc_delta_q, bit_depth).get()),
    i32::from(ac_q(qindex, ac_delta_q, bit_depth).get()),
  ];
  // SAFETY: every load and store lies in the first `n` elements of both
  // slices.
  unsafe {
    match <T::Pixel as Pixel>::type_enum() {
      // The result is the low half of the product.
      PixelType::U8 if log_tx_scale == 0 => {
        let coeffs = coeffs.as_ptr() as *const i16;
        let rcoeffs = rcoeffs.as_mut_ptr() as *mut i16;
        let ac = vdupq_n_s16(quants[1] as i16);
        let mut quant = vsetq_lane_s16::<0>(quants[0] as i16, ac);
        for i in (0..n).step_by(8) {
          let c = vld1q_s16(coeffs.add(i));
          vst1q_s16(rcoeffs.add(i), vmulq_s16(c, quant));
          quant = ac;
        }
      }
      PixelType::U8 => dequantize_neon(
        coeffs.as_ptr() as *const i16,
        rcoeffs.as_mut_ptr() as *mut i16,
        quants,
        log_tx_scale,
        n,
      ),
      PixelType::U16 => dequantize_neon(
        coeffs.as_ptr() as *const i32,
        rcoeffs.as_mut_ptr() as *mut i32,
        quants,
        log_tx_scale,
        n,
      ),
    }
  }
  #[cfg(any(avif_turbo_check_asm, test))]
  {
    let mut want = vec![MaybeUninit::new(T::cast_from(0)); n];
    crate::av1::enc::quantize::rust::dequantize(
      qindex, coeffs, eob, &mut want, tx_size, bit_depth, dc_delta_q,
      ac_delta_q, cpu,
    );
    // SAFETY: both buffers were initialized above.
    unsafe {
      assert_eq!(
        slice_assume_init_mut(&mut rcoeffs[..n]),
        slice_assume_init_mut(&mut want)
      );
    }
  }
}

/// `(c * quant + ((c >> 31) & offset)) >> log_tx_scale` in wrapping 32-bit
/// arithmetic, as the scalar code computes it.
#[inline(always)]
unsafe fn dequantize_neon<C: Lanes>(
  coeffs: *const C, rcoeffs: *mut C, quants: [i32; 2], log_tx_scale: usize,
  n: usize,
) {
  let neg_log_scale = vdupq_n_s32(-(log_tx_scale as i32));
  let offset = vdupq_n_s32((1 << log_tx_scale) - 1);
  let (mut quant0, quant1) =
    (dc_ac_s32(quants[0], quants[1]), vdupq_n_s32(quants[1]));
  for i in (0..n).step_by(8) {
    let (c0, c1) = C::load(coeffs.add(i));
    let scale = |c: int32x4_t, quant: int32x4_t| {
      let bias = vandq_s32(vshrq_n_s32::<31>(c), offset);
      vshlq_s32(vmlaq_s32(bias, c, quant), neg_log_scale)
    };
    C::store(rcoeffs.add(i), (scale(c0, quant0), scale(c1, quant1)));
    quant0 = quant1;
  }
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
  if cpu < CpuFeatureLevel::NEON || n % 8 != 0 {
    return crate::av1::enc::quantize::rust::dequantize_with_matrix(
      qindex, coeffs, rcoeffs, tx_size, bit_depth, dc_delta_q, ac_delta_q,
      matrix, cpu,
    );
  }
  assert!(matrix.len() >= n);
  let log_tx_scale = get_log_tx_scale(tx_size);
  let quants = [
    u32::from(dc_q(qindex, dc_delta_q, bit_depth).get()),
    u32::from(ac_q(qindex, ac_delta_q, bit_depth).get()),
  ];
  // SAFETY: every load and store lies in the first `n` elements of the
  // slices, and `T` is the type its pixel type names.
  unsafe {
    match <T::Pixel as Pixel>::type_enum() {
      PixelType::U8 if quants[0].max(quants[1]) < 1 << 12 => {
        dequantize_with_matrix_narrow_neon(
          coeffs.as_ptr() as *const i16,
          rcoeffs.as_mut_ptr() as *mut i16,
          matrix.as_ptr(),
          quants,
          log_tx_scale,
          n,
        );
      }
      PixelType::U8 => dequantize_with_matrix_neon(
        coeffs.as_ptr() as *const i16,
        rcoeffs.as_mut_ptr() as *mut i16,
        matrix.as_ptr(),
        quants,
        log_tx_scale,
        1 << (bit_depth + 7),
        n,
      ),
      PixelType::U16 => dequantize_with_matrix_neon(
        coeffs.as_ptr() as *const i32,
        rcoeffs.as_mut_ptr() as *mut i32,
        matrix.as_ptr(),
        quants,
        log_tx_scale,
        1 << (bit_depth + 7),
        n,
      ),
    }
  }
}

/// `dequantize_with_matrix_neon` for the coefficients of 8-bit pictures,
/// whose limits are those of an `i16`.
///
/// # Safety
///
/// The pointers are to `n` elements each, `n` is a multiple of eight, and the
/// quantizers are below 2^12.
#[inline(always)]
unsafe fn dequantize_with_matrix_narrow_neon(
  coeffs: *const i16, rcoeffs: *mut i16, weights: *const u8, quants: [u32; 2],
  log_tx_scale: usize, n: usize,
) {
  let neg_log_scale = vdupq_n_s32(-(log_tx_scale as i32));
  let low24 = vdupq_n_u32(0xff_ffff);
  let max = vdupq_n_u16(0x7fff);
  let ac = vdupq_n_s16((quants[1] << 3) as i16);
  let mut quant8 = vsetq_lane_s16::<0>((quants[0] << 3) as i16, ac);
  for i in (0..n).step_by(8) {
    let c = vld1q_s16(coeffs.add(i));
    let abs = vreinterpretq_u16_s16(vabsq_s16(c));
    if vmaxvq_u16(abs) == 0 {
      vst1q_s16(rcoeffs.add(i), c);
      quant8 = ac;
      continue;
    }
    let step = matrix_steps_neon(weights.add(i), quant8);
    let lo = vmull_u16(vget_low_u16(abs), vget_low_u16(step));
    let hi = vmull_high_u16(abs, step);
    let lo = vshlq_u32(vandq_u32(lo, low24), neg_log_scale);
    let hi = vshlq_u32(vandq_u32(hi, low24), neg_log_scale);
    let value = vqmovn_high_u32(vqmovn_u32(lo), hi);
    // A negative value reaches one further.
    let sign = vshrq_n_s16::<15>(c);
    let value = vminq_u16(value, vsubq_u16(max, vreinterpretq_u16_s16(sign)));
    let value = vreinterpretq_s16_u16(value);
    vst1q_s16(rcoeffs.add(i), vsubq_s16(veorq_s16(value, sign), sign));
    quant8 = ac;
  }
}

/// # Safety
///
/// The pointers are to `n` elements each, and `n` is a multiple of eight.
#[inline(always)]
unsafe fn dequantize_with_matrix_neon<C: Lanes>(
  coeffs: *const C, rcoeffs: *mut C, weights: *const u8, quants: [u32; 2],
  log_tx_scale: usize, limit: i32, n: usize,
) {
  let neg_log_scale = vdupq_n_s32(-(log_tx_scale as i32));
  let low24 = vdupq_n_u32(0xff_ffff);
  let (low, high) = (vdupq_n_s32(-limit), vdupq_n_s32(limit - 1));
  let round = vdupq_n_u32(16);
  let quant1 = vdupq_n_u32(quants[1]);
  let mut quant0 = vsetq_lane_u32::<0>(quants[0], quant1);
  for i in (0..n).step_by(8) {
    let (c0, c1) = C::load(coeffs.add(i));
    let w = vmovl_u8(vld1_u8(weights.add(i)));
    let scale = |c: int32x4_t, weights: uint32x4_t, quant: uint32x4_t| {
      let step = vshrq_n_u32::<5>(vmlaq_u32(round, weights, quant));
      let magnitude = vmulq_u32(vreinterpretq_u32_s32(vabsq_s32(c)), step);
      let magnitude = vshlq_u32(vandq_u32(magnitude, low24), neg_log_scale);
      let sign = vshrq_n_s32::<31>(c);
      let value = veorq_s32(vreinterpretq_s32_u32(magnitude), sign);
      vmaxq_s32(vminq_s32(vsubq_s32(value, sign), high), low)
    };
    let r0 = scale(c0, vmovl_u16(vget_low_u16(w)), quant0);
    let r1 = scale(c1, vmovl_high_u16(w), quant1);
    C::store(rcoeffs.add(i), (r0, r1));
    quant0 = quant1;
  }
}
