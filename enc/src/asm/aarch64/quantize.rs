// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! NEON quantizer and dequantizer. Each returns the result of the scalar code
//! in `crate::quantize`, bit for bit.

use crate::cpu_features::CpuFeatureLevel;
use crate::quantize::*;
use crate::transform::TxSize;
use crate::util::*;
use core::arch::aarch64::*;
use std::mem::MaybeUninit;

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

/// The constants of the AC quantizer, as `QuantizationContext` holds them.
pub(crate) struct AcQuant {
  pub quant: u32,
  /// Multiplier, addend and shift that divide by `quant`.
  pub mul_add: (u32, u32, u32),
  /// Rounding bias after a zero, and after a level above one.
  pub offset0: u32,
  pub offset1: u32,
  pub log_tx_scale: usize,
  /// Magnitudes below this do not move the end of the block.
  pub deadzone: i32,
}

/// Quantizes the AC coefficients of a block whose DC level is already in
/// `qcoeffs[0]`, zeroes every level past the end of the block, and returns
/// the end of the block.
///
/// The scalar loop's rounding bias depends on the levels before a
/// coefficient, but only where the truncated level is exactly one: then the
/// two biases can give one or two, and neither outcome changes the state the
/// loop carries. So every level is found without that state first, with one
/// for the open cases, and the scan is walked only for a block that has any.
pub(crate) fn quantize_ac<T: Coefficient>(
  qc: &AcQuant, coeffs: &[T], qcoeffs: &mut [T], scan: &[u16], iscan: &[u16],
) -> u16 {
  let n = iscan.len();
  assert!(n % 8 == 0 && n <= 1 << 15);
  assert!(coeffs.len() >= n && qcoeffs.len() >= n && scan.len() == n);
  let dc = qcoeffs[0];
  // SAFETY: every load and store lies in the first `n` elements of slices
  // checked above to hold them.
  let (eob, open) = unsafe {
    match <T::Pixel as Pixel>::type_enum() {
      PixelType::U8 => quantize_ac_neon(
        qc,
        coeffs.as_ptr() as *const i16,
        qcoeffs.as_mut_ptr() as *mut i16,
        iscan.as_ptr(),
        n,
      ),
      PixelType::U16 => quantize_ac_neon(
        qc,
        coeffs.as_ptr() as *const i32,
        qcoeffs.as_mut_ptr() as *mut i32,
        iscan.as_ptr(),
        n,
      ),
    }
  };
  qcoeffs[0] = dc;
  if eob == 0 {
    return u16::from(dc != T::cast_from(0));
  }

  if open {
    let mut large = true;
    for &pos in &scan[1..usize::from(eob)] {
      let level = i32::cast_from(qcoeffs[usize::from(pos)]);
      match level.unsigned_abs() {
        0 => large = false,
        1 if large => {
          let coeff =
            i32::cast_from(coeffs[usize::from(pos)]) << qc.log_tx_scale;
          if coeff.unsigned_abs() + qc.offset1 >= 2 * qc.quant {
            qcoeffs[usize::from(pos)] = T::cast_from(2 * level);
          }
        }
        1 => {}
        _ => large = true,
      }
    }
  }
  eob
}

/// Returns the end of the block, zero when no AC coefficient reaches the
/// dead zone, and whether some level hangs on the levels before it.
#[inline(always)]
unsafe fn quantize_ac_neon<C: Lanes>(
  qc: &AcQuant, coeffs: *const C, qcoeffs: *mut C, iscan: *const u16, n: usize,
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
  let mut open = vdupq_n_u32(0);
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
    let mut level = |sign: int32x4_t, abs: uint32x4_t, coded: uint32x4_t| {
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
      open = vorrq_u32(
        open,
        vandq_u32(
          vandq_u32(vceqq_u32(trunc, one), coded),
          vbicq_u32(up1, up0),
        ),
      );
      let level = vandq_u32(vsubq_u32(trunc, up), coded);
      vsubq_s32(veorq_s32(vreinterpretq_s32_u32(level), sign), sign)
    };
    let coded = vreinterpretq_s16_u16(coded);
    let coded0 = vreinterpretq_u32_s32(vmovl_s16(vget_low_s16(coded)));
    let coded1 = vreinterpretq_u32_s32(vmovl_high_s16(coded));
    let levels = (level(s0, a0, coded0), level(s1, a1, coded1));
    C::store(qcoeffs.add(i), levels);
  }
  (last + 1, vmaxvq_u32(open) != 0)
}

/// `crate::quantize::rust::dequantize` in a kernel where one runs.
#[inline(always)]
pub fn dequantize<T: Coefficient>(
  qindex: u8, coeffs: &[T], eob: u16, rcoeffs: &mut [MaybeUninit<T>],
  tx_size: TxSize, bit_depth: usize, dc_delta_q: i8, ac_delta_q: i8,
  cpu: CpuFeatureLevel,
) {
  let n = coeffs.len().min(rcoeffs.len());
  let log_tx_scale = get_log_tx_scale(tx_size);
  if cpu < CpuFeatureLevel::NEON || n % 8 != 0 {
    return crate::quantize::rust::dequantize(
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
  #[cfg(any(feature = "check_asm", test))]
  {
    let mut want = vec![MaybeUninit::new(T::cast_from(0)); n];
    crate::quantize::rust::dequantize(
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
