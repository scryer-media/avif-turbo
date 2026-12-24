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

use crate::asm::shared::quantize::*;
use crate::cpu_features::CpuFeatureLevel;
use crate::quantize::*;
use crate::transform::TxSize;
use crate::util::*;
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
