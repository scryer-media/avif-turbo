// Copyright (c) 2019-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! SSE4.1 and AVX2 quantizers and dequantizers. Each returns the result of the
//! scalar code in `crate::av1::enc::quantize`, bit for bit.

use crate::av1::enc::asm::shared::quantize::*;
use crate::av1::enc::cpu_features::CpuFeatureLevel;
use crate::av1::enc::quantize::*;
use crate::av1::enc::transform::TxSize;
use crate::av1::enc::util::*;
use std::arch::x86_64::*;
use std::mem::MaybeUninit;

/// The lowest level that has a `quantize_ac`.
pub(crate) const QUANTIZE_AC_LEVEL: CpuFeatureLevel = CpuFeatureLevel::SSE4_1;

/// Eight coefficients as 32-bit lanes.
///
/// # Safety
///
/// `p` points to eight coefficients, and the CPU has the feature the function
/// is named after.
trait Lanes: Copy {
  unsafe fn load_sse4(p: *const Self) -> (__m128i, __m128i);
  /// Narrows by truncation, as `CastFromPrimitive` does.
  unsafe fn store_sse4(p: *mut Self, v0: __m128i, v1: __m128i);
  unsafe fn load_avx2(p: *const Self) -> __m256i;
  unsafe fn store_avx2(p: *mut Self, v: __m256i);
}

impl Lanes for i16 {
  #[target_feature(enable = "sse4.1")]
  #[inline]
  unsafe fn load_sse4(p: *const i16) -> (__m128i, __m128i) {
    let v = _mm_loadu_si128(p as *const __m128i);
    (_mm_cvtepi16_epi32(v), _mm_cvtepi16_epi32(_mm_srli_si128::<8>(v)))
  }

  #[target_feature(enable = "sse4.1")]
  #[inline]
  unsafe fn store_sse4(p: *mut i16, v0: __m128i, v1: __m128i) {
    let low = _mm_set1_epi32(0xffff);
    let v = _mm_packus_epi32(_mm_and_si128(v0, low), _mm_and_si128(v1, low));
    _mm_storeu_si128(p as *mut __m128i, v);
  }

  #[target_feature(enable = "avx2")]
  #[inline]
  unsafe fn load_avx2(p: *const i16) -> __m256i {
    _mm256_cvtepi16_epi32(_mm_loadu_si128(p as *const __m128i))
  }

  #[target_feature(enable = "avx2")]
  #[inline]
  unsafe fn store_avx2(p: *mut i16, v: __m256i) {
    let v = _mm256_and_si256(v, _mm256_set1_epi32(0xffff));
    let v = _mm_packus_epi32(
      _mm256_castsi256_si128(v),
      _mm256_extracti128_si256::<1>(v),
    );
    _mm_storeu_si128(p as *mut __m128i, v);
  }
}

impl Lanes for i32 {
  #[target_feature(enable = "sse4.1")]
  #[inline]
  unsafe fn load_sse4(p: *const i32) -> (__m128i, __m128i) {
    let p = p as *const __m128i;
    (_mm_loadu_si128(p), _mm_loadu_si128(p.add(1)))
  }

  #[target_feature(enable = "sse4.1")]
  #[inline]
  unsafe fn store_sse4(p: *mut i32, v0: __m128i, v1: __m128i) {
    let p = p as *mut __m128i;
    _mm_storeu_si128(p, v0);
    _mm_storeu_si128(p.add(1), v1);
  }

  #[target_feature(enable = "avx2")]
  #[inline]
  unsafe fn load_avx2(p: *const i32) -> __m256i {
    _mm256_loadu_si256(p as *const __m256i)
  }

  #[target_feature(enable = "avx2")]
  #[inline]
  unsafe fn store_avx2(p: *mut i32, v: __m256i) {
    _mm256_storeu_si256(p as *mut __m256i, v);
  }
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
  // checked above to hold them, `T` is the type its pixel type names, and
  // the CPU has the features of the level each kernel is run at.
  let (eob, any_open) = unsafe {
    let open = &mut open;
    let avx2 = cpu >= CpuFeatureLevel::AVX2;
    match <T::Pixel as Pixel>::type_enum() {
      PixelType::U8 => {
        let (src, dst) = (src as *const i16, dst as *mut i16);
        let scale = qc.log_tx_scale;
        let narrow = match qc.narrow() {
          // The AVX2 kernel takes sixteen at a time.
          Some(narrow) if avx2 && n % 16 == 0 => {
            quantize_ac_narrow_avx2(&narrow, scale, src, dst, order, n, open)
          }
          Some(narrow) => {
            quantize_ac_narrow_sse4(&narrow, scale, src, dst, order, n, open)
          }
          None => None,
        };
        match narrow {
          Some(done) => done,
          None if avx2 => quantize_ac_avx2(qc, src, dst, order, n, open),
          None => quantize_ac_sse4(qc, src, dst, order, n, open),
        }
      }
      PixelType::U16 => {
        let (src, dst) = (src as *const i32, dst as *mut i32);
        if avx2 {
          quantize_ac_avx2(qc, src, dst, order, n, open)
        } else {
          quantize_ac_sse4(qc, src, dst, order, n, open)
        }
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

#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn ge_epu32_sse4(a: __m128i, b: __m128i) -> __m128i {
  _mm_cmpeq_epi32(_mm_max_epu32(a, b), a)
}

/// The constants of `quantize_ac` in every lane.
#[derive(Clone, Copy)]
struct LevelSse4 {
  quant: __m128i,
  mul: __m128i,
  add: __m128i,
  shift: __m128i,
  offset0: __m128i,
  offset1: __m128i,
}

impl LevelSse4 {
  /// The signed levels of the magnitudes `abs` where `coded` is set, and the
  /// lanes among them that hang on the levels before them.
  #[target_feature(enable = "sse4.1")]
  #[inline]
  unsafe fn level(
    self, sign: __m128i, abs: __m128i, coded: __m128i,
  ) -> (__m128i, __m128i) {
    // `divu_pair`, on the even and the odd lanes
    let even = _mm_add_epi64(_mm_mul_epu32(abs, self.mul), self.add);
    let odd = _mm_srli_epi64::<32>(abs);
    let odd = _mm_add_epi64(_mm_mul_epu32(odd, self.mul), self.add);
    let high = _mm_blend_epi16::<0xcc>(_mm_srli_epi64::<32>(even), odd);
    let trunc = _mm_srl_epi32(high, self.shift);

    let next = _mm_add_epi32(_mm_mullo_epi32(trunc, self.quant), self.quant);
    let up0 = ge_epu32_sse4(_mm_add_epi32(abs, self.offset0), next);
    let up1 = ge_epu32_sse4(_mm_add_epi32(abs, self.offset1), next);
    let one = _mm_set1_epi32(1);
    let up = _mm_blendv_epi8(up0, up1, _mm_cmpgt_epi32(trunc, one));
    let open = _mm_and_si128(
      _mm_and_si128(_mm_cmpeq_epi32(trunc, one), coded),
      _mm_andnot_si128(up0, up1),
    );
    let level = _mm_and_si128(_mm_sub_epi32(trunc, up), coded);
    (_mm_sub_epi32(_mm_xor_si128(level, sign), sign), open)
  }
}

/// Returns the end of the block, zero when no AC coefficient reaches the
/// dead zone, and whether some level hangs on the levels before it. Those are
/// marked in `open`.
///
/// # Safety
///
/// The pointers are to `n` elements each, `n` is a multiple of eight, and the
/// CPU has SSE4.1.
#[target_feature(enable = "sse4.1")]
unsafe fn quantize_ac_sse4<C: Lanes>(
  qc: &AcQuant, coeffs: *const C, qcoeffs: *mut C, iscan: *const u16,
  n: usize, open: &mut OpenLevels,
) -> (u16, bool) {
  let zero = _mm_setzero_si128();
  let below = _mm_set1_epi32(qc.deadzone - 1);
  let mut last = zero;
  for i in (0..n).step_by(8) {
    let (c0, c1) = C::load_sse4(coeffs.add(i));
    let above = _mm_packs_epi32(
      _mm_cmpgt_epi32(_mm_abs_epi32(c0), below),
      _mm_cmpgt_epi32(_mm_abs_epi32(c1), below),
    );
    let order = _mm_loadu_si128(iscan.add(i) as *const __m128i);
    last = _mm_max_epu16(last, _mm_and_si128(order, above));
  }
  // The largest lane is the smallest of the complement.
  let last = _mm_minpos_epu16(_mm_xor_si128(last, _mm_set1_epi16(-1)));
  let last = !(_mm_cvtsi128_si32(last) as u16);
  // The DC coefficient has scan index zero and its own quantizer.
  if last == 0 {
    for i in (0..n).step_by(8) {
      C::store_sse4(qcoeffs.add(i), zero, zero);
    }
    return (0, false);
  }

  let (mul, add, shift) = qc.mul_add;
  let q = LevelSse4 {
    quant: _mm_set1_epi32(qc.quant as i32),
    mul: _mm_set1_epi32(mul as i32),
    add: _mm_set1_epi64x(i64::from(add)),
    shift: _mm_cvtsi32_si128(shift as i32),
    offset0: _mm_set1_epi32(qc.offset0 as i32),
    offset1: _mm_set1_epi32(qc.offset1 as i32),
  };
  let scale = _mm_cvtsi32_si128(qc.log_tx_scale as i32);
  // Smaller magnitudes round to zero under the bias for a level of zero.
  let least = _mm_set1_epi32((qc.quant - qc.offset0) as i32);
  let end = _mm_set1_epi16(last as i16);
  let mut any_open = 0;
  for i in (0..n).step_by(8) {
    let (c0, c1) = C::load_sse4(coeffs.add(i));
    let (c0, c1) = (_mm_sll_epi32(c0, scale), _mm_sll_epi32(c1, scale));
    let (a0, a1) = (_mm_abs_epi32(c0), _mm_abs_epi32(c1));
    let order = _mm_loadu_si128(iscan.add(i) as *const __m128i);
    let inside = _mm_cmpeq_epi16(_mm_min_epu16(order, end), order);
    let coded = _mm_and_si128(
      inside,
      _mm_packs_epi32(ge_epu32_sse4(a0, least), ge_epu32_sse4(a1, least)),
    );
    if _mm_testz_si128(coded, coded) != 0 {
      C::store_sse4(qcoeffs.add(i), zero, zero);
      continue;
    }
    let (l0, open0) =
      q.level(_mm_srai_epi32::<31>(c0), a0, _mm_unpacklo_epi16(coded, coded));
    let (l1, open1) =
      q.level(_mm_srai_epi32::<31>(c1), a1, _mm_unpackhi_epi16(coded, coded));
    let hangs = _mm_packs_epi16(_mm_packs_epi32(open0, open1), zero);
    let hangs = _mm_movemask_epi8(hangs) as u8;
    any_open |= hangs;
    open[i / 8] = hangs;
    C::store_sse4(qcoeffs.add(i), l0, l1);
  }
  (last + 1, any_open != 0)
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn ge_epu32_avx2(a: __m256i, b: __m256i) -> __m256i {
  _mm256_cmpeq_epi32(_mm256_max_epu32(a, b), a)
}

/// `quantize_ac_sse4`, on eight 32-bit lanes.
///
/// # Safety
///
/// The pointers are to `n` elements each, `n` is a multiple of eight, and the
/// CPU has AVX2.
#[target_feature(enable = "avx2")]
unsafe fn quantize_ac_avx2<C: Lanes>(
  qc: &AcQuant, coeffs: *const C, qcoeffs: *mut C, iscan: *const u16,
  n: usize, open: &mut OpenLevels,
) -> (u16, bool) {
  let zero = _mm256_setzero_si256();
  let below = _mm256_set1_epi32(qc.deadzone - 1);
  let mut last = zero;
  for i in (0..n).step_by(8) {
    let c = C::load_avx2(coeffs.add(i));
    let above = _mm256_cmpgt_epi32(_mm256_abs_epi32(c), below);
    let order = _mm_loadu_si128(iscan.add(i) as *const __m128i);
    let order = _mm256_cvtepu16_epi32(order);
    last = _mm256_max_epi32(last, _mm256_and_si256(order, above));
  }
  let last = _mm_max_epi32(
    _mm256_castsi256_si128(last),
    _mm256_extracti128_si256::<1>(last),
  );
  let last = _mm_max_epi32(last, _mm_shuffle_epi32::<0b01_00_11_10>(last));
  let last = _mm_max_epi32(last, _mm_shuffle_epi32::<0b10_11_00_01>(last));
  let last = _mm_cvtsi128_si32(last);
  // The DC coefficient has scan index zero and its own quantizer.
  if last == 0 {
    for i in (0..n).step_by(8) {
      C::store_avx2(qcoeffs.add(i), zero);
    }
    return (0, false);
  }

  let (mul, add, shift) = qc.mul_add;
  let quant = _mm256_set1_epi32(qc.quant as i32);
  let mul = _mm256_set1_epi32(mul as i32);
  let add = _mm256_set1_epi64x(i64::from(add));
  let shift = _mm_cvtsi32_si128(shift as i32);
  let offset0 = _mm256_set1_epi32(qc.offset0 as i32);
  let offset1 = _mm256_set1_epi32(qc.offset1 as i32);
  let one = _mm256_set1_epi32(1);
  let scale = _mm_cvtsi32_si128(qc.log_tx_scale as i32);
  // Smaller magnitudes round to zero under the bias for a level of zero.
  let least = _mm256_set1_epi32((qc.quant - qc.offset0) as i32);
  let past = _mm256_set1_epi32(last + 1);
  let mut any_open = 0;
  for i in (0..n).step_by(8) {
    let c = _mm256_sll_epi32(C::load_avx2(coeffs.add(i)), scale);
    let abs = _mm256_abs_epi32(c);
    let order = _mm_loadu_si128(iscan.add(i) as *const __m128i);
    let inside = _mm256_cmpgt_epi32(past, _mm256_cvtepu16_epi32(order));
    let coded = _mm256_and_si256(inside, ge_epu32_avx2(abs, least));
    if _mm256_testz_si256(coded, coded) != 0 {
      C::store_avx2(qcoeffs.add(i), zero);
      continue;
    }

    // `divu_pair`, on the even and the odd lanes
    let even = _mm256_add_epi64(_mm256_mul_epu32(abs, mul), add);
    let odd = _mm256_srli_epi64::<32>(abs);
    let odd = _mm256_add_epi64(_mm256_mul_epu32(odd, mul), add);
    let high = _mm256_blend_epi32::<0xaa>(_mm256_srli_epi64::<32>(even), odd);
    let trunc = _mm256_srl_epi32(high, shift);

    let next = _mm256_add_epi32(_mm256_mullo_epi32(trunc, quant), quant);
    let up0 = ge_epu32_avx2(_mm256_add_epi32(abs, offset0), next);
    let up1 = ge_epu32_avx2(_mm256_add_epi32(abs, offset1), next);
    let up = _mm256_blendv_epi8(up0, up1, _mm256_cmpgt_epi32(trunc, one));
    let is_open = _mm256_and_si256(
      _mm256_and_si256(_mm256_cmpeq_epi32(trunc, one), coded),
      _mm256_andnot_si256(up0, up1),
    );
    let hangs = _mm256_movemask_ps(_mm256_castsi256_ps(is_open)) as u8;
    any_open |= hangs;
    open[i / 8] = hangs;
    let level = _mm256_and_si256(_mm256_sub_epi32(trunc, up), coded);
    let sign = _mm256_srai_epi32::<31>(c);
    let level = _mm256_sub_epi32(_mm256_xor_si256(level, sign), sign);
    C::store_avx2(qcoeffs.add(i), level);
  }
  (last as u16 + 1, any_open != 0)
}

#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn ge_epu16_sse4(a: __m128i, b: __m128i) -> __m128i {
  _mm_cmpeq_epi16(_mm_max_epu16(a, b), a)
}

/// The largest of eight unsigned lanes.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn max_lane_epu16(v: __m128i) -> u16 {
  // It is the smallest of the complement.
  let v = _mm_minpos_epu16(_mm_xor_si128(v, _mm_set1_epi16(-1)));
  !(_mm_cvtsi128_si32(v) as u16)
}

/// `quantize_ac_sse4` in 16-bit lanes. Returns `None`, with nothing that
/// matters written, when a scaled magnitude takes more than 16 bits.
///
/// # Safety
///
/// The pointers are to `n` elements each, `n` is a multiple of eight, and the
/// CPU has SSE4.1.
#[target_feature(enable = "sse4.1")]
unsafe fn quantize_ac_narrow_sse4(
  qc: &NarrowQuant, log_tx_scale: usize, coeffs: *const i16,
  qcoeffs: *mut i16, iscan: *const u16, n: usize, open: &mut OpenLevels,
) -> Option<(u16, bool)> {
  let zero = _mm_setzero_si128();
  let deadzone = _mm_set1_epi16(qc.deadzone as i16);
  let mut last = zero;
  let mut peak = zero;
  for i in (0..n).step_by(8) {
    let abs = _mm_abs_epi16(_mm_loadu_si128(coeffs.add(i) as *const __m128i));
    let order = _mm_loadu_si128(iscan.add(i) as *const __m128i);
    let above = ge_epu16_sse4(abs, deadzone);
    last = _mm_max_epu16(last, _mm_and_si128(order, above));
    peak = _mm_max_epu16(peak, abs);
  }
  // The DC coefficient has scan index zero and its own quantizer.
  let last = max_lane_epu16(last);
  if last == 0 {
    for i in (0..n).step_by(8) {
      _mm_storeu_si128(qcoeffs.add(i) as *mut __m128i, zero);
    }
    return Some((0, false));
  }
  if u32::from(max_lane_epu16(peak)) << log_tx_scale > 0xffff {
    return None;
  }

  let scale = _mm_cvtsi32_si128(log_tx_scale as i32);
  let quant = _mm_set1_epi16(qc.quant as i16);
  let reciprocal = _mm_set1_epi16(qc.reciprocal as i16);
  let up0 = _mm_set1_epi16(qc.up0 as i16);
  let up1 = _mm_set1_epi16(qc.up1 as i16);
  let one = _mm_set1_epi16(1);
  let end = _mm_set1_epi16(last as i16);
  let mut any_open = 0;
  for i in (0..n).step_by(8) {
    let c = _mm_loadu_si128(coeffs.add(i) as *const __m128i);
    let sign = _mm_srai_epi16::<15>(c);
    let abs = _mm_sll_epi16(_mm_abs_epi16(c), scale);
    let order = _mm_loadu_si128(iscan.add(i) as *const __m128i);
    let inside = ge_epu16_sse4(end, order);

    let trunc = _mm_mulhi_epu16(abs, reciprocal);
    let rest = _mm_sub_epi16(abs, _mm_mullo_epi16(trunc, quant));
    let short = ge_epu16_sse4(rest, quant);
    let trunc = _mm_sub_epi16(trunc, short);
    let rest = _mm_sub_epi16(rest, _mm_and_si128(short, quant));

    let round0 = ge_epu16_sse4(rest, up0);
    let round1 = ge_epu16_sse4(rest, up1);
    // Quotients are below 2^15, as the quantizer is at least two.
    let round = _mm_blendv_epi8(round0, round1, _mm_cmpgt_epi16(trunc, one));
    let hangs = _mm_and_si128(
      _mm_and_si128(_mm_cmpeq_epi16(trunc, one), inside),
      _mm_andnot_si128(round0, round1),
    );
    let hangs = _mm_movemask_epi8(_mm_packs_epi16(hangs, zero)) as u8;
    any_open |= hangs;
    open[i / 8] = hangs;
    let level = _mm_and_si128(_mm_sub_epi16(trunc, round), inside);
    let level = _mm_sub_epi16(_mm_xor_si128(level, sign), sign);
    _mm_storeu_si128(qcoeffs.add(i) as *mut __m128i, level);
  }
  Some((last + 1, any_open != 0))
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn ge_epu16_avx2(a: __m256i, b: __m256i) -> __m256i {
  _mm256_cmpeq_epi16(_mm256_max_epu16(a, b), a)
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn max_half_epu16(v: __m256i) -> __m128i {
  _mm_max_epu16(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v))
}

/// `quantize_ac_narrow_sse4`, sixteen at a time.
///
/// # Safety
///
/// The pointers are to `n` elements each, `n` is a multiple of sixteen, and
/// the CPU has AVX2.
#[target_feature(enable = "avx2")]
unsafe fn quantize_ac_narrow_avx2(
  qc: &NarrowQuant, log_tx_scale: usize, coeffs: *const i16,
  qcoeffs: *mut i16, iscan: *const u16, n: usize, open: &mut OpenLevels,
) -> Option<(u16, bool)> {
  let zero = _mm256_setzero_si256();
  let deadzone = _mm256_set1_epi16(qc.deadzone as i16);
  let mut last = zero;
  let mut peak = zero;
  for i in (0..n).step_by(16) {
    let c = _mm256_loadu_si256(coeffs.add(i) as *const __m256i);
    let abs = _mm256_abs_epi16(c);
    let order = _mm256_loadu_si256(iscan.add(i) as *const __m256i);
    let above = ge_epu16_avx2(abs, deadzone);
    last = _mm256_max_epu16(last, _mm256_and_si256(order, above));
    peak = _mm256_max_epu16(peak, abs);
  }
  // The DC coefficient has scan index zero and its own quantizer.
  let last = max_lane_epu16(max_half_epu16(last));
  if last == 0 {
    for i in (0..n).step_by(16) {
      _mm256_storeu_si256(qcoeffs.add(i) as *mut __m256i, zero);
    }
    return Some((0, false));
  }
  if u32::from(max_lane_epu16(max_half_epu16(peak))) << log_tx_scale > 0xffff {
    return None;
  }

  let scale = _mm_cvtsi32_si128(log_tx_scale as i32);
  let quant = _mm256_set1_epi16(qc.quant as i16);
  let reciprocal = _mm256_set1_epi16(qc.reciprocal as i16);
  let up0 = _mm256_set1_epi16(qc.up0 as i16);
  let up1 = _mm256_set1_epi16(qc.up1 as i16);
  let one = _mm256_set1_epi16(1);
  let end = _mm256_set1_epi16(last as i16);
  let mut any_open = 0;
  for i in (0..n).step_by(16) {
    let c = _mm256_loadu_si256(coeffs.add(i) as *const __m256i);
    let sign = _mm256_srai_epi16::<15>(c);
    let abs = _mm256_sll_epi16(_mm256_abs_epi16(c), scale);
    let order = _mm256_loadu_si256(iscan.add(i) as *const __m256i);
    let inside = ge_epu16_avx2(end, order);

    let trunc = _mm256_mulhi_epu16(abs, reciprocal);
    let rest = _mm256_sub_epi16(abs, _mm256_mullo_epi16(trunc, quant));
    let short = ge_epu16_avx2(rest, quant);
    let trunc = _mm256_sub_epi16(trunc, short);
    let rest = _mm256_sub_epi16(rest, _mm256_and_si256(short, quant));

    let round0 = ge_epu16_avx2(rest, up0);
    let round1 = ge_epu16_avx2(rest, up1);
    // Quotients are below 2^15, as the quantizer is at least two.
    let round =
      _mm256_blendv_epi8(round0, round1, _mm256_cmpgt_epi16(trunc, one));
    let hangs = _mm256_and_si256(
      _mm256_and_si256(_mm256_cmpeq_epi16(trunc, one), inside),
      _mm256_andnot_si256(round0, round1),
    );
    let hangs = _mm_movemask_epi8(_mm_packs_epi16(
      _mm256_castsi256_si128(hangs),
      _mm256_extracti128_si256::<1>(hangs),
    ));
    any_open |= hangs;
    open[i / 8] = hangs as u8;
    open[i / 8 + 1] = (hangs >> 8) as u8;
    let level = _mm256_and_si256(_mm256_sub_epi16(trunc, round), inside);
    let level = _mm256_sub_epi16(_mm256_xor_si256(level, sign), sign);
    _mm256_storeu_si256(qcoeffs.add(i) as *mut __m256i, level);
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
  // checked above to hold them, `T` is the type its pixel type names, and
  // the CPU has the features of the level each kernel is run at.
  let (eob, any_open) = unsafe {
    let open = &mut open;
    let avx2 = cpu >= CpuFeatureLevel::AVX2;
    match <T::Pixel as Pixel>::type_enum() {
      PixelType::U8 => {
        let (src, dst) = (src as *const i16, dst as *mut i16);
        let narrow = if !qc.is_narrow() {
          None
        } else if avx2 && n % 16 == 0 {
          // This one takes sixteen at a time.
          quantize_ac_with_matrix_narrow_avx2(qc, src, dst, order, n, open)
        } else {
          quantize_ac_with_matrix_narrow_sse4(qc, src, dst, order, n, open)
        };
        match narrow {
          Some(done) => done,
          None if avx2 => {
            quantize_ac_with_matrix_avx2(qc, src, dst, order, n, open)?
          }
          None => quantize_ac_with_matrix_sse4(qc, src, dst, order, n, open)?,
        }
      }
      PixelType::U16 => {
        let (src, dst) = (src as *const i32, dst as *mut i32);
        if avx2 {
          quantize_ac_with_matrix_avx2(qc, src, dst, order, n, open)?
        } else {
          quantize_ac_with_matrix_sse4(qc, src, dst, order, n, open)?
        }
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
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn matrix_steps_sse4(weights: *const u8, quant8: __m128i) -> __m128i {
  let weights = _mm_loadl_epi64(weights as *const __m128i);
  // The rounding multiply shifts right by fifteen, so the factors carry ten
  // more bits between them.
  let weights = _mm_slli_epi16::<7>(_mm_cvtepu8_epi16(weights));
  _mm_mulhrs_epi16(weights, quant8)
}

/// `step - step * bias / 256`, where `bias` holds a bias times 256.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn round_up_from_sse4(step: __m128i, bias: __m128i) -> __m128i {
  _mm_sub_epi16(step, _mm_mulhi_epu16(step, bias))
}

/// `a / b` for unsigned 16-bit lanes, in single precision.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn div_epu16_sse4(a: __m128i, b: __m128i) -> __m128i {
  let zero = _mm_setzero_si128();
  let lo = _mm_div_ps(
    _mm_cvtepi32_ps(_mm_unpacklo_epi16(a, zero)),
    _mm_cvtepi32_ps(_mm_unpacklo_epi16(b, zero)),
  );
  let hi = _mm_div_ps(
    _mm_cvtepi32_ps(_mm_unpackhi_epi16(a, zero)),
    _mm_cvtepi32_ps(_mm_unpackhi_epi16(b, zero)),
  );
  _mm_packus_epi32(_mm_cvttps_epi32(lo), _mm_cvttps_epi32(hi))
}

/// `quantize_ac_with_matrix_sse4` in 16-bit lanes. Returns `None`, with
/// nothing written, when a scaled magnitude takes more than 16 bits.
///
/// # Safety
///
/// The pointers, and the weights, are to `n` elements each, `n` is a multiple
/// of eight, `qc.is_narrow()`, and the CPU has SSE4.1.
#[target_feature(enable = "sse4.1")]
unsafe fn quantize_ac_with_matrix_narrow_sse4(
  qc: &MatrixQuant, coeffs: *const i16, qcoeffs: *mut i16, iscan: *const u16,
  n: usize, open: &mut OpenLevels,
) -> Option<(u16, bool)> {
  let zero = _mm_setzero_si128();
  let weights = qc.weights.as_ptr();
  let quant8 = _mm_set1_epi16((qc.quant << 3) as i16);
  let scale = _mm_cvtsi32_si128(qc.log_tx_scale as i32);
  let bias_eob = _mm_set1_epi16((AC_BIAS_EOB << 8) as i16);
  // What rounds a threshold up when it is divided by the scale
  let ceil = _mm_set1_epi16((1 << qc.log_tx_scale) - 1);
  let mut last = zero;
  let mut peak = zero;
  for i in (0..n).step_by(8) {
    let abs = _mm_abs_epi16(_mm_loadu_si128(coeffs.add(i) as *const __m128i));
    peak = _mm_max_epu16(peak, abs);
    let step = matrix_steps_sse4(weights.add(i), quant8);
    let least = round_up_from_sse4(step, bias_eob);
    let least = _mm_srl_epi16(_mm_add_epi16(least, ceil), scale);
    let order = _mm_loadu_si128(iscan.add(i) as *const __m128i);
    let above = ge_epu16_sse4(abs, least);
    last = _mm_max_epu16(last, _mm_and_si128(order, above));
  }
  if u32::from(max_lane_epu16(peak)) << qc.log_tx_scale > 0xffff {
    return None;
  }
  // The DC coefficient has scan index zero and its own quantizer.
  let last = max_lane_epu16(last);
  if last == 0 {
    for i in (0..n).step_by(8) {
      _mm_storeu_si128(qcoeffs.add(i) as *mut __m128i, zero);
    }
    return Some((0, false));
  }

  let bias0 = _mm_set1_epi16((AC_BIAS_SMALL << 8) as i16);
  let bias1 = _mm_set1_epi16((AC_BIAS_LARGE << 8) as i16);
  let one = _mm_set1_epi16(1);
  let end = _mm_set1_epi16(last as i16);
  let mut any_open = 0;
  for i in (0..n).step_by(8) {
    let c = _mm_loadu_si128(coeffs.add(i) as *const __m128i);
    let sign = _mm_srai_epi16::<15>(c);
    let abs = _mm_sll_epi16(_mm_abs_epi16(c), scale);
    let step = matrix_steps_sse4(weights.add(i), quant8);
    let up0 = round_up_from_sse4(step, bias0);
    let up1 = round_up_from_sse4(step, bias1);
    let order = _mm_loadu_si128(iscan.add(i) as *const __m128i);
    // Smaller magnitudes round to zero under the bias for a level of zero.
    let coded =
      _mm_and_si128(ge_epu16_sse4(end, order), ge_epu16_sse4(abs, up0));
    if _mm_testz_si128(coded, coded) != 0 {
      _mm_storeu_si128(qcoeffs.add(i) as *mut __m128i, zero);
      continue;
    }

    let trunc = div_epu16_sse4(abs, step);
    let rest = _mm_sub_epi16(abs, _mm_mullo_epi16(trunc, step));
    let round0 = ge_epu16_sse4(rest, up0);
    let round1 = ge_epu16_sse4(rest, up1);
    let small = ge_epu16_sse4(one, trunc);
    let round = _mm_blendv_epi8(round1, round0, small);
    let hangs = _mm_and_si128(
      _mm_and_si128(_mm_cmpeq_epi16(trunc, one), coded),
      _mm_andnot_si128(round0, round1),
    );
    let hangs = _mm_movemask_epi8(_mm_packs_epi16(hangs, zero)) as u8;
    any_open |= hangs;
    open[i / 8] = hangs;
    let level = _mm_and_si128(_mm_sub_epi16(trunc, round), coded);
    let level = _mm_sub_epi16(_mm_xor_si128(level, sign), sign);
    _mm_storeu_si128(qcoeffs.add(i) as *mut __m128i, level);
  }
  Some((last + 1, any_open != 0))
}

/// `matrix_steps_sse4`, for sixteen weights.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn matrix_steps_avx2(weights: *const u8, quant8: __m256i) -> __m256i {
  let weights = _mm_loadu_si128(weights as *const __m128i);
  let weights = _mm256_slli_epi16::<7>(_mm256_cvtepu8_epi16(weights));
  _mm256_mulhrs_epi16(weights, quant8)
}

/// `step - step * bias / 256`, where `bias` holds a bias times 256.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn round_up_from_avx2(step: __m256i, bias: __m256i) -> __m256i {
  _mm256_sub_epi16(step, _mm256_mulhi_epu16(step, bias))
}

/// `a / b` for unsigned 16-bit lanes, in single precision.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn div_epu16_avx2(a: __m256i, b: __m256i) -> __m256i {
  let zero = _mm256_setzero_si256();
  let lo = _mm256_div_ps(
    _mm256_cvtepi32_ps(_mm256_unpacklo_epi16(a, zero)),
    _mm256_cvtepi32_ps(_mm256_unpacklo_epi16(b, zero)),
  );
  let hi = _mm256_div_ps(
    _mm256_cvtepi32_ps(_mm256_unpackhi_epi16(a, zero)),
    _mm256_cvtepi32_ps(_mm256_unpackhi_epi16(b, zero)),
  );
  // The unpacking and the packing both stay in their 128-bit halves.
  _mm256_packus_epi32(_mm256_cvttps_epi32(lo), _mm256_cvttps_epi32(hi))
}

/// `quantize_ac_with_matrix_narrow_sse4`, sixteen at a time.
///
/// # Safety
///
/// The pointers, and the weights, are to `n` elements each, `n` is a multiple
/// of sixteen, `qc.is_narrow()`, and the CPU has AVX2.
#[target_feature(enable = "avx2")]
unsafe fn quantize_ac_with_matrix_narrow_avx2(
  qc: &MatrixQuant, coeffs: *const i16, qcoeffs: *mut i16, iscan: *const u16,
  n: usize, open: &mut OpenLevels,
) -> Option<(u16, bool)> {
  let zero = _mm256_setzero_si256();
  let weights = qc.weights.as_ptr();
  let quant8 = _mm256_set1_epi16((qc.quant << 3) as i16);
  let scale = _mm_cvtsi32_si128(qc.log_tx_scale as i32);
  let bias_eob = _mm256_set1_epi16((AC_BIAS_EOB << 8) as i16);
  // What rounds a threshold up when it is divided by the scale
  let ceil = _mm256_set1_epi16((1 << qc.log_tx_scale) - 1);
  let mut last = zero;
  let mut peak = zero;
  for i in (0..n).step_by(16) {
    let c = _mm256_loadu_si256(coeffs.add(i) as *const __m256i);
    let abs = _mm256_abs_epi16(c);
    peak = _mm256_max_epu16(peak, abs);
    let step = matrix_steps_avx2(weights.add(i), quant8);
    let least = round_up_from_avx2(step, bias_eob);
    let least = _mm256_srl_epi16(_mm256_add_epi16(least, ceil), scale);
    let order = _mm256_loadu_si256(iscan.add(i) as *const __m256i);
    let above = ge_epu16_avx2(abs, least);
    last = _mm256_max_epu16(last, _mm256_and_si256(order, above));
  }
  let peak = max_lane_epu16(max_half_epu16(peak));
  if u32::from(peak) << qc.log_tx_scale > 0xffff {
    return None;
  }
  // The DC coefficient has scan index zero and its own quantizer.
  let last = max_lane_epu16(max_half_epu16(last));
  if last == 0 {
    for i in (0..n).step_by(16) {
      _mm256_storeu_si256(qcoeffs.add(i) as *mut __m256i, zero);
    }
    return Some((0, false));
  }

  let bias0 = _mm256_set1_epi16((AC_BIAS_SMALL << 8) as i16);
  let bias1 = _mm256_set1_epi16((AC_BIAS_LARGE << 8) as i16);
  let one = _mm256_set1_epi16(1);
  let end = _mm256_set1_epi16(last as i16);
  let mut any_open = 0;
  for i in (0..n).step_by(16) {
    let c = _mm256_loadu_si256(coeffs.add(i) as *const __m256i);
    let sign = _mm256_srai_epi16::<15>(c);
    let abs = _mm256_sll_epi16(_mm256_abs_epi16(c), scale);
    let step = matrix_steps_avx2(weights.add(i), quant8);
    let up0 = round_up_from_avx2(step, bias0);
    let up1 = round_up_from_avx2(step, bias1);
    let order = _mm256_loadu_si256(iscan.add(i) as *const __m256i);
    // Smaller magnitudes round to zero under the bias for a level of zero.
    let coded =
      _mm256_and_si256(ge_epu16_avx2(end, order), ge_epu16_avx2(abs, up0));
    if _mm256_testz_si256(coded, coded) != 0 {
      _mm256_storeu_si256(qcoeffs.add(i) as *mut __m256i, zero);
      continue;
    }

    let trunc = div_epu16_avx2(abs, step);
    let rest = _mm256_sub_epi16(abs, _mm256_mullo_epi16(trunc, step));
    let round0 = ge_epu16_avx2(rest, up0);
    let round1 = ge_epu16_avx2(rest, up1);
    let small = ge_epu16_avx2(one, trunc);
    let round = _mm256_blendv_epi8(round1, round0, small);
    let hangs = _mm256_and_si256(
      _mm256_and_si256(_mm256_cmpeq_epi16(trunc, one), coded),
      _mm256_andnot_si256(round0, round1),
    );
    let hangs = _mm_movemask_epi8(_mm_packs_epi16(
      _mm256_castsi256_si128(hangs),
      _mm256_extracti128_si256::<1>(hangs),
    ));
    any_open |= hangs;
    open[i / 8] = hangs as u8;
    open[i / 8 + 1] = (hangs >> 8) as u8;
    let level = _mm256_and_si256(_mm256_sub_epi16(trunc, round), coded);
    let level = _mm256_sub_epi16(_mm256_xor_si256(level, sign), sign);
    _mm256_storeu_si256(qcoeffs.add(i) as *mut __m256i, level);
  }
  Some((last + 1, any_open != 0))
}

/// `(quant * weight + 16) >> 5` for four weights.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn matrix_steps_wide_sse4(
  weights: *const u8, quant: __m128i,
) -> __m128i {
  let weights = _mm_cvtsi32_si128((weights as *const i32).read_unaligned());
  let step = _mm_mullo_epi32(_mm_cvtepu8_epi32(weights), quant);
  _mm_srli_epi32::<5>(_mm_add_epi32(step, _mm_set1_epi32(16)))
}

/// `step - step * bias / 256`
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn round_up_from_wide_sse4(step: __m128i, bias: u32) -> __m128i {
  let bias = _mm_mullo_epi32(step, _mm_set1_epi32(bias as i32));
  _mm_sub_epi32(step, _mm_srli_epi32::<8>(bias))
}

/// The signed levels of the scaled coefficients `c` where `coded` is set, and
/// the lanes among them that hang on the levels before them. `up0` is where a
/// remainder rounds up after a zero.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn matrix_level_sse4(
  c: __m128i, step: __m128i, up0: __m128i, coded: __m128i,
) -> (__m128i, __m128i) {
  let abs = _mm_abs_epi32(c);
  let sign = _mm_srai_epi32::<31>(c);
  let one = _mm_set1_epi32(1);
  let trunc =
    _mm_cvttps_epi32(_mm_div_ps(_mm_cvtepi32_ps(abs), _mm_cvtepi32_ps(step)));
  let rest = _mm_sub_epi32(abs, _mm_mullo_epi32(trunc, step));
  let up1 = round_up_from_wide_sse4(step, AC_BIAS_LARGE);
  let round0 = ge_epu32_sse4(rest, up0);
  let round1 = ge_epu32_sse4(rest, up1);
  let round = _mm_blendv_epi8(round0, round1, _mm_cmpgt_epi32(trunc, one));
  let hangs = _mm_and_si128(
    _mm_and_si128(_mm_cmpeq_epi32(trunc, one), coded),
    _mm_andnot_si128(round0, round1),
  );
  let level = _mm_and_si128(_mm_sub_epi32(trunc, round), coded);
  (_mm_sub_epi32(_mm_xor_si128(level, sign), sign), hangs)
}

/// Returns what `quantize_ac_sse4` does, or `None`, with nothing written,
/// when a scaled magnitude is not below 2^24.
///
/// # Safety
///
/// The pointers, and the weights, are to `n` elements each, `n` is a multiple
/// of eight, and the CPU has SSE4.1.
#[target_feature(enable = "sse4.1")]
unsafe fn quantize_ac_with_matrix_sse4<C: Lanes>(
  qc: &MatrixQuant, coeffs: *const C, qcoeffs: *mut C, iscan: *const u16,
  n: usize, open: &mut OpenLevels,
) -> Option<(u16, bool)> {
  let zero = _mm_setzero_si128();
  let weights = qc.weights.as_ptr();
  let quant = _mm_set1_epi32(qc.quant as i32);
  let scale = _mm_cvtsi32_si128(qc.log_tx_scale as i32);
  let mut last = zero;
  let mut peak = zero;
  for i in (0..n).step_by(8) {
    let (c0, c1) = C::load_sse4(coeffs.add(i));
    let (a0, a1) = (_mm_abs_epi32(c0), _mm_abs_epi32(c1));
    // The bits of every magnitude
    peak = _mm_or_si128(peak, _mm_or_si128(a0, a1));
    let s0 = matrix_steps_wide_sse4(weights.add(i), quant);
    let s1 = matrix_steps_wide_sse4(weights.add(i + 4), quant);
    let above = _mm_packs_epi32(
      ge_epu32_sse4(
        _mm_sll_epi32(a0, scale),
        round_up_from_wide_sse4(s0, AC_BIAS_EOB),
      ),
      ge_epu32_sse4(
        _mm_sll_epi32(a1, scale),
        round_up_from_wide_sse4(s1, AC_BIAS_EOB),
      ),
    );
    let order = _mm_loadu_si128(iscan.add(i) as *const __m128i);
    last = _mm_max_epu16(last, _mm_and_si128(order, above));
  }
  let large = _mm_set1_epi32(!((1 << (24 - qc.log_tx_scale)) - 1));
  if _mm_testz_si128(peak, large) == 0 {
    return None;
  }
  // The DC coefficient has scan index zero and its own quantizer.
  let last = max_lane_epu16(last);
  if last == 0 {
    for i in (0..n).step_by(8) {
      C::store_sse4(qcoeffs.add(i), zero, zero);
    }
    return Some((0, false));
  }

  let end = _mm_set1_epi16(last as i16);
  let mut any_open = 0;
  for i in (0..n).step_by(8) {
    let (c0, c1) = C::load_sse4(coeffs.add(i));
    let (c0, c1) = (_mm_sll_epi32(c0, scale), _mm_sll_epi32(c1, scale));
    let s0 = matrix_steps_wide_sse4(weights.add(i), quant);
    let s1 = matrix_steps_wide_sse4(weights.add(i + 4), quant);
    let least0 = round_up_from_wide_sse4(s0, AC_BIAS_SMALL);
    let least1 = round_up_from_wide_sse4(s1, AC_BIAS_SMALL);
    let order = _mm_loadu_si128(iscan.add(i) as *const __m128i);
    let inside = ge_epu16_sse4(end, order);
    // Smaller magnitudes round to zero under the bias for a level of zero.
    let coded0 = _mm_and_si128(
      _mm_unpacklo_epi16(inside, inside),
      ge_epu32_sse4(_mm_abs_epi32(c0), least0),
    );
    let coded1 = _mm_and_si128(
      _mm_unpackhi_epi16(inside, inside),
      ge_epu32_sse4(_mm_abs_epi32(c1), least1),
    );
    let coded = _mm_or_si128(coded0, coded1);
    if _mm_testz_si128(coded, coded) != 0 {
      C::store_sse4(qcoeffs.add(i), zero, zero);
      continue;
    }
    let (l0, open0) = matrix_level_sse4(c0, s0, least0, coded0);
    let (l1, open1) = matrix_level_sse4(c1, s1, least1, coded1);
    let hangs = _mm_packs_epi16(_mm_packs_epi32(open0, open1), zero);
    let hangs = _mm_movemask_epi8(hangs) as u8;
    any_open |= hangs;
    open[i / 8] = hangs;
    C::store_sse4(qcoeffs.add(i), l0, l1);
  }
  Some((last + 1, any_open != 0))
}

/// `(quant * weight + 16) >> 5` for eight weights.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn matrix_steps_wide_avx2(
  weights: *const u8, quant: __m256i,
) -> __m256i {
  let weights = _mm_loadl_epi64(weights as *const __m128i);
  let step = _mm256_mullo_epi32(_mm256_cvtepu8_epi32(weights), quant);
  _mm256_srli_epi32::<5>(_mm256_add_epi32(step, _mm256_set1_epi32(16)))
}

/// `step - step * bias / 256`
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn round_up_from_wide_avx2(step: __m256i, bias: u32) -> __m256i {
  let bias = _mm256_mullo_epi32(step, _mm256_set1_epi32(bias as i32));
  _mm256_sub_epi32(step, _mm256_srli_epi32::<8>(bias))
}

/// `quantize_ac_with_matrix_sse4`, on eight 32-bit lanes.
///
/// # Safety
///
/// The pointers, and the weights, are to `n` elements each, `n` is a multiple
/// of eight, and the CPU has AVX2.
#[target_feature(enable = "avx2")]
unsafe fn quantize_ac_with_matrix_avx2<C: Lanes>(
  qc: &MatrixQuant, coeffs: *const C, qcoeffs: *mut C, iscan: *const u16,
  n: usize, open: &mut OpenLevels,
) -> Option<(u16, bool)> {
  let zero = _mm256_setzero_si256();
  let weights = qc.weights.as_ptr();
  let quant = _mm256_set1_epi32(qc.quant as i32);
  let scale = _mm_cvtsi32_si128(qc.log_tx_scale as i32);
  let mut last = zero;
  let mut peak = zero;
  for i in (0..n).step_by(8) {
    let abs = _mm256_abs_epi32(C::load_avx2(coeffs.add(i)));
    // The bits of every magnitude
    peak = _mm256_or_si256(peak, abs);
    let step = matrix_steps_wide_avx2(weights.add(i), quant);
    let least = round_up_from_wide_avx2(step, AC_BIAS_EOB);
    let above = ge_epu32_avx2(_mm256_sll_epi32(abs, scale), least);
    let order = _mm_loadu_si128(iscan.add(i) as *const __m128i);
    let order = _mm256_cvtepu16_epi32(order);
    last = _mm256_max_epi32(last, _mm256_and_si256(order, above));
  }
  let large = _mm256_set1_epi32(!((1 << (24 - qc.log_tx_scale)) - 1));
  if _mm256_testz_si256(peak, large) == 0 {
    return None;
  }
  let last = _mm_max_epi32(
    _mm256_castsi256_si128(last),
    _mm256_extracti128_si256::<1>(last),
  );
  let last = _mm_max_epi32(last, _mm_shuffle_epi32::<0b01_00_11_10>(last));
  let last = _mm_max_epi32(last, _mm_shuffle_epi32::<0b10_11_00_01>(last));
  let last = _mm_cvtsi128_si32(last);
  // The DC coefficient has scan index zero and its own quantizer.
  if last == 0 {
    for i in (0..n).step_by(8) {
      C::store_avx2(qcoeffs.add(i), zero);
    }
    return Some((0, false));
  }

  let one = _mm256_set1_epi32(1);
  let past = _mm256_set1_epi32(last + 1);
  let mut any_open = 0;
  for i in (0..n).step_by(8) {
    let c = _mm256_sll_epi32(C::load_avx2(coeffs.add(i)), scale);
    let abs = _mm256_abs_epi32(c);
    let step = matrix_steps_wide_avx2(weights.add(i), quant);
    let up0 = round_up_from_wide_avx2(step, AC_BIAS_SMALL);
    let up1 = round_up_from_wide_avx2(step, AC_BIAS_LARGE);
    let order = _mm_loadu_si128(iscan.add(i) as *const __m128i);
    let inside = _mm256_cmpgt_epi32(past, _mm256_cvtepu16_epi32(order));
    // Smaller magnitudes round to zero under the bias for a level of zero.
    let coded = _mm256_and_si256(inside, ge_epu32_avx2(abs, up0));
    if _mm256_testz_si256(coded, coded) != 0 {
      C::store_avx2(qcoeffs.add(i), zero);
      continue;
    }

    let trunc = _mm256_cvttps_epi32(_mm256_div_ps(
      _mm256_cvtepi32_ps(abs),
      _mm256_cvtepi32_ps(step),
    ));
    let rest = _mm256_sub_epi32(abs, _mm256_mullo_epi32(trunc, step));
    let round0 = ge_epu32_avx2(rest, up0);
    let round1 = ge_epu32_avx2(rest, up1);
    let round =
      _mm256_blendv_epi8(round0, round1, _mm256_cmpgt_epi32(trunc, one));
    let is_open = _mm256_and_si256(
      _mm256_and_si256(_mm256_cmpeq_epi32(trunc, one), coded),
      _mm256_andnot_si256(round0, round1),
    );
    let hangs = _mm256_movemask_ps(_mm256_castsi256_ps(is_open)) as u8;
    any_open |= hangs;
    open[i / 8] = hangs;
    let level = _mm256_and_si256(_mm256_sub_epi32(trunc, round), coded);
    let sign = _mm256_srai_epi32::<31>(c);
    let level = _mm256_sub_epi32(_mm256_xor_si256(level, sign), sign);
    C::store_avx2(qcoeffs.add(i), level);
  }
  Some((last as u16 + 1, any_open != 0))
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
  let avx2 = cpu >= CpuFeatureLevel::AVX2;
  let n = iscan.len();
  assert!(n % 8 == 0);
  assert!(coeffs.len() >= n && qcoeffs.len() >= n);
  assert!(magnitudes.len() >= n && qc.weights.len() >= n);
  let (src, dst) = (coeffs.as_ptr(), qcoeffs.as_mut_ptr());
  let steps = magnitudes.as_mut_ptr() as *mut f32;
  let order = iscan.as_ptr();
  // SAFETY: every load and store lies in the first `n` elements of slices
  // checked above to hold them, `T` is the type its pixel type names, and the
  // CPU has the features of the level each kernel is run at.
  unsafe {
    match <T::Pixel as Pixel>::type_enum() {
      PixelType::U8 => {
        let (src, dst) = (src as *const i16, dst as *mut i16);
        if avx2 {
          round_ac_with_matrix_avx2(qc, src, dst, steps, order, n)
        } else {
          round_ac_with_matrix_sse4(qc, src, dst, steps, order, n)
        }
      }
      PixelType::U16 => {
        let (src, dst) = (src as *const i32, dst as *mut i32);
        if avx2 {
          round_ac_with_matrix_avx2(qc, src, dst, steps, order, n)
        } else {
          round_ac_with_matrix_sse4(qc, src, dst, steps, order, n)
        }
      }
    }
  }
}

/// The magnitudes of four coefficients in steps, their signed levels, and
/// which of those are not zero.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn round_sse4(
  c: __m128i, step: __m128i, scale: __m128i,
) -> (__m128, __m128i, __m128i) {
  let half = _mm_set1_ps(0.5);
  let abs = _mm_sll_epi32(_mm_abs_epi32(c), scale);
  let step = _mm_cvtepi32_ps(_mm_max_epi32(step, _mm_set1_epi32(1)));
  let x = _mm_div_ps(_mm_cvtepi32_ps(abs), step);
  let level = _mm_cvttps_epi32(_mm_add_ps(x, half));
  let sign = _mm_srai_epi32::<31>(c);
  let level = _mm_sub_epi32(_mm_xor_si128(level, sign), sign);
  (x, level, _mm_castps_si128(_mm_cmpge_ps(x, half)))
}

/// # Safety
///
/// The pointers, and the weights, are to `n` elements each, `n` is a multiple
/// of eight, and the CPU has SSE4.1.
#[target_feature(enable = "sse4.1")]
unsafe fn round_ac_with_matrix_sse4<C: Lanes>(
  qc: &MatrixQuant, coeffs: *const C, qcoeffs: *mut C, magnitudes: *mut f32,
  iscan: *const u16, n: usize,
) -> u16 {
  let weights = qc.weights.as_ptr();
  let quant = _mm_set1_epi32(qc.quant as i32);
  let scale = _mm_cvtsi32_si128(qc.log_tx_scale as i32);
  let mut last = _mm_setzero_si128();
  for i in (0..n).step_by(8) {
    let (c0, c1) = C::load_sse4(coeffs.add(i));
    let s0 = matrix_steps_wide_sse4(weights.add(i), quant);
    let s1 = matrix_steps_wide_sse4(weights.add(i + 4), quant);
    let (x0, l0, coded0) = round_sse4(c0, s0, scale);
    let (x1, l1, coded1) = round_sse4(c1, s1, scale);
    _mm_storeu_ps(magnitudes.add(i), x0);
    _mm_storeu_ps(magnitudes.add(i + 4), x1);
    C::store_sse4(qcoeffs.add(i), l0, l1);
    let order = _mm_loadu_si128(iscan.add(i) as *const __m128i);
    let coded = _mm_packs_epi32(coded0, coded1);
    last = _mm_max_epu16(last, _mm_and_si128(order, coded));
  }
  max_lane_epu16(last)
}

/// `round_ac_with_matrix_sse4`, on eight lanes.
///
/// # Safety
///
/// The pointers, and the weights, are to `n` elements each, `n` is a multiple
/// of eight, and the CPU has AVX2.
#[target_feature(enable = "avx2")]
unsafe fn round_ac_with_matrix_avx2<C: Lanes>(
  qc: &MatrixQuant, coeffs: *const C, qcoeffs: *mut C, magnitudes: *mut f32,
  iscan: *const u16, n: usize,
) -> u16 {
  let weights = qc.weights.as_ptr();
  let quant = _mm256_set1_epi32(qc.quant as i32);
  let scale = _mm_cvtsi32_si128(qc.log_tx_scale as i32);
  let (half, one) = (_mm256_set1_ps(0.5), _mm256_set1_epi32(1));
  let mut last = _mm_setzero_si128();
  for i in (0..n).step_by(8) {
    let c = C::load_avx2(coeffs.add(i));
    let step = matrix_steps_wide_avx2(weights.add(i), quant);
    let step = _mm256_cvtepi32_ps(_mm256_max_epi32(step, one));
    let abs = _mm256_sll_epi32(_mm256_abs_epi32(c), scale);
    let x = _mm256_div_ps(_mm256_cvtepi32_ps(abs), step);
    _mm256_storeu_ps(magnitudes.add(i), x);
    let level = _mm256_cvttps_epi32(_mm256_add_ps(x, half));
    let sign = _mm256_srai_epi32::<31>(c);
    let level = _mm256_sub_epi32(_mm256_xor_si256(level, sign), sign);
    C::store_avx2(qcoeffs.add(i), level);
    let coded = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GE_OQ>(x, half));
    let coded = _mm_packs_epi32(
      _mm256_castsi256_si128(coded),
      _mm256_extracti128_si256::<1>(coded),
    );
    let order = _mm_loadu_si128(iscan.add(i) as *const __m128i);
    last = _mm_max_epu16(last, _mm_and_si128(order, coded));
  }
  max_lane_epu16(last)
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
  if cpu < CpuFeatureLevel::SSE4_1 || n % 8 != 0 {
    return crate::av1::enc::quantize::rust::dequantize(
      qindex, coeffs, eob, rcoeffs, tx_size, bit_depth, dc_delta_q,
      ac_delta_q, cpu,
    );
  }
  let quants = [
    i32::from(dc_q(qindex, dc_delta_q, bit_depth).get()),
    i32::from(ac_q(qindex, ac_delta_q, bit_depth).get()),
  ];
  let (src, dst) = (coeffs.as_ptr(), rcoeffs.as_mut_ptr());
  let avx2 = cpu >= CpuFeatureLevel::AVX2;
  // SAFETY: every load and store lies in the first `n` elements of both
  // slices, `T` is the type its pixel type names, and the CPU has the
  // features of the level each kernel is run at.
  unsafe {
    match <T::Pixel as Pixel>::type_enum() {
      // The AVX2 kernel takes sixteen at a time.
      PixelType::U8 if avx2 && n % 16 == 0 => dequantize_avx2(
        src as *const i16,
        dst as *mut i16,
        quants,
        log_tx_scale,
        n,
      ),
      PixelType::U8 => dequantize_sse4(
        src as *const i16,
        dst as *mut i16,
        quants,
        log_tx_scale,
        n,
      ),
      PixelType::U16 if avx2 => dequantize_hbd_avx2(
        src as *const i32,
        dst as *mut i32,
        quants,
        log_tx_scale,
        n,
      ),
      PixelType::U16 => dequantize_hbd_sse4(
        src as *const i32,
        dst as *mut i32,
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

/// `(c * quant + ((c >> 31) & offset)) >> log_tx_scale` in 32-bit arithmetic,
/// as the scalar code computes it, for 16-bit coefficients.
///
/// # Safety
///
/// The pointers are to `n` elements each, `n` is a multiple of eight, and the
/// CPU has SSE4.1. The quantizers fit in 15 bits, as those of 8-bit video do.
#[target_feature(enable = "sse4.1")]
unsafe fn dequantize_sse4(
  coeffs: *const i16, rcoeffs: *mut i16, quants: [i32; 2],
  log_tx_scale: usize, n: usize,
) {
  let shift = _mm_cvtsi32_si128(log_tx_scale as i32);
  let offset = _mm_set1_epi16((1 << log_tx_scale) - 1);
  let ac = _mm_set1_epi16(quants[1] as i16);
  let mut quant = _mm_insert_epi16::<0>(ac, quants[0]);
  for i in (0..n).step_by(8) {
    let c = _mm_loadu_si128(coeffs.add(i) as *const __m128i);
    let bias = _mm_and_si128(_mm_srai_epi16::<15>(c), offset);
    // Both halves of the signed products
    let lo = _mm_mullo_epi16(c, quant);
    let hi = _mm_mulhi_epi16(c, quant);
    let zero = _mm_setzero_si128();
    let r0 = _mm_add_epi32(
      _mm_unpacklo_epi16(lo, hi),
      _mm_unpacklo_epi16(bias, zero),
    );
    let r1 = _mm_add_epi32(
      _mm_unpackhi_epi16(lo, hi),
      _mm_unpackhi_epi16(bias, zero),
    );
    i16::store_sse4(
      rcoeffs.add(i),
      _mm_sra_epi32(r0, shift),
      _mm_sra_epi32(r1, shift),
    );
    quant = ac;
  }
}

/// `dequantize_sse4` for 32-bit coefficients, in wrapping arithmetic.
///
/// # Safety
///
/// The pointers are to `n` elements each, `n` is a multiple of eight, and the
/// CPU has SSE4.1.
#[target_feature(enable = "sse4.1")]
unsafe fn dequantize_hbd_sse4(
  coeffs: *const i32, rcoeffs: *mut i32, quants: [i32; 2],
  log_tx_scale: usize, n: usize,
) {
  let shift = _mm_cvtsi32_si128(log_tx_scale as i32);
  let offset = _mm_set1_epi32((1 << log_tx_scale) - 1);
  let ac = _mm_set1_epi32(quants[1]);
  let mut quant = _mm_insert_epi32::<0>(ac, quants[0]);
  for i in (0..n).step_by(4) {
    let c = _mm_loadu_si128(coeffs.add(i) as *const __m128i);
    let bias = _mm_and_si128(_mm_srai_epi32::<31>(c), offset);
    let r = _mm_add_epi32(_mm_mullo_epi32(c, quant), bias);
    let r = _mm_sra_epi32(r, shift);
    _mm_storeu_si128(rcoeffs.add(i) as *mut __m128i, r);
    quant = ac;
  }
}

/// `dequantize_hbd_sse4`, on eight lanes.
///
/// # Safety
///
/// The pointers are to `n` elements each, `n` is a multiple of eight, and the
/// CPU has AVX2.
#[target_feature(enable = "avx2")]
unsafe fn dequantize_hbd_avx2(
  coeffs: *const i32, rcoeffs: *mut i32, quants: [i32; 2],
  log_tx_scale: usize, n: usize,
) {
  let shift = _mm_cvtsi32_si128(log_tx_scale as i32);
  let offset = _mm256_set1_epi32((1 << log_tx_scale) - 1);
  let ac = _mm256_set1_epi32(quants[1]);
  let mut quant = _mm256_insert_epi32::<0>(ac, quants[0]);
  for i in (0..n).step_by(8) {
    let c = _mm256_loadu_si256(coeffs.add(i) as *const __m256i);
    let bias = _mm256_and_si256(_mm256_srai_epi32::<31>(c), offset);
    let r = _mm256_add_epi32(_mm256_mullo_epi32(c, quant), bias);
    let r = _mm256_sra_epi32(r, shift);
    _mm256_storeu_si256(rcoeffs.add(i) as *mut __m256i, r);
    quant = ac;
  }
}

/// # Safety
///
/// The pointers are to `n` elements each, `n` is a multiple of sixteen, and
/// the CPU has AVX2. The quantizers fit in 15 bits, as those of 8-bit video
/// do, and the dequantized values in 16.
#[target_feature(enable = "avx2")]
unsafe fn dequantize_avx2(
  coeffs_ptr: *const i16, rcoeffs_ptr: *mut i16, quants: [i32; 2],
  log_tx_scale: usize, n: usize,
) {
  let log_tx_scale = _mm256_set1_epi32(log_tx_scale as i32);

  let quants_ac = _mm256_set1_epi32(quants[1]);
  // Use the dc quantize as first vector element for the first iteration
  let mut quants = _mm256_insert_epi32::<0>(quants_ac, quants[0]);

  // Step by 16 (256/16) coefficients for each iteration
  let step: usize = 16;

  // Increase the pointers as we iterate
  let mut coeffs_ptr: *const i16 = coeffs_ptr;
  let mut rcoeffs_ptr: *mut i16 = rcoeffs_ptr;
  for _i in (0..n).step_by(step) {
    let coeffs = _mm256_loadu_si256(coeffs_ptr as *const _);
    let coeffs_abs = _mm256_abs_epi16(coeffs);

    // TODO: Since log_tx_scale is at most 2 and we gain an extra bit by taking
    // the abs value (unless the range is [-(2^15), 2^15 + 1]), it might be
    // possible to perform a 16-bit multiply and get the highest bit by
    // comparing coeffs to (1<<16) / quant. The would cost 1 compare, 1 blend,
    // and 1 add, but would get rid of 1 pack, 2 unpacks, 1 shift, and 1
    // multiply.

    let rcoeffs = _mm256_sign_epi16(
      _mm256_packs_epi32(
        // (abs_coeff * quant) >> log_tx_scale
        _mm256_srlv_epi32(
          _mm256_madd_epi16(
            quants,
            // Convert the first half of each lane to 32-bits
            _mm256_unpacklo_epi16(coeffs_abs, _mm256_setzero_si256()),
          ),
          log_tx_scale,
        ),
        // Second half
        _mm256_srlv_epi32(
          _mm256_madd_epi16(
            quants_ac,
            _mm256_unpackhi_epi16(coeffs_abs, _mm256_setzero_si256()),
          ),
          log_tx_scale,
        ),
      ),
      coeffs,
    );
    _mm256_storeu_si256(rcoeffs_ptr as *mut _, rcoeffs);

    // Only use a dc quantizer for the first iteration
    quants = quants_ac;
    coeffs_ptr = coeffs_ptr.add(step);
    rcoeffs_ptr = rcoeffs_ptr.add(step);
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
  let quants = [
    i32::from(dc_q(qindex, dc_delta_q, bit_depth).get()),
    i32::from(ac_q(qindex, ac_delta_q, bit_depth).get()),
  ];
  let pixel = <T::Pixel as Pixel>::type_enum();
  // The kernels for 16-bit coefficients find the steps in 16-bit lanes.
  let too_wide =
    matches!(pixel, PixelType::U8) && quants[0].max(quants[1]) >= 1 << 12;
  if cpu < CpuFeatureLevel::SSE4_1 || n % 8 != 0 || too_wide {
    return crate::av1::enc::quantize::rust::dequantize_with_matrix(
      qindex, coeffs, rcoeffs, tx_size, bit_depth, dc_delta_q, ac_delta_q,
      matrix, cpu,
    );
  }
  assert!(matrix.len() >= n);
  let scale = get_log_tx_scale(tx_size);
  let limit = 1 << (bit_depth + 7);
  let (src, dst) = (coeffs.as_ptr(), rcoeffs.as_mut_ptr());
  let weights = matrix.as_ptr();
  let avx2 = cpu >= CpuFeatureLevel::AVX2;
  // SAFETY: every load and store lies in the first `n` elements of the
  // slices, `T` is the type its pixel type names, the quantizers of the
  // 16-bit kernels are checked above, and the CPU has the features of the
  // level each kernel is run at.
  unsafe {
    match pixel {
      PixelType::U8 => {
        let (src, dst) = (src as *const i16, dst as *mut i16);
        // The AVX2 kernel takes sixteen at a time.
        if avx2 && n % 16 == 0 {
          dequantize_with_matrix_avx2(src, dst, weights, quants, scale, n);
        } else {
          dequantize_with_matrix_sse4(src, dst, weights, quants, scale, n);
        }
      }
      PixelType::U16 => {
        let (src, dst) = (src as *const i32, dst as *mut i32);
        if avx2 {
          dequantize_with_matrix_hbd_avx2(
            src, dst, weights, quants, scale, limit, n,
          );
        } else {
          dequantize_with_matrix_hbd_sse4(
            src, dst, weights, quants, scale, limit, n,
          );
        }
      }
    }
  }
}

/// `dequantize_with_matrix` for the coefficients of 8-bit pictures, whose
/// limits are those of an `i16`.
///
/// # Safety
///
/// The pointers are to `n` elements each, `n` is a multiple of eight, the
/// quantizers are below 2^12, and the CPU has SSE4.1.
#[target_feature(enable = "sse4.1")]
unsafe fn dequantize_with_matrix_sse4(
  coeffs: *const i16, rcoeffs: *mut i16, weights: *const u8, quants: [i32; 2],
  log_tx_scale: usize, n: usize,
) {
  let shift = _mm_cvtsi32_si128(log_tx_scale as i32);
  let low24 = _mm_set1_epi32(0xff_ffff);
  let max = _mm_set1_epi16(0x7fff);
  let ac = _mm_set1_epi16((quants[1] << 3) as i16);
  let mut quant8 = _mm_insert_epi16::<0>(ac, quants[0] << 3);
  for i in (0..n).step_by(8) {
    let c = _mm_loadu_si128(coeffs.add(i) as *const __m128i);
    let abs = _mm_abs_epi16(c);
    let step = matrix_steps_sse4(weights.add(i), quant8);
    // Both halves of the unsigned products
    let lo = _mm_mullo_epi16(abs, step);
    let hi = _mm_mulhi_epu16(abs, step);
    let r0 = _mm_and_si128(_mm_unpacklo_epi16(lo, hi), low24);
    let r1 = _mm_and_si128(_mm_unpackhi_epi16(lo, hi), low24);
    let value =
      _mm_packus_epi32(_mm_srl_epi32(r0, shift), _mm_srl_epi32(r1, shift));
    // A negative value reaches one further.
    let sign = _mm_srai_epi16::<15>(c);
    let value = _mm_min_epu16(value, _mm_sub_epi16(max, sign));
    let value = _mm_sub_epi16(_mm_xor_si128(value, sign), sign);
    _mm_storeu_si128(rcoeffs.add(i) as *mut __m128i, value);
    quant8 = ac;
  }
}

/// `dequantize_with_matrix_sse4`, sixteen at a time.
///
/// # Safety
///
/// The pointers are to `n` elements each, `n` is a multiple of sixteen, the
/// quantizers are below 2^12, and the CPU has AVX2.
#[target_feature(enable = "avx2")]
unsafe fn dequantize_with_matrix_avx2(
  coeffs: *const i16, rcoeffs: *mut i16, weights: *const u8, quants: [i32; 2],
  log_tx_scale: usize, n: usize,
) {
  let shift = _mm_cvtsi32_si128(log_tx_scale as i32);
  let low24 = _mm256_set1_epi32(0xff_ffff);
  let max = _mm256_set1_epi16(0x7fff);
  let ac = _mm256_set1_epi16((quants[1] << 3) as i16);
  let mut quant8 = _mm256_insert_epi16::<0>(ac, (quants[0] << 3) as i16);
  for i in (0..n).step_by(16) {
    let c = _mm256_loadu_si256(coeffs.add(i) as *const __m256i);
    let abs = _mm256_abs_epi16(c);
    let step = matrix_steps_avx2(weights.add(i), quant8);
    // Both halves of the unsigned products
    let lo = _mm256_mullo_epi16(abs, step);
    let hi = _mm256_mulhi_epu16(abs, step);
    let r0 = _mm256_and_si256(_mm256_unpacklo_epi16(lo, hi), low24);
    let r1 = _mm256_and_si256(_mm256_unpackhi_epi16(lo, hi), low24);
    let value = _mm256_packus_epi32(
      _mm256_srl_epi32(r0, shift),
      _mm256_srl_epi32(r1, shift),
    );
    // A negative value reaches one further.
    let sign = _mm256_srai_epi16::<15>(c);
    let value = _mm256_min_epu16(value, _mm256_sub_epi16(max, sign));
    let value = _mm256_sub_epi16(_mm256_xor_si256(value, sign), sign);
    _mm256_storeu_si256(rcoeffs.add(i) as *mut __m256i, value);
    quant8 = ac;
  }
}

/// # Safety
///
/// The pointers are to `n` elements each, `n` is a multiple of eight, and the
/// CPU has SSE4.1.
#[target_feature(enable = "sse4.1")]
unsafe fn dequantize_with_matrix_hbd_sse4(
  coeffs: *const i32, rcoeffs: *mut i32, weights: *const u8, quants: [i32; 2],
  log_tx_scale: usize, limit: i32, n: usize,
) {
  let shift = _mm_cvtsi32_si128(log_tx_scale as i32);
  let low24 = _mm_set1_epi32(0xff_ffff);
  let (low, high) = (_mm_set1_epi32(-limit), _mm_set1_epi32(limit - 1));
  let ac = _mm_set1_epi32(quants[1]);
  let mut quant = _mm_insert_epi32::<0>(ac, quants[0]);
  for i in (0..n).step_by(4) {
    let c = _mm_loadu_si128(coeffs.add(i) as *const __m128i);
    let step = matrix_steps_wide_sse4(weights.add(i), quant);
    let value = _mm_mullo_epi32(_mm_abs_epi32(c), step);
    let value = _mm_srl_epi32(_mm_and_si128(value, low24), shift);
    let sign = _mm_srai_epi32::<31>(c);
    let value = _mm_sub_epi32(_mm_xor_si128(value, sign), sign);
    let value = _mm_max_epi32(_mm_min_epi32(value, high), low);
    _mm_storeu_si128(rcoeffs.add(i) as *mut __m128i, value);
    quant = ac;
  }
}

/// `dequantize_with_matrix_hbd_sse4`, on eight lanes.
///
/// # Safety
///
/// The pointers are to `n` elements each, `n` is a multiple of eight, and the
/// CPU has AVX2.
#[target_feature(enable = "avx2")]
unsafe fn dequantize_with_matrix_hbd_avx2(
  coeffs: *const i32, rcoeffs: *mut i32, weights: *const u8, quants: [i32; 2],
  log_tx_scale: usize, limit: i32, n: usize,
) {
  let shift = _mm_cvtsi32_si128(log_tx_scale as i32);
  let low24 = _mm256_set1_epi32(0xff_ffff);
  let (low, high) = (_mm256_set1_epi32(-limit), _mm256_set1_epi32(limit - 1));
  let ac = _mm256_set1_epi32(quants[1]);
  let mut quant = _mm256_insert_epi32::<0>(ac, quants[0]);
  for i in (0..n).step_by(8) {
    let c = _mm256_loadu_si256(coeffs.add(i) as *const __m256i);
    let step = matrix_steps_wide_avx2(weights.add(i), quant);
    let value = _mm256_mullo_epi32(_mm256_abs_epi32(c), step);
    let value = _mm256_srl_epi32(_mm256_and_si256(value, low24), shift);
    let sign = _mm256_srai_epi32::<31>(c);
    let value = _mm256_sub_epi32(_mm256_xor_si256(value, sign), sign);
    let value = _mm256_max_epi32(_mm256_min_epi32(value, high), low);
    _mm256_storeu_si256(rcoeffs.add(i) as *mut __m256i, value);
    quant = ac;
  }
}

/// The sums of the squared errors of every eighth coefficient, each error
/// weighted by 32 over its entry of the matrix.
///
/// Each lane does the operations of the scalar code in its order, without a
/// fused multiply and add, so the sums are the same to the last bit.
pub(crate) fn coeff_error_lanes<T: Coefficient>(
  coeffs: &[T], rcoeffs: Option<&[T]>, matrix: Option<&[u8]>,
  cpu: CpuFeatureLevel,
) -> [f32; 8] {
  assert!(cpu >= QUANTIZE_AC_LEVEL);
  let n = coeffs.len() & !7;
  assert!(rcoeffs.is_none_or(|r| r.len() >= n));
  assert!(matrix.is_none_or(|m| m.len() >= n));
  let c = coeffs.as_ptr();
  let r = rcoeffs.map(|r| r.as_ptr());
  let m = matrix.map(|m| m.as_ptr());
  // SAFETY: every load lies in the first `n` elements of slices checked above
  // to hold them, `T` is the type its pixel type names, and the CPU has the
  // features of the level each kernel is run at.
  unsafe {
    match <T::Pixel as Pixel>::type_enum() {
      PixelType::U8 => {
        let (c, r) = (c as *const i16, r.map(|r| r as *const i16));
        if cpu >= CpuFeatureLevel::AVX2 {
          coeff_error_lanes_avx2(c, r, m, n)
        } else {
          coeff_error_lanes_sse4(c, r, m, n)
        }
      }
      PixelType::U16 => {
        let (c, r) = (c as *const i32, r.map(|r| r as *const i32));
        if cpu >= CpuFeatureLevel::AVX2 {
          coeff_error_lanes_avx2(c, r, m, n)
        } else {
          coeff_error_lanes_sse4(c, r, m, n)
        }
      }
    }
  }
}

/// # Safety
///
/// The pointers are to `n` elements each, `n` is a multiple of eight, and the
/// CPU has SSE4.1.
#[target_feature(enable = "sse4.1")]
unsafe fn coeff_error_lanes_sse4<C: Lanes>(
  coeffs: *const C, rcoeffs: Option<*const C>, matrix: Option<*const u8>,
  n: usize,
) -> [f32; 8] {
  let unit = _mm_set1_ps(32.);
  let mut sums = [_mm_setzero_ps(); 2];
  for i in (0..n).step_by(8) {
    let (mut c0, mut c1) = C::load_sse4(coeffs.add(i));
    if let Some(r) = rcoeffs {
      let (r0, r1) = C::load_sse4(r.add(i));
      c0 = _mm_sub_epi32(c0, r0);
      c1 = _mm_sub_epi32(c1, r1);
    }
    let mut errors = [_mm_cvtepi32_ps(c0), _mm_cvtepi32_ps(c1)];
    if let Some(m) = matrix {
      let m = _mm_loadl_epi64(m.add(i) as *const __m128i);
      let steps =
        [_mm_cvtepu8_epi32(m), _mm_cvtepu8_epi32(_mm_srli_si128::<4>(m))];
      for (e, step) in errors.iter_mut().zip(steps) {
        *e = _mm_div_ps(_mm_mul_ps(*e, unit), _mm_cvtepi32_ps(step));
      }
    }
    for (sum, e) in sums.iter_mut().zip(errors) {
      *sum = _mm_add_ps(*sum, _mm_mul_ps(e, e));
    }
  }
  let mut out = [0.; 8];
  _mm_storeu_ps(out.as_mut_ptr(), sums[0]);
  _mm_storeu_ps(out.as_mut_ptr().add(4), sums[1]);
  out
}

/// `coeff_error_lanes_sse4`, on eight lanes.
///
/// # Safety
///
/// The pointers are to `n` elements each, `n` is a multiple of eight, and the
/// CPU has AVX2.
#[target_feature(enable = "avx2")]
unsafe fn coeff_error_lanes_avx2<C: Lanes>(
  coeffs: *const C, rcoeffs: Option<*const C>, matrix: Option<*const u8>,
  n: usize,
) -> [f32; 8] {
  let unit = _mm256_set1_ps(32.);
  let mut sum = _mm256_setzero_ps();
  for i in (0..n).step_by(8) {
    let mut c = C::load_avx2(coeffs.add(i));
    if let Some(r) = rcoeffs {
      c = _mm256_sub_epi32(c, C::load_avx2(r.add(i)));
    }
    let mut e = _mm256_cvtepi32_ps(c);
    if let Some(m) = matrix {
      let m = _mm_loadl_epi64(m.add(i) as *const __m128i);
      let step = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(m));
      e = _mm256_div_ps(_mm256_mul_ps(e, unit), step);
    }
    sum = _mm256_add_ps(sum, _mm256_mul_ps(e, e));
  }
  let mut out = [0.; 8];
  _mm256_storeu_ps(out.as_mut_ptr(), sum);
  out
}
