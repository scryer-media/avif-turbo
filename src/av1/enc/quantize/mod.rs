// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

#![allow(non_upper_case_globals)]

mod error;
mod levels;
mod matrices;
mod tables;

cfg_if::cfg_if! {
  if #[cfg(nasm_x86_64)] {
    pub use crate::av1::enc::asm::x86::quantize::*;
  } else if #[cfg(asm_neon)] {
    pub use crate::av1::enc::asm::aarch64::quantize::*;
  } else if #[cfg(wasm_simd128)] {
    pub use crate::av1::enc::asm::wasm32::quantize::*;
  } else {
    pub use self::rust::*;
  }
}

pub(crate) use error::coeff_error;
pub(crate) use levels::{quant_matrix_levels, QM_LEVEL_FLAT};
pub(crate) use matrices::quant_matrix;
pub use tables::*;

use crate::av1::enc::cpu_features::CpuFeatureLevel;
use crate::av1::enc::scan_order::av1_scan_orders;
use crate::av1::enc::transform::{TxSize, TxType};
use crate::av1::enc::util::*;
use std::mem::{self, MaybeUninit};
use std::num::{NonZeroU16, NonZeroU32, NonZeroU64};

pub fn get_log_tx_scale(tx_size: TxSize) -> usize {
  let num_pixels = tx_size.area();

  Into::<usize>::into(num_pixels > 256)
    + Into::<usize>::into(num_pixels > 1024)
}

pub fn dc_q(qindex: u8, delta_q: i8, bit_depth: usize) -> NonZeroU16 {
  let dc_q: [&[NonZeroU16; 256]; 3] =
    [&dc_qlookup_Q3, &dc_qlookup_10_Q3, &dc_qlookup_12_Q3];
  let bd = ((bit_depth ^ 8) >> 1).min(2);
  dc_q[bd][((qindex as isize + delta_q as isize).max(0) as usize).min(255)]
}

pub fn ac_q(qindex: u8, delta_q: i8, bit_depth: usize) -> NonZeroU16 {
  let ac_q: [&[NonZeroU16; 256]; 3] =
    [&ac_qlookup_Q3, &ac_qlookup_10_Q3, &ac_qlookup_12_Q3];
  let bd = ((bit_depth ^ 8) >> 1).min(2);
  ac_q[bd][((qindex as isize + delta_q as isize).max(0) as usize).min(255)]
}

// TODO: Handle lossless properly.
fn select_qi(quantizer: i64, qlookup: &[NonZeroU16; QINDEX_RANGE]) -> u8 {
  if quantizer < qlookup[MINQ].get() as i64 {
    MINQ as u8
  } else if quantizer >= qlookup[MAXQ].get() as i64 {
    MAXQ as u8
  } else {
    match qlookup
      .binary_search(&NonZeroU16::new(quantizer as u16).expect("Not zero"))
    {
      Ok(qi) => qi as u8,
      Err(qi) => {
        debug_assert!(qi > MINQ);
        debug_assert!(qi <= MAXQ);
        // Pick the closest quantizer in the log domain.
        let qthresh =
          (qlookup[qi - 1].get() as i32) * (qlookup[qi].get() as i32);
        let q2_i32 = (quantizer as i32) * (quantizer as i32);
        if q2_i32 < qthresh {
          (qi - 1) as u8
        } else {
          qi as u8
        }
      }
    }
  }
}

pub fn select_dc_qi(quantizer: i64, bit_depth: usize) -> u8 {
  let qlookup = match bit_depth {
    8 => &dc_qlookup_Q3,
    10 => &dc_qlookup_10_Q3,
    12 => &dc_qlookup_12_Q3,
    _ => unimplemented!(),
  };
  select_qi(quantizer, qlookup)
}

pub fn select_ac_qi(quantizer: i64, bit_depth: usize) -> u8 {
  let qlookup = match bit_depth {
    8 => &ac_qlookup_Q3,
    10 => &ac_qlookup_10_Q3,
    12 => &ac_qlookup_12_Q3,
    _ => unimplemented!(),
  };
  select_qi(quantizer, qlookup)
}

/// The step of a coefficient under a matrix weight, where 32 is no change.
const fn matrix_step(quant: NonZeroU16, weight: u8) -> u32 {
  (quant.get() as u32 * weight as u32 + 16) >> 5
}

// Rounding biases, as 256ths of a coefficient's step. See
// `QuantizationContext::update`.
const DC_BIAS: u32 = 109;
pub(crate) const AC_BIAS_SMALL: u32 = 98;
pub(crate) const AC_BIAS_LARGE: u32 = 109;
pub(crate) const AC_BIAS_EOB: u32 = 88;

#[derive(Debug, Clone, Copy)]
pub struct QuantizationContext {
  /// The quantizer index, bit depth and DC and AC offsets of the fields
  /// below, which do not depend on the transform size.
  steps: Option<(u8, usize, i8, i8)>,
  log_tx_scale: usize,
  dc_quant: NonZeroU16,
  dc_offset: u32,
  dc_mul_add: (u32, u32, u32),

  ac_quant: NonZeroU16,
  ac_offset_eob: u32,
  ac_offset0: u32,
  ac_offset1: u32,
  ac_mul_add: (u32, u32, u32),
}

impl Default for QuantizationContext {
  fn default() -> Self {
    QuantizationContext {
      steps: None,
      dc_quant: NonZeroU16::new(1).expect("Not zero"),
      ac_quant: NonZeroU16::new(1).expect("Not zero"),
      log_tx_scale: Default::default(),
      dc_offset: Default::default(),
      dc_mul_add: Default::default(),
      ac_offset_eob: Default::default(),
      ac_offset0: Default::default(),
      ac_offset1: Default::default(),
      ac_mul_add: Default::default(),
    }
  }
}

fn divu_gen(d: NonZeroU32) -> (u32, u32, u32) {
  let nbits = (mem::size_of_val(&d) as u64) * 8;
  let m = nbits - d.leading_zeros() as u64 - 1;
  if d.is_power_of_two() {
    (0xFFFF_FFFF, 0xFFFF_FFFF, m as u32)
  } else {
    let d = NonZeroU64::from(d);
    let t = (1u64 << (m + nbits)) / d;

    let d = d.get();
    let r = (t * d + d) & ((1 << nbits) - 1);
    if r <= 1u64 << m {
      (t as u32 + 1, 0u32, m as u32)
    } else {
      (t as u32, t as u32, m as u32)
    }
  }
}

#[inline]
const fn divu_pair(x: u32, d: (u32, u32, u32)) -> u32 {
  let x = x as u64;
  let (a, b, shift) = d;
  let shift = shift as u64;
  let a = a as u64;
  let b = b as u64;

  (((a * x + b) >> 32) >> shift) as u32
}

#[inline]
const fn copysign(value: u32, signed: i32) -> i32 {
  if signed < 0 {
    -(value as i32)
  } else {
    value as i32
  }
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::av1::enc::transform::TxSize::*;
  use rand::{Rng, SeedableRng};
  use rand_chacha::ChaChaRng;

  #[test]
  fn test_divu_pair() {
    for d in 1..1024 {
      for x in 0..1000 {
        let ab = divu_gen(NonZeroU32::new(d).unwrap());
        assert_eq!(x / d, divu_pair(x, ab));
      }
    }
  }
  #[test]
  fn gen_divu_table() {
    let b: Vec<(u32, u32, u32)> =
      dc_qlookup_Q3.iter().map(|&v| divu_gen(v.into())).collect();

    println!("{:?}", b);
  }
  const TX_SIZES_AND_SCALES: [(TxSize, usize); TxSize::TX_SIZES_ALL] = [
    (TX_4X4, 0),
    (TX_8X8, 0),
    (TX_16X16, 0),
    (TX_32X32, 1),
    (TX_64X64, 2),
    (TX_4X8, 0),
    (TX_8X4, 0),
    (TX_8X16, 0),
    (TX_16X8, 0),
    (TX_16X32, 1),
    (TX_32X16, 1),
    (TX_32X64, 2),
    (TX_64X32, 2),
    (TX_4X16, 0),
    (TX_16X4, 0),
    (TX_8X32, 0),
    (TX_32X8, 0),
    (TX_16X64, 1),
    (TX_64X16, 1),
  ];

  #[test]
  fn test_tx_log_scale() {
    for (tx_size, scale) in TX_SIZES_AND_SCALES {
      assert_eq!(scale, get_log_tx_scale(tx_size));
    }
  }

  #[test]
  fn quantize_matrix_round_trip() {
    let mut rng = ChaChaRng::from_seed([7; 32]);
    for (tx_size, log_scale) in TX_SIZES_AND_SCALES {
      let len = tx_size.width().min(32) * tx_size.height().min(32);
      let coeffs: Vec<i32> =
        (0..tx_size.area()).map(|_| rng.random_range(-2048..=2048)).collect();
      for (level, qindex, depth) in [(0, 32, 8), (7, 120, 10), (14, 200, 12)] {
        for chroma in [false, true] {
          let matrix = quant_matrix(level, chroma, tx_size).unwrap();
          let mut qc = QuantizationContext::default();
          qc.update(qindex, tx_size, depth, -7, 3);
          let mut qcoeffs = vec![0; len];
          qc.quantize_with_matrix(
            &coeffs,
            &mut qcoeffs,
            tx_size,
            TxType::DCT_DCT,
            matrix,
            CpuFeatureLevel::default(),
          );
          let mut recon = vec![MaybeUninit::new(i32::MAX); len];
          dequantize_with_matrix(
            qindex,
            &qcoeffs,
            &mut recon,
            tx_size,
            depth,
            -7,
            3,
            matrix,
            CpuFeatureLevel::default(),
          );
          for i in 0..len {
            let base = if i == 0 {
              dc_q(qindex, -7, depth)
            } else {
              ac_q(qindex, 3, depth)
            };
            let step =
              (i32::from(base.get()) * i32::from(matrix[i]) + 16) / 32;
            let scale = 1 << log_scale;
            // SAFETY: Each element was initialized before reconstruction.
            let actual = unsafe { recon[i].assume_init() };
            assert_eq!(actual, qcoeffs[i] * step / scale);
            assert!(
              (coeffs[i] - actual).abs() <= (step + scale - 1) / scale,
              "{tx_size:?} level {level} chroma {chroma} coefficient {i}"
            );
          }
        }
      }
    }
  }

  #[test]
  fn quantize_matrix_clips_extreme_residuals() {
    fn check<T: Coefficient>(depth: usize, qindex: u8, level: u8, token: i32) {
      let tx_size = TX_16X16;
      let tx_type = TxType::DCT_DCT;
      let matrix = quant_matrix(level, false, tx_size).unwrap();
      let mut qc = QuantizationContext::default();
      qc.update(qindex, tx_size, depth, 0, 0);
      let limit = 1 << (depth + 7);
      for sign in [-1, 1] {
        let residual = (sign * ((1 << depth) - 1)) as i16;
        let mut coeffs = [MaybeUninit::<T>::uninit(); 256];
        crate::av1::enc::transform::forward::rust::forward_transform(
          &[residual; 256],
          &mut coeffs,
          16,
          tx_size,
          tx_type,
          depth,
          CpuFeatureLevel::RUST,
        );
        // SAFETY: The forward transform wrote all 256 coefficients.
        let coeffs = unsafe { slice_assume_init_mut(&mut coeffs) };
        assert_eq!(i32::cast_from(coeffs[0]), i32::from(residual) * 128);
        let mut quantized = [T::cast_from(0); 256];
        let eob = qc.quantize_with_matrix(
          coeffs,
          &mut quantized,
          tx_size,
          tx_type,
          matrix,
          CpuFeatureLevel::default(),
        );
        assert_eq!(eob, 1);
        assert_eq!(i32::cast_from(quantized[0]), sign * token);
        let mut recon = [MaybeUninit::new(T::cast_from(0)); 256];
        dequantize_with_matrix(
          qindex,
          &quantized,
          &mut recon,
          tx_size,
          depth,
          0,
          0,
          matrix,
          CpuFeatureLevel::default(),
        );
        // SAFETY: The buffer was initialized before reconstruction.
        let dc = i32::cast_from(unsafe { recon[0].assume_init() });
        assert_eq!(dc, if sign < 0 { -limit } else { limit - 1 });
      }
    }

    check::<i16>(8, 202, 13, 82);
    check::<i32>(10, 125, 10, 246);
    check::<i32>(12, 36, 7, 1118);
  }

  #[test]
  fn dequantize_matrix_masks_before_transform_scale() {
    let matrix = quant_matrix(13, false, TX_32X32).unwrap();
    let mut coeffs = [0i32; 1024];
    coeffs[1] = 1695;
    coeffs[2] = -1695;
    let mut recon = [MaybeUninit::new(0); 1024];
    dequantize_with_matrix(
      200,
      &coeffs,
      &mut recon,
      TX_32X32,
      12,
      0,
      0,
      matrix,
      CpuFeatureLevel::default(),
    );
    // 1695 * 9901 = 2^24 + 4979. The transform shifts the magnitude by one.
    // SAFETY: The buffer was initialized before reconstruction.
    let recon = unsafe { slice_assume_init_mut(&mut recon) };
    assert_eq!(&recon[1..3], &[2489, -2489]);
  }

  #[test]
  fn quantize_matrix_dead_zone() {
    let tx_size = TX_4X4;
    let tx_type = TxType::ADST_DCT;
    let scan = av1_scan_orders[tx_size as usize][tx_type as usize].scan;
    let last = usize::from(scan[15]);
    let mut matrix = [32; 16];
    matrix[0] = 64;
    matrix[last] = 96;
    let mut qc = QuantizationContext::default();
    qc.update(100, tx_size, 8, 1, -1);
    let dc_step = 2 * dc_q(100, 1, 8).get() as i16;
    let ac_step = 3 * i32::from(ac_q(100, -1, 8).get());
    let threshold = (ac_step - ac_step * 88 / 256) as i16;
    for (ac, expected_eob) in [(threshold - 1, 1), (threshold, 16)] {
      let mut coeffs = [0; 16];
      coeffs[0] = -dc_step;
      coeffs[last] = -ac;
      let mut quantized = [0; 16];
      let eob = qc.quantize_with_matrix(
        &coeffs,
        &mut quantized,
        tx_size,
        tx_type,
        &matrix,
        CpuFeatureLevel::default(),
      );
      assert_eq!(eob, expected_eob);
      assert_eq!(quantized[0], -1);
      assert_eq!(quantized[last], if eob == 16 { -1 } else { 0 });
    }
  }

  #[test]
  fn quantize_matrix_matches_libaom_tables() {
    fn fnv(values: &[i32]) -> u64 {
      let mut hash = 0xcbf2_9ce4_8422_2325_u64;
      for byte in values.iter().flat_map(|v| v.to_le_bytes()) {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
      }
      hash
    }

    // Inputs are a fixed LCG stream. Expected values come from a C program
    // built on libaom's matrix, quantizer and scan tables and its decoder
    // dequantization (get_dqv, 24-bit mask, shift, clamp); its forward
    // rounding is this encoder's biased rule on the weighted step.
    // ((tx, level, chroma), (qindex, depth, dc_delta, ac_delta), seed,
    //  eob, quantized hash, reconstructed hash, [q[0], r[0], r[1]])
    let cases = [
      (
        (TX_4X4, 6, false),
        (40, 8, 0, 0),
        1,
        15,
        0x9e5d_7b1e_a9bd_379f_u64,
        0x33ed_1ede_31e6_b101_u64,
        [-42, -1722, -768],
      ),
      (
        (TX_8X16, 11, true),
        (100, 10, -4, 3),
        3,
        125,
        0x9769_f9d1_07ed_c721,
        0xb058_830a_fad8_098d,
        [41, 14063, -7667],
      ),
      (
        (TX_16X64, 13, true),
        (180, 10, 2, -5),
        5,
        502,
        0x63b8_79f6_7eda_6db2,
        0x9122_46fc_3dc9_2411,
        [0, 0, 12424],
      ),
    ];
    for (matrix, quantizer, seed, eob_expected, qhash, rhash, first) in cases {
      let (tx_size, level, chroma) = matrix;
      let (qindex, depth, dc_delta, ac_delta) = quantizer;
      let len = tx_size.width().min(32) * tx_size.height().min(32);
      let mut state: u64 = seed;
      let mut coeffs = vec![0i32; tx_size.area()];
      for (i, c) in coeffs.iter_mut().take(len).enumerate() {
        state = state
          .wrapping_mul(6_364_136_223_846_793_005)
          .wrapping_add(1_442_695_040_888_963_407);
        let amp = (4095 >> (6 * i / len)) << (depth - 8);
        *c = ((state >> 33) as u32 % (2 * amp + 1) as u32) as i32 - amp;
      }
      let matrix = quant_matrix(level, chroma, tx_size).unwrap();
      let mut qc = QuantizationContext::default();
      qc.update(qindex, tx_size, depth, dc_delta, ac_delta);
      let mut quantized = vec![0i32; len];
      let eob = qc.quantize_with_matrix(
        &coeffs,
        &mut quantized,
        tx_size,
        TxType::DCT_DCT,
        matrix,
        CpuFeatureLevel::default(),
      );
      let mut recon = vec![MaybeUninit::new(0i32); len];
      dequantize_with_matrix(
        qindex,
        &quantized,
        &mut recon,
        tx_size,
        depth,
        dc_delta,
        ac_delta,
        matrix,
        CpuFeatureLevel::default(),
      );
      // SAFETY: The buffer was initialized before reconstruction.
      let recon = unsafe { slice_assume_init_mut(&mut recon) };
      assert_eq!(eob, eob_expected, "{tx_size:?}");
      assert_eq!([quantized[0], recon[0], recon[1]], first, "{tx_size:?}");
      assert_eq!(fnv(&quantized), qhash, "{tx_size:?}");
      assert_eq!(fnv(recon), rhash, "{tx_size:?}");
    }
  }

  #[test]
  fn quantize_flat_matrix_matches_scalar() {
    let mut rng = ChaChaRng::from_seed([9; 32]);
    for (tx_size, _) in TX_SIZES_AND_SCALES {
      let scan =
        av1_scan_orders[tx_size as usize][TxType::DCT_DCT as usize].scan;
      let mut coeffs = vec![0i32; tx_size.area()];
      // Leave a trailing run of small values to exercise the EOB dead zone.
      for (i, &pos) in scan.iter().enumerate() {
        let limit = if i < scan.len() / 2 { 512 } else { 16 };
        coeffs[usize::from(pos)] = rng.random_range(-limit..=limit);
      }
      let flat = vec![32u8; scan.len()];
      let mut qc = QuantizationContext::default();
      qc.update(97, tx_size, 8, -3, 2);
      let mut reference = vec![0; scan.len()];
      let expected_eob = qc.quantize(
        &coeffs,
        &mut reference,
        tx_size,
        TxType::DCT_DCT,
        CpuFeatureLevel::RUST,
      );
      let mut expected = vec![MaybeUninit::new(i32::MAX); scan.len()];
      rust::dequantize(
        97,
        &reference,
        expected_eob,
        &mut expected,
        tx_size,
        8,
        -3,
        2,
        CpuFeatureLevel::RUST,
      );
      let mut quantized = vec![0; scan.len()];
      let eob = qc.quantize_with_matrix(
        &coeffs,
        &mut quantized,
        tx_size,
        TxType::DCT_DCT,
        &flat,
        CpuFeatureLevel::default(),
      );
      assert_eq!(eob, expected_eob);
      assert_eq!(quantized, reference);
      let mut actual = vec![MaybeUninit::new(i32::MIN); scan.len()];
      dequantize_with_matrix(
        97,
        &quantized,
        &mut actual,
        tx_size,
        8,
        -3,
        2,
        &flat,
        CpuFeatureLevel::default(),
      );
      // SAFETY: Both buffers were initialized before reconstruction.
      unsafe {
        assert_eq!(
          slice_assume_init_mut(&mut actual),
          slice_assume_init_mut(&mut expected)
        );
      }
    }
  }
}

#[cfg(all(test, any(asm_neon, nasm_x86_64, wasm_simd128)))]
mod kernel_test {
  use super::*;
  use rand::{Rng, SeedableRng};
  use rand_chacha::ChaChaRng;

  const SIZES: [TxSize; 8] = [
    TxSize::TX_4X4,
    TxSize::TX_8X4,
    TxSize::TX_8X8,
    TxSize::TX_16X16,
    TxSize::TX_16X32,
    TxSize::TX_32X32,
    TxSize::TX_16X64,
    TxSize::TX_64X64,
  ];

  /// The levels above plain Rust that this machine runs.
  fn levels() -> &'static [CpuFeatureLevel] {
    &CpuFeatureLevel::all()[1..=CpuFeatureLevel::default().as_index()]
  }

  /// Blocks whose coefficients sit on and around every rounding boundary of
  /// the levels zero to three, among zeros and large values.
  fn quantize_matches<T: Coefficient>(bit_depth: usize, max: i32) {
    let mut rng = ChaChaRng::seed_from_u64(bit_depth as u64);
    let mut raised = 0;
    for tx_size in SIZES {
      let types: &[TxType] = if tx_size.sqr_up() > TxSize::TX_16X16 {
        &[TxType::DCT_DCT]
      } else {
        &[TxType::DCT_DCT, TxType::V_DCT, TxType::H_DCT]
      };
      let coded =
        crate::av1::enc::context::av1_get_coded_tx_size(tx_size).area();
      for qindex in [1, 2, 9, 40, 81, 121, 153, 200, 255] {
        let mut qc = QuantizationContext::default();
        qc.update(qindex, tx_size, bit_depth, 0, 0);
        let q = qc.ac_quant.get() as i32;
        let near = [
          q - qc.ac_offset_eob as i32,
          q - qc.ac_offset0 as i32,
          q - qc.ac_offset1 as i32,
          q,
          2 * q - qc.ac_offset0 as i32,
          2 * q - qc.ac_offset1 as i32,
          2 * q,
          3 * q - qc.ac_offset1 as i32,
          3 * q,
        ];
        for round in 0..24 {
          let zeros = [2, 5, 9][round % 3];
          let coeffs: Vec<T> = (0..tx_size.area())
            .map(|_| {
              let v = match rng.random_range(0..10) {
                k if k < zeros => 0,
                9 => rng.random_range(0..=max),
                _ => {
                  (near[rng.random_range(0..near.len())] >> qc.log_tx_scale)
                    + rng.random_range(-1..=1)
                }
              };
              let v = v.clamp(0, max);
              T::cast_from(if rng.random() { -v } else { v })
            })
            .collect();
          for &tx_type in types {
            let run = |cpu| {
              let mut levels = vec![T::cast_from(0); coded];
              let eob =
                qc.quantize(&coeffs, &mut levels, tx_size, tx_type, cpu);
              (eob, levels)
            };
            let want = run(CpuFeatureLevel::RUST);
            for &cpu in levels() {
              let got = run(cpu);
              assert_eq!(
                got, want,
                "{cpu:?} {tx_size:?} {tx_type:?} q{qindex}"
              );
            }
            // Levels the truncated quotient and the smaller bias leave at one.
            raised += coeffs[..coded]
              .iter()
              .zip(&want.1)
              .skip(1)
              .filter(|&(&c, &level)| {
                let abs = i32::cast_from(c).abs() << qc.log_tx_scale;
                i32::cast_from(level).abs() == 2
                  && abs + (qc.ac_offset0 as i32) < 2 * q
              })
              .count();
          }
        }
      }
    }
    assert!(raised > 0, "no level depended on the levels before it");
  }

  /// Every magnitude under every quantizer of an 8-bit picture.
  #[test]
  fn quantize_kernel_matches_scalar_everywhere() {
    for (tx_size, step) in
      [(TxSize::TX_16X16, 7), (TxSize::TX_32X32, 11), (TxSize::TX_64X64, 13)]
    {
      let coded =
        crate::av1::enc::context::av1_get_coded_tx_size(tx_size).area();
      for qindex in (0..=255).step_by(5) {
        let mut qc = QuantizationContext::default();
        qc.update(qindex, tx_size, 8, 0, 0);
        for start in (0..=1 << 15).step_by(coded * step) {
          let coeffs: Vec<i16> = (0..tx_size.area() as i32)
            .map(|i| (-(start as i32) - i).max(-(1 << 15)) as i16)
            .collect();
          let run = |cpu| {
            let mut levels = vec![0i16; coded];
            let eob =
              qc.quantize(&coeffs, &mut levels, tx_size, TxType::DCT_DCT, cpu);
            (eob, levels)
          };
          let want = run(CpuFeatureLevel::RUST);
          for &cpu in levels() {
            assert_eq!(
              run(cpu),
              want,
              "{cpu:?} {tx_size:?} q{qindex} {start}"
            );
          }
        }
      }
    }
  }

  /// Blocks of ones and twos only, where long runs of ones make a level hang
  /// on one far before it, and where many or few levels hang.
  #[test]
  fn quantize_kernel_settles_runs_of_ones() {
    let mut rng = ChaChaRng::seed_from_u64(11);
    let tx_size = TxSize::TX_16X16;
    let mut qc = QuantizationContext::default();
    qc.update(120, tx_size, 8, 0, 0);
    let q = qc.ac_quant.get() as i16;
    let hanging = 2 * q - qc.ac_offset1 as i16;
    for round in 0..400 {
      let coeffs: Vec<i16> = (0..256)
        .map(|_| {
          let v = match rng.random_range(0..200) {
            0 => 0,
            1 => 3 * q,
            k if k < 2 + round / 4 => hanging,
            _ => q,
          };
          if rng.random() {
            -v
          } else {
            v
          }
        })
        .collect();
      let run = |cpu| {
        let mut levels = vec![0i16; 256];
        let eob =
          qc.quantize(&coeffs, &mut levels, tx_size, TxType::DCT_DCT, cpu);
        (eob, levels)
      };
      let want = run(CpuFeatureLevel::RUST);
      for &cpu in levels() {
        assert_eq!(run(cpu), want, "{cpu:?} round {round}");
      }
    }
  }

  #[test]
  fn quantize_kernel_matches_scalar() {
    quantize_matches::<i16>(8, i16::MAX as i32);
    quantize_matches::<i32>(8, 1 << 18);
    quantize_matches::<i32>(10, 1 << 20);
    quantize_matches::<i32>(12, 1 << 22);
  }

  /// Levels up to `max` once scaled, in blocks of the coded size and in
  /// lengths no vector divides.
  fn dequantize_matches<T: Coefficient>(bit_depth: usize, max: i32) {
    let mut rng = ChaChaRng::seed_from_u64(bit_depth as u64);
    for tx_size in SIZES {
      let coded =
        crate::av1::enc::context::av1_get_coded_tx_size(tx_size).area();
      for len in [coded, coded + 8, coded - 1, 5] {
        for qindex in [1, 81, 153, 255] {
          let quant = |i| {
            let q = if i == 0 { dc_q } else { ac_q };
            i32::from(q(qindex, 0, bit_depth).get())
          };
          let coeffs: Vec<T> = (0..len)
            .map(|i| {
              let level = match rng.random_range(0..8) {
                0 => max,
                1..=3 => rng.random_range(0..=16.min(max)),
                _ => rng.random_range(0..=max),
              } / quant(i);
              T::cast_from(if rng.random() { -level } else { level })
            })
            .collect();
          let run = |cpu| {
            let mut out = vec![MaybeUninit::new(T::cast_from(0)); len];
            dequantize(
              qindex, &coeffs, len as u16, &mut out, tx_size, bit_depth, 0, 0,
              cpu,
            );
            // SAFETY: every element was initialized above.
            unsafe { slice_assume_init_mut(&mut out) }.to_vec()
          };
          let want = run(CpuFeatureLevel::RUST);
          for &cpu in levels() {
            assert_eq!(run(cpu), want, "{cpu:?} {tx_size:?} {len} q{qindex}");
          }
        }
      }
    }
  }

  #[test]
  fn dequantize_kernel_matches_scalar() {
    dequantize_matches::<i16>(8, i16::MAX.into());
    dequantize_matches::<i32>(8, 1 << 28);
    dequantize_matches::<i32>(10, 1 << 28);
    dequantize_matches::<i32>(12, 1 << 28);
  }

  /// The weights of a matrix, as it is or spread over most values a table may
  /// hold.
  fn weights(level: u8, tx_size: TxSize, rng: &mut ChaChaRng) -> Vec<u8> {
    let table = quant_matrix(level, level % 2 == 1, tx_size).unwrap();
    if level < 10 {
      table.to_vec()
    } else {
      table.iter().map(|_| rng.random_range(16..=255)).collect()
    }
  }

  /// Blocks whose coefficients sit on and around every rounding boundary of
  /// the levels zero to three under the weighted step of their position,
  /// among zeros and large values, quantized and dequantized.
  fn matrix_matches<T: Coefficient>(bit_depth: usize, max: i32) {
    let mut rng = ChaChaRng::seed_from_u64(0x700 + bit_depth as u64);
    let mut raised = 0;
    for tx_size in SIZES {
      let types: &[TxType] = if tx_size.sqr_up() > TxSize::TX_16X16 {
        &[TxType::DCT_DCT]
      } else {
        &[TxType::DCT_DCT, TxType::ADST_DCT]
      };
      let coded =
        crate::av1::enc::context::av1_get_coded_tx_size(tx_size).area();
      for qindex in [0, 1, 9, 40, 81, 121, 153, 200, 255] {
        for level in [0, 5, 8, 9, 13] {
          let matrix = weights(level, tx_size, &mut rng);
          let mut qc = QuantizationContext::default();
          qc.update(qindex, tx_size, bit_depth, -3, 2);
          let step = |i: usize| matrix_step(qc.ac_quant, matrix[i % coded]);
          for round in 0..9 {
            let zeros = [2, 5, 9][round % 3];
            let coeffs: Vec<T> = (0..tx_size.area())
              .map(|i| {
                let step = step(i);
                let below = |bias| step - step * bias / 256;
                let near = [
                  below(AC_BIAS_EOB),
                  below(AC_BIAS_SMALL),
                  below(AC_BIAS_LARGE),
                  step,
                  step + below(AC_BIAS_SMALL),
                  step + below(AC_BIAS_LARGE),
                  2 * step,
                  2 * step + below(AC_BIAS_LARGE),
                  3 * step,
                ];
                let v = match rng.random_range(0..10) {
                  k if k < zeros => 0,
                  9 => rng.random_range(0..=max),
                  _ => {
                    let near = near[rng.random_range(0..near.len())] as i32;
                    (near >> qc.log_tx_scale) + rng.random_range(-1..=1)
                  }
                };
                let v = v.clamp(0, max);
                T::cast_from(if rng.random() { -v } else { v })
              })
              .collect();
            for &tx_type in types {
              let run = |cpu| {
                let mut levels = vec![T::cast_from(0); coded];
                let eob = qc.quantize_with_matrix(
                  &coeffs,
                  &mut levels,
                  tx_size,
                  tx_type,
                  &matrix,
                  cpu,
                );
                let mut out = vec![MaybeUninit::new(T::cast_from(0)); coded];
                dequantize_with_matrix(
                  qindex, &levels, &mut out, tx_size, bit_depth, -3, 2,
                  &matrix, cpu,
                );
                // SAFETY: every element was initialized above.
                let out = unsafe { slice_assume_init_mut(&mut out) }.to_vec();
                (eob, levels, out)
              };
              let want = run(CpuFeatureLevel::RUST);
              for &cpu in levels() {
                assert_eq!(
                  run(cpu),
                  want,
                  "{cpu:?} {tx_size:?} {tx_type:?} q{qindex} level {level}"
                );
              }
              raised += (1..coded)
                .filter(|&i| {
                  let abs = i32::cast_from(coeffs[i]).unsigned_abs();
                  let step = step(i);
                  i32::cast_from(want.1[i]).abs() == 2
                    && (abs << qc.log_tx_scale) + step * AC_BIAS_SMALL / 256
                      < 2 * step
                })
                .count();
            }
          }
        }
      }
    }
    assert!(raised > 0, "no level depended on the levels before it");
  }

  fn round_matches<T: Coefficient>(bit_depth: usize, max: i32) {
    let mut rng = ChaChaRng::seed_from_u64(0xb00 + bit_depth as u64);
    for tx_size in SIZES {
      let n = crate::av1::enc::context::av1_get_coded_tx_size(tx_size).area();
      for (qindex, level) in [(0, 10), (1, 0), (81, 9), (153, 6), (255, 4)] {
        let matrix = weights(level, tx_size, &mut rng);
        let mut qc = QuantizationContext::default();
        qc.update(qindex, tx_size, bit_depth, -3, 2);
        for most in [0, 40, max.min(3000), max] {
          let coeffs: Vec<T> = (0..n)
            .map(|_| T::cast_from(rng.random_range(-most..=most)))
            .collect();
          let run = |cpu| {
            let mut levels = vec![T::cast_from(0); n];
            let mut steps = vec![MaybeUninit::uninit(); n];
            let (eob, steps) = qc.round_with_matrix(
              &coeffs,
              &mut levels,
              &mut steps,
              tx_size,
              TxType::DCT_DCT,
              &matrix,
              cpu,
            );
            let steps: Vec<u32> = steps.iter().map(|x| x.to_bits()).collect();
            (eob, levels, steps)
          };
          let want = run(CpuFeatureLevel::RUST);
          let scan = av1_scan_orders[tx_size as usize][0].scan;
          let coded = |&i: &u16| want.1[usize::from(i)] != T::cast_from(0);
          let end = scan.iter().rposition(coded).map_or(0, |i| i + 1);
          assert_eq!(usize::from(want.0), end);
          for &cpu in levels() {
            assert_eq!(run(cpu), want, "{cpu:?} {tx_size:?} q{qindex} {most}");
          }
        }
      }
    }
  }

  #[test]
  fn rounding_kernel_with_matrix_matches_scalar() {
    round_matches::<i16>(8, i16::MAX as i32);
    round_matches::<i32>(8, 1 << 18);
    round_matches::<i32>(10, 1 << 20);
    round_matches::<i32>(12, (1 << 22) - 1);
  }

  #[test]
  fn quantize_kernel_with_matrix_matches_scalar() {
    matrix_matches::<i16>(8, i16::MAX as i32);
    matrix_matches::<i16>(8, 4000);
    matrix_matches::<i32>(8, 1 << 18);
    matrix_matches::<i32>(10, 1 << 20);
    matrix_matches::<i32>(12, (1 << 22) - 1);
    // Past what the kernels take.
    matrix_matches::<i32>(12, 1 << 25);
  }

  /// Every magnitude under every step a matrix can make of the quantizers of
  /// an 8-bit picture, as near as the tables of steps go.
  #[test]
  fn quantize_kernel_with_matrix_matches_scalar_everywhere() {
    let tx_size = TxSize::TX_32X32;
    for qindex in (0..=255).step_by(15) {
      let mut qc = QuantizationContext::default();
      qc.update(qindex, tx_size, 8, 0, 0);
      for turn in 0..16u32 {
        let matrix: Vec<u8> = (0..1024u32)
          .map(|i| (16 + (i * 7 + turn * 15) % 240) as u8)
          .collect();
        for start in (0..1 << 15).step_by(1024) {
          let coeffs: Vec<i16> =
            (0..1024).map(|i| (-start - i) as i16).collect();
          let run = |cpu| {
            let mut levels = vec![0i16; 1024];
            let eob = qc.quantize_with_matrix(
              &coeffs,
              &mut levels,
              tx_size,
              TxType::DCT_DCT,
              &matrix,
              cpu,
            );
            (eob, levels)
          };
          let want = run(CpuFeatureLevel::RUST);
          for &cpu in levels() {
            assert_eq!(run(cpu), want, "{cpu:?} q{qindex} {turn} {start}");
          }
        }
      }
    }
  }

  /// Levels of any size, past the 24 bits AV1 keeps of a product and past the
  /// limits of a coefficient.
  fn dequantize_matrix_matches<T: Coefficient>(bit_depth: usize, max: i32) {
    let mut rng = ChaChaRng::seed_from_u64(0x900 + bit_depth as u64);
    for tx_size in SIZES {
      let coded =
        crate::av1::enc::context::av1_get_coded_tx_size(tx_size).area();
      for len in [coded, coded - 8, coded - 1] {
        for (qindex, level) in [(1, 0), (81, 11), (153, 6), (255, 12)] {
          let matrix = weights(level, tx_size, &mut rng);
          let coeffs: Vec<T> = (0..len)
            .map(|_| {
              let level = match rng.random_range(0..8) {
                0 => max,
                1 => rng.random_range(0..=max),
                2 => rng.random_range(0..=max.min(2000)),
                3 | 4 => rng.random_range(0..=16),
                _ => 0,
              };
              T::cast_from(if rng.random() { -level } else { level })
            })
            .collect();
          let run = |cpu| {
            let mut out = vec![MaybeUninit::new(T::cast_from(0)); len];
            dequantize_with_matrix(
              qindex, &coeffs, &mut out, tx_size, bit_depth, 4, -5, &matrix,
              cpu,
            );
            // SAFETY: every element was initialized above.
            unsafe { slice_assume_init_mut(&mut out) }.to_vec()
          };
          let want = run(CpuFeatureLevel::RUST);
          for &cpu in levels() {
            assert_eq!(run(cpu), want, "{cpu:?} {tx_size:?} q{qindex} {len}");
          }
        }
      }
    }
  }

  #[test]
  fn dequantize_kernel_with_matrix_matches_scalar() {
    dequantize_matrix_matches::<i16>(8, i16::MAX as i32);
    dequantize_matrix_matches::<i32>(8, 1 << 18);
    dequantize_matrix_matches::<i32>(10, 1 << 20);
    dequantize_matrix_matches::<i32>(12, i32::MAX);
  }
}

impl QuantizationContext {
  pub fn update(
    &mut self, qindex: u8, tx_size: TxSize, bit_depth: usize, dc_delta_q: i8,
    ac_delta_q: i8,
  ) {
    self.log_tx_scale = get_log_tx_scale(tx_size);

    let steps = Some((qindex, bit_depth, dc_delta_q, ac_delta_q));
    if self.steps == steps {
      return;
    }
    self.steps = steps;

    self.dc_quant = dc_q(qindex, dc_delta_q, bit_depth);
    self.dc_mul_add = divu_gen(self.dc_quant.into());

    self.ac_quant = ac_q(qindex, ac_delta_q, bit_depth);
    self.ac_mul_add = divu_gen(self.ac_quant.into());

    // All of these biases were derived by measuring the cost of coding
    // a zero vs coding a one on any given coefficient position, or, in
    // the case of the EOB bias, the cost of coding the block with
    // the chosen EOB (rounding to one) vs rounding to zero and continuing
    // to choose a new EOB. This was done over several clips, with the
    // average of the bit costs taken over all blocks in the set, and a new
    // bias derived via the method outlined in Jean-Marc Valin's
    // Journal of Dubious Theoretical Results[1], aka:
    //
    // lambda = ln(2) / 6.0
    // threshold = 0.5 + (lambda * avg_rate_diff) / 2.0
    // bias = 1 - threshold
    //
    // lambda is a constant since our offsets are already adjusted for the
    // quantizer.
    //
    // Biases were then updated, and cost collection was re-run, until
    // the calculated biases started to converge after 2-4 iterations.
    //
    // [1] https://jmvalin.ca/notes/theoretical_results.pdf
    self.dc_offset = self.dc_quant.get() as u32 * DC_BIAS / 256;
    self.ac_offset0 = self.ac_quant.get() as u32 * AC_BIAS_SMALL / 256;
    self.ac_offset1 = self.ac_quant.get() as u32 * AC_BIAS_LARGE / 256;
    self.ac_offset_eob = self.ac_quant.get() as u32 * AC_BIAS_EOB / 256;
  }

  #[inline]
  pub fn quantize<T: Coefficient>(
    &self, coeffs: &[T], qcoeffs: &mut [T], tx_size: TxSize, tx_type: TxType,
    cpu: CpuFeatureLevel,
  ) -> u16 {
    let scan = av1_scan_orders[tx_size as usize][tx_type as usize].scan;
    let iscan = av1_scan_orders[tx_size as usize][tx_type as usize].iscan;

    qcoeffs[0] = {
      let coeff: i32 = i32::cast_from(coeffs[0]) << self.log_tx_scale;
      let abs_coeff = coeff.unsigned_abs();
      T::cast_from(copysign(
        divu_pair(abs_coeff + self.dc_offset, self.dc_mul_add),
        coeff,
      ))
    };

    // Find the last non-zero coefficient using our smaller biases and
    // zero everything else.
    // This threshold is such that `abs(coeff) < deadzone` implies:
    // (abs(coeff << log_tx_scale) + ac_offset_eob) / ac_quant == 0
    let deadzone = T::cast_from(
      (self.ac_quant.get() as usize - self.ac_offset_eob as usize)
        .align_power_of_two_and_shift(self.log_tx_scale),
    );

    #[cfg(any(asm_neon, nasm_x86_64, wasm_simd128))]
    if cpu >= QUANTIZE_AC_LEVEL {
      let ac = crate::av1::enc::asm::shared::quantize::AcQuant {
        quant: self.ac_quant.get().into(),
        mul_add: self.ac_mul_add,
        offset0: self.ac_offset0,
        offset1: self.ac_offset1,
        log_tx_scale: self.log_tx_scale,
        deadzone: i32::cast_from(deadzone),
      };
      return quantize_ac(&ac, coeffs, qcoeffs, scan, iscan, cpu);
    }
    #[cfg(not(any(asm_neon, nasm_x86_64, wasm_simd128)))]
    let _ = cpu;

    let eob = {
      let eob_minus_one = iscan
        .iter()
        .zip(coeffs)
        .map(|(&i, &c)| if c.abs() >= deadzone { i } else { 0 })
        .max()
        .unwrap_or(0);
      // We skip the DC coefficient since it has its own quantizer index.
      if eob_minus_one > 0 {
        eob_minus_one + 1
      } else {
        u16::from(qcoeffs[0] != T::cast_from(0))
      }
    };

    // Here we use different rounding biases depending on whether we've
    // had recent coefficients that are larger than one, or less than
    // one. The reason for this is that a block usually has a chunk of
    // large coefficients and a tail of zeroes and ones, and the tradeoffs
    // for coding these two are different. In the tail of zeroes and ones,
    // you'll likely end up spending most bits just saying where that
    // coefficient is in the block, whereas in the chunk of larger
    // coefficients, most bits will be spent on coding its magnitude.
    // To that end, we want to bias more toward rounding to zero for
    // that tail of zeroes and ones than we do for the larger coefficients.
    let mut level_mode = 1;
    let ac_quant = self.ac_quant.get() as u32;
    for &pos in scan.iter().take(usize::from(eob)).skip(1) {
      let coeff = i32::cast_from(coeffs[pos as usize]) << self.log_tx_scale;
      let abs_coeff = coeff.unsigned_abs();

      let level0 = divu_pair(abs_coeff, self.ac_mul_add);
      let offset = if level0 > 1 - level_mode {
        self.ac_offset1
      } else {
        self.ac_offset0
      };

      let abs_qcoeff: u32 =
        level0 + (abs_coeff + offset >= (level0 + 1) * ac_quant) as u32;
      if level_mode != 0 && abs_qcoeff == 0 {
        level_mode = 0;
      } else if abs_qcoeff > 1 {
        level_mode = 1;
      }

      qcoeffs[pos as usize] = T::cast_from(copysign(abs_qcoeff, coeff));
    }

    // Rather than zeroing the tail in scan order, assume that qcoeffs is
    // pre-filled with zeros.

    // Check the eob is correct
    debug_assert_eq!(
      usize::from(eob),
      scan
        .iter()
        .rposition(|&i| qcoeffs[i as usize] != T::cast_from(0))
        .map(|n| n + 1)
        .unwrap_or(0)
    );

    eob
  }

  /// Quantizes to the nearest levels, with the step of each coefficient
  /// weighted by `matrix`, and gives the end of the block. `magnitudes`
  /// receives the coefficients in steps. Scaled for the transform size, a
  /// coefficient is below 2^24.
  pub(crate) fn round_with_matrix<'m, T: Coefficient>(
    &self, coeffs: &[T], qcoeffs: &mut [T],
    magnitudes: &'m mut [MaybeUninit<f32>], tx_size: TxSize, tx_type: TxType,
    matrix: &[u8], cpu: CpuFeatureLevel,
  ) -> (u16, &'m mut [f32]) {
    let iscan = av1_scan_orders[tx_size as usize][tx_type as usize].iscan;
    let n = iscan.len();
    let (coeffs, qcoeffs) = (&coeffs[..n], &mut qcoeffs[..n]);
    let (magnitudes, matrix) = (&mut magnitudes[..n], &matrix[..n]);

    #[cfg(any(asm_neon, nasm_x86_64, wasm_simd128))]
    let last = if cpu >= QUANTIZE_AC_LEVEL {
      let ac = crate::av1::enc::asm::shared::quantize::MatrixQuant {
        quant: self.ac_quant.get().into(),
        weights: matrix,
        log_tx_scale: self.log_tx_scale,
      };
      round_ac_with_matrix(&ac, coeffs, qcoeffs, magnitudes, iscan, cpu)
    } else {
      self.round_ac_scalar(coeffs, qcoeffs, magnitudes, iscan, matrix)
    };
    #[cfg(not(any(asm_neon, nasm_x86_64, wasm_simd128)))]
    let last = {
      let _ = cpu;
      self.round_ac_scalar(coeffs, qcoeffs, magnitudes, iscan, matrix)
    };

    // The DC coefficient has its own quantizer.
    let dc = self.round_one(coeffs[0], self.dc_quant, matrix[0]);
    (qcoeffs[0], _) = (dc.0, magnitudes[0].write(dc.1));
    let eob =
      if last > 0 { last + 1 } else { (dc.0 != T::cast_from(0)).into() };
    // SAFETY: both forms wrote every element.
    (eob, unsafe { slice_assume_init_mut(magnitudes) })
  }

  /// The nearest level of a coefficient, and its magnitude in steps.
  #[inline(always)]
  fn round_one<T: Coefficient>(
    &self, coeff: T, quant: NonZeroU16, weight: u8,
  ) -> (T, f32) {
    let c = i32::cast_from(coeff);
    let step = matrix_step(quant, weight).max(1);
    let x = (c.unsigned_abs() << self.log_tx_scale) as f32 / step as f32;
    (T::cast_from(copysign((x + 0.5) as u32, c)), x)
  }

  /// `round_with_matrix` with the AC step everywhere. Returns the largest
  /// place in the scan of a level that is not zero, or zero.
  fn round_ac_scalar<T: Coefficient>(
    &self, coeffs: &[T], qcoeffs: &mut [T],
    magnitudes: &mut [MaybeUninit<f32>], iscan: &[u16], matrix: &[u8],
  ) -> u16 {
    let mut last = 0;
    for ((((q, x), &c), &m), &i) in
      (qcoeffs.iter_mut().zip(magnitudes).zip(coeffs).zip(matrix)).zip(iscan)
    {
      let (level, steps) = self.round_one(c, self.ac_quant, m);
      (*q, _) = (level, x.write(steps));
      last = last.max(if steps >= 0.5 { i } else { 0 });
    }
    last
  }

  /// `quantize`, with the step of each coefficient weighted by `matrix`.
  pub(crate) fn quantize_with_matrix<T: Coefficient>(
    &self, coeffs: &[T], qcoeffs: &mut [T], tx_size: TxSize, tx_type: TxType,
    matrix: &[u8], cpu: CpuFeatureLevel,
  ) -> u16 {
    let scan = av1_scan_orders[tx_size as usize][tx_type as usize].scan;
    debug_assert_eq!(scan.len(), matrix.len());
    let scaled = |pos: usize| i32::cast_from(coeffs[pos]) << self.log_tx_scale;
    let dc = scaled(0);
    let step = matrix_step(self.dc_quant, matrix[0]);
    qcoeffs[0] = T::cast_from(copysign(
      (dc.unsigned_abs() + step * DC_BIAS / 256) / step,
      dc,
    ));

    #[cfg(any(asm_neon, nasm_x86_64, wasm_simd128))]
    if cpu >= QUANTIZE_AC_LEVEL {
      let ac = crate::av1::enc::asm::shared::quantize::MatrixQuant {
        quant: self.ac_quant.get().into(),
        weights: matrix,
        log_tx_scale: self.log_tx_scale,
      };
      let iscan = av1_scan_orders[tx_size as usize][tx_type as usize].iscan;
      if let Some(eob) =
        quantize_ac_with_matrix(&ac, coeffs, qcoeffs, scan, iscan, cpu)
      {
        return eob;
      }
    }
    #[cfg(not(any(asm_neon, nasm_x86_64, wasm_simd128)))]
    let _ = cpu;

    // Each position has its own threshold for extending the coded block.
    let last_ac = scan[1..].iter().rposition(|&pos| {
      let pos = usize::from(pos);
      let step = matrix_step(self.ac_quant, matrix[pos]);
      scaled(pos).unsigned_abs() >= step - step * AC_BIAS_EOB / 256
    });
    let eob = last_ac
      .map_or(u16::from(qcoeffs[0] != T::cast_from(0)), |i| (i + 2) as u16);

    let mut level_mode = 1;
    for &pos in scan.iter().take(usize::from(eob)).skip(1) {
      let pos = usize::from(pos);
      let coeff = scaled(pos);
      let magnitude = coeff.unsigned_abs();
      let step = matrix_step(self.ac_quant, matrix[pos]);
      let level0 = magnitude / step;
      let bias =
        if level0 > 1 - level_mode { AC_BIAS_LARGE } else { AC_BIAS_SMALL };
      let offset = step * bias / 256;
      let level =
        level0 + u32::from(magnitude + offset >= (level0 + 1) * step);
      if level == 0 {
        level_mode = 0;
      } else if level > 1 {
        level_mode = 1;
      }
      qcoeffs[pos] = T::cast_from(copysign(level, coeff));
    }

    debug_assert_eq!(
      usize::from(eob),
      scan
        .iter()
        .rposition(|&i| qcoeffs[usize::from(i)] != T::cast_from(0))
        .map_or(0, |i| i + 1)
    );
    eob
  }
}

pub mod rust {
  use super::*;

  pub fn dequantize<T: Coefficient>(
    qindex: u8, coeffs: &[T], _eob: u16, rcoeffs: &mut [MaybeUninit<T>],
    tx_size: TxSize, bit_depth: usize, dc_delta_q: i8, ac_delta_q: i8,
    _cpu: CpuFeatureLevel,
  ) {
    let log_tx_scale = get_log_tx_scale(tx_size) as i32;
    let offset = (1 << log_tx_scale) - 1;

    let dc_quant = dc_q(qindex, dc_delta_q, bit_depth).get() as i32;
    let ac_quant = ac_q(qindex, ac_delta_q, bit_depth).get() as i32;

    for (i, (r, c)) in rcoeffs
      .iter_mut()
      .zip(coeffs.iter().map(|&c| i32::cast_from(c)))
      .enumerate()
    {
      let quant = if i == 0 { dc_quant } else { ac_quant };
      r.write(T::cast_from(
        (c * quant + ((c >> 31) & offset)) >> log_tx_scale,
      ));
    }
  }

  /// `dequantize`, with the step of each coefficient weighted by `matrix`.
  pub fn dequantize_with_matrix<T: Coefficient>(
    qindex: u8, coeffs: &[T], rcoeffs: &mut [MaybeUninit<T>], tx_size: TxSize,
    bit_depth: usize, dc_delta_q: i8, ac_delta_q: i8, matrix: &[u8],
    _cpu: CpuFeatureLevel,
  ) {
    debug_assert!(matrix.len() >= rcoeffs.len());
    let log_tx_scale = get_log_tx_scale(tx_size);
    let limit = 1 << (bit_depth + 7);
    let dc_quant = dc_q(qindex, dc_delta_q, bit_depth);
    let ac_quant = ac_q(qindex, ac_delta_q, bit_depth);
    for (i, (r, &c)) in rcoeffs.iter_mut().zip(coeffs).enumerate() {
      let c = i32::cast_from(c);
      let quant = if i == 0 { dc_quant } else { ac_quant };
      let step = matrix_step(quant, matrix[i]);
      // AV1 scales the low 24 bits of the magnitude, then clips the
      // signed coefficient before the inverse transform.
      let magnitude = c.unsigned_abs().wrapping_mul(step) & 0xff_ffff;
      let value = copysign(magnitude >> log_tx_scale, c);
      r.write(T::cast_from(value.clamp(-limit, limit - 1)));
    }
  }
}
