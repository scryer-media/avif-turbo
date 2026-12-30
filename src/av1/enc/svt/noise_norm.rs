// SPDX-License-Identifier: BSD-3-Clause-Clear
//
// Derived from SVT-AV1-HDR at 22f52ae62
// (https://github.com/juliobbv-p/svt-av1-hdr):
//
// - `Source/Lib/Codec/full_loop.c`: `svt_av1_perform_noise_normalization`,
//   `get_dqv` and `get_qc_dqc_low`.
//   Copyright(c) 2019 Intel Corporation
//   Copyright (c) 2016, Alliance for Open Media. All rights reserved
//
// The Rust form is that of scryer-rav1e at 45c14b07, `src/sah_tune/mod.rs`.
// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// Changes made here:
// - Written in Rust. The dequantized coefficients are worked out from the
//   levels, and are not updated, as nothing has dequantized them yet.
// - The search calls it for every trial and not only for the block that is
//   coded, so that a trial is weighed with the levels it would be coded with.
// - It says whether it raised a level.

//! Raises one level of a luma block that quantization has left too smooth.

use crate::av1::enc::context::av1_get_coded_tx_size;
use crate::av1::enc::quantize::get_log_tx_scale;
use crate::av1::enc::scan_order::av1_scan_orders;
use crate::av1::enc::transform::{TxSize, TxType};
use crate::av1::enc::util::{CastFromPrimitive, Coefficient};

/// The steps of a transform block.
pub(crate) struct Steps<'a> {
  pub dc: u16,
  pub ac: u16,
  /// The weights of a quantization matrix, where 32 is no change.
  pub matrix: Option<&'a [u8]>,
}

impl Steps<'_> {
  fn at(&self, position: usize) -> i32 {
    let step = i32::from(if position == 0 { self.dc } else { self.ac });
    self.matrix.map_or(step, |matrix| {
      (i32::from(matrix[position]) * step + (1 << 4)) >> 5
    })
  }
}

/// Raises the level of one AC coefficient by one where that brings it nearer
/// to the source: the last such of a block that has some, and in a block of
/// DC alone the one of low frequency that ends up nearest. `strength` is from
/// zero, which does nothing, to four. Takes the end of the block, and gives the
/// new one if it raised a level.
pub(crate) fn raise_one_level<T: Coefficient>(
  coeffs: &[T], qcoeffs: &mut [T], eob: u16, tx_size: TxSize, tx_type: TxType,
  steps: &Steps, strength: u8,
) -> Option<u16> {
  if tx_size == TxSize::TX_4X4 || strength == 0 || eob == 0 {
    return None;
  }
  // How much of the step the raise has to gain, in sixteenths.
  let least = match strength {
    1 => 9,
    2 => 8,
    3 => 6,
    _ => 4,
  };
  let shift = get_log_tx_scale(tx_size);
  let scan = av1_scan_orders[tx_size as usize][tx_type as usize].scan;
  let value = |position: usize, level: i32| {
    let magnitude = (level.abs() * steps.at(position)) >> shift;
    if level < 0 {
      -magnitude
    } else {
      magnitude
    }
  };
  // What is left of the error at `level`, if a raise to it gains enough.
  let gap = |position: usize, coeff: i32, from: i32, level: i32| {
    let raised = value(position, level);
    let gap = (raised - coeff).abs();
    let step = (raised - from).abs();
    (step > 0 && ((step - gap) << 4) / step >= least).then_some(gap)
  };

  let mut best = None;
  if eob > 1 {
    for at in 1..usize::from(eob) {
      let position = usize::from(scan[at]);
      let coeff = i32::cast_from(coeffs[position]);
      let level = i32::cast_from(qcoeffs[position]);
      let now = value(position, level);
      if now != 0 && coeff.abs() > now.abs() {
        let raised = if coeff < 0 { -1 } else { 1 } * (level.abs() + 1);
        if gap(position, coeff, now, raised).is_some() {
          best = Some((at, raised));
        }
      }
    }
  } else {
    let mut least_gap = i32::MAX;
    for at in 1..av1_get_coded_tx_size(tx_size).area() / 16 {
      let position = usize::from(scan[at]);
      let coeff = i32::cast_from(coeffs[position]);
      if coeff == 0 {
        continue;
      }
      let raised = coeff.signum();
      if let Some(gap) = gap(position, coeff, 0, raised) {
        if gap < least_gap {
          least_gap = gap;
          best = Some((at, raised));
        }
      }
    }
  }

  let (at, level) = best?;
  qcoeffs[usize::from(scan[at])] = T::cast_from(level);
  Some(eob.max(at as u16 + 1))
}

#[cfg(test)]
mod test {
  use super::*;

  const FLAT: Steps = Steps { dc: 80, ac: 100, matrix: None };

  /// Raises a block given as coefficients and levels in scan order, and gives
  /// its levels in that order and its end.
  fn raise(
    tx_size: TxSize, steps: &Steps, strength: u8, block: &[(i32, i32)],
  ) -> (Vec<i32>, u16) {
    let scan = av1_scan_orders[tx_size as usize][0].scan;
    let area = av1_get_coded_tx_size(tx_size).area();
    let (mut coeffs, mut levels) = (vec![0i32; area], vec![0i32; area]);
    let mut eob = 0;
    for (at, &(coeff, level)) in block.iter().enumerate() {
      coeffs[usize::from(scan[at])] = coeff;
      levels[usize::from(scan[at])] = level;
      if level != 0 {
        eob = at as u16 + 1;
      }
    }
    let eob = raise_one_level(
      &coeffs,
      &mut levels,
      eob,
      tx_size,
      TxType::DCT_DCT,
      steps,
      strength,
    )
    .unwrap_or(eob);
    let levels =
      scan.iter().take(block.len()).map(|&at| levels[usize::from(at)]);
    (levels.collect(), eob)
  }

  #[test]
  fn the_last_level_that_gains_enough_is_raised() {
    let block = [(300, 3), (160, 1), (0, 0), (-260, -2), (156, 1), (90, 1)];
    let (levels, eob) = raise(TxSize::TX_8X8, &FLAT, 1, &block);
    assert_eq!((levels, eob), (vec![3, 1, 0, -3, 1, 1], 6));
    // A higher strength asks for less.
    let (levels, _) = raise(TxSize::TX_8X8, &FLAT, 2, &block);
    assert_eq!(levels, [3, 1, 0, -2, 2, 1]);
    let (levels, _) = raise(TxSize::TX_8X8, &FLAT, 0, &block);
    assert_eq!(levels, [3, 1, 0, -2, 1, 1]);
  }

  #[test]
  fn a_block_of_dc_gets_the_nearest_low_frequency_back() {
    // An 8x8 block looks at the first three after DC.
    let block = [(80, 1), (60, 0), (-70, 0), (65, 0), (99, 0)];
    let (levels, eob) = raise(TxSize::TX_8X8, &FLAT, 1, &block);
    assert_eq!((levels, eob), (vec![1, 0, -1, 0, 0], 3));
    let weak = [(80, 1), (50, 0), (-40, 0), (55, 0), (99, 0)];
    let (levels, eob) = raise(TxSize::TX_8X8, &FLAT, 1, &weak);
    assert_eq!((levels, eob), (vec![1, 0, 0, 0, 0], 1));
  }

  #[test]
  fn blocks_of_4x4_and_empty_ones_stay() {
    let block = [(300, 3), (170, 1)];
    let (levels, eob) = raise(TxSize::TX_4X4, &FLAT, 4, &block);
    assert_eq!((levels, eob), (vec![3, 1], 2));
    let empty = [(30, 0), (99, 0)];
    let (levels, eob) = raise(TxSize::TX_8X8, &FLAT, 4, &empty);
    assert_eq!((levels, eob), (vec![0, 0], 0));
  }

  #[test]
  fn steps_follow_the_matrix_and_the_transform_scale() {
    let matrix = [64; 1024];
    let steps = Steps { dc: 80, ac: 100, matrix: Some(&matrix) };
    // Twice the step, halved by the scale of a 32x32 transform.
    let block = [(80, 1), (170, 1), (155, 1)];
    let (levels, _) = raise(TxSize::TX_32X32, &steps, 1, &block);
    assert_eq!(levels, [1, 2, 1]);
    let (levels, _) = raise(TxSize::TX_16X16, &steps, 1, &block);
    assert_eq!(levels, [1, 1, 1]);
  }
}
