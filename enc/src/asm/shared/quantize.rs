// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! What the vector quantizers of every architecture share.

use crate::util::*;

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

/// Settles the levels a kernel left open.
///
/// The scalar loop's rounding bias depends on the levels before a
/// coefficient, but only where the truncated level is exactly one: then the
/// two biases can give one or two, and neither outcome changes the state the
/// loop carries. So a kernel finds every level without that state, with one
/// for the open cases, and the scan is walked only for a block that has any.
pub(crate) fn settle_open_levels<T: Coefficient>(
  qc: &AcQuant, coeffs: &[T], qcoeffs: &mut [T], scan: &[u16], eob: u16,
) {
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
