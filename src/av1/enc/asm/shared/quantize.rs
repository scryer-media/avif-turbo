// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! What the vector quantizers of every architecture share.

use crate::av1::enc::util::*;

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

/// The constants of the kernels that quantize in 16-bit lanes.
///
/// For a magnitude `a`, already scaled, `(a * reciprocal) >> 16` is
/// `a / quant` or one less: the reciprocal is less than one too small, so the
/// product falls short by less than `a / 2^16`, which is below one. One
/// comparison of the remainder with `quant` settles which.
pub(crate) struct NarrowQuant {
  pub quant: u16,
  pub reciprocal: u16,
  /// Remainders from which a level rounds up after a zero, and after a level
  /// above one.
  pub up0: u16,
  pub up1: u16,
  pub deadzone: u16,
}

impl AcQuant {
  /// `None` when some constant, or twice the quantizer, takes more than 16
  /// bits. Those of 8-bit pictures never do.
  pub fn narrow(&self) -> Option<NarrowQuant> {
    if !(2..=0x7fff).contains(&self.quant) {
      return None;
    }
    Some(NarrowQuant {
      quant: self.quant as u16,
      reciprocal: (0x1_0000 / self.quant) as u16,
      up0: (self.quant - self.offset0) as u16,
      up1: (self.quant - self.offset1) as u16,
      deadzone: u16::try_from(self.deadzone).ok()?,
    })
  }
}

/// The AC quantizer of a block whose steps a matrix weights.
///
/// The kernels divide in single precision and truncate. That is exact for
/// magnitudes below 2^24: a quotient that is not whole lies at least
/// `1 / step` below the next integer, which is more than the rounding of the
/// division can close.
pub(crate) struct MatrixQuant<'a> {
  pub quant: u32,
  /// A weight for every coefficient, where 32 is no change.
  pub weights: &'a [u8],
  pub log_tx_scale: usize,
}

impl MatrixQuant<'_> {
  /// Whether the steps can be found in 16-bit lanes: they are then below
  /// 2^15, and so is eight times the quantizer. Those of 8-bit pictures are.
  pub const fn is_narrow(&self) -> bool {
    self.quant < 1 << 12
  }
}

/// A bit for every coefficient of a coded block, eight to a byte, lowest
/// first: the levels that hang on the levels before them.
pub(crate) type OpenLevels = [u8; 32 * 32 / 8];

/// Settles the levels a kernel left open.
///
/// The scalar loop's rounding bias depends on the levels before a
/// coefficient, but only where the truncated level is exactly one: then the
/// two biases can give one or two, and neither outcome changes the state the
/// loop carries. So a kernel finds every level without that state, with one
/// for the open cases. An open level is two if the last level before it that
/// is not one is above one, or if there is none.
pub(crate) fn settle_open_levels<T: Coefficient>(
  open: &mut OpenLevels, qcoeffs: &mut [T], scan: &[u16], iscan: &[u16],
  eob: u16,
) {
  // The DC level is not the kernel's.
  open[0] &= !1;
  let words = || {
    let bytes = open.chunks_exact(8).take(iscan.len().div_ceil(64));
    bytes.map(|b| u64::from_le_bytes(b.try_into().expect("eight bytes")))
  };
  let count: u32 = words().map(u64::count_ones).sum();
  // Each open level is settled by looking back from it, which ends soon. With
  // many of them that could be long, so the scan is then walked once.
  if count > 16 {
    let mut large = true;
    for &pos in &scan[1..usize::from(eob)] {
      let pos = usize::from(pos);
      let level = i32::cast_from(qcoeffs[pos]);
      match level.unsigned_abs() {
        0 => large = false,
        1 if large && open[pos / 8] >> (pos % 8) & 1 != 0 => {
          qcoeffs[pos] = T::cast_from(2 * level);
        }
        1 => {}
        _ => large = true,
      }
    }
    return;
  }
  for (i, mut word) in words().enumerate() {
    while word != 0 {
      let pos = 64 * i + word.trailing_zeros() as usize;
      word &= word - 1;
      let before = &scan[1..usize::from(iscan[pos])];
      let magnitude =
        |&pos: &u16| i32::cast_from(qcoeffs[usize::from(pos)]).unsigned_abs();
      // Raised levels count as they would have before: they follow a large one.
      if before.iter().rev().map(magnitude).find(|&m| m != 1) != Some(0) {
        qcoeffs[pos] = T::cast_from(2 * i32::cast_from(qcoeffs[pos]));
      }
    }
  }
}
