// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.
//
// Ported from libaom at commit ff56526e29ed6ce585eae92e0987090bcff33d36, under
// the same licenses, from:
//   aom_dsp/avg.c (aom_satd)
//   av1/encoder/tx_search.c (search_tx_type, choose_tx_size_type_from_rd)
// Copyright (c) 2016, Alliance for Open Media. All rights reserved.
//
// Changed here: written in Rust. One transform type is chosen for all
// transform blocks of a block, so the sums of coefficients are compared over
// the transform blocks coded so far instead of over one.

//! Leaves transform types and sizes out of the search that are unlikely to be
//! chosen.

use crate::av1::enc::tiling::PlaneRegion;
use crate::av1::enc::util::{CastFromPrimitive, Coefficient, Pixel};

/// The most transform blocks the search splits a block into: two halvings.
const MAX_TX_BLOCKS: usize = 16;

/// How much larger, in percent, the sum of a type's coefficients may be than
/// the smallest before the type is given up.
// libaom: satd_early_exit_th of intra blocks
const SATD_EXCESS: u64 = 15;

/// Source variance per pixel, at 8 bits, below which a second transform size
/// that lost to the first rules out the third.
const LOW_VARIANCE: u64 = 256;

/// The sums of absolute coefficients of the types tried on a block.
pub struct SatdPrune {
  /// The smallest sum over the transform blocks up to each one.
  lowest: [u64; MAX_TX_BLOCKS],
  sum: u64,
  coded: usize,
}

impl SatdPrune {
  pub const fn new() -> Self {
    SatdPrune { lowest: [u64::MAX; MAX_TX_BLOCKS], sum: 0, coded: 0 }
  }

  /// Starts on the next type.
  pub fn next_type(&mut self) {
    self.sum = 0;
    self.coded = 0;
  }

  /// Counts the coefficients of the next transform block. Returns whether
  /// the type is to be given up.
  pub fn add<C: Coefficient>(&mut self, coeffs: &[C]) -> bool {
    let satd: u32 =
      coeffs.iter().map(|&c| i32::cast_from(c).unsigned_abs()).sum();
    self.sum += u64::from(satd);
    let Some(lowest) = self.lowest.get_mut(self.coded) else {
      return false;
    };
    self.coded += 1;
    if self.sum < *lowest {
      *lowest = self.sum;
      return false;
    }
    *lowest > 0 && (self.sum - *lowest) * 100 > *lowest * SATD_EXCESS
  }
}

/// Whether the source is flat enough to stop at the second of three transform
/// sizes when it costs more than the first.
pub fn low_contrast<T: Pixel>(
  source: &PlaneRegion<'_, T>, width: usize, height: usize, bit_depth: usize,
) -> bool {
  let (mut sum, mut squares, mut count) = (0u64, 0u64, 0u64);
  for row in source.rows_iter().take(height) {
    let row = &row[..width.min(row.len())];
    for &v in row {
      let v = u64::from(u32::cast_from(v));
      sum += v;
      squares += v * v;
    }
    count += row.len() as u64;
  }
  if count == 0 {
    return true;
  }
  let variance = (squares - sum * sum / count) / count;
  variance >> (2 * (bit_depth - 8)) < LOW_VARIANCE
}

#[cfg(test)]
mod test {
  use super::*;

  #[test]
  fn types_with_large_sums_are_given_up() {
    let mut prune = SatdPrune::new();
    assert!(!prune.add(&[100i16, 0, -100, 0]));
    assert!(!prune.add(&[0i16; 4]));
    // Up to 15% more is kept, whatever the sign.
    prune.next_type();
    assert!(!prune.add(&[-230i16, 0, 0, 0]));
    prune.next_type();
    assert!(prune.add(&[231i16, 0, 0, 0]));
    // A smaller sum becomes the one to beat.
    prune.next_type();
    assert!(!prune.add(&[100i16, 0, 0, 0]));
    assert!(!prune.add(&[100i16, 0, 0, 0]));
    prune.next_type();
    assert!(prune.add(&[200i16, 0, 0, 0]));
  }

  #[test]
  fn nothing_is_given_up_against_zero() {
    let mut prune = SatdPrune::new();
    assert!(!prune.add(&[0i32; 16]));
    prune.next_type();
    assert!(!prune.add(&[i32::from(i16::MAX); 16]));
    // More transform blocks than a block can have are not compared.
    for _ in 0..2 * MAX_TX_BLOCKS {
      prune.add(&[1i32; 16]);
    }
  }
}
