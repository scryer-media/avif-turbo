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
//   av1/encoder/speed_features.c (coeff_opt_thresholds, the row of
//   perform_coeff_opt = 1)
//   av1/encoder/tx_search.c (search_tx_type, av1_pixel_diff_dist)
// Copyright (c) 2016, 2020, Alliance for Open Media. All rights reserved.
//
// Changed here: written in Rust. The threshold is copied exactly. That of the
// row for the sum of coefficients is not here, as it is one that no block
// reaches. libaom chooses the levels of the best way to code a block again
// without this rule. Here a block is written with the levels it was weighed
// with, so the rule holds for what is coded too.

//! Tells the transform blocks whose levels are not worth choosing by their
//! rate, as libaom does at its slowest setting for still pictures.

/// The most squared error of a sample for which levels are chosen, in 1/256
/// of a squared step.
// libaom: coeff_opt_thresholds[1][DEFAULT_EVAL][0]
const MOST_ERROR: u64 = 3200;

#[cfg(test)]
thread_local! {
  /// How many transform blocks this thread only rounded the levels of.
  pub(crate) static PLAIN_LEVELS: std::cell::Cell<usize> =
    const { std::cell::Cell::new(0) };
}

/// Whether the prediction of a transform block is so far off that its levels
/// are only rounded. `residual` has rows of `stride` samples, of which
/// `width`x`height` are in the picture, and `ac_step` is the step of the AC
/// coefficients.
///
/// It depends on nothing but what the block is predicted from and its
/// quantizer, so every trial of the block and its coding agree.
pub(crate) fn has_plain_levels(
  residual: &[i16], stride: usize, (width, height): (usize, usize),
  ac_step: u16, bit_depth: usize,
) -> bool {
  if width == 0 || height == 0 {
    return false;
  }
  let sse: u64 = residual
    .chunks_exact(stride)
    .take(height)
    .map(|row| {
      // At most 64 squares of 12 bits and a sign
      let sum: i32 =
        row[..width].iter().map(|&r| i32::from(r) * i32::from(r)).sum();
      sum as u64
    })
    .sum();
  // Both as they are at 8 bits
  let excess = bit_depth - 8;
  let mse = 256 * sse / (width * height) as u64;
  let mse = (mse + ((1 << (2 * excess)) >> 1)) >> (2 * excess);
  let step = u64::from(ac_step >> (excess + 3));
  let plain = mse > MOST_ERROR * step * step;
  #[cfg(test)]
  PLAIN_LEVELS.set(PLAIN_LEVELS.get() + usize::from(plain));
  plain
}

#[cfg(test)]
mod test {
  use super::*;

  /// An error of 12.5 squared steps is the most, which is 1250 for a step of
  /// ten: 25 * 25 * 2.
  #[test]
  fn levels_are_chosen_up_to_twelve_and_a_half_squared_steps() {
    let mut residual = [0i16; 64];
    for pair in residual.chunks_exact_mut(2) {
      pair.copy_from_slice(&[-50, 0]);
    }
    let plain = |residual: &[i16], step| {
      has_plain_levels(residual, 8, (8, 8), step, 8)
    };
    assert!(!plain(&residual, 80));
    // The step is one of whole samples.
    assert!(!plain(&residual, 87));
    assert!(plain(&residual, 79));
    residual[1] = 4;
    assert!(plain(&residual, 80));
  }

  #[test]
  fn deeper_samples_are_judged_as_those_of_8_bits() {
    for (bit_depth, scale) in [(10, 4), (12, 16)] {
      let at = |level: i16| {
        let residual = [level * scale; 16];
        has_plain_levels(
          &residual,
          4,
          (4, 4),
          80 * scale as u16,
          bit_depth,
        )
      };
      assert!(!at(35) && !at(-35), "{bit_depth} bits");
      assert!(at(36) && at(-36), "{bit_depth} bits");
    }
  }

  #[test]
  fn only_what_is_in_the_picture_counts() {
    let mut residual = [0i16; 64];
    residual[0] = 100;
    residual[3] = 4000;
    residual[8 * 5] = 4000;
    let of = |area| has_plain_levels(&residual, 8, area, 80, 8);
    // 10000 over 9 samples, and over 6.
    assert!(!of((3, 3)));
    assert!(of((3, 2)));
    assert!(of((4, 4)) && of((3, 6)));
    assert!(!of((0, 4)) && !of((4, 0)));
  }

  /// The largest error there can be does not wrap.
  #[test]
  fn the_largest_error_fits() {
    let residual = [-4095i16; 64 * 64];
    assert!(has_plain_levels(&residual, 64, (64, 64), 80, 12));
  }
}
