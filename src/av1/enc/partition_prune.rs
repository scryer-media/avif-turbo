// Copyright (c) 2026, The avif-turbo contributors. All rights reserved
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
//   av1/encoder/partition_strategy.c (av1_prune_ab_partitions,
//   ml_prune_ab_partition, av1_ml_prune_4_partition)
//   av1/encoder/partition_search.c (split_partition_search,
//   prune_4_way_partition_search)
//   av1/encoder/ml.c (av1_nn_predict for one hidden layer,
//   av1_nn_output_prec_reduce, av1_nn_softmax)
//   av1/encoder/rdopt.c (av1_get_perpixel_variance)
// Copyright (c) 2016, 2019, 2020, Alliance for Open Media. All rights
// reserved.
//
// Changed here: written in Rust, with costs that are floating point and known
// or not. The variance is that of the samples in the picture, and of the block
// itself for both models, where libaom gives the first that of the block it
// searched last. That a direction is left out when the best partition so far
// is not of it is not ported: `svt::partition_shapes` goes by the costs of the
// halves for that.

//! Which partitions of a block are not worth a search, by what those that
//! were searched before cost. The quarters come first, then the halves.

use crate::av1::enc::partition::{BlockSize, PartitionType};
use crate::av1::enc::partition_models::{divided_halves, strips, Model};
use crate::av1::enc::tiling::PlaneRegion;
use crate::av1::enc::util::{CastFromPrimitive, Pixel};

#[cfg(test)]
thread_local! {
  /// How many times this thread left out what follows the quarters, halves of
  /// which one is divided, and strips.
  pub(crate) static PARTITIONS_RULED_OUT: std::cell::Cell<[usize; 3]> =
    const { std::cell::Cell::new([0; 3]) };
}

#[cfg(test)]
fn count(rule: usize, ruled_out: usize) {
  let mut counts = PARTITIONS_RULED_OUT.get();
  counts[rule] += ruled_out;
  PARTITIONS_RULED_OUT.set(counts);
}

/// From this cost on, in the units of libaom, the models are not asked.
const MOST: f64 = 1e9;

/// What the partitions of a block cost that were searched so far.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PartCosts {
  /// The best partition, or that of the whole block if there is none.
  pub partition: PartitionType,
  /// Its cost, or what the block may cost at most.
  pub best: f64,
  /// The upper and the lower half, and then the left and the right one,
  /// without the cost of the partition. Zero is not known.
  pub halves: [[f64; 2]; 2],
  /// Each quarter if it is not divided, likewise.
  pub quarters: [f64; 4],
}

impl PartCosts {
  fn in_reach(&self, bit_depth: usize) -> bool {
    // libaom: RDCOST, with the squared error in sixteenths, and that of deeper
    // samples brought to eight bits.
    let unit = 2048. / f64::from(1u32 << (2 * (bit_depth - 8)));
    self.best * unit < MOST
  }

  /// What the parts cost of the best, or one where that is no less.
  fn ratios(&self) -> impl Iterator<Item = f32> + '_ {
    self.halves.iter().flatten().chain(&self.quarters).map(|&cost| {
      if cost > 0. && cost < self.best {
        (cost / self.best) as f32
      } else {
        1.
      }
    })
  }
}

/// Whether the whole block, which has a cost, says enough once its quarters
/// cost more than it. `last` is the quarter that took them over.
// libaom: split_partition_search, less_rectangular_check_level 1
pub(crate) fn whole_is_enough(last: usize) -> bool {
  let enough = last <= 2;
  #[cfg(test)]
  count(0, usize::from(enough));
  enough
}

/// Which halves are worth dividing again, from `PARTITION_HORZ_A` on. The
/// model is only asked where blocks may be divided in `both` directions.
// libaom: av1_prune_ab_partitions, prune_ext_partition_types_search_level 1,
// and ml_prune_ab_partition
pub(crate) fn halves_to_divide<T: Pixel>(
  costs: &PartCosts, bsize: BlockSize, source: &PlaneRegion<'_, T>,
  bit_depth: usize, both: bool,
) -> [bool; 4] {
  let model =
    divided_halves(bsize).filter(|_| both && costs.in_reach(bit_depth));
  let allowed = if let Some(model) = model {
    let (w, h) = (bsize.width(), bsize.height());
    let mut inputs = [0.; 10];
    inputs[0] = costs.partition as usize as f32;
    inputs[1] = bits(variance(source, (0, 0), (w, h), bit_depth));
    for (input, ratio) in inputs[2..].iter_mut().zip(costs.ratios()) {
      *input = ratio;
    }
    likely_halves(&predict(model, &inputs), bsize)
  } else {
    affordable_halves(costs)
  };
  #[cfg(test)]
  count(1, allowed.iter().filter(|&&allowed| !allowed).count());
  allowed
}

/// Whether the parts of each shape cost little enough where they were
/// searched as parts of another.
fn affordable_halves(costs: &PartCosts) -> [bool; 4] {
  let ([[top, bottom], [left, right]], q) = (costs.halves, costs.quarters);
  [
    bottom + q[0] + q[1],
    top + q[2] + q[3],
    right + q[0] + q[2],
    left + q[1] + q[3],
  ]
  .map(|sum| sum / 16. * 14. < costs.best)
}

/// The shapes in every set of them that scores close to the best.
fn likely_halves(scores: &[f32; 16], bsize: BlockSize) -> [bool; 4] {
  let scores = scores.map(|score| (100. * score) as i32);
  let most = scores.iter().fold(-1000, |most, &score| most.max(score));
  let least = match bsize {
    BlockSize::BLOCK_16X16 => most - 150,
    BlockSize::BLOCK_32X32 => most - 100,
    _ => most,
  };
  let mut allowed = [false; 4];
  for (set, score) in scores.into_iter().enumerate() {
    if score >= least {
      for (shape, allowed) in allowed.iter_mut().enumerate() {
        *allowed |= set >> shape & 1 == 1;
      }
    }
  }
  allowed
}

/// Whether four strips are worth a search, one above the other and side by
/// side. `least` is the smallest size of a block, and `shorter` the shorter
/// side of the picture.
// libaom: prune_4_way_partition_search, prune_part4_search 2, and
// av1_ml_prune_4_partition
pub(crate) fn strips_to_search<T: Pixel>(
  costs: &PartCosts, bsize: BlockSize, source: &PlaneRegion<'_, T>,
  bit_depth: usize, both: bool, least: BlockSize, shorter: usize,
) -> [bool; 2] {
  let (w, h) = (bsize.width(), bsize.height());
  let allowed = if w < least.width() << 2 {
    [false; 2]
  } else if let Some(model) =
    strips(bsize).filter(|_| both && costs.in_reach(bit_depth))
  {
    let whole = variance(source, (0, 0), (w, h), bit_depth);
    let mut inputs = [0.; 18];
    inputs[0] = costs.partition as usize as f32;
    inputs[1] = bits(whole);
    for (input, ratio) in inputs[2..10].iter_mut().zip(costs.ratios()) {
      *input = ratio;
    }
    let of = |variance: u32| {
      ((variance + 1) as f32 / (whole + 1) as f32).clamp(0.1, 10.)
    };
    for i in 0..4 {
      let (x, y) = (i * w / 4, i * h / 4);
      inputs[10 + i] = of(variance(source, (0, y), (w, h / 4), bit_depth));
      inputs[14 + i] = of(variance(source, (x, 0), (w / 4, h), bit_depth));
    }
    for ((input, mean), deviation) in
      inputs.iter_mut().zip(model.mean).zip(model.deviation)
    {
      *input = (*input - mean) / deviation;
    }
    let least =
      model.least[usize::from(shorter >= 480) + usize::from(shorter >= 720)];
    let [_, across, down] = shares(predict(&model.model, &inputs));
    [across >= least, down >= least]
  } else {
    [true; 2]
  };
  #[cfg(test)]
  count(2, allowed.iter().filter(|&&allowed| !allowed).count());
  allowed
}

/// How many bits a number takes.
fn bits(value: u32) -> f32 {
  (u32::BITS - value.leading_zeros()) as f32
}

/// The variance of the samples of `size` at `at`, as of eight bits.
fn variance<T: Pixel>(
  source: &PlaneRegion<'_, T>, at: (usize, usize), size: (usize, usize),
  bit_depth: usize,
) -> u32 {
  let (mut sum, mut squares, mut n) = (0u64, 0u64, 0u64);
  for row in source.rows_iter().skip(at.1).take(size.1) {
    let row = &row[at.0.min(row.len())..(at.0 + size.0).min(row.len())];
    for &v in row {
      let v = u64::from(u32::cast_from(v));
      sum += v;
      squares += v * v;
    }
    n += row.len() as u64;
  }
  if n == 0 {
    return 0;
  }
  let shift = bit_depth - 8;
  let round = |v: u64, shift: usize| (v + ((1 << shift) >> 1)) >> shift;
  let (sum, squares) = (round(sum, shift), round(squares, 2 * shift));
  ((squares.saturating_sub(sum * sum / n) + n / 2) / n) as u32
}

/// What a model gives, in steps of 1/512.
fn predict<const N: usize>(model: &Model, inputs: &[f32]) -> [f32; N] {
  let layer = |weights: &[f32], bias: f32, inputs: &[f32]| {
    weights.iter().zip(inputs).fold(bias, |sum, (w, v)| sum + w * v)
  };
  let mut hidden = [0f32; 64];
  let hidden = &mut hidden[..model.hidden_bias.len()];
  for ((node, weights), &bias) in hidden
    .iter_mut()
    .zip(model.hidden_weights.chunks_exact(inputs.len()))
    .zip(model.hidden_bias)
  {
    *node = layer(weights, bias, inputs).max(0.);
  }
  let mut outputs = [0.; N];
  for ((output, weights), &bias) in outputs
    .iter_mut()
    .zip(model.weights.chunks_exact(hidden.len()))
    .zip(model.bias)
  {
    let value = layer(weights, bias, hidden);
    *output = (f64::from(value * 512.) + 0.5) as i32 as f32 / 512.;
  }
  outputs
}

/// How likely each output says its label is.
fn shares<const N: usize>(outputs: [f32; N]) -> [f32; N] {
  let most = outputs.iter().copied().fold(f32::MIN, f32::max);
  let shares = outputs.map(|output| (output - most).max(-10.).exp());
  let sum: f32 = shares.iter().sum();
  shares.map(|share| share / sum)
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::av1::enc::frame::{AsRegion, Plane};
  use crate::av1::enc::partition::BlockSize::*;
  use crate::av1::enc::partition::PartitionType::*;

  const SIZES: [BlockSize; 3] = [BLOCK_16X16, BLOCK_32X32, BLOCK_64X64];

  /// Against the same models run by a C program with the tables of libaom.
  #[test]
  fn the_models_give_what_libaom_has() {
    let halves = [
      [
        -2001, 275, 225, -92, 331, 912, 977, 921, -1987, -1002, -587, -509,
        -1134, -618, -249, 149,
      ],
      [
        -2016, -999, 379, -755, -124, 537, 1094, 999, -757, -195, 504, 292,
        -634, 191, 483, 1144,
      ],
      [
        -2380, -342, 36, -49, 78, 867, 1101, 1659, -721, -61, 61, 450, -499,
        406, 652, 1531,
      ],
    ];
    let four = [[2852, -9543, -4924], [790, -818, -731], [1110, -3020, -2735]];
    let inputs = [3., 9., 0.45, 0.5, 0.6, 0.4, 0.25, 0.2, 0.3, 0.22];
    let scaled: [f32; 18] =
      std::array::from_fn(|i| ((i % 5) as f32 - 2.) * 0.5);
    let close = |found: &[f32], wanted: &[i32]| {
      for (found, &wanted) in found.iter().zip(wanted) {
        assert!((found * 512. - wanted as f32).abs() <= 1., "{wanted}");
      }
    };
    for (i, bsize) in SIZES.into_iter().enumerate() {
      let found: [f32; 16] = predict(divided_halves(bsize).unwrap(), &inputs);
      close(&found, &halves[i]);
      let found: [f32; 3] = predict(&strips(bsize).unwrap().model, &scaled);
      close(&found, &four[i]);
    }
    assert!(
      divided_halves(BLOCK_8X8).is_none() && strips(BLOCK_8X8).is_none()
    );
  }

  #[test]
  fn shapes_that_score_close_to_the_best_are_likely() {
    let mut scores = [-9.; 16];
    // The first shape alone, and the last two together.
    (scores[1], scores[12]) = (1., 2.2);
    let last_two = [false, false, true, true];
    assert_eq!(likely_halves(&scores, BLOCK_16X16), [true, false, true, true]);
    assert_eq!(likely_halves(&scores, BLOCK_32X32), last_two);
    scores[1] = 2.19;
    assert_eq!(likely_halves(&scores, BLOCK_32X32), [true, false, true, true]);
    assert_eq!(likely_halves(&scores, BLOCK_64X64), last_two);
    // No shape at all.
    scores[0] = 5.;
    assert_eq!(likely_halves(&scores, BLOCK_16X16), [false; 4]);
  }

  #[test]
  fn parts_that_cost_too_much_together_are_not_affordable() {
    let costs = PartCosts {
      partition: PARTITION_NONE,
      best: 875.,
      halves: [[500., 600.], [700., 0.]],
      quarters: [200., 199., 300., 100.],
    };
    // 600 + 200 + 199, 500 + 300 + 100, 0 + 200 + 300, 700 + 199 + 100
    assert_eq!(affordable_halves(&costs), [true; 4]);
    let quarters = [201., 199., 301., 100.];
    let costs = PartCosts { quarters, ..costs };
    assert_eq!(affordable_halves(&costs), [false, true, true, true]);
  }

  #[test]
  fn the_first_three_quarters_say_enough() {
    let found = [0, 1, 2, 3].map(whole_is_enough);
    assert_eq!(found, [true, true, true, false]);
  }

  #[test]
  fn the_variance_is_that_of_eight_bits() {
    let mut eight = Plane::<u8>::new(24, 16, 0, 0, 0, 0);
    let mut ten = Plane::<u16>::new(24, 16, 0, 0, 0, 0);
    for (y, row) in
      eight.mut_slice(Default::default()).rows_iter_mut().enumerate()
    {
      for (x, out) in row.iter_mut().enumerate() {
        *out = if (x / 4 + y) % 2 == 0 { 100 } else { 120 };
      }
    }
    for (row, from) in ten
      .mut_slice(Default::default())
      .rows_iter_mut()
      .zip(eight.as_region().rows_iter())
    {
      for (out, &v) in row.iter_mut().zip(from) {
        *out = u16::from(v) << 2;
      }
    }
    let size = (16, 16);
    assert_eq!(variance(&eight.as_region(), (0, 0), size, 8), 100);
    assert_eq!(variance(&ten.as_region(), (0, 0), size, 10), 100);
    assert_eq!(variance(&eight.as_region(), (0, 0), (4, 1), 8), 0);
    // Outside of the picture.
    assert_eq!(variance(&eight.as_region(), (0, 64), size, 8), 0);
    assert_eq!([0, 1, 100].map(bits), [0., 1., 7.]);
  }

  #[test]
  fn shapes_are_only_ruled_out_where_a_rule_applies() {
    let plane = Plane::<u8>::new(64, 64, 0, 0, 0, 0);
    let source = plane.as_region();
    let costs = PartCosts {
      partition: PARTITION_NONE,
      best: f64::MAX,
      halves: [[0.; 2]; 2],
      quarters: [0.; 4],
    };
    // Without a cost there is nothing to go by.
    let all =
      strips_to_search(&costs, BLOCK_16X16, &source, 8, true, BLOCK_4X4, 512);
    assert_eq!(all, [true; 2]);
    assert_eq!(
      halves_to_divide(&costs, BLOCK_16X16, &source, 8, true),
      [true; 4]
    );
    // A strip would be half as wide as the smallest block.
    let none =
      strips_to_search(&costs, BLOCK_16X16, &source, 8, true, BLOCK_8X8, 512);
    assert_eq!(none, [false; 2]);
  }
}
