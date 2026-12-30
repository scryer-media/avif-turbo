// SPDX-License-Identifier: BSD-3-Clause-Clear
//
// Derived from SVT-AV1-HDR at 22f52ae62
// (https://github.com/juliobbv-p/svt-av1-hdr):
//
// - `Source/Lib/Codec/rc_aq.c`: `svt_av1_convert_qindex_to_q_fp8`,
//   `svt_av1_compute_qdelta_fp`, `av1_get_deltaq_sb_variance_boost`,
//   `svt_av1_variance_adjust_qp` and `svt_av1_normalize_sb_delta_q`.
//   Copyright(c) 2026 Meta Platforms, Inc. and affiliates.
// - `Source/Lib/Codec/resource_coordination_process.c`: `get_delta_q_res`.
//   Copyright(c) 2019 Intel Corporation
// - `Source/Lib/Codec/pic_analysis_process.c`: the means and variances of
//   8x8 blocks.
//   Copyright(c) 2019 Intel Corporation
// - `Source/Lib/Codec/rc_process.c`: `def_kf_rd_multiplier`,
//   `svt_aom_compute_rd_mult_based_on_qindex`, and what `update_lambda` does
//   for a superblock with a quantizer of its own.
//   Copyright(c) 2019 Intel Corporation
//   Copyright (c) 2016, Alliance for Open Media. All rights reserved
//
// The Rust form follows that of scryer-rav1e at 45c14b07,
// `src/variance_boost.rs`.
// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// Changes made here:
// - Written in Rust, with only what `TUNE_IQ` uses: its curve for still
//   pictures, that for PQ, and the fifth octile.
// - The 8x8 blocks are measured as rows of the picture come in, and are
//   grouped into superblocks later. A superblock that the picture ends in
//   repeats its last blocks, not its last samples.
// - The resolution of the quantizers follows the index of the frame before
//   the boost, and not the number that the caller gave.
// - The multiplier of a superblock is given as a weight of its distortion.

//! Finer quantizers for the superblocks whose luma varies little.

use crate::av1::enc::quantize::{ac_q, dc_q};
use crate::av1::enc::rdo::DistortionScale;
use crate::av1::enc::tiling::{Area, PlaneRegion};
use crate::av1::enc::util::{CastFromPrimitive, Pixel};

/// The 8x8 blocks across a superblock.
const SB_BLOCKS: usize = 8;
/// The octile of the ordered variances that stands for a superblock.
const OCTILE: usize = 5;

/// The even rows of an 8x8 block of luma, as 8-bit samples.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BlockMeans {
  /// 256 times the mean.
  mean: u32,
  /// 65536 times the mean of the squares.
  square: u32,
}

/// Measures the 8x8 blocks of `luma`, which is as wide as a row of them.
pub(crate) fn measure<T: Pixel>(
  luma: &PlaneRegion<'_, T>, bit_depth: usize, blocks: &mut [BlockMeans],
) {
  let across = luma.rect().width >> 3;
  for (y, row) in blocks.chunks_mut(across).enumerate() {
    for (x, means) in row.iter_mut().enumerate() {
      let block = luma.subregion(Area::Rect {
        x: (x << 3) as isize,
        y: (y << 3) as isize,
        width: 8,
        height: 8,
      });
      let (mut sum, mut squares) = (0, 0);
      for y in (0..8).step_by(2) {
        for &sample in &block[y][..8] {
          let sample = u32::cast_from(sample) >> (bit_depth - 8);
          sum += sample;
          squares += sample * sample;
        }
      }
      *means = BlockMeans { mean: sum << 3, square: squares << 11 };
    }
  }
}

fn variance(mean: u64, square: u64) -> f64 {
  square.saturating_sub(mean * mean) as f64 / 65536.
}

/// What the boost of a superblock depends on.
#[derive(Clone, Copy, Debug)]
struct Superblock {
  /// The variances of its 8x8 blocks.
  variances: [f64; SB_BLOCKS * SB_BLOCKS],
  /// The variance of all of it.
  variance: f64,
  /// 256 times its mean.
  mean: f64,
}

impl Superblock {
  /// The superblock at `sbx` and `sby` of a picture of `w` by `h` blocks.
  fn new(
    blocks: &[BlockMeans], (w, h): (usize, usize), sbx: usize, sby: usize,
  ) -> Self {
    let mut variances = [0.; SB_BLOCKS * SB_BLOCKS];
    let (mut means, mut squares) = (0, 0);
    for (i, of_block) in variances.iter_mut().enumerate() {
      let x = (sbx * SB_BLOCKS + i % SB_BLOCKS).min(w - 1);
      let y = (sby * SB_BLOCKS + i / SB_BLOCKS).min(h - 1);
      let BlockMeans { mean, square } = blocks[y * w + x];
      let (mean, square) = (u64::from(mean), u64::from(square));
      *of_block = variance(mean, square);
      means += mean;
      squares += square;
    }
    let count = variances.len() as u64;
    let (mean, square) = (means / count, squares / count);
    Self { variances, variance: variance(mean, square), mean: mean as f64 }
  }
}

/// How the step falls with the variance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Curve {
  /// Curve 2, tuned on stills.
  Still,
  /// Curve 3, for samples coded with PQ.
  Pq,
}

impl Curve {
  /// How far apart the indices of two superblocks may be.
  fn range(self) -> i32 {
    match self {
      Self::Still => 80,
      Self::Pq => 120,
    }
  }
}

/// How much lower the quantizer index of a superblock is than `base`.
fn boost_of(
  base: u8, sb: &Superblock, bit_depth: usize, strength: usize, curve: Curve,
) -> i32 {
  let mut ordered = sb.variances;
  ordered.sort_by(f64::total_cmp);
  let mid = OCTILE * SB_BLOCKS - 1;
  let (low, high) = (mid - SB_BLOCKS, mid + SB_BLOCKS);
  let variance = (ordered[low] + 2. * ordered[mid] + ordered[high]) / 4.;

  let ratio = match curve {
    Curve::Still => {
      let bits = variance.max(1.).log2();
      (0.15 * strength as f64 * (10. - bits) + 1.).clamp(1., 8.)
    }
    Curve::Pq => {
      let bits = variance.max(0.25).log2();
      let strength = [0., 0.65, 1.1, 1.6, 2.5][strength];
      let mut ratio = 1.018_f64.powf(strength * (80. - 10. * bits));
      // The darker, the less, but not for a superblock of mixed content.
      if sb.mean <= 25000. && sb.variance <= 256. {
        let dark = 0.25 + 0.75 * (sb.mean / 25000.).powi(2);
        ratio = (ratio - 1.) * dark + 1.;
      }
      ratio.clamp(1., 14.)
    }
  };

  let shift = match bit_depth {
    8 => 6,
    10 => 4,
    _ => 3,
  };
  let step = |index: u8| i32::from(ac_q(index, 0, bit_depth).get()) << shift;
  let index_of = |target: i32| {
    let index = (0..255).find(|&i| step(i) >= target).unwrap_or(254);
    i32::from(index)
  };
  let from = step(base);
  let finer = index_of(from) - index_of((f64::from(from) / ratio) as i32);
  let base = i32::from(base);
  let boost = match curve {
    Curve::Still => (base + 544) * finer / (255 + 1024),
    Curve::Pq => (base + 2000) * finer / (255 + 2000),
  };
  boost.min(curve.range())
}

/// Lowers `base` by each of `boosts`, and centres the frame's index among
/// the results. Gives both.
fn centre(base: u8, boosts: &[i32], curve: Curve) -> (Vec<u8>, u8) {
  let range = curve.range();
  let boosted = |boost: &i32| (i32::from(base) - boost).clamp(1, 255);
  let least = boosts.iter().map(boosted).min().unwrap_or(base.into());
  let most = boosts.iter().map(boosted).max().unwrap_or(base.into());
  let base = least + ((most - least).min(range) >> 1);
  let indices = boosts.iter().map(|boost| {
    let offset = (boosted(boost) - base).clamp(-range >> 1, range >> 1);
    (base + offset).clamp(1, 255) as u8
  });
  (indices.collect(), base as u8)
}

/// The binary logarithm of the distance between the indices that can be
/// coded.
fn resolution(base: u8) -> u8 {
  match base {
    160.. => 3,
    120.. => 2,
    80.. => 1,
    _ => 0,
  }
}

/// Moves `index` to one that lies a multiple of the resolution from `base`.
fn round_to(index: u8, base: u8, res_log2: u8) -> u8 {
  if res_log2 == 0 {
    return index;
  }
  let res = 1 << res_log2;
  let rest = i32::from(base) & (res - 1);
  let index = (i32::from(index) + res - rest - res / 2).clamp(1, 255);
  match (index & -res) + rest {
    0 => res as u8,
    index => index as u8,
  }
}

/// The multiplier of rate at a quantizer index.
pub(crate) fn rate_multiplier(index: u8, bit_depth: usize) -> i64 {
  let q = f64::from(dc_q(index, 0, bit_depth).get());
  let multiplier = ((3.3 + 0.0015 * q) * q * q) as i64;
  let multiplier = match bit_depth {
    8 => multiplier,
    10 => (multiplier + 8) >> 4,
    _ => (multiplier + 128) >> 8,
  };
  multiplier.max(1)
}

/// What the distortion of a superblock counts, so that the multiplier of the
/// frame stands for its own.
pub(crate) fn weight(
  index: u8, base: u8, bit_depth: usize,
) -> DistortionScale {
  let factor = match i32::from(index) - i32::from(base) {
    ..=-8 => 90,
    -7..=-1 => 115,
    0 => 128,
    1..=8 => 135,
    _ => 150,
  };
  let own = (rate_multiplier(index, bit_depth) * factor) >> 7;
  let frame = rate_multiplier(base, bit_depth);
  DistortionScale::new(frame as u64, own.max(1) as u64)
}

/// The quantizers of a boosted frame.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Boosted {
  /// The index of the frame.
  pub base: u8,
  /// That of every superblock, each a multiple of `1 << res_log2` from
  /// `base`.
  pub indices: Vec<u8>,
  pub res_log2: u8,
  /// How many times larger the multiplier of rate is than at the index
  /// before the boost.
  pub lambda: f64,
}

/// Boosts the superblocks of a frame of `size` 8x8 blocks, whose quantizer
/// index would be `base`. The strength is from 1 to 4.
pub(crate) fn boost(
  blocks: &[BlockMeans], size: (usize, usize), base: u8, bit_depth: usize,
  strength: u8, pq: bool,
) -> Boosted {
  let curve = if pq { Curve::Pq } else { Curve::Still };
  let strength = usize::from(strength.clamp(1, 4));
  let (across, down) =
    (size.0.div_ceil(SB_BLOCKS), size.1.div_ceil(SB_BLOCKS));
  let boosts: Vec<_> = (0..across * down)
    .map(|i| Superblock::new(blocks, size, i % across, i / across))
    .map(|sb| boost_of(base, &sb, bit_depth, strength, curve))
    .collect();
  let (mut indices, centred) = centre(base, &boosts, curve);
  let res_log2 = resolution(base);
  for index in &mut indices {
    *index = round_to(*index, centred, res_log2);
  }
  let multiplier = |index| rate_multiplier(index, bit_depth) as f64;
  let lambda = multiplier(centred) / multiplier(base);
  Boosted { base: centred, indices, res_log2, lambda }
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::av1::enc::frame::{AsRegion, Plane};

  fn even(variance: f64, mean: f64) -> Superblock {
    Superblock { variances: [variance; 64], variance, mean }
  }

  #[test]
  fn the_less_a_superblock_varies_the_finer_it_is() {
    for depth in [8, 10, 12] {
      for curve in [Curve::Still, Curve::Pq] {
        let boost =
          |variance| boost_of(120, &even(variance, 30000.), depth, 3, curve);
        assert_eq!(boost(1024.), 0);
        let boosts = [256., 64., 16., 4., 1.].map(boost);
        assert!(boosts.is_sorted(), "{curve:?} {boosts:?}");
        assert!(boosts[4] > boosts[0] && boosts[4] <= curve.range());
      }
    }
  }

  #[test]
  fn dark_superblocks_of_pq_are_boosted_less() {
    let boost = |mean, curve| boost_of(120, &even(1., mean), 10, 3, curve);
    assert!(boost(2000., Curve::Pq) < boost(30000., Curve::Pq));
    assert_eq!(boost(2000., Curve::Still), boost(30000., Curve::Still));
    let mixed = Superblock { variance: 300., ..even(1., 2000.) };
    let boost_mixed = boost_of(120, &mixed, 10, 3, Curve::Pq);
    assert_eq!(boost_mixed, boost(30000., Curve::Pq));
  }

  #[test]
  fn the_frame_is_centred_among_its_superblocks() {
    let still = |base, boosts: &[i32]| centre(base, boosts, Curve::Still);
    assert_eq!(still(200, &[0, 10, 100]), (vec![180, 180, 100], 140));
    assert_eq!(still(200, &[0, 10, 30]), (vec![200, 190, 170], 185));
    assert_eq!(still(20, &[0, 30]), (vec![20, 1], 10));
    assert_eq!(still(90, &[7]), (vec![83], 83));
  }

  #[test]
  fn indices_can_be_coded_from_the_frame() {
    let rounded = [142, 141, 137, 134, 130, 3].map(|i| round_to(i, 142, 3));
    assert_eq!(rounded, [142, 142, 134, 134, 134, 6]);
    assert_eq!(round_to(1, 120, 3), 8);
    for res_log2 in 0..=3 {
      for base in 1..=255 {
        for index in 1..=255 {
          let to = round_to(index, base, res_log2);
          assert!(to > 0);
          assert_eq!(to.abs_diff(base) % (1 << res_log2), 0);
        }
      }
    }
  }

  #[test]
  fn a_finer_superblock_counts_more() {
    for depth in [8, 10, 12] {
      let weight = |index| weight(index, 100, depth).0;
      assert_eq!(weight(100), DistortionScale::default().0);
      let weights = [150, 105, 100, 95, 60].map(weight);
      assert!(weights.is_sorted_by(|a, b| a < b), "{weights:?}");
    }
  }

  #[test]
  fn flat_superblocks_are_finer_than_busy_ones_at_every_depth() {
    fn indices<T: Pixel>(depth: usize) -> Boosted {
      // Two superblocks and a part of a third, the first of them flat.
      let (width, height) = (136, 72);
      let mut luma = Plane::<T>::new(width, height, 0, 0, 0, 0);
      let stride = luma.cfg.stride;
      let rows = luma.data_origin_mut().chunks_mut(stride);
      for (y, row) in rows.take(height).enumerate() {
        for (x, sample) in row[..width].iter_mut().enumerate() {
          let level = if x < 64 { 90 } else { (x * 83 + y * 47) % 251 };
          *sample = T::cast_from((level as u16) << (depth - 8));
        }
      }
      let mut blocks = vec![BlockMeans::default(); 17 * 9];
      let whole = Area::Rect { x: 0, y: 0, width, height };
      measure(&luma.region(whole), depth, &mut blocks);
      assert_eq!(blocks[0], BlockMeans { mean: 90 << 8, square: 8100 << 16 });
      boost(&blocks, (17, 9), 130, depth, 3, false)
    }
    let boosted = indices::<u8>(8);
    assert_eq!(boosted.res_log2, 2);
    let [flat, busy, edge, below, ..] = boosted.indices[..] else { panic!() };
    assert!(flat < boosted.base && boosted.base < busy, "{boosted:?}");
    assert_eq!((flat, busy), (below, edge));
    assert!(boosted.lambda < 1.);
    // The steps of deeper samples are not quite in proportion, and the
    // indices are rounded to multiples of 4.
    for (deep, index) in indices::<u16>(10).indices.iter().zip(boosted.indices)
    {
      assert!(deep.abs_diff(index) <= 8, "{deep} {index}");
    }
  }
}
