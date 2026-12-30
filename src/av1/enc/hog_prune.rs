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
//   av1/encoder/intra_mode_search_utils.h (av1_intra_hog_model_bias,
//   av1_intra_hog_model_weights, get_hist_bin_idx, collect_hog_data,
//   prune_intra_mode_with_hog)
//   av1/encoder/intra_mode_search.c (the threshold of key frames)
//   av1/encoder/ml.c (av1_nn_predict for one layer, av1_nn_output_prec_reduce)
// Copyright (c) 2016, 2020, Alliance for Open Media. All rights reserved.
//
// Changed here: written in Rust. The gradients are those of the block alone,
// computed when it is searched, and not kept for a superblock. The weights,
// the bias and the limits of the bins are copied exactly.

//! Leaves directional modes out of the search that the gradients of the source
//! speak against.

use crate::av1::enc::predict::PredictionMode;
use crate::av1::enc::tiling::PlaneRegion;
use crate::av1::enc::util::{CastFromPrimitive, Pixel};

const BINS: usize = 32;
const DIRECTIONS: usize = 8;

/// A direction that scores no more than this is left out.
// libaom: thresh[] of av1_rd_pick_intra_sby_mode, intra_pruning_with_hog = 1
const THRESHOLD: f32 = -1.2;

/// The largest slope of each bin but the last, times 2^16.
// libaom: thresholds of get_hist_bin_idx
const SLOPES: [i32; BINS] = [
  -1334015,
  -441798,
  -261605,
  -183158,
  -138560,
  -109331,
  -88359,
  -72303,
  -59392,
  -48579,
  -39272,
  -30982,
  -23445,
  -16400,
  -9715,
  -3194,
  3227,
  9748,
  16433,
  23478,
  31015,
  39305,
  48611,
  59425,
  72336,
  88392,
  109364,
  138593,
  183191,
  261638,
  441831,
  i32::MAX,
];

// The digits are libaom's.
#[allow(clippy::excessive_precision)]
const BIAS: [f32; DIRECTIONS] = [
  0.450578, 0.695518, -0.717944, -0.639894, -0.602019, -0.453454, 0.055857,
  -0.465480,
];

/// By direction, from `V_PRED` to `D67_PRED`, and by bin.
#[rustfmt::skip]
// The digits are libaom's.
#[allow(clippy::excessive_precision)]
const WEIGHTS: [[f32; BINS]; DIRECTIONS] = [
  // V
  [
    -3.076402, -3.757063, -3.275266, -3.180665, -3.452105, -3.216593,
    -2.871212, -3.134296, -1.822324, -2.401411, -1.541016, -1.195322,
    -0.434156, 0.322868, 2.260546, 3.368715, 3.989290, 3.308487,
    2.277893, 0.923793, 0.026412, -0.385174, -0.718622, -1.408867,
    -1.050558, -2.323941, -2.225827, -2.585453, -3.054283, -2.875087,
    -2.985709, -3.447155,
  ],
  // H
  [
    3.758139, 3.204353, 2.170998, 0.826587, -0.269665, -0.702068,
    -1.085776, -2.175249, -1.623180, -2.975142, -2.779629, -3.190799,
    -3.521900, -3.375480, -3.319355, -3.897389, -3.172334, -3.594528,
    -2.879132, -2.547777, -2.921023, -2.281844, -1.818988, -2.041771,
    -0.618268, -1.396458, -0.567153, -0.285868, -0.088058, 0.753494,
    2.092413, 3.215266,
  ],
  // D45
  [
    -3.300277, -2.748658, -2.315784, -2.423671, -2.257283, -2.269583,
    -2.196660, -2.301076, -2.646516, -2.271319, -2.254366, -2.300102,
    -2.217960, -2.473300, -2.116866, -2.528246, -3.314712, -1.701010,
    -0.589040, -0.088077, 0.813112, 1.702213, 2.653045, 3.351749,
    3.243554, 3.199409, 2.437856, 1.468854, 0.533039, -0.099065,
    -0.622643, -2.200732,
  ],
  // D135
  [
    -4.228861, -2.875263, -1.273956, -0.433280, 0.803771, 1.975043,
    3.179528, 3.939064, 3.454379, 3.689386, 3.116411, 1.970991,
    0.798406, -0.628514, -1.252546, -2.825176, -4.090178, -3.777448,
    -3.227314, -3.479403, -3.320569, -3.159372, -2.729202, -2.722341,
    -3.054913, -2.742923, -2.612703, -2.662632, -2.907314, -3.117794,
    -3.102660, -3.970972,
  ],
  // D113
  [
    -4.891357, -3.935582, -3.347758, -2.721924, -2.219011, -1.702391,
    -0.866529, -0.153743, 0.107733, 1.416882, 2.572884, 3.607755,
    3.974820, 3.997783, 2.970459, 0.791687, -1.478921, -1.228154,
    -1.216955, -1.765932, -1.951003, -1.985301, -1.975881, -1.985593,
    -2.422371, -2.419978, -2.531288, -2.951853, -3.071380, -3.277027,
    -3.373539, -4.462010,
  ],
  // D157
  [
    -0.967888, 0.805524, 2.794130, 3.685984, 3.745195, 3.252444,
    2.316108, 1.399146, -0.136519, -0.162811, -1.004357, -1.667911,
    -1.964662, -2.937579, -3.019533, -3.942766, -5.102767, -3.882073,
    -3.532027, -3.451956, -2.944015, -2.643064, -2.529872, -2.077290,
    -2.809965, -1.803734, -1.783593, -1.662585, -1.415484, -1.392673,
    -0.788794, -1.204819,
  ],
  // D203
  [
    -1.998864, -1.182102, -0.892110, -1.317415, -1.359112, -1.522867,
    -1.468552, -1.779072, -2.332959, -2.160346, -2.329387, -2.631259,
    -2.744936, -3.052494, -2.787363, -3.442548, -4.245075, -3.032172,
    -2.061609, -1.768116, -1.286072, -0.706587, -0.192413, 0.386938,
    0.716997, 1.481393, 2.216702, 2.737986, 3.109809, 3.226084,
    2.490098, -0.095827,
  ],
  // D67
  [
    -3.864816, -3.507248, -3.128925, -2.908251, -2.883836, -2.881411,
    -2.524377, -2.624478, -2.399573, -2.367718, -1.918255, -1.926277,
    -1.694584, -1.723790, -0.966491, -1.183115, -1.430687, 0.872896,
    2.766550, 3.610080, 3.578041, 3.334928, 2.586680, 1.895721,
    1.122195, 0.488519, -0.140689, -0.799076, -1.222860, -1.502437,
    -1.900969, -3.206816,
  ],
];

#[cfg(test)]
thread_local! {
  /// How many modes this thread left out by the gradients.
  pub(crate) static MODES_RULED_OUT: std::cell::Cell<usize> =
    const { std::cell::Cell::new(0) };
}

/// The directional modes that a block is not worth searching.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnlikelyModes([bool; DIRECTIONS]);

impl UnlikelyModes {
  /// `source` is the luma of the block, `width` by `height` of which lie in
  /// the picture.
  pub fn of<T: Pixel>(
    source: &PlaneRegion<'_, T>, width: usize, height: usize,
  ) -> Self {
    let gradients = histogram(source, width, height);
    UnlikelyModes(scores(&gradients).map(|score| score <= THRESHOLD))
  }

  pub fn contains(&self, mode: PredictionMode) -> bool {
    let unlikely = mode.is_directional()
      && self.0[mode as usize - PredictionMode::V_PRED as usize];
    #[cfg(test)]
    MODES_RULED_OUT.set(MODES_RULED_OUT.get() + usize::from(unlikely));
    unlikely
  }
}

/// The bin of a gradient whose `dx` is not zero.
fn bin(dx: i32, dy: i32) -> usize {
  let slope = dy * (1 << 16) / dx;
  SLOPES.partition_point(|&limit| limit < slope)
}

/// How much of the gradient of a block lies in each direction. All zero where
/// there is none, or no sample has neighbours on every side.
fn histogram<T: Pixel>(
  source: &PlaneRegion<'_, T>, width: usize, height: usize,
) -> [f32; BINS] {
  let mut sums = [0u32; BINS];
  let mut upright = 0;
  let mut total = 0;
  for y in 1..height.max(1) - 1 {
    let [above, row, below] = [y - 1, y, y + 1].map(|y| &source[y][..width]);
    for x in 1..width.max(1) - 1 {
      let at = |row: &[T], x: usize| i32::cast_from(row[x]);
      let column = |x| at(above, x) + 2 * at(row, x) + at(below, x);
      let line = |row| at(row, x - 1) + 2 * at(row, x) + at(row, x + 1);
      let dx = column(x + 1) - column(x - 1);
      let dy = line(below) - line(above);
      let size = dx.unsigned_abs() + dy.unsigned_abs();
      total += size;
      if dx == 0 {
        upright += size;
      } else {
        sums[bin(dx, dy)] += size;
      }
    }
  }
  if total == 0 {
    return [0.; BINS];
  }
  // An infinite slope belongs to both ends.
  sums[0] += upright / 2;
  sums[BINS - 1] += upright / 2;
  let total = 0.1 + total as f32;
  sums.map(|sum| sum as f32 / total)
}

/// What the model makes of each direction.
fn scores(gradients: &[f32; BINS]) -> [f32; DIRECTIONS] {
  std::array::from_fn(|direction| {
    let mut score = BIAS[direction];
    for (weight, gradient) in WEIGHTS[direction].iter().zip(gradients) {
      score += weight * gradient;
    }
    // Fewer digits, for the same answer from any order of the sum.
    ((f64::from(score) * 512. + 0.5) as i32) as f32 / 512.
  })
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::av1::enc::frame::Plane;
  use crate::av1::enc::tiling::Rect;
  use PredictionMode::*;

  fn with<T: Pixel, R>(
    side: usize, f: impl Fn(usize, usize) -> usize,
    see: impl Fn(&PlaneRegion<'_, T>) -> R,
  ) -> R {
    let mut plane = Plane::<T>::new(side, side, 0, 0, 0, 0);
    let stride = plane.cfg.stride;
    for y in 0..side {
      for x in 0..side {
        plane.data_origin_mut()[y * stride + x] = T::cast_from(f(x, y) as u16);
      }
    }
    let rect = Rect { x: 0, y: 0, width: side, height: side };
    see(&PlaneRegion::new(&plane, rect))
  }

  #[test]
  fn slopes_fall_in_the_bins_of_libaom() {
    for ((dx, dy), expected) in [
      ((1, 0), 16),
      ((-1, 0), 16),
      ((5, 5), 24),
      ((-5, 5), 8),
      ((1, 100), 31),
      ((1, -100), 0),
      ((100, 1), 16),
      ((2, 1), 21),
      ((1, 2), 27),
      ((-2, 1), 11),
      // The largest there is at 12 bits.
      ((1, 4 * 4095), 31),
      ((1, -4 * 4095), 0),
    ] {
      assert_eq!(bin(dx, dy), expected, "{dx}, {dy}");
    }
  }

  /// A ramp has one gradient, of 8 times its step, at each of the 14x14 inner
  /// samples of a 16x16 block.
  #[test]
  fn a_ramp_fills_the_bins_of_its_direction() {
    let of = |f: fn(usize, usize) -> usize| {
      with::<u8, _>(16, f, |source| histogram(source, 16, 16))
    };
    let only = |bins: &[(usize, f32)]| {
      let mut all = [0.; BINS];
      for &(bin, share) in bins {
        all[bin] = share;
      }
      all
    };
    let ramp = 14. * 14. * 4. * 8.;
    let whole = ramp / (ramp + 0.1);
    assert_eq!(of(|x, _| 4 * x), only(&[(16, whole)]));
    // Along both axes the sizes of the two gradients add up.
    let both = 2. * ramp / (2. * ramp + 0.1);
    assert_eq!(of(|x, y| 4 * (x + y)), only(&[(24, both)]));
    assert_eq!(of(|x, y| 64 + 4 * x - 4 * y), only(&[(8, both)]));
    let half = ramp / 2. / (ramp + 0.1);
    assert_eq!(of(|_, y| 4 * y), only(&[(0, half), (31, half)]));
    assert_eq!(of(|_, _| 7), [0.; BINS]);
  }

  /// The scores, times 512, that the tables of libaom give by hand.
  #[test]
  fn the_model_scores_as_libaom_does() {
    type Case = (fn(usize, usize) -> usize, [i32; DIRECTIONS]);
    let cases: [Case; 5] = [
      (|_, _| 7, [231, 356, -367, -327, -307, -231, 29, -237]),
      (|x, _| 4 * x, [2273, -1267, -2064, -2421, -1064, -2844, -2144, -970]),
      (|_, y| 4 * y, [-1438, 2141, -1775, -2426, -2702, -787, -507, -2048]),
      (|x, y| 4 * (x + y), [-306, 40, 1293, -1891, -1547, -1670, 396, 336]),
      (
        |x, y| 64 + 4 * x - 4 * y,
        [-701, -474, -1722, 1441, -252, -301, -1165, -1466],
      ),
    ];
    for (f, expected) in cases {
      let found =
        with::<u8, _>(16, f, |source| scores(&histogram(source, 16, 16)));
      for (found, expected) in found.iter().zip(expected) {
        // The last digit may round either way.
        assert!((found * 512. - expected as f32).abs() <= 1., "{expected}");
      }
    }
  }

  #[test]
  fn clear_directions_leave_the_others_out() {
    fn left<T: Pixel>(
      f: impl Fn(usize, usize) -> usize, size: (usize, usize),
    ) -> Vec<PredictionMode> {
      let unlikely = with::<T, _>(16, f, |source| {
        UnlikelyModes::of(source, size.0, size.1)
      });
      [
        DC_PRED, V_PRED, H_PRED, D45_PRED, D135_PRED, D113_PRED, D157_PRED,
        D203_PRED, D67_PRED, PAETH_PRED,
      ]
      .into_iter()
      .filter(|&mode| !unlikely.contains(mode))
      .collect()
    }
    // Columns are predicted from above, and rows from the left.
    let columns = |x: usize, _: usize| 4 * x;
    let rows = |_: usize, y: usize| 4 * y;
    let whole = (16, 16);
    assert_eq!(left::<u8>(columns, whole), [DC_PRED, V_PRED, PAETH_PRED]);
    let kept = [DC_PRED, H_PRED, D203_PRED, PAETH_PRED];
    assert_eq!(left::<u8>(rows, whole), kept);
    // The scale of the samples makes no difference to speak of.
    assert_eq!(left::<u16>(|x, y| 16 * rows(x, y), whole), kept);
    // Nothing is known of a flat block, or of one with no inner samples.
    assert_eq!(left::<u8>(|_, _| 9, whole).len(), 10);
    assert_eq!(left::<u8>(columns, (2, 16)).len(), 10);
    assert_eq!(left::<u8>(columns, (16, 1)).len(), 10);
  }
}
