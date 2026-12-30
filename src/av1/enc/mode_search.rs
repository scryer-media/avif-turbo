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
//   av1/encoder/intra_mode_search.h (set_y_mode_and_delta_angle)
//   av1/encoder/intra_mode_search.c (uv_rd_search_mode_order,
//   rd_pick_intra_angle_sbuv, av1_rd_pick_intra_sbuv_mode)
// Copyright (c) 2016, 2020, Alliance for Open Media. All rights reserved.
//
// Changed here: written in Rust, with costs in floating point. Costs are those
// of the whole block, so the caller names the part that chroma has nothing to
// do with. Chroma from luma is not in the list: the caller weighs it after the
// other modes, where libaom has it second.

//! The luma and chroma modes that the wide search goes through, and in which
//! order.

use crate::av1::enc::context::MAX_ANGLE_DELTA;
use crate::av1::enc::predict::PredictionMode::{self, *};

/// How many luma modes there are, counting each angle.
// libaom: LUMA_MODE_COUNT
pub const LUMA_MODES: usize = 61;

// libaom: luma_mode_order, up to INTRA_MODE_END
const LUMA_ORDER: [PredictionMode; 13] = [
  DC_PRED,
  H_PRED,
  V_PRED,
  SMOOTH_PRED,
  PAETH_PRED,
  SMOOTH_V_PRED,
  SMOOTH_H_PRED,
  D135_PRED,
  D203_PRED,
  D157_PRED,
  D67_PRED,
  D113_PRED,
  D45_PRED,
];

// libaom: luma_mode_order, after INTRA_MODE_END
const TURNED_ORDER: [PredictionMode; 8] = [
  V_PRED, H_PRED, D45_PRED, D135_PRED, D113_PRED, D157_PRED, D203_PRED,
  D67_PRED,
];

// libaom: uv_rd_search_mode_order
pub(crate) const CHROMA_ORDER: [PredictionMode; 13] = [
  DC_PRED,
  H_PRED,
  V_PRED,
  SMOOTH_PRED,
  PAETH_PRED,
  SMOOTH_V_PRED,
  SMOOTH_H_PRED,
  D135_PRED,
  D203_PRED,
  D157_PRED,
  D67_PRED,
  D113_PRED,
  D45_PRED,
];

#[cfg(test)]
thread_local! {
  /// What the wide search of this thread chose: how often a chroma mode that
  /// is neither that of luma nor DC, and how often an angle of a luma mode that
  /// was not the best mode without one.
  pub(crate) static WIDE_CHOICES: std::cell::Cell<[usize; 2]> =
    const { std::cell::Cell::new([0; 2]) };
  /// How many blocks this thread coded with such a chroma mode, of the picture
  /// and of its search.
  pub(crate) static CHROMA_OF_ITS_OWN: std::cell::Cell<usize> =
    const { std::cell::Cell::new(0) };
}

/// Whether chroma has a mode that only a search of its own finds.
#[cfg(test)]
pub(crate) fn is_of_its_own(
  chroma: PredictionMode, luma: PredictionMode,
) -> bool {
  chroma != luma && chroma != DC_PRED && !chroma.is_cfl()
}

/// Every luma mode with its angle delta, in the order of the search. The
/// deltas come after all modes without one, if the block may have any.
pub fn luma_modes(angles: bool) -> impl Iterator<Item = (PredictionMode, i8)> {
  let most = MAX_ANGLE_DELTA as i8;
  let turned = TURNED_ORDER.into_iter().flat_map(move |mode| {
    (-most..=most).filter(|&delta| delta != 0).map(move |delta| (mode, delta))
  });
  let turned = angles.then_some(turned).into_iter().flatten();
  LUMA_ORDER.into_iter().map(|mode| (mode, 0)).chain(turned)
}

/// Weighs every chroma mode but chroma from luma.
///
/// `weigh` gives the cost of the block with a mode and an angle delta, or
/// `None` once that is known to reach its last argument. It is what remembers
/// the best. `apart` is the part of every cost that chroma has nothing to do
/// with, and `budget` is what the block may cost.
pub fn search_chroma(
  angles: bool, apart: f64, budget: f64,
  mut weigh: impl FnMut(PredictionMode, i8, f64) -> Option<f64>,
) {
  let mut best = budget;
  let mut weigh = |mode, delta, bound, best: &mut f64| {
    let cost = weigh(mode, delta, bound).unwrap_or(f64::INFINITY);
    *best = best.min(cost);
    cost
  };
  // The best cost, and this part of that of chroma.
  let above = |best: f64, part: f64| best + (best - apart) * part;
  for mode in CHROMA_ORDER {
    if !(mode.is_directional() && angles) {
      weigh(mode, 0, best, &mut best);
      continue;
    }
    let first = weigh(mode, 0, above(best, 1. / 8.), &mut best);
    if first == f64::INFINITY {
      continue;
    }
    // By size of the delta, to the one side and to the other.
    let mut costs = [[f64::INFINITY; 2]; MAX_ANGLE_DELTA + 2];
    costs[0] = [first; 2];
    for (side, sign) in [1, -1].into_iter().enumerate() {
      costs[2][side] = weigh(mode, 2 * sign, above(best, 1. / 32.), &mut best);
    }
    // An odd delta needs a neighbour that comes near the best.
    for size in [1, 3] {
      for (side, sign) in [1, -1].into_iter().enumerate() {
        let near = above(best, 1. / 32.);
        if costs[size - 1][side] <= near || costs[size + 1][side] <= near {
          weigh(mode, size as i8 * sign, best, &mut best);
        }
      }
    }
  }
}

#[cfg(test)]
mod test {
  use super::*;

  #[test]
  fn every_luma_mode_and_angle_comes_once() {
    let all: Vec<_> = luma_modes(true).collect();
    assert_eq!(all.len(), LUMA_MODES);
    for (i, one) in all.iter().enumerate() {
      assert!(!all[..i].contains(one), "{one:?}");
      assert_eq!(one.1 != 0, i >= 13, "{one:?}");
      assert!(one.1 == 0 || one.0.is_directional(), "{one:?}");
    }
    assert_eq!(all[13..16], [(V_PRED, -3), (V_PRED, -2), (V_PRED, -1)]);
    assert_eq!(luma_modes(false).collect::<Vec<_>>(), all[..13]);
  }

  /// What is weighed when these are the costs, of which 1000 are not those of
  /// chroma.
  fn weighed(
    angles: bool, cost: impl Fn(PredictionMode, i8) -> f64,
  ) -> Vec<(PredictionMode, i8)> {
    let mut seen = Vec::new();
    search_chroma(angles, 1000., f64::INFINITY, |mode, delta, bound| {
      seen.push((mode, delta));
      Some(cost(mode, delta)).filter(|&cost| cost < bound)
    });
    seen
  }

  #[test]
  fn chroma_modes_near_the_best_are_turned() {
    // All cost the same, so all are weighed.
    let all = weighed(true, |_, _| 1320.);
    assert_eq!(all.len(), 5 + 8 * 7);
    let modes = weighed(false, |_, _| 1320.);
    assert_eq!(modes, CHROMA_ORDER.map(|mode| (mode, 0)));

    // One direction is within an eighth of the best chroma, and gets better
    // the further it is turned to one side.
    let turned = weighed(true, |mode, delta| match mode {
      DC_PRED => 1320.,
      D67_PRED => 1350. - 20. * f64::from(delta),
      _ => 2000.,
    });
    let turned: Vec<_> =
      turned.into_iter().filter(|(mode, _)| *mode == D67_PRED).collect();
    // 1 has 2 beside it, and so has 3. Nothing on the other side comes near.
    assert_eq!(turned, [0, 2, -2, 1, 3].map(|delta| (D67_PRED, delta)));
  }

  #[test]
  fn chroma_modes_far_from_the_best_are_not_turned() {
    let seen = weighed(true, |mode, _| match mode {
      DC_PRED => 1320.,
      _ => 1361.,
    });
    assert_eq!(seen, CHROMA_ORDER.map(|mode| (mode, 0)));
  }

  #[test]
  fn nothing_above_the_budget_is_the_best() {
    let mut bounds = Vec::new();
    search_chroma(false, 100., 500., |_, _, bound| {
      bounds.push(bound);
      Some(600.)
    });
    assert_eq!(bounds, [500.; 13]);
  }
}
