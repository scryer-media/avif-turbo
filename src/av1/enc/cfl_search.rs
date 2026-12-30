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
//   av1/encoder/intra_mode_search.c (cfl_pick_plane_rd,
//   cfl_rd_pick_alpha_multi)
//   av1/encoder/speed_features.c (cfl_search_range)
// Copyright (c) 2016, Alliance for Open Media. All rights reserved.
//
// Changed here: written in Rust. The search begins at the factors that leave
// the least squared error, where libaom begins at those that leave the least
// transformed differences. Both planes are coded at once, each at its own
// factor. A block is given up when it costs too much at the first pair.

//! How much of its luma each chroma plane of a block is predicted from, by
//! what coding the block costs.

use arrayvec::ArrayVec;

/// The largest factor either way, in eighths.
const MOST: i16 = 16;

/// How far from where the search begins the factors are weighed, the nearest
/// first.
// libaom: cfl_search_range, which counts the first
const STEPS: [i16; 4] = [1, 2, -1, -2];

#[cfg(test)]
thread_local! {
  /// How often this thread chose other factors than those it began at.
  pub(crate) static MOVED_FACTORS: std::cell::Cell<usize> =
    const { std::cell::Cell::new(0) };
}

/// The factors of both planes that cost the least together, near `first`, or
/// `None` if that costs `bound` or more.
///
/// `weigh` gives what each plane costs at its factor, and `naming` what the
/// two take to be named. A block may not have zero for both.
// libaom: cfl_rd_pick_alpha_multi
pub(crate) fn cheapest(
  first: [i16; 2], bound: f64, mut weigh: impl FnMut([i16; 2]) -> [f64; 2],
  naming: impl Fn([i16; 2]) -> f64,
) -> Option<[i16; 2]> {
  type Weighed = ArrayVec<(i16, f64), { STEPS.len() + 1 }>;
  let mut planes: [Weighed; 2] = Default::default();
  let mut least = f64::INFINITY;
  for step in std::iter::once(0).chain(STEPS) {
    let inside = first.map(|factor| (factor + step).abs() <= MOST);
    if inside == [false; 2] {
      continue;
    }
    let factors: [i16; 2] =
      std::array::from_fn(|p| first[p] + if inside[p] { step } else { 0 });
    let costs = weigh(factors);
    if step == 0 {
      least = costs[0] + costs[1] + naming(first);
      if least >= bound {
        return None;
      }
    }
    for p in 0..2 {
      if inside[p] {
        planes[p].push((factors[p], costs[p]));
      }
    }
  }
  let mut best = first;
  for &(u, u_cost) in &planes[0] {
    for &(v, v_cost) in &planes[1] {
      let coded = u_cost + v_cost;
      if (u, v) == (0, 0) || coded >= least {
        continue;
      }
      let cost = coded + naming([u, v]);
      if cost < least {
        (best, least) = ([u, v], cost);
      }
    }
  }
  #[cfg(test)]
  if best != first {
    MOVED_FACTORS.set(MOVED_FACTORS.get() + 1);
  }
  Some(best)
}

#[cfg(test)]
mod test {
  use super::*;

  /// What is weighed, and what wins.
  fn searched(
    first: [i16; 2], bound: f64, least: [i16; 2],
    naming: impl Fn([i16; 2]) -> f64,
  ) -> (Vec<[i16; 2]>, Option<[i16; 2]>) {
    let mut seen = Vec::new();
    let weigh = |factors: [i16; 2]| {
      seen.push(factors);
      std::array::from_fn(|p| f64::from((factors[p] - least[p]).pow(2)))
    };
    let best = cheapest(first, bound, weigh, naming);
    (seen, best)
  }

  #[test]
  fn each_plane_has_its_own_factor() {
    let (seen, best) = searched([4, -3], 100., [6, -4], |_| 0.);
    assert_eq!(seen, [[4, -3], [5, -2], [6, -1], [3, -4], [2, -5]]);
    assert_eq!(best, Some([6, -4]));
  }

  #[test]
  fn what_the_factors_take_to_be_named_counts() {
    // Every other pair takes more than the error it saves.
    let naming = |pair: [i16; 2]| if pair == [4, -3] { 0. } else { 9. };
    assert_eq!(searched([4, -3], 100., [6, -4], naming).1, Some([4, -3]));
  }

  #[test]
  fn factors_stay_in_range_and_are_not_both_zero() {
    let (seen, best) = searched([16, 15], 100., [20, 20], |_| 0.);
    assert_eq!(seen, [[16, 15], [16, 16], [15, 14], [14, 13]]);
    assert_eq!(best, Some([16, 16]));
    let best = searched([1, -1], 100., [0, 0], |_| 0.).1;
    assert!(best.is_some_and(|pair| pair != [0, 0]), "{best:?}");
  }

  #[test]
  fn a_block_far_from_the_best_is_given_up() {
    let (seen, best) = searched([1, 1], 5., [3, 2], |_| 0.);
    assert_eq!((seen.len(), best), (1, None));
  }
}
