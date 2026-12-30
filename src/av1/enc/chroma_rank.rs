// Copyright (c) 2026, The avif-turbo contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Which chroma modes and angles are worth a trial, by a cheap rank.
//!
//! With the luma of a block chosen, every chroma mode is ranked by what its
//! prediction leaves of the source and what naming it costs. Only those that
//! rank first are coded and weighed. libaom weighs every mode at its slowest
//! setting for still pictures; this rule is written here.

use arrayvec::ArrayVec;

use crate::av1::enc::context::MAX_ANGLE_DELTA;
use crate::av1::enc::mode_search::CHROMA_ORDER;
use crate::av1::enc::predict::PredictionMode;

/// How many modes are weighed, besides chroma from luma.
const WEIGHED: usize = 4;

/// A mode with its angle delta.
type Turned = (PredictionMode, i8);

#[cfg(test)]
thread_local! {
  /// How many chroma modes this thread left out by their rank, and how many
  /// trials of others only rounded levels that are chosen once a mode has won.
  pub(crate) static CHROMA_BY_RANK: std::cell::Cell<[usize; 2]> =
    const { std::cell::Cell::new([0; 2]) };
}

#[cfg(test)]
pub(crate) fn count(kind: usize, more: usize) {
  let mut counts = CHROMA_BY_RANK.get();
  counts[kind] += more;
  CHROMA_BY_RANK.set(counts);
}

/// The modes to weigh, the best first. A directional one that ranks among them
/// has the angle that ranks best, if the block may have any.
pub fn candidates(
  angles: bool, mut rank: impl FnMut(PredictionMode, i8) -> f32,
) -> ArrayVec<Turned, WEIGHED> {
  let mut ranked = CHROMA_ORDER.map(|mode| (rank(mode, 0), (mode, 0i8)));
  ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
  #[cfg(test)]
  count(0, ranked.len() - WEIGHED);
  let ranked = &mut ranked[..WEIGHED];
  if angles {
    for (best, (mode, delta)) in ranked.iter_mut() {
      if !mode.is_directional() {
        continue;
      }
      for size in 1..=MAX_ANGLE_DELTA as i8 {
        for turned in [size, -size] {
          let cost = rank(*mode, turned);
          if cost < *best {
            (*best, *delta) = (cost, turned);
          }
        }
      }
    }
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
  }
  ranked.iter().map(|&(_, turned)| turned).collect()
}

/// The cheapest of `candidates`, or of the angles beside the one that wins.
///
/// `weigh` gives the cost of the block, or `None` once that is known to reach
/// its last argument. `bound` is what the block may cost.
pub fn cheapest(
  candidates: &[Turned], angles: bool, bound: f64,
  mut weigh: impl FnMut(PredictionMode, i8, f64) -> Option<f64>,
) -> Option<Turned> {
  let mut least = bound;
  let mut best = None;
  let mut attempt = |(mode, delta), best: &mut Option<Turned>| {
    if let Some(cost) = weigh(mode, delta, least).filter(|&c| c < least) {
      least = cost;
      *best = Some((mode, delta));
    }
  };
  for &turned in candidates {
    attempt(turned, &mut best);
  }
  if let Some((mode, delta)) = best {
    if angles && mode.is_directional() {
      let most = MAX_ANGLE_DELTA as i8;
      for beside in [delta - 1, delta + 1] {
        if (-most..=most).contains(&beside) {
          attempt((mode, beside), &mut best);
        }
      }
    }
  }
  best
}

#[cfg(test)]
mod test {
  use super::*;
  use PredictionMode::*;

  fn rank(mode: PredictionMode, delta: i8) -> f32 {
    match mode {
      D67_PRED => 30. - f32::from(delta),
      PAETH_PRED => 28.5,
      SMOOTH_PRED => 20.,
      H_PRED => 35. + f32::from(delta).abs(),
      _ => 100. - 50. * f32::from(delta).abs(),
    }
  }

  #[test]
  fn the_modes_that_rank_first_are_weighed() {
    // Modes that do not rank first are not turned, however well they would do.
    let found = candidates(true, rank);
    let expected =
      [(SMOOTH_PRED, 0), (D67_PRED, 3), (PAETH_PRED, 0), (H_PRED, 0)];
    assert_eq!(found[..], expected);
    let found = candidates(false, rank);
    let expected =
      [(SMOOTH_PRED, 0), (PAETH_PRED, 0), (D67_PRED, 0), (H_PRED, 0)];
    assert_eq!(found[..], expected);
  }

  #[test]
  fn modes_of_the_same_rank_keep_their_order() {
    let found = candidates(true, |_, _| 1.);
    let first: Vec<_> =
      CHROMA_ORDER[..WEIGHED].iter().map(|&mode| (mode, 0)).collect();
    assert_eq!(found[..], first);
  }

  /// What is weighed, and what wins.
  fn weighed(
    candidates: &[Turned], angles: bool, bound: f64,
    cost: impl Fn(PredictionMode, i8) -> f64,
  ) -> (Vec<Turned>, Option<Turned>) {
    let mut seen = Vec::new();
    let best = cheapest(candidates, angles, bound, |mode, delta, bound| {
      seen.push((mode, delta));
      Some(cost(mode, delta)).filter(|&cost| cost < bound)
    });
    (seen, best)
  }

  #[test]
  fn the_winner_is_turned_to_both_sides() {
    let all = [(DC_PRED, 0), (V_PRED, 1), (D45_PRED, 3)];
    let cost = |mode, delta: i8| match mode {
      V_PRED => 10. - f64::from(delta),
      _ => 9.5,
    };
    let (seen, best) = weighed(&all, true, 100., cost);
    assert_eq!(seen, [&all[..], &[(V_PRED, 0), (V_PRED, 2)]].concat());
    assert_eq!(best, Some((V_PRED, 2)));
    let (seen, best) = weighed(&all, false, 100., cost);
    assert_eq!((&seen[..], best), (&all[..], Some((V_PRED, 1))));
    // No delta is larger than three.
    let (seen, _) = weighed(&all[2..], true, 100., cost);
    assert_eq!(seen, [(D45_PRED, 3), (D45_PRED, 2)]);
  }

  #[test]
  fn nothing_wins_that_reaches_the_bound() {
    let all = [(V_PRED, 0), (DC_PRED, 0)];
    let (seen, best) = weighed(&all, true, 5., |_, _| 5.);
    assert_eq!((&seen[..], best), (&all[..], None));
  }
}
