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
//   av1/encoder/intra_mode_search.c (prune_intra_y_mode,
//   rd_pick_filter_intra_sby)
//   av1/encoder/intra_mode_search_utils.h (model_intra_yrd_and_prune)
// Copyright (c) 2020, Alliance for Open Media. All rights reserved.
//
// Changed here: written in Rust. The caller brings the sum of transformed
// differences of each mode, which it has of the whole block.

//! Leaves luma modes out of the search whose prediction is far worse than that
//! of others.

/// How many of the best predictions so far a mode has to be among.
// libaom: TOP_INTRA_MODEL_COUNT
const TOP: usize = 4;

#[cfg(test)]
thread_local! {
  /// How many modes, and how many filters, this thread left out by their
  /// prediction.
  pub(crate) static PREDICTIONS_RULED_OUT: std::cell::Cell<[usize; 2]> =
    const { std::cell::Cell::new([0; 2]) };
}

/// The best predictions of a block so far, each by the sum of its transformed
/// differences.
#[derive(Debug)]
pub struct ModelPrune {
  best: Option<u64>,
  top: [u64; TOP],
}

impl ModelPrune {
  pub const fn new() -> Self {
    ModelPrune { best: None, top: [u64::MAX; TOP] }
  }

  /// Counts the next mode. Returns whether it is to be left out, which the
  /// first never is.
  pub fn rules_out_mode(&mut self, satd: u32) -> bool {
    let satd = u64::from(satd);
    if let Some(place) = self.top.iter().position(|&other| satd < other) {
      self.top[place..].rotate_right(1);
      self.top[place] = satd;
    }
    let out = satd > self.top[TOP - 1] || self.exceeds_best(satd, 1);
    #[cfg(test)]
    count(0, out);
    out
  }

  /// The same for a filter, once the modes are counted.
  pub fn rules_out_filter(&mut self, satd: u32) -> bool {
    let out = self.exceeds_best(u64::from(satd), 2);
    #[cfg(test)]
    count(1, out);
    out
  }

  /// Whether `satd` is above the best by more than that shifted by `shift`.
  /// It may be the best from now on otherwise.
  fn exceeds_best(&mut self, satd: u64, shift: u32) -> bool {
    match self.best {
      Some(best) if satd > best + (best >> shift) => true,
      Some(best) if satd >= best => false,
      _ => {
        self.best = Some(satd);
        false
      }
    }
  }
}

#[cfg(test)]
fn count(kind: usize, out: bool) {
  let mut counts = PREDICTIONS_RULED_OUT.get();
  counts[kind] += usize::from(out);
  PREDICTIONS_RULED_OUT.set(counts);
}

#[cfg(test)]
mod test {
  use super::*;

  #[test]
  fn modes_far_from_the_best_are_left_out() {
    let mut prune = ModelPrune::new();
    assert!(!prune.rules_out_mode(1000));
    // Half more than the best is the most.
    assert!(!prune.rules_out_mode(1500));
    assert!(prune.rules_out_mode(1501));
    // A better one becomes the best.
    assert!(!prune.rules_out_mode(900));
    assert!(prune.rules_out_mode(1351));
  }

  #[test]
  fn modes_have_to_be_among_the_best_four() {
    let mut prune = ModelPrune::new();
    for satd in [1000, 1010, 1020, 1030] {
      assert!(!prune.rules_out_mode(satd));
    }
    assert!(prune.rules_out_mode(1031));
    assert!(!prune.rules_out_mode(1030));
    // This one moves the fourth to 1020.
    assert!(!prune.rules_out_mode(1005));
    assert!(prune.rules_out_mode(1021));
  }

  #[test]
  fn filters_are_held_closer_to_the_best() {
    let mut prune = ModelPrune::new();
    assert!(!prune.rules_out_mode(1000));
    assert!(!prune.rules_out_filter(1250));
    assert!(prune.rules_out_filter(1251));
    assert!(!prune.rules_out_filter(800));
    assert!(prune.rules_out_filter(1001));
  }
}
