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
//   av1/common/blockd.h (av1_reduced_intra_tx_used_flag)
//   av1/encoder/tx_search.c (get_tx_mask, get_search_init_depth,
//   search_tx_type, block_rd_txfm)
// Copyright (c) 2016, 2020, Alliance for Open Media. All rights reserved.
//
// Changed here: written in Rust. The table is copied exactly. Where one type
// is chosen for all transform blocks of a block, it is chosen from the same
// types. Costs are floating point.

//! Leaves transform types and sizes of intra blocks out of the search, as
//! libaom does at its slowest setting for still pictures.

use crate::av1::enc::predict::{FilterIntraMode, PredictionMode};
use crate::av1::enc::transform::{TxSet, TxType};

/// The types searched for each mode, a bit for each `TxType`.
// libaom: av1_reduced_intra_tx_used_flag
const REDUCED: [u16; 13] = [
  0x080F, // DC_PRED
  0x040F, // V_PRED
  0x080F, // H_PRED
  0x020F, // D45_PRED
  0x080F, // D135_PRED
  0x040F, // D113_PRED
  0x080F, // D157_PRED
  0x080F, // D203_PRED
  0x040F, // D67_PRED
  0x080F, // SMOOTH_PRED
  0x040F, // SMOOTH_V_PRED
  0x080F, // SMOOTH_H_PRED
  0x0C0E, // PAETH_PRED
];

#[cfg(test)]
thread_local! {
  /// How often this thread left out a transform type, the smallest size of a
  /// square block, and the rest of a block that cost too much.
  pub(crate) static TRANSFORMS_RULED_OUT: std::cell::Cell<[usize; 3]> =
    const { std::cell::Cell::new([0; 3]) };
}

#[cfg(test)]
fn count(kind: usize, out: bool) {
  let mut counts = TRANSFORMS_RULED_OUT.get();
  counts[kind] += usize::from(out);
  TRANSFORMS_RULED_OUT.set(counts);
}

/// The transform types that are searched for a block.
#[derive(Clone, Copy, Debug)]
pub struct SearchedTypes(u16);

impl SearchedTypes {
  pub const ALL: Self = SearchedTypes(u16::MAX);

  /// Those that go with the prediction of a block, where its transform has
  /// the seven types of `TX_SET_INTRA_1`. A smaller set is searched whole.
  pub fn reduced(
    set: TxSet, mode: PredictionMode, filter: Option<FilterIntraMode>,
  ) -> Self {
    if set != TxSet::TX_SET_INTRA_1 {
      return Self::ALL;
    }
    let mode = filter.map_or(mode, FilterIntraMode::intra_direction);
    REDUCED.get(mode as usize).map_or(Self::ALL, |&types| SearchedTypes(types))
  }

  pub fn contains(self, tx_type: TxType) -> bool {
    let searched = self.0 & (1 << tx_type as u16) != 0;
    #[cfg(test)]
    count(0, !searched);
    searched
  }
}

/// How many times the largest transform of a block is divided in the search,
/// of the two there may be.
// libaom: intra_tx_size_search_init_depth_sqr = 1
pub fn transform_depth(square: bool) -> usize {
  #[cfg(test)]
  count(1, square);
  if square {
    1
  } else {
    2
  }
}

/// What the transform blocks of a block may still cost before the block is no
/// better than another way to code it.
#[derive(Debug)]
pub struct Budget(f64);

impl Budget {
  pub const fn new(bound: f64) -> Self {
    Budget(bound)
  }

  /// Whether the types tried on a transform block leave no hope of one that
  /// is cheap enough, when the best costs `cost`.
  // libaom: adaptive_txb_search_level = 1
  pub fn is_hopeless(&self, cost: f64) -> bool {
    let out = cost - cost / 2. > self.0;
    #[cfg(test)]
    count(2, out);
    out
  }

  /// Takes off what a transform block costs. Returns whether that was more
  /// than there was.
  pub fn spend(&mut self, cost: f64) -> bool {
    self.0 -= cost;
    let out = self.0 < 0.;
    #[cfg(test)]
    count(2, out);
    out
  }
}

#[cfg(test)]
mod test {
  use super::*;
  use PredictionMode::*;
  use TxType::*;

  fn searched(
    set: TxSet, mode: PredictionMode, filter: Option<FilterIntraMode>,
  ) -> Vec<TxType> {
    let types = SearchedTypes::reduced(set, mode, filter);
    [DCT_DCT, ADST_DCT, DCT_ADST, ADST_ADST, IDTX, V_DCT, H_DCT]
      .into_iter()
      .filter(|&tx_type| types.contains(tx_type))
      .collect()
  }

  /// What is left of a block predicted along one direction has its energy
  /// across the other.
  #[test]
  fn types_go_with_the_direction_of_prediction() {
    let of = |mode| searched(TxSet::TX_SET_INTRA_1, mode, None);
    let pairs = [DCT_DCT, ADST_DCT, DCT_ADST, ADST_ADST];
    let and = |tx_type| [&pairs[..], &[tx_type]].concat();
    for mode in [V_PRED, D113_PRED, D67_PRED, SMOOTH_V_PRED] {
      assert_eq!(of(mode), and(V_DCT), "{mode:?}");
    }
    for mode in [
      DC_PRED,
      H_PRED,
      D135_PRED,
      D157_PRED,
      D203_PRED,
      SMOOTH_PRED,
      SMOOTH_H_PRED,
    ] {
      assert_eq!(of(mode), and(H_DCT), "{mode:?}");
    }
    assert_eq!(of(D45_PRED), and(IDTX));
    let paeth = [ADST_DCT, DCT_ADST, ADST_ADST, V_DCT, H_DCT];
    assert_eq!(of(PAETH_PRED), paeth);
  }

  #[test]
  fn a_filter_has_the_types_of_its_direction() {
    for filter in FilterIntraMode::ALL {
      let set = TxSet::TX_SET_INTRA_1;
      let direction = filter.intra_direction();
      assert_eq!(
        searched(set, DC_PRED, Some(filter)),
        searched(set, direction, None)
      );
    }
  }

  #[test]
  fn a_smaller_set_is_searched_whole() {
    assert_eq!(searched(TxSet::TX_SET_INTRA_2, PAETH_PRED, None).len(), 7);
    assert_eq!(searched(TxSet::TX_SET_DCTONLY, V_PRED, None).len(), 7);
  }

  #[test]
  fn a_block_is_given_up_once_it_costs_too_much() {
    let mut budget = Budget::new(100.);
    assert!(!budget.is_hopeless(200.));
    assert!(budget.is_hopeless(201.));
    assert!(!budget.spend(60.));
    assert!(!budget.is_hopeless(80.));
    assert!(budget.is_hopeless(81.));
    assert!(!budget.spend(40.));
    assert!(budget.spend(1.));
    let mut unbounded = Budget::new(f64::MAX);
    assert!(!unbounded.is_hopeless(1e30) && !unbounded.spend(1e30));
  }
}
