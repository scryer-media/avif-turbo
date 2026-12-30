// SPDX-License-Identifier: BSD-3-Clause-Clear
//
// Derived from SVT-AV1-HDR at 22f52ae62
// (https://github.com/juliobbv-p/svt-av1-hdr):
//
// - `Source/Lib/Codec/product_coding_loop.c`: `update_skip_nsq_shapes`, and
//   which blocks are the same in `update_redundant`.
//   Copyright(c) 2019 Intel Corporation
//   Copyright (c) 2016, Alliance for Open Media. All rights reserved
// - `Source/Lib/Codec/enc_mode_config.c`: `sq_weight` and `hv_weight` of
//   search level 1 of `set_nsq_search_ctrls`. The file has no copyright line.
// - `Source/Lib/Codec/definitions.h`: `CONSERVATIVE_OFFSET_0` and
//   `AGGRESSIVE_OFFSET_1`.
//   Copyright(c) 2019 Intel Corporation
//   Copyright (c) 2016, Alliance for Open Media. All rights reserved
//
// Changes made here:
// - Written in Rust, once for both directions, with costs that are floating
//   point.
// - Where the search of two halves ended at the first, its cost stands for
//   both when it is too high already.

//! Which extended partitions of a block are worth a search, by what the block
//! and its halves cost.

use crate::av1::enc::partition::PartitionType::{self, *};

/// How much two halves may cost, in percent of the whole block.
const SQUARE_WEIGHT: u32 = 105;
/// How much two halves may cost, in percent of those of the other direction.
const OTHER_HALVES_WEIGHT: u32 = 115;
/// What four strips may cost more.
const CONSERVATIVE_OFFSET: u32 = 5;
/// What is taken off when the half to be divided again has no coefficients.
const AGGRESSIVE_OFFSET: u32 = 10;

/// What the search of the two halves of a block found.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Halves {
  /// The cost of those that were searched, without that of the partition.
  pub cost: f64,
  /// How many were.
  pub searched: usize,
  /// Whether each has no coefficients.
  pub empty: [bool; 2],
}

fn exceeds(cost: f64, other: f64, percent: u32) -> bool {
  cost > other * f64::from(percent) / 100.
}

/// Whether the extended partition `shape` is not worth a search. `square` is
/// the cost of the whole block, without that of the partition.
pub(crate) fn skips(
  shape: PartitionType, square: f64, horizontal: &Halves, vertical: &Halves,
) -> bool {
  let (along, across) = match shape {
    PARTITION_HORZ_A | PARTITION_HORZ_B | PARTITION_HORZ_4 => {
      (horizontal, vertical)
    }
    _ => (vertical, horizontal),
  };
  let divided_is_empty = match shape {
    PARTITION_HORZ_A | PARTITION_VERT_A => along.empty[0],
    PARTITION_HORZ_B | PARTITION_VERT_B => along.empty[1],
    _ => false,
  };
  let weight = match shape {
    PARTITION_HORZ_4 | PARTITION_VERT_4 => SQUARE_WEIGHT + CONSERVATIVE_OFFSET,
    _ if divided_is_empty => SQUARE_WEIGHT - AGGRESSIVE_OFFSET,
    _ => SQUARE_WEIGHT,
  };
  along.searched > 0
    && (exceeds(along.cost, square, weight)
      || across.searched == 2
        && exceeds(along.cost, across.cost, OTHER_HALVES_WEIGHT))
}

/// The partition whose first part is that of `shape`, with the same blocks
/// around it, and is searched before.
pub(crate) fn same_first_part(shape: PartitionType) -> Option<PartitionType> {
  match shape {
    PARTITION_HORZ_B => Some(PARTITION_HORZ),
    PARTITION_VERT_B => Some(PARTITION_VERT),
    PARTITION_VERT_A => Some(PARTITION_HORZ_A),
    _ => None,
  }
}

#[cfg(test)]
mod test {
  use super::*;

  fn halves(cost: f64) -> Halves {
    Halves { cost, searched: 2, empty: [false; 2] }
  }

  #[test]
  fn halves_dearer_than_the_block_are_not_divided_again() {
    let none = Halves::default();
    for (ab, four, turned) in [
      ([PARTITION_HORZ_A, PARTITION_HORZ_B], PARTITION_HORZ_4, false),
      ([PARTITION_VERT_A, PARTITION_VERT_B], PARTITION_VERT_4, true),
    ] {
      let skips = |shape, along: Halves, across: Halves| {
        let (h, v) = if turned { (across, along) } else { (along, across) };
        skips(shape, 1000., &h, &v)
      };
      for (i, shape) in ab.into_iter().enumerate() {
        assert!(!skips(shape, halves(1050.), none));
        assert!(skips(shape, halves(1051.), none));
        // Without coefficients in the half that it divides.
        let mut empty = halves(951.);
        empty.empty[i] = true;
        assert!(skips(shape, empty, none));
        empty.empty = [i == 1, i == 0];
        assert!(!skips(shape, empty, none));
      }
      assert!(!skips(four, halves(1100.), none));
      assert!(skips(four, halves(1101.), none));
      // The other halves are much cheaper.
      assert!(!skips(four, halves(920.), halves(800.)));
      assert!(skips(four, halves(921.), halves(800.)));
      // One of them alone says nothing, and neither does no search at all.
      let one = Halves { searched: 1, ..halves(300.) };
      assert!(!skips(four, halves(921.), one));
      assert!(!skips(four, one, none));
      assert!(!skips(four, none, halves(1.)));
    }
  }
}
