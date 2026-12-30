// SPDX-License-Identifier: BSD-3-Clause-Clear
//
// Derived from SVT-AV1-HDR at 22f52ae62
// (https://github.com/juliobbv-p/svt-av1-hdr):
//
// - `Source/Lib/Codec/deblocking_filter.c`: the sharpness that
//   `svt_av1_pick_filter_level` gives `TUNE_IQ`.
//   Copyright(c) 2019 Intel Corporation
//   Copyright (c) 2016, Alliance for Open Media. All rights reserved
//
// Changes made here:
// - Written in Rust, with only the rule of that tune.

//! How sharp the deblocking filter leaves the edges of blocks.

/// The sharpness of the deblocking filter for a frame of this quantizer, up to
/// `most`. The steps are few because what one changes is far from even: 1
/// looks more like 7 than like 0.
pub(crate) fn sharpness(base_q_idx: u8, most: u8) -> u8 {
  let limit = match base_q_idx {
    0..=112 => 7,
    113..=160 => 1,
    _ => 0,
  };
  most.min(limit)
}

#[cfg(test)]
mod test {
  use super::*;

  #[test]
  fn coarser_quantizers_filter_more() {
    for (q, expected) in
      [(1, 7), (112, 7), (113, 1), (160, 1), (161, 0), (255, 0)]
    {
      assert_eq!(sharpness(q, 7), expected, "q {q}");
      assert_eq!(sharpness(q, 0), 0, "q {q}");
    }
    assert_eq!(sharpness(50, 3), 3);
  }
}
