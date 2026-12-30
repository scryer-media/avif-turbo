// Copyright (c) 2026, The avif-turbo contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Quantizers of single superblocks.

use crate::av1::enc::context::{PlaneBlockOffset, SUPERBLOCK_TO_BLOCK_SHIFT};
use crate::av1::enc::rdo::DistortionScale;

/// The quantizer of a superblock.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SuperblockQuantizer {
  /// Never zero, which would code without loss.
  pub qidx: u8,
  /// What its distortion counts beside that of a superblock with the
  /// quantizer of the frame.
  pub weight: DistortionScale,
}

/// The quantizers of a frame whose superblocks do not all have that of the
/// frame.
#[derive(Clone, Debug)]
pub(crate) struct DeltaQ {
  /// The indices differ from that of the frame by multiples of
  /// `1 << res_log2`.
  pub res_log2: u8,
  /// The superblocks across the frame.
  sb_width: usize,
  superblocks: Box<[SuperblockQuantizer]>,
}

impl DeltaQ {
  /// `None` when every superblock has the quantizer of the frame, `base`.
  pub fn new(
    base: u8, res_log2: u8, sb_width: usize,
    superblocks: Box<[SuperblockQuantizer]>,
  ) -> Option<Self> {
    debug_assert!(superblocks.iter().all(|sb| {
      sb.qidx > 0 && sb.qidx.abs_diff(base) % (1 << res_log2) == 0
    }));
    (superblocks.iter().any(|sb| sb.qidx != base)).then_some(Self {
      res_log2,
      sb_width,
      superblocks,
    })
  }

  /// The quantizer of the superblock that a block is in.
  pub fn at(&self, bo: PlaneBlockOffset) -> SuperblockQuantizer {
    let x = bo.0.x >> SUPERBLOCK_TO_BLOCK_SHIFT;
    let y = bo.0.y >> SUPERBLOCK_TO_BLOCK_SHIFT;
    self.superblocks[y * self.sb_width + x]
  }
}
