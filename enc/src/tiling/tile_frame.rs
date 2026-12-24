// Copyright (c) 2026, The dav1fe contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use super::*;

use crate::context::{MAX_PLANES, SB_SIZE_LOG2};
use crate::frame::*;
use crate::util::*;

/// The samples of one tile of a frame, in memory of their own.
///
/// Views of it report their place in the whole frame, as views of a tile in a
/// whole frame do.
pub(crate) struct TileFrame<T: Pixel> {
  planes: [(PlaneData<T>, PlaneConfig); MAX_PLANES],
  rect: TileRect,
}

impl<T: Pixel> TileFrame<T> {
  /// Allocates the tile at `rect` of a frame with these planes.
  pub fn new(frame: [&PlaneConfig; MAX_PLANES], rect: TileRect) -> Self {
    let planes = frame.map(|cfg| {
      let TileRect { width, height, .. } = rect.decimated(cfg.xdec, cfg.ydec);
      let mut cfg = cfg.clone();
      cfg.xorigin = 0;
      cfg.yorigin = 0;
      // Whole rows of 64 samples keep every row aligned as the assembly
      // expects. The spare row is for loads that run past the last one.
      cfg.stride = width.align_power_of_two(SB_SIZE_LOG2);
      cfg.alloc_height = height + 1;
      let absent = cfg.width == 0 || cfg.height == 0;
      let len = if absent { 0 } else { cfg.stride * cfg.alloc_height };
      (PlaneData::new(len), cfg)
    });
    Self { planes, rect }
  }

  pub fn as_tile_mut(&mut self) -> TileMut<'_, T> {
    let rect = self.rect;
    TileMut {
      planes: self.planes.each_mut().map(|(data, cfg)| {
        let rect = rect.decimated(cfg.xdec, cfg.ydec);
        PlaneRegionMut::detached(data, cfg, rect.into())
      }),
    }
  }
}
