// Copyright (c) 2026, The avif-turbo contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use super::*;

use crate::av1::enc::context::{MAX_PLANES, SB_SIZE_LOG2};
use crate::av1::enc::frame::*;
use crate::av1::enc::util::*;

/// The samples of one tile of a frame, in memory of their own.
///
/// Views of it report their place in the whole frame, as views of a tile in a
/// whole frame do.
pub(crate) struct TileFrame<T: Pixel> {
  planes: [(PlaneData<T>, PlaneConfig); MAX_PLANES],
  rect: TileRect,
}

impl<T: Pixel> TileFrame<T> {
  /// Gives the tile at `rect` of a frame with these planes. It takes the
  /// memory of `old`, a tile that is done with, where that is large enough,
  /// and is filled as new memory is.
  pub fn reusing(
    old: Option<Self>, frame: [&PlaneConfig; MAX_PLANES], rect: TileRect,
  ) -> Self {
    let mut old = old.map(|old| old.planes.map(|(data, _)| Some(data)));
    let planes = std::array::from_fn(|p| {
      let cfg = frame[p];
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
      let old = old.as_mut().and_then(|old| old[p].take());
      let data = match old {
        Some(mut data) if data.len() >= len => {
          data[..len].fill(T::cast_from(128));
          data
        }
        _ => PlaneData::new(len),
      };
      (data, cfg)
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

#[cfg(test)]
mod test {
  use super::*;
  use v_frame::plane::Plane;

  #[test]
  fn reused_memory_is_as_new() {
    let plane = Plane::<u8>::new(256, 128, 0, 0, 0, 0);
    let chroma = Plane::<u8>::new(128, 64, 1, 1, 0, 0);
    let planes = [&plane.cfg, &chroma.cfg, &chroma.cfg];
    let mut old: Option<TileFrame<u8>> = None;
    // A tile, a smaller one in its memory, and one that does not fit in it.
    for (width, height) in [(128, 64), (64, 60), (192, 128)] {
      let rect = TileRect { x: 0, y: 0, width, height };
      let mut new = TileFrame::<u8>::reusing(None, planes, rect);
      let mut reused = TileFrame::reusing(old.take(), planes, rect);
      let (new, tile) = (new.as_tile_mut(), &mut reused.as_tile_mut());
      for (new, plane) in new.planes.iter().zip(&mut tile.planes) {
        assert_eq!(new.rect(), plane.rect());
        for (new, row) in new.rows_iter().zip(plane.rows_iter_mut()) {
          assert_eq!(new, row);
          row.fill(7);
        }
      }
      old = Some(reused);
    }
  }
}
