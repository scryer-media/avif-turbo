// Copyright (c) 2018-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use crate::api::{Opaque, T35};
use crate::context::SB_SIZE_LOG2;
use crate::util::*;

use crate::tiling::*;

mod picture;
mod plane;
pub use picture::*;
pub use plane::*;

/// Alignment of the plane rows in bytes, which the assembly expects.
const ROW_ALIGNMENT_LOG2: usize = 6;

/// What is sent along with the frame.
#[derive(Debug, Default)]
pub struct FrameParameters {
  /// Output the provided data in the matching encoded Packet
  pub opaque: Option<Opaque>,
  /// List of t35 metadata associated with this frame
  pub t35_metadata: Box<[T35]>,
}

pub use v_frame::frame::Frame;

/// Public Trait Interface for Frame Allocation
pub(crate) trait FrameAlloc {
  /// Initialise new frame default type
  fn new(width: usize, height: usize, chroma_sampling: ChromaSampling)
    -> Self;
}

impl<T: Pixel> FrameAlloc for Frame<T> {
  /// Creates a new frame with the given parameters.
  ///
  /// The planes hold the picture rounded up to whole superblocks, which is
  /// what the tiles cover, and no margin around it.
  fn new(
    width: usize, height: usize, chroma_sampling: ChromaSampling,
  ) -> Self {
    let width = width.align_power_of_two(3);
    let height = height.align_power_of_two(3);
    let (xdec, ydec) = chroma_sampling.get_decimation().unwrap_or((0, 0));
    let (chroma_width, chroma_height) =
      chroma_sampling.get_chroma_dimensions(width, height);

    Frame {
      planes: [
        superblock_plane(width, height, 0, 0),
        superblock_plane(chroma_width, chroma_height, xdec, ydec),
        superblock_plane(chroma_width, chroma_height, xdec, ydec),
      ],
    }
  }
}

fn superblock_plane<T: Pixel>(
  width: usize, height: usize, xdec: usize, ydec: usize,
) -> Plane<T> {
  let row_alignment_log2 = ROW_ALIGNMENT_LOG2 + 1 - size_of::<T>();
  let stride = width
    .align_power_of_two(SB_SIZE_LOG2 - xdec)
    .max(1)
    .align_power_of_two(row_alignment_log2);
  // One spare row, so a vector load that starts inside the last row and runs
  // past its end stays in the allocation, as it does in every other row.
  let alloc_height = height.align_power_of_two(SB_SIZE_LOG2 - ydec) + 1;

  Plane {
    data: PlaneData::new(stride * alloc_height),
    cfg: PlaneConfig {
      stride,
      alloc_height,
      width,
      height,
      xdec,
      ydec,
      xpad: stride - width,
      ypad: alloc_height - height,
      xorigin: 0,
      yorigin: 0,
    },
  }
}

/// Public Trait for calculating Padding
pub(crate) trait FramePad {
  fn pad(&mut self, w: usize, h: usize, planes: usize);
}

impl<T: Pixel> FramePad for Frame<T> {
  fn pad(&mut self, w: usize, h: usize, planes: usize) {
    for pli in 0..planes {
      self.planes[pli].pad(w, h);
    }
  }
}

/// Public Trait for new Tile of a frame
pub(crate) trait AsTile<T: Pixel> {
  fn as_tile(&self) -> Tile<'_, T>;
  fn as_tile_mut(&mut self) -> TileMut<'_, T>;
}

impl<T: Pixel> AsTile<T> for Frame<T> {
  #[inline(always)]
  fn as_tile(&self) -> Tile<'_, T> {
    let PlaneConfig { width, height, .. } = self.planes[0].cfg;
    Tile::new(self, TileRect { x: 0, y: 0, width, height })
  }
  #[inline(always)]
  fn as_tile_mut(&mut self) -> TileMut<'_, T> {
    let PlaneConfig { width, height, .. } = self.planes[0].cfg;
    TileMut::new(self, TileRect { x: 0, y: 0, width, height })
  }
}
