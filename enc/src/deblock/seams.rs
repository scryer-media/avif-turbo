// Copyright (c) 2026, The dav1fe contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! The edges between tiles.
//!
//! Each tile tallies the edges inside it while it has its reconstruction.
//! What is left for the levels of the whole frame are the edges tiles share,
//! and those need only the samples closest to them.

use super::*;
use crate::frame::*;
use crate::partition::BlockSize;
use crate::transform::TxSize;

/// The most samples a filter reads on one side of an edge.
const fn reach(pli: usize) -> usize {
  if pli == 0 {
    7
  } else {
    3
  }
}

/// A tile's reconstruction next to its four sides, before the deblocking
/// filter, and the sizes of the blocks there.
pub(crate) struct TileBorders<T: Pixel> {
  planes: Vec<PlaneBorders<T>>,
  /// The same of the picture to encode, when that is not kept for the seams.
  source: Vec<PlaneBorders<T>>,
  left: Vec<Sizes>,
  right: Vec<Sizes>,
  top: Vec<Sizes>,
  bottom: Vec<Sizes>,
}

/// What the filter of an edge depends on in the blocks beside it.
#[derive(Clone, Copy)]
struct Sizes(BlockSize, TxSize);

impl From<&Block> for Sizes {
  fn from(block: &Block) -> Self {
    Self(block.bsize, block.txsize)
  }
}

impl From<Sizes> for Block {
  fn from(Sizes(bsize, txsize): Sizes) -> Self {
    Self { bsize, txsize, ..Default::default() }
  }
}

/// The rows and columns in the order they have in the plane. Every one of
/// them is stored row by row.
struct PlaneBorders<T: Pixel> {
  width: usize,
  left: Vec<T>,
  right: Vec<T>,
  top: Vec<T>,
  bottom: Vec<T>,
}

impl<T: Pixel> TileBorders<T> {
  /// The borders in the first `planes` planes. None are kept of a tile that
  /// shares no edge, which asks for no planes. `source` is the picture to
  /// encode, for [`tally_seams`] to do without.
  pub fn new(
    rec: &Tile<'_, T>, source: Option<&Tile<'_, T>>, blocks: &TileBlocks,
    planes: usize,
  ) -> Self {
    let borders = |(pli, plane): (usize, &PlaneRegion<'_, T>)| {
      let n = reach(pli);
      let &Rect { width, height, .. } = plane.rect();
      let columns = |from: usize| {
        let mut out = Vec::with_capacity(n * height);
        for row in plane.rows_iter() {
          out.extend_from_slice(&row[from..from + n]);
        }
        out
      };
      let rows = |from: usize| {
        let mut out = Vec::with_capacity(n * width);
        for y in from..from + n {
          out.extend_from_slice(&plane[y]);
        }
        out
      };
      PlaneBorders {
        width,
        left: columns(0),
        right: columns(width - n),
        top: rows(0),
        bottom: rows(height - n),
      }
    };
    let (cols, rows) =
      if planes > 0 { (blocks.cols(), blocks.rows()) } else { (0, 0) };
    let column =
      |x: usize| (0..rows).map(|y| Sizes::from(&blocks[y][x])).collect();
    let row =
      |y: usize| (0..cols).map(|x| Sizes::from(&blocks[y][x])).collect();
    let sides = |tile: &Tile<'_, T>| {
      tile.planes[..planes].iter().enumerate().map(borders).collect()
    };
    Self {
      planes: sides(rec),
      source: source.map(sides).unwrap_or_default(),
      left: column(0),
      right: column(blocks.cols() - 1),
      top: row(0),
      bottom: row(blocks.rows() - 1),
    }
  }
}

/// Which borders of a tile: those of its reconstruction or of its source.
type Side<T> = fn(&TileBorders<T>) -> &[PlaneBorders<T>];

/// Tallies the edges between the tiles of a frame, which no tile has counted.
/// `borders` are those of every tile, in raster order. They have the borders
/// of the source too when there is no `input`.
pub(crate) fn tally_seams<T: Pixel>(
  fi: &FrameInvariants<T>, borders: &[TileBorders<T>],
  input: Option<&Tile<T>>, tallies: &mut DeblockTallies,
) {
  let ti = &fi.sequence.tiling;
  let bd = fi.sequence.bit_depth;
  let cpu = fi.cpu_feature_level;
  assert_eq!(borders.len(), ti.tile_count());
  let tile_cols = ti.tile_width_sb << SUPERBLOCK_TO_BLOCK_SHIFT;
  let tile_rows = ti.tile_height_sb << SUPERBLOCK_TO_BLOCK_SHIFT;
  let (xdec, ydec) =
    fi.sequence.chroma_sampling.get_decimation().unwrap_or((0, 0));
  // The taps of one edge, and the samples of the source there.
  let mut taps: Plane<T> = Plane::new(16, 16, 0, 0, 0, 0);
  let mut source_taps: [Plane<T>; 2] =
    [(0, 0), (xdec, ydec)].map(|(x, y)| Plane::new(16, 16, x, y, 0, 0));

  for (index, tile) in borders.iter().enumerate() {
    let (tile_x, tile_y) = (index % ti.cols, index / ti.cols);
    let (x0, y0) = (tile_x * tile_cols, tile_y * tile_rows);
    for pli in 0..tile.planes.len() {
      let source_taps = &mut source_taps[usize::from(pli > 0)];
      let cfg = source_taps.cfg.clone();
      let PlaneConfig { xdec, ydec, .. } = cfg;
      let n = reach(pli);
      let end = |blocks: usize, crop: usize, dec: usize| {
        let end = blocks.min(crop.div_ceil(MI_SIZE));
        (end + (1 << dec >> 1)) >> dec << dec
      };
      let x1 = end(fi.w_in_b, fi.width, xdec).min(x0 + tile_cols);
      let y1 = end(fi.h_in_b, fi.height, ydec).min(y0 + tile_rows);
      let mut tally =
        |bo: TileBlockOffset,
         block: Sizes,
         prev: Sizes,
         vertical: bool,
         copy: &dyn Fn(Side<T>, usize, &mut PlaneRegionMut<'_, T>)| {
          // Horizontal edges take the width of the transform here too, as they
          // do inside a tile.
          let area = Area::Rect { x: 0, y: 0, width: 16, height: 16 };
          let mut src = source_taps.region_mut(area);
          let size = deblock_size(
            &block.into(),
            &prev.into(),
            &src.as_const(),
            pli,
            true,
          );
          let half = size / 2;
          let po = bo.plane_offset(&cfg);
          let (x, y, width, height) = if vertical {
            (po.x - half as isize, po.y, size, 4)
          } else {
            (po.x, po.y - half as isize, 4, size)
          };
          let mut rec =
            taps.region_mut(Area::Rect { x: 0, y: 0, width, height });
          copy(|tile| &tile.planes, half, &mut rec);
          let src = match input {
            Some(input) => {
              input.planes[pli].subregion(Area::Rect { x, y, width, height })
            }
            None => {
              let area = Area::Rect { x: 0, y: 0, width, height };
              copy(|tile| &tile.source, half, &mut src.subregion_mut(area));
              source_taps.region(area)
            }
          };
          edge_sse(
            &rec.as_const(),
            &src,
            &mut tallies.0[pli][usize::from(!vertical)],
            size,
            vertical,
            bd,
            cpu,
          );
        };

      if tile_x > 0 {
        let beside = &borders[index - 1];
        for y in (y0..y1).step_by(1 << ydec) {
          let bo = TileBlockOffset(BlockOffset { x: x0, y });
          let first = ((y - y0) >> ydec) * MI_SIZE;
          // Subsampled chroma goes by the block at the odd row or column, as
          // `deblock_left` and `deblock_up` do inside a tile.
          let sizes = (tile.left[y - y0], beside.right[(y - y0) | ydec]);
          tally(bo, sizes.0, sizes.1, true, &|side, half, rec| {
            let (left, own) = (&side(beside)[pli].right, &side(tile)[pli]);
            for (i, out) in rec.rows_iter_mut().enumerate() {
              let at = (first + i) * n;
              let (before, after) = out.split_at_mut(half);
              before.copy_from_slice(&left[at + n - half..at + n]);
              after.copy_from_slice(&own.left[at..at + half]);
            }
          });
        }
      }
      if tile_y > 0 {
        let beside = &borders[index - ti.cols];
        for x in (x0..x1).step_by(1 << xdec) {
          let bo = TileBlockOffset(BlockOffset { x, y: y0 });
          let first = ((x - x0) >> xdec) * MI_SIZE;
          let sizes = (tile.top[x - x0], beside.bottom[(x - x0) | xdec]);
          tally(bo, sizes.0, sizes.1, false, &|side, half, rec| {
            let (above, own) = (&side(beside)[pli].bottom, &side(tile)[pli]);
            for (i, out) in rec.rows_iter_mut().enumerate() {
              let (from, row) = if i < half {
                (above, n - half + i)
              } else {
                (&own.top, i - half)
              };
              let at = row * own.width + first;
              out.copy_from_slice(&from[at..at + MI_SIZE]);
            }
          });
        }
      }
    }
  }
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::encoder::{FrameState, Sequence};
  use crate::prelude::*;
  use crate::transform::TxSize::*;
  use rand::rngs::StdRng;
  use rand::{Rng, SeedableRng};
  use std::sync::Arc;

  /// The tallies of the tiles and of their seams add up to those of the
  /// frame as one tile.
  fn check(chroma_sampling: ChromaSampling, bit_depth: usize) {
    let (width, height) = (203, 334);
    let config = Arc::new(EncoderConfig {
      width,
      height,
      bit_depth,
      chroma_sampling,
      tiles: 6,
      reconstruction: true,
      ..Default::default()
    });
    let sequence = Arc::new(Sequence::new(&config));
    let fi = FrameInvariants::<u16>::new(config, sequence);
    let ti = fi.sequence.tiling;
    assert!(ti.cols > 1 && ti.rows > 1);

    let mut rng = StdRng::seed_from_u64(7);
    let shift = bit_depth - 8;
    let mut frame = || {
      let mut frame = Frame::new(width, height, chroma_sampling);
      for plane in &mut frame.planes {
        // Nearly flat samples, so that every filter has edges to work on.
        plane.data.fill_with(|| rng.random_range(60..68) << shift);
      }
      Arc::new(frame)
    };
    let mut fs = FrameState::with_picture(&fi, Picture::from(frame()));
    fs.rec = frame();

    let sizes = [
      (BlockSize::BLOCK_4X4, TX_4X4),
      (BlockSize::BLOCK_8X8, TX_8X8),
      (BlockSize::BLOCK_16X16, TX_16X16),
      (BlockSize::BLOCK_32X32, TX_16X16),
      (BlockSize::BLOCK_64X64, TX_64X64),
    ];
    let mut blocks = FrameBlocks::new(fi.w_in_b, fi.h_in_b);
    for y in 0..fi.h_in_b {
      for x in 0..fi.w_in_b {
        let (bsize, txsize) = sizes[(x / 16 + 2 * (y / 16)) % sizes.len()];
        blocks[y][x] = Block { bsize, txsize, ..Default::default() };
      }
    }

    let planes =
      if chroma_sampling == ChromaSampling::Cs400 { 1 } else { MAX_PLANES };
    let mut counted: Option<DeblockTallies> = None;
    let mut borders = Vec::new();
    for ctx in ti.tile_iter_mut(&mut fs, &mut blocks) {
      let rec = ctx.ts.rec.as_const();
      let tile =
        tally_edges(&fi, &rec, &ctx.ts.input_tile, &ctx.tb.as_const());
      match &mut counted {
        Some(counted) => counted.add(&tile),
        None => counted = Some(tile),
      }
      let source = Some(&ctx.ts.input_tile);
      borders.push(TileBorders::new(&rec, source, &ctx.tb.as_const(), planes));
    }
    let mut counted = counted.unwrap();
    let (input, blocks) = (fs.input.as_tile(), blocks.as_tile_blocks());
    let whole = tally_edges(&fi, &fs.rec.as_tile(), &input, &blocks);
    assert!(counted.0 != whole.0);
    let mut without = counted.clone();
    tally_seams(&fi, &borders, Some(&input), &mut counted);
    assert!(counted.0 == whole.0, "{chroma_sampling:?} {bit_depth}");
    // The borders alone say as much as the whole source does.
    tally_seams(&fi, &borders, None, &mut without);
    assert!(without.0 == whole.0, "{chroma_sampling:?} {bit_depth}");
  }

  #[test]
  fn tiles_and_seams_add_up_to_the_frame() {
    for bit_depth in [8, 10] {
      check(ChromaSampling::Cs400, bit_depth);
      check(ChromaSampling::Cs420, bit_depth);
      check(ChromaSampling::Cs422, bit_depth);
      check(ChromaSampling::Cs444, bit_depth);
    }
  }
}
