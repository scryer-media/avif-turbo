// Copyright (c) 2026, The avif-turbo contributors. All rights reserved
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
use crate::av1::enc::frame::*;
use crate::av1::enc::partition::BlockSize;
use crate::av1::enc::transform::TxSize;

/// The most samples a filter reads on one side of an edge.
const fn reach(pli: usize) -> usize {
  if pli == 0 {
    7
  } else {
    3
  }
}

/// What the filters of the edges along one side of a tile read of it.
pub(crate) struct Side<T: Pixel> {
  /// The samples of each plane next to the side, before the deblocking filter.
  /// They are stored row by row, in the order they have in the plane.
  rec: Vec<Vec<T>>,
  /// The same of the picture to encode, when that is not kept for the seams.
  source: Vec<Vec<T>>,
  sizes: Vec<Sizes>,
}

/// The sides of a tile that it shares with others.
pub(crate) struct TileBorders<T: Pixel> {
  pub left: Option<Side<T>>,
  pub right: Option<Side<T>>,
  pub top: Option<Side<T>>,
  pub bottom: Option<Side<T>>,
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

impl<T: Pixel> TileBorders<T> {
  /// The borders of the tile at `index` in the first `planes` planes. `source`
  /// is the picture to encode, for [`Seam::tally`] to do without.
  pub fn new(
    ti: &TilingInfo, index: usize, rec: &Tile<'_, T>,
    source: Option<&Tile<'_, T>>, blocks: &TileBlocks, planes: usize,
  ) -> Self {
    let both = |samples: &dyn Fn(usize, &PlaneRegion<'_, T>) -> Vec<T>| {
      let of = |tile: &Tile<'_, T>| {
        let planes = tile.planes[..planes].iter().enumerate();
        planes.map(|(pli, plane)| samples(pli, plane)).collect()
      };
      (of(rec), source.map(of).unwrap_or_default())
    };
    // The first or the last columns, or rows.
    let columns = |last: bool| {
      let (rec, source) = both(&|pli, plane| {
        let n = reach(pli);
        let &Rect { width, height, .. } = plane.rect();
        let from = if last { width - n } else { 0 };
        let mut out = Vec::with_capacity(n * height);
        for row in plane.rows_iter() {
          out.extend_from_slice(&row[from..from + n]);
        }
        out
      });
      let x = if last { blocks.cols() - 1 } else { 0 };
      let sizes = (0..blocks.rows()).map(|y| (&blocks[y][x]).into()).collect();
      Side { rec, source, sizes }
    };
    let rows = |last: bool| {
      let (rec, source) = both(&|pli, plane| {
        let n = reach(pli);
        let &Rect { width, height, .. } = plane.rect();
        let from = if last { height - n } else { 0 };
        let mut out = Vec::with_capacity(n * width);
        for y in from..from + n {
          out.extend_from_slice(&plane[y]);
        }
        out
      });
      let y = if last { blocks.rows() - 1 } else { 0 };
      let sizes = (0..blocks.cols()).map(|x| (&blocks[y][x]).into()).collect();
      Side { rec, source, sizes }
    };
    let (x, y) = (index % ti.cols, index / ti.cols);
    Self {
      left: (x > 0).then(|| columns(false)),
      right: (x + 1 < ti.cols).then(|| columns(true)),
      top: (y > 0).then(|| rows(false)),
      bottom: (y + 1 < ti.rows).then(|| rows(true)),
    }
  }
}

/// The sides of tiles that wait for the tile on the other side.
pub(crate) struct Seams<T: Pixel> {
  cols: usize,
  /// The seams to the left of each tile and above it.
  waiting: Vec<[Option<Side<T>>; 2]>,
}

impl<T: Pixel> Seams<T> {
  pub fn new(ti: &TilingInfo) -> Self {
    let waiting = (0..ti.tile_count()).map(|_| [None, None]).collect();
    Self { cols: ti.cols, waiting }
  }

  /// Takes the borders of the tile at `index` in raster order, and returns the
  /// seams that have both sides now. The tiles may come in any order.
  pub fn add(
    &mut self, index: usize, borders: TileBorders<T>,
  ) -> impl Iterator<Item = Seam<T>> + use<T> {
    let TileBorders { left, right, top, bottom } = borders;
    let sides = [
      (left, index, 0, false),
      (top, index, 1, false),
      (right, index + 1, 0, true),
      (bottom, index + self.cols, 1, true),
    ];
    let seams = sides.map(|(side, tile, direction, is_before)| {
      let side = side?;
      let waiting = &mut self.waiting[tile][direction];
      let Some(other) = waiting.take() else {
        *waiting = Some(side);
        return None;
      };
      let (before, after) =
        if is_before { (side, other) } else { (other, side) };
      Some(Seam { tile, vertical: direction == 0, before, after })
    });
    seams.into_iter().flatten()
  }
}

/// The edges between two tiles.
pub(crate) struct Seam<T: Pixel> {
  /// The tile to the right of it or below it.
  tile: usize,
  vertical: bool,
  before: Side<T>,
  after: Side<T>,
}

impl<T: Pixel> Seam<T> {
  /// Tallies the edges, which no tile has counted. The sides have the source
  /// too when there is no `input`.
  pub fn tally(
    &self, fi: &FrameInvariants<T>, input: Option<&Tile<T>>,
    tallies: &mut DeblockTallies,
  ) {
    let &Self { tile, vertical, ref before, ref after } = self;
    let ti = &fi.sequence.tiling;
    let (tile_cols, tile_rows) = (
      ti.tile_width_sb << SUPERBLOCK_TO_BLOCK_SHIFT,
      ti.tile_height_sb << SUPERBLOCK_TO_BLOCK_SHIFT,
    );
    let (x0, y0) = (tile % ti.cols * tile_cols, tile / ti.cols * tile_rows);

    for pli in 0..after.rec.len() {
      let (xdec, ydec) = if pli == 0 {
        (0, 0)
      } else {
        fi.sequence.chroma_sampling.get_decimation().unwrap_or((0, 0))
      };
      // The taps of one edge, and the samples of the source there.
      let mut taps: Plane<T> = Plane::new(16, 16, xdec, ydec, 0, 0);
      let mut source_taps = taps.clone();
      let cfg = taps.cfg.clone();
      let n = reach(pli);
      let end = |blocks: usize, crop: usize, dec: usize| {
        let end = blocks.min(crop.div_ceil(MI_SIZE));
        (end + (1 << dec >> 1)) >> dec << dec
      };
      // Along the seam, the first and last block and the subsampling.
      let (start, end, dec) = if vertical {
        (y0, end(fi.h_in_b, fi.height, ydec).min(y0 + tile_rows), ydec)
      } else {
        (x0, end(fi.w_in_b, fi.width, xdec).min(x0 + tile_cols), xdec)
      };

      for along in (start..end).step_by(1 << dec) {
        let block = along - start;
        let bo = TileBlockOffset(if vertical {
          BlockOffset { x: x0, y: along }
        } else {
          BlockOffset { x: along, y: y0 }
        });
        let area = |width, height| Area::Rect { x: 0, y: 0, width, height };
        // Horizontal edges are sized here as they are inside a tile. Subsampled chroma goes by the block at the odd row
        // or column, as `deblock_left` and `deblock_up` do.
        let size = deblock_size(
          &after.sizes[block].into(),
          &before.sizes[block | dec].into(),
          &taps.region(area(16, 16)),
          pli,
          vertical || sizes_horizontal_edges_by_width(fi),
        );
        let half = size / 2;
        let (width, height) = if vertical { (size, 4) } else { (4, size) };
        let first = (block >> dec) * MI_SIZE;
        let copy = |taps: &mut Plane<T>, before: &[T], after: &[T]| {
          let mut taps = taps.region_mut(area(width, height));
          for (i, out) in taps.rows_iter_mut().enumerate() {
            if vertical {
              let at = (first + i) * n;
              let (left, right) = out.split_at_mut(half);
              left.copy_from_slice(&before[at + n - half..at + n]);
              right.copy_from_slice(&after[at..at + half]);
            } else {
              let (from, row) = if i < half {
                (before, n - half + i)
              } else {
                (after, i - half)
              };
              let at = row * (from.len() / n) + first;
              out.copy_from_slice(&from[at..at + MI_SIZE]);
            }
          }
        };
        copy(&mut taps, &before.rec[pli], &after.rec[pli]);
        let source = if let Some(input) = input {
          let PlaneOffset { x, y } = bo.plane_offset(&cfg);
          let half = half as isize;
          let (x, y) = if vertical { (x - half, y) } else { (x, y - half) };
          input.planes[pli].subregion(Area::Rect { x, y, width, height })
        } else {
          copy(&mut source_taps, &before.source[pli], &after.source[pli]);
          source_taps.region(area(width, height))
        };
        tally_edge(
          &taps.region(area(width, height)),
          &source,
          &mut tallies.0[pli][usize::from(!vertical)],
          size,
          vertical,
          fi.sequence.bit_depth,
          fi.deblock_sharpness(),
          fi.cpu_feature_level,
        );
      }
    }
  }
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::av1::enc::encoder::{FrameState, Sequence};
  use crate::av1::enc::prelude::*;
  use crate::av1::enc::transform::TxSize::*;
  use rand::rngs::StdRng;
  use rand::seq::SliceRandom;
  use rand::{Rng, SeedableRng};
  use std::sync::Arc;

  /// The tallies of the tiles and of their seams add up to those of the
  /// frame as one tile.
  fn check(chroma_sampling: ChromaSampling, bit_depth: usize, extended: bool) {
    let (width, height) = (203, 334);
    let mut speed_settings = SpeedSettings::default();
    speed_settings.partition.extended = extended;
    let config = Arc::new(EncoderConfig {
      width,
      height,
      bit_depth,
      chroma_sampling,
      tiles: 6,
      speed_settings,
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
      (BlockSize::BLOCK_16X4, TX_16X4),
      (BlockSize::BLOCK_64X16, TX_64X16),
    ];
    let sizes = if extended { &sizes[..] } else { &sizes[..5] };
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
    for (index, ctx) in ti.tile_iter_mut(&mut fs, &mut blocks).enumerate() {
      let rec = ctx.ts.rec.as_const();
      let tile =
        tally_edges(&fi, &rec, &ctx.ts.input_tile, &ctx.tb.as_const());
      match &mut counted {
        Some(counted) => counted.add(&tile),
        None => counted = Some(tile),
      }
      let blocks = ctx.tb.as_const();
      for source in [None, Some(&ctx.ts.input_tile)] {
        borders.push((
          index,
          TileBorders::new(&ti, index, &rec, source, &blocks, planes),
        ));
      }
    }
    let mut counted = counted.unwrap();
    let (input, blocks) = (fs.input.as_tile(), blocks.as_tile_blocks());
    let whole = tally_edges(&fi, &fs.rec.as_tile(), &input, &blocks);
    assert!(counted.0 != whole.0);
    let mut without = counted.clone();
    // The tiles come in any order.
    borders.shuffle(&mut rng);
    let mut seams = [(); 2].map(|()| Seams::new(&ti));
    for (index, borders) in borders {
      let has_source =
        [&borders.left, &borders.right, &borders.top, &borders.bottom]
          .into_iter()
          .flatten()
          .all(|side| !side.source.is_empty());
      // The borders alone say as much as the whole source does.
      let (input, tallies) = if has_source {
        (None, &mut without)
      } else {
        (Some(&input), &mut counted)
      };
      for seam in seams[usize::from(has_source)].add(index, borders) {
        seam.tally(&fi, input, tallies);
      }
    }
    assert!(counted.0 == whole.0, "{chroma_sampling:?} {bit_depth}");
    assert!(without.0 == whole.0, "{chroma_sampling:?} {bit_depth}");
    // No side is left waiting.
    let mut waiting = seams.iter().flat_map(|seams| &seams.waiting).flatten();
    assert!(waiting.all(Option::is_none));
  }

  #[test]
  fn tiles_and_seams_add_up_to_the_frame() {
    for bit_depth in [8, 10] {
      for extended in [false, true] {
        check(ChromaSampling::Cs400, bit_depth, extended);
        check(ChromaSampling::Cs420, bit_depth, extended);
        check(ChromaSampling::Cs422, bit_depth, extended);
        check(ChromaSampling::Cs444, bit_depth, extended);
      }
    }
  }
}
