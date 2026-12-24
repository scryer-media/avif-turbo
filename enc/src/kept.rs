// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! What the search of a block found, kept until the block is coded.
//!
//! The levels and the reconstruction of a block depend on its mode, its
//! transform, its quantizer and the blocks around it. The search has them for
//! the choice that wins, so coding the block only has to write them.

use crate::context::{BlockOffset, TileBlockOffset};
use crate::partition::{BlockEdges, BlockSize};
use crate::predict::PredictionMode;
use crate::tiling::{Area, TileMut};
use crate::transform::{TxSize, TxType};
use crate::util::{CastFromPrimitive, Pixel};
use std::mem;
use std::ops::Range;

/// The mode, the angle delta and the segment that luma or chroma is coded
/// with.
pub(crate) type PlaneKey = (PredictionMode, i8, u8);

/// The levels and the reconstruction of the luma of a block, or of its
/// chroma.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CodedPlanes<T: Pixel> {
  /// `None` while there is nothing whole in here.
  key: Option<PlaneKey>,
  /// The end of every transform block, in coding order.
  eobs: Vec<u16>,
  /// The levels of the transform blocks that have some.
  levels: Vec<T::Coeff>,
  rec: Vec<T>,
}

// SAFETY: these are vectors of plain numbers, which nothing else refers to.
// `Coefficient` does not say so, but the coefficients of `u8` and `u16`, the
// only pixels there are, are `i16` and `i32`.
unsafe impl<T: Pixel> Send for CodedPlanes<T> {}

impl<T: Pixel> Default for CodedPlanes<T> {
  fn default() -> Self {
    CodedPlanes {
      key: None,
      eobs: Vec::new(),
      levels: Vec::new(),
      rec: Vec::new(),
    }
  }
}

/// The part of plane `p` that a block covers, as far as it is in the tile.
fn covered<T: Pixel>(
  rec: &TileMut<'_, T>, p: usize, bo: TileBlockOffset, bsize: BlockSize,
) -> Area {
  let plane = &rec.planes[p];
  let (xdec, ydec) = (plane.plane_cfg.xdec, plane.plane_cfg.ydec);
  let size = bsize.subsampled_size(xdec, ydec).expect("a size of chroma");
  let origin = bo.plane_offset(plane.plane_cfg);
  let left = |of: usize, from: isize| of.saturating_sub(from as usize);
  Area::BlockRect {
    bo: bo.0,
    width: size.width().min(left(plane.rect().width, origin.x)),
    height: size.height().min(left(plane.rect().height, origin.y)),
  }
}

/// Copies a row, most often a power of two of samples, without a call.
#[inline(always)]
fn copy_row<T: Copy>(to: &mut [T], from: &[T]) {
  #[inline(always)]
  fn copy<T: Copy, const N: usize>(to: &mut [T], from: &[T]) {
    let from: &[T; N] = from.try_into().expect("the length is matched");
    let to: &mut [T; N] = to.try_into().expect("the lengths are equal");
    *to = *from;
  }
  assert_eq!(to.len(), from.len());
  match from.len() {
    4 => copy::<T, 4>(to, from),
    8 => copy::<T, 8>(to, from),
    16 => copy::<T, 16>(to, from),
    32 => copy::<T, 32>(to, from),
    _ => to.copy_from_slice(from),
  }
}

impl<T: Pixel> CodedPlanes<T> {
  /// Starts over.
  pub fn begin(&mut self) -> &mut Self {
    self.key = None;
    self.eobs.clear();
    self.levels.clear();
    self
  }

  /// Zeroed room for the levels of the next transform block.
  pub fn next_levels(&mut self, len: usize) -> &mut [T::Coeff] {
    let start = self.levels.len();
    self.levels.resize(start + len, T::Coeff::cast_from(0));
    &mut self.levels[start..]
  }

  /// Ends the transform block that `next_levels` gave `len` levels.
  pub fn end_levels(&mut self, len: usize, eob: u16) {
    self.eobs.push(eob);
    if eob == 0 {
      self.levels.truncate(self.levels.len() - len);
    }
  }

  /// Takes the reconstruction out of `rec`, now that every transform block is
  /// coded.
  pub fn finish(
    &mut self, key: PlaneKey, rec: &TileMut<'_, T>, planes: Range<usize>,
    bo: TileBlockOffset, bsize: BlockSize,
  ) {
    let mut len = 0;
    for p in planes {
      let area = covered(rec, p, bo, bsize);
      let region = rec.planes[p].as_const();
      let region = region.subregion(area);
      let (width, height) = (region.rect().width, region.rect().height);
      let start = len;
      len += width * height;
      if self.rec.len() < len {
        self.rec.resize(len, T::cast_from(0));
      }
      let to = self.rec[start..len].chunks_exact_mut(width.max(1));
      for (to, from) in to.zip(region.rows_iter()) {
        copy_row(to, from);
      }
    }
    self.rec.truncate(len);
    self.key = Some(key);
  }

  /// Puts the reconstruction back into `rec`.
  pub fn restore(
    &self, rec: &mut TileMut<'_, T>, planes: Range<usize>,
    bo: TileBlockOffset, bsize: BlockSize,
  ) {
    let mut kept = self.rec.as_slice();
    for p in planes {
      let area = covered(rec, p, bo, bsize);
      for row in rec.planes[p].subregion_mut(area).rows_iter_mut() {
        let (from, rest) = kept.split_at(row.len());
        copy_row(row, from);
        kept = rest;
      }
    }
  }

  pub fn holds(&self, key: PlaneKey) -> bool {
    self.key == Some(key)
  }

  /// The levels, one transform block after the other.
  pub fn levels(&self) -> KeptLevels<'_, T> {
    KeptLevels { eobs: &self.eobs, levels: &self.levels }
  }
}

pub(crate) struct KeptLevels<'a, T: Pixel> {
  eobs: &'a [u16],
  levels: &'a [T::Coeff],
}

impl<'a, T: Pixel> KeptLevels<'a, T> {
  /// The levels of the next transform block, of which `len` are coded, and
  /// their end. There are none if the end is zero.
  pub fn next(&mut self, len: usize) -> (&'a [T::Coeff], u16) {
    let (&eob, eobs) = self.eobs.split_first().expect("a transform block");
    self.eobs = eobs;
    let (levels, rest) = self.levels.split_at(if eob == 0 { 0 } else { len });
    self.levels = rest;
    (levels, eob)
  }
}

/// The ways to code luma, or chroma, that the search of a block still needs.
#[derive(Debug)]
pub(crate) struct PlaneTrials<T: Pixel> {
  /// Written by the trial that is running.
  pub trial: CodedPlanes<T>,
  /// The last trial that was accepted.
  last: CodedPlanes<T>,
  /// That of the best way to code the block.
  best: CodedPlanes<T>,
}

impl<T: Pixel> Default for PlaneTrials<T> {
  fn default() -> Self {
    PlaneTrials {
      trial: CodedPlanes::default(),
      last: CodedPlanes::default(),
      best: CodedPlanes::default(),
    }
  }
}

impl<T: Pixel> PlaneTrials<T> {
  fn forget(&mut self) {
    self.last.key = None;
    self.best.key = None;
  }

  /// Keeps the trial that has just run, whose reconstruction is in `rec`.
  pub fn accept(
    &mut self, key: PlaneKey, rec: &TileMut<'_, T>, planes: Range<usize>,
    bo: TileBlockOffset, bsize: BlockSize,
  ) {
    self.trial.finish(key, rec, planes, bo, bsize);
    mem::swap(&mut self.trial, &mut self.last);
  }

  /// The best way to code the block now has `key`, or `None` for one that is
  /// not kept.
  pub fn choose(&mut self, key: Option<PlaneKey>) {
    if key.is_some() && self.best.key == key {
      return;
    }
    if key.is_some() && self.last.key == key {
      mem::swap(&mut self.last, &mut self.best);
    } else {
      self.best.key = None;
    }
  }

  pub const fn best(&self) -> &CodedPlanes<T> {
    &self.best
  }
}

/// The trials of one block.
#[derive(Debug)]
pub(crate) struct BlockTrials<T: Pixel> {
  pub luma: PlaneTrials<T>,
  pub chroma: PlaneTrials<T>,
  /// What every trial is predicted from.
  pub edges: BlockEdges<T>,
}

impl<T: Pixel> Default for BlockTrials<T> {
  fn default() -> Self {
    BlockTrials {
      luma: PlaneTrials::default(),
      chroma: PlaneTrials::default(),
      edges: BlockEdges::default(),
    }
  }
}

/// What the search of a block kept for coding it.
#[derive(Debug)]
pub(crate) struct KeptBlock<T: Pixel> {
  /// Where the block is, and how its luma is transformed. `None` if nothing
  /// is kept.
  of: Option<(TileBlockOffset, BlockSize, TxSize, TxType)>,
  luma: CodedPlanes<T>,
  chroma: CodedPlanes<T>,
}

impl<T: Pixel> Default for KeptBlock<T> {
  fn default() -> Self {
    KeptBlock {
      of: None,
      luma: CodedPlanes::default(),
      chroma: CodedPlanes::default(),
    }
  }
}

impl<T: Pixel> KeptBlock<T> {
  /// Starts over with a block that is coded in this way. Its luma and its
  /// chroma are to be recorded.
  pub fn begin(
    &mut self, of: (TileBlockOffset, BlockSize, TxSize, TxType),
  ) -> [&mut CodedPlanes<T>; 2] {
    self.of = Some(of);
    [self.luma.begin(), self.chroma.begin()]
  }

  /// The luma and the chroma of a block coded in this way, if they are here.
  pub fn planes(
    &self, of: (TileBlockOffset, BlockSize, TxSize, TxType), luma: PlaneKey,
    chroma: PlaneKey,
  ) -> [Option<&CodedPlanes<T>>; 2] {
    if self.of != Some(of) {
      return [None; 2];
    }
    [(&self.luma, luma), (&self.chroma, chroma)]
      .map(|(planes, key)| planes.holds(key).then_some(planes))
  }
}

/// The blocks of a tile whose search is over and that are still to be coded.
///
/// There is one place for each size of block and each quarter of the block
/// around it. A search goes from a block to its parts, and codes the parts
/// before the next block, so whatever is still wanted is not overwritten.
#[derive(Debug)]
pub(crate) struct KeptBlocks<T: Pixel> {
  trials: Option<Box<BlockTrials<T>>>,
  /// A block that is recorded while it is coded, and not yet in its place.
  spare: Option<Box<KeptBlock<T>>>,
  blocks: Vec<Option<Box<KeptBlock<T>>>>,
}

impl<T: Pixel> Default for KeptBlocks<T> {
  fn default() -> Self {
    KeptBlocks { trials: None, spare: None, blocks: Vec::new() }
  }
}

fn place(bo: TileBlockOffset, bsize: BlockSize) -> usize {
  let TileBlockOffset(BlockOffset { x, y }) = bo;
  let quarter = if bsize == BlockSize::BLOCK_64X64 {
    0
  } else {
    (x / bsize.width_mi() & 1) + 2 * (y / bsize.height_mi() & 1)
  };
  4 * bsize as usize + quarter
}

impl<T: Pixel> KeptBlocks<T> {
  /// Forgets every block, but not the memory they are in.
  pub fn forget(&mut self) {
    for block in self.blocks.iter_mut().flatten().chain(&mut self.spare) {
      block.of = None;
    }
  }

  /// Starts the search of a block: forgets what is kept in its place, and
  /// gives room for its trials, which goes back through `hand_back`.
  pub fn trials(
    &mut self, bo: TileBlockOffset, bsize: BlockSize,
  ) -> Box<BlockTrials<T>> {
    if let Some(Some(block)) = self.blocks.get_mut(place(bo, bsize)) {
      block.of = None;
    }
    let mut trials = self.trials.take().unwrap_or_default();
    trials.luma.forget();
    trials.chroma.forget();
    trials.edges.clear();
    trials
  }

  pub fn hand_back(&mut self, trials: Box<BlockTrials<T>>) {
    self.trials = Some(trials);
  }

  fn place(
    &mut self, bo: TileBlockOffset, bsize: BlockSize,
  ) -> &mut Option<Box<KeptBlock<T>>> {
    let place = place(bo, bsize);
    if self.blocks.len() <= place {
      self.blocks.resize_with(place + 1, || None);
    }
    &mut self.blocks[place]
  }

  /// Room to record a block in while it is coded, to be given to `recorded`.
  pub fn spare(&mut self) -> Box<KeptBlock<T>> {
    self.spare.take().unwrap_or_default()
  }

  pub fn recorded(&mut self, block: Box<KeptBlock<T>>) {
    self.spare = Some(block);
  }

  /// Keeps the block that was recorded last, which is the one at `bo`.
  pub fn keep_recorded(&mut self, bo: TileBlockOffset, bsize: BlockSize) {
    let recorded = self.spare.take();
    debug_assert!(recorded
      .as_ref()
      .and_then(|block| block.of)
      .is_some_and(|of| (of.0, of.1) == (bo, bsize)));
    self.spare = mem::replace(self.place(bo, bsize), recorded);
  }

  /// Keeps the best trials of a block.
  pub fn keep(
    &mut self, of: (TileBlockOffset, BlockSize, TxSize, TxType),
    trials: &BlockTrials<T>,
  ) {
    let block = self.place(of.0, of.1).get_or_insert_default();
    block.of = Some(of);
    for (to, from) in [
      (&mut block.luma, &trials.luma.best),
      (&mut block.chroma, &trials.chroma.best),
    ] {
      to.key = from.key;
      if from.key.is_some() {
        to.eobs.clone_from(&from.eobs);
        to.levels.clone_from(&from.levels);
        to.rec.clone_from(&from.rec);
      }
    }
  }

  /// Takes what is kept in the place of a block, to be put back with `put`.
  pub fn take(
    &mut self, bo: TileBlockOffset, bsize: BlockSize,
  ) -> Option<Box<KeptBlock<T>>> {
    self.blocks.get_mut(place(bo, bsize)).and_then(Option::take)
  }

  pub fn put(
    &mut self, bo: TileBlockOffset, bsize: BlockSize,
    block: Option<Box<KeptBlock<T>>>,
  ) {
    if let Some(to) = self.blocks.get_mut(place(bo, bsize)) {
      *to = block;
    }
  }
}
