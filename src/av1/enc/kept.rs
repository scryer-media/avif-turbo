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

use crate::av1::enc::context::{BlockOffset, TileBlockOffset};
use crate::av1::enc::partition::{BlockEdges, BlockSize};
use crate::av1::enc::predict::{FilterIntraMode, PredictionMode};
use crate::av1::enc::tiling::{Area, TileMut};
use crate::av1::enc::transform::{TxSize, TxTypes};
use crate::av1::enc::util::Pixel;
use std::mem;
use std::ops::Range;

/// The mode, the angle delta, the filter and the segment that luma or chroma is
/// coded with. Chroma has no filter.
pub(crate) type PlaneKey = (PredictionMode, i8, Option<FilterIntraMode>, u8);

/// The levels and the reconstruction of the luma of a block, or of its
/// chroma.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CodedPlanes<T: Pixel> {
  /// `None` while there is nothing whole in here.
  key: Option<PlaneKey>,
  /// The scan order of every transform block up to its end, in coding order.
  scans: Vec<&'static [u16]>,
  /// The levels of the transform blocks that have some.
  levels: Vec<T::Coeff>,
  /// Whether `levels` has only those that a scan order gets to, in that order.
  /// Most blocks have few, where their transforms have room for thousands. A
  /// trial has all of them as they are: most trials are not kept, and to pick
  /// the levels takes time.
  packed: bool,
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
      scans: Vec::new(),
      levels: Vec::new(),
      packed: true,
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
  /// For a trial.
  fn unpacked() -> Self {
    CodedPlanes { packed: false, ..CodedPlanes::default() }
  }

  /// Starts over.
  pub fn begin(&mut self) -> &mut Self {
    self.key = None;
    self.scans.clear();
    self.levels.clear();
    self
  }

  /// Adds a transform block, whose levels are zero but at the positions of
  /// `scan`, the scan order up to its end.
  pub fn add_levels(&mut self, levels: &[T::Coeff], scan: &'static [u16]) {
    self.scans.push(scan);
    if self.packed {
      self.levels.extend(scan.iter().map(|&pos| levels[usize::from(pos)]));
    } else if !scan.is_empty() {
      self.levels.extend_from_slice(levels);
    }
  }

  /// Takes over what a trial has, and packs it.
  fn pack(&mut self, trial: &Self) {
    debug_assert!(self.packed && !trial.packed);
    self.begin();
    // The transform blocks of a plane trial all have the same size.
    let coded = trial.scans.iter().filter(|scan| !scan.is_empty()).count();
    let area = trial.levels.len() / coded.max(1);
    let mut blocks = trial.levels.chunks_exact(area.max(1));
    self.levels.reserve(trial.scans.iter().map(|scan| scan.len()).sum());
    for scan in &trial.scans {
      let levels = if scan.is_empty() { None } else { blocks.next() };
      self.add_levels(levels.unwrap_or_default(), scan);
    }
    self.rec.clone_from(&trial.rec);
    self.key = trial.key;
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
    KeptLevels {
      scans: &self.scans,
      levels: &self.levels,
      packed: self.packed,
    }
  }
}

pub(crate) struct KeptLevels<'a, T: Pixel> {
  scans: &'a [&'static [u16]],
  levels: &'a [T::Coeff],
  packed: bool,
}

impl<T: Pixel> KeptLevels<'_, T> {
  /// Puts the levels of the next transform block into zeroed `levels`, and
  /// returns their end.
  pub fn next(&mut self, levels: &mut [T::Coeff]) -> u16 {
    let (&scan, scans) = self.scans.split_first().expect("a transform block");
    self.scans = scans;
    if self.packed {
      let (kept, rest) = self.levels.split_at(scan.len());
      self.levels = rest;
      for (&level, &pos) in kept.iter().zip(scan) {
        levels[usize::from(pos)] = level;
      }
    } else if !scan.is_empty() {
      let (kept, rest) = self.levels.split_at(levels.len());
      self.levels = rest;
      levels.copy_from_slice(kept);
    }
    scan.len() as u16
  }
}

/// The ways to code luma, or chroma, that the search of a block still needs.
#[derive(Debug)]
pub(crate) struct PlaneTrials<T: Pixel> {
  /// Written by the trial that is running, which has no reconstruction in
  /// here.
  pub trial: CodedPlanes<T>,
  /// The last trial that was accepted.
  last: CodedPlanes<T>,
  /// That of the best way to code the block.
  best: CodedPlanes<T>,
}

impl<T: Pixel> Default for PlaneTrials<T> {
  fn default() -> Self {
    PlaneTrials {
      trial: CodedPlanes::unpacked(),
      last: CodedPlanes::unpacked(),
      best: CodedPlanes::unpacked(),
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
    mem::swap(&mut self.trial.scans, &mut self.last.scans);
    mem::swap(&mut self.trial.levels, &mut self.last.levels);
    self.last.finish(key, rec, planes, bo, bsize);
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
  of: Option<(TileBlockOffset, BlockSize, TxSize, TxTypes)>,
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
    &mut self, of: (TileBlockOffset, BlockSize, TxSize, TxTypes),
  ) -> [&mut CodedPlanes<T>; 2] {
    self.of = Some(of);
    [self.luma.begin(), self.chroma.begin()]
  }

  /// The luma and the chroma of a block coded in this way, if they are here.
  pub fn planes(
    &self, of: (TileBlockOffset, BlockSize, TxSize, TxTypes), luma: PlaneKey,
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

  /// Forgets the parts of a block of `bsize` that were searched in one way to
  /// divide it. In another, blocks of the same place and size may have other
  /// blocks around them.
  pub fn forget_parts(&mut self, bsize: BlockSize) {
    for block in self.blocks.iter_mut().flatten() {
      block.of = block.of.filter(|of| of.1.area() >= bsize.area());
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
    &mut self, of: (TileBlockOffset, BlockSize, TxSize, TxTypes),
    trials: &BlockTrials<T>,
  ) {
    let block = self.place(of.0, of.1).get_or_insert_default();
    block.of = Some(of);
    for (to, from) in [
      (&mut block.luma, &trials.luma.best),
      (&mut block.chroma, &trials.chroma.best),
    ] {
      to.key = None;
      if from.key.is_some() {
        to.pack(from);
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

#[cfg(test)]
mod tests {
  use super::CodedPlanes;

  #[test]
  fn levels_come_back_where_they_were() {
    static SCAN: [u16; 16] =
      [0, 4, 1, 2, 5, 8, 12, 9, 6, 3, 7, 10, 13, 14, 11, 15];
    let mut some = [0i16; 16];
    (some[0], some[4], some[5]) = (-300, 1, 7);
    let mut last = [0i16; 16];
    last[15] = -1;
    let blocks = [(some, 5), ([0; 16], 0), (last, 16)];

    let mut kept = CodedPlanes::<u8>::default();
    let mut trial = CodedPlanes::unpacked();
    let mut from_trial = CodedPlanes::default();
    for _ in 0..2 {
      for planes in [&mut kept, &mut trial] {
        planes.begin();
        for (levels, eob) in &blocks {
          planes.add_levels(levels, &SCAN[..*eob]);
        }
      }
      from_trial.pack(&trial);
      assert_eq!(from_trial, kept);
      for planes in [&kept, &trial] {
        let mut known = planes.levels();
        for (levels, eob) in &blocks {
          let mut back = [0i16; 16];
          assert_eq!(usize::from(known.next(&mut back)), *eob);
          assert_eq!(back, *levels);
        }
      }
    }
  }
}
