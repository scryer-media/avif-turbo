// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use std::mem::MaybeUninit;

use super::*;

use crate::av1::enc::cpu_features::CpuFeatureLevel;

use crate::av1::enc::palette::{
  bsize_ctx, color_context, color_literals_uv, color_literals_y,
  palette_cache, wavefront, BlockDims, PaletteInfo, PALETTE_MAX_SIZE,
  PALETTE_MIN_SIZE,
};
use crate::av1::enc::predict::{FilterIntraMode, PredictionMode};

pub const MAX_PLANES: usize = 3;

pub const MAX_ANGLE_DELTA: usize = 3;

/// The least change of a quantizer index whose size is not one symbol.
pub const DELTA_Q_SMALL: u32 = 3;

pub const DIRECTIONAL_MODES: usize = 8;
pub const KF_MODE_CONTEXTS: usize = 5;

pub const PLANE_TYPES: usize = 2;

pub const COEFF_CONTEXT_MAX_WIDTH: usize = MAX_TILE_WIDTH / MI_SIZE;

/// Absolute offset in blocks, where a block is defined
/// to be an `N*N` square where `N == (1 << BLOCK_TO_PLANE_SHIFT)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockOffset {
  pub x: usize,
  pub y: usize,
}

/// Absolute offset in blocks inside a plane, where a block is defined
/// to be an `N*N` square where `N == (1 << BLOCK_TO_PLANE_SHIFT)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaneBlockOffset(pub BlockOffset);

/// Absolute offset in blocks inside a tile, where a block is defined
/// to be an `N*N` square where `N == (1 << BLOCK_TO_PLANE_SHIFT)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TileBlockOffset(pub BlockOffset);

impl BlockOffset {
  /// Offset of the superblock in which this block is located.
  #[inline]
  const fn sb_offset(self) -> SuperBlockOffset {
    SuperBlockOffset {
      x: self.x >> SUPERBLOCK_TO_BLOCK_SHIFT,
      y: self.y >> SUPERBLOCK_TO_BLOCK_SHIFT,
    }
  }

  /// Offset of the top-left pixel of this block.
  #[inline]
  const fn plane_offset(self, plane: &PlaneConfig) -> PlaneOffset {
    PlaneOffset {
      x: (self.x >> plane.xdec << BLOCK_TO_PLANE_SHIFT) as isize,
      y: (self.y >> plane.ydec << BLOCK_TO_PLANE_SHIFT) as isize,
    }
  }

  /// Convert to plane offset without decimation.
  #[inline]
  const fn to_luma_plane_offset(self) -> PlaneOffset {
    PlaneOffset {
      x: (self.x as isize) << BLOCK_TO_PLANE_SHIFT,
      y: (self.y as isize) << BLOCK_TO_PLANE_SHIFT,
    }
  }

  #[inline]
  const fn y_in_sb(self) -> usize {
    self.y % MIB_SIZE
  }

  #[inline]
  fn with_offset(self, col_offset: isize, row_offset: isize) -> BlockOffset {
    let x = self.x as isize + col_offset;
    let y = self.y as isize + row_offset;
    debug_assert!(x >= 0);
    debug_assert!(y >= 0);

    BlockOffset { x: x as usize, y: y as usize }
  }
}

impl PlaneBlockOffset {
  /// Offset of the superblock in which this block is located.
  #[inline]
  pub const fn sb_offset(self) -> PlaneSuperBlockOffset {
    PlaneSuperBlockOffset(self.0.sb_offset())
  }

  /// Offset of the top-left pixel of this block.
  #[inline]
  pub const fn plane_offset(self, plane: &PlaneConfig) -> PlaneOffset {
    self.0.plane_offset(plane)
  }

  /// Convert to plane offset without decimation.
  #[inline]
  pub const fn to_luma_plane_offset(self) -> PlaneOffset {
    self.0.to_luma_plane_offset()
  }

  #[inline]
  pub const fn y_in_sb(self) -> usize {
    self.0.y_in_sb()
  }

  #[inline]
  pub fn with_offset(
    self, col_offset: isize, row_offset: isize,
  ) -> PlaneBlockOffset {
    Self(self.0.with_offset(col_offset, row_offset))
  }
}

impl TileBlockOffset {
  /// Offset of the superblock in which this block is located.
  #[inline]
  pub const fn sb_offset(self) -> TileSuperBlockOffset {
    TileSuperBlockOffset(self.0.sb_offset())
  }

  /// Offset of the top-left pixel of this block.
  #[inline]
  pub const fn plane_offset(self, plane: &PlaneConfig) -> PlaneOffset {
    self.0.plane_offset(plane)
  }

  /// Convert to plane offset without decimation.
  #[inline]
  pub const fn to_luma_plane_offset(self) -> PlaneOffset {
    self.0.to_luma_plane_offset()
  }

  #[inline]
  pub const fn y_in_sb(self) -> usize {
    self.0.y_in_sb()
  }

  #[inline]
  pub fn with_offset(
    self, col_offset: isize, row_offset: isize,
  ) -> TileBlockOffset {
    Self(self.0.with_offset(col_offset, row_offset))
  }
}

#[derive(Copy, Clone)]
pub struct Block {
  pub mode: PredictionMode,
  pub skip: bool,
  pub bsize: BlockSize,
  pub txsize: TxSize,
  pub segmentation_idx: u8,
  /// Whether luma is predicted from a palette.
  pub luma_palette: bool,
}

impl Default for Block {
  fn default() -> Block {
    Block {
      mode: PredictionMode::DC_PRED,
      skip: false,
      bsize: BLOCK_64X64,
      txsize: TX_64X64,
      segmentation_idx: 0,
      luma_palette: false,
    }
  }
}

#[derive(Clone)]
pub struct BlockContextCheckpoint {
  x: usize,
  chroma_sampling: ChromaSampling,
  cdef_coded: bool,
  delta_q_due: bool,
  current_qidx: u8,
  above_partition_context: [u8; MIB_SIZE >> 1],
  // left context is also at 8x8 granularity
  left_partition_context: [u8; MIB_SIZE >> 1],
  above_tx_context: [u8; MIB_SIZE],
  left_tx_context: [u8; MIB_SIZE],
  above_coeff_context: [[u8; MIB_SIZE]; MAX_PLANES],
  left_coeff_context: [[u8; MIB_SIZE]; MAX_PLANES],
}

pub struct BlockContext<'a> {
  pub cdef_coded: bool,
  /// Whether the next block is the first of its superblock, and says which
  /// quantizer the superblock has.
  pub delta_q_due: bool,
  /// The quantizer index last coded in the tile.
  pub current_qidx: u8,
  pub above_partition_context: [u8; PARTITION_CONTEXT_MAX_WIDTH],
  pub left_partition_context: [u8; MIB_SIZE >> 1],
  pub above_tx_context: [u8; COEFF_CONTEXT_MAX_WIDTH],
  pub left_tx_context: [u8; MIB_SIZE],
  pub above_coeff_context: [[u8; COEFF_CONTEXT_MAX_WIDTH]; MAX_PLANES],
  pub left_coeff_context: [[u8; MIB_SIZE]; MAX_PLANES],
  pub blocks: &'a mut TileBlocksMut<'a>,
  /// What filters the luma of the block that is being measured or coded. No
  /// other block reads it.
  pub filter_intra: Option<FilterIntraMode>,
  /// The palettes of the blocks in the current superblock and the one to its
  /// left, by position. Empty unless the search for palettes is on.
  palettes: Vec<PaletteInfo>,
}

/// The columns of `BlockContext::palettes`, two superblocks wide.
const PALETTE_COLS: usize = 2 * MIB_SIZE;

const fn palette_index(bo: TileBlockOffset) -> usize {
  (bo.0.y % MIB_SIZE) * PALETTE_COLS + bo.0.x % PALETTE_COLS
}

impl<'a> BlockContext<'a> {
  pub fn new(blocks: &'a mut TileBlocksMut<'a>) -> Self {
    BlockContext {
      cdef_coded: false,
      delta_q_due: false,
      current_qidx: 0,
      above_partition_context: [0; PARTITION_CONTEXT_MAX_WIDTH],
      left_partition_context: [0; MIB_SIZE >> 1],
      above_tx_context: [0; COEFF_CONTEXT_MAX_WIDTH],
      left_tx_context: [0; MIB_SIZE],
      above_coeff_context: [
        [0; COEFF_CONTEXT_MAX_WIDTH],
        [0; COEFF_CONTEXT_MAX_WIDTH],
        [0; COEFF_CONTEXT_MAX_WIDTH],
      ],
      left_coeff_context: [[0; MIB_SIZE]; MAX_PLANES],
      blocks,
      filter_intra: None,
      palettes: Vec::new(),
    }
  }

  /// Makes room for the palettes of the blocks. Without it `set_palette`
  /// does nothing and no block has a palette.
  pub fn enable_palettes(&mut self) {
    self.palettes = vec![PaletteInfo::default(); MIB_SIZE * PALETTE_COLS];
  }

  /// The palette last set for the block at `bo`, which lies in the current
  /// superblock or the one to its left.
  pub fn palette(&self, bo: TileBlockOffset) -> PaletteInfo {
    self.palettes.get(palette_index(bo)).copied().unwrap_or_default()
  }

  /// Sets the palette that the block at `bo` is predicted from. As with the
  /// segment, this comes before the block is measured or coded.
  pub fn set_palette(
    &mut self, bo: TileBlockOffset, bsize: BlockSize, palette: &PaletteInfo,
  ) {
    if self.palettes.is_empty() {
      debug_assert_eq!(*palette, PaletteInfo::default());
      return;
    }
    // A block lies inside one superblock, so its rows never wrap.
    let rows = self.palettes[palette_index(bo)..].chunks_mut(PALETTE_COLS);
    for row in rows.take(bsize.height_mi()) {
      row[..bsize.width_mi()].fill(*palette);
    }
    self.blocks.set_luma_palette(bo, bsize, palette.size[0] > 0);
  }

  pub fn checkpoint(
    &self, tile_bo: &TileBlockOffset, chroma_sampling: ChromaSampling,
  ) -> BlockContextCheckpoint {
    let x = tile_bo.0.x & (COEFF_CONTEXT_MAX_WIDTH - MIB_SIZE);
    let mut checkpoint = BlockContextCheckpoint {
      x,
      chroma_sampling,
      cdef_coded: self.cdef_coded,
      delta_q_due: self.delta_q_due,
      current_qidx: self.current_qidx,
      above_partition_context: [0; MIB_SIZE >> 1],
      left_partition_context: self.left_partition_context,
      above_tx_context: [0; MIB_SIZE],
      left_tx_context: self.left_tx_context,
      above_coeff_context: [[0; MIB_SIZE]; MAX_PLANES],
      left_coeff_context: self.left_coeff_context,
    };
    checkpoint.above_partition_context.copy_from_slice(
      &self.above_partition_context[(x >> 1)..][..(MIB_SIZE >> 1)],
    );
    checkpoint
      .above_tx_context
      .copy_from_slice(&self.above_tx_context[x..][..MIB_SIZE]);
    let num_planes =
      if chroma_sampling == ChromaSampling::Cs400 { 1 } else { 3 };
    for (p, (dst, src)) in checkpoint
      .above_coeff_context
      .iter_mut()
      .zip(self.above_coeff_context.iter())
      .enumerate()
      .take(num_planes)
    {
      let xdec = (p > 0 && chroma_sampling != ChromaSampling::Cs444) as usize;
      dst.copy_from_slice(&src[(x >> xdec)..][..MIB_SIZE]);
    }
    checkpoint
  }

  pub fn rollback(&mut self, checkpoint: &BlockContextCheckpoint) {
    let x = checkpoint.x & (COEFF_CONTEXT_MAX_WIDTH - MIB_SIZE);
    self.cdef_coded = checkpoint.cdef_coded;
    self.delta_q_due = checkpoint.delta_q_due;
    self.current_qidx = checkpoint.current_qidx;
    self.above_partition_context[(x >> 1)..][..(MIB_SIZE >> 1)]
      .copy_from_slice(&checkpoint.above_partition_context);
    self.left_partition_context = checkpoint.left_partition_context;
    self.above_tx_context[x..][..MIB_SIZE]
      .copy_from_slice(&checkpoint.above_tx_context);
    self.left_tx_context = checkpoint.left_tx_context;
    let num_planes =
      if checkpoint.chroma_sampling == ChromaSampling::Cs400 { 1 } else { 3 };
    for (p, (dst, src)) in self
      .above_coeff_context
      .iter_mut()
      .zip(checkpoint.above_coeff_context.iter())
      .enumerate()
      .take(num_planes)
    {
      let xdec = (p > 0 && checkpoint.chroma_sampling != ChromaSampling::Cs444)
        as usize;
      dst[(x >> xdec)..][..MIB_SIZE].copy_from_slice(src);
    }
    self.left_coeff_context = checkpoint.left_coeff_context;
  }

  #[inline]
  pub fn set_dc_sign(cul_level: &mut u32, dc_val: i32) {
    if dc_val < 0 {
      *cul_level |= 1 << COEFF_CONTEXT_BITS;
    } else if dc_val > 0 {
      *cul_level += 2 << COEFF_CONTEXT_BITS;
    }
  }

  pub fn set_coeff_context(
    &mut self, plane: usize, bo: TileBlockOffset, tx_size: TxSize,
    xdec: usize, ydec: usize, value: u8,
  ) {
    for above in &mut self.above_coeff_context[plane][(bo.0.x >> xdec)..]
      [..tx_size.width_mi()]
    {
      *above = value;
    }
    let bo_y = bo.y_in_sb();
    for left in &mut self.left_coeff_context[plane][(bo_y >> ydec)..]
      [..tx_size.height_mi()]
    {
      *left = value;
    }
  }

  fn reset_left_coeff_context(&mut self, plane: usize) {
    for c in &mut self.left_coeff_context[plane] {
      *c = 0;
    }
  }

  fn reset_left_partition_context(&mut self) {
    for c in &mut self.left_partition_context {
      *c = 0;
    }
  }

  pub fn update_tx_size_context(
    &mut self, bo: TileBlockOffset, bsize: BlockSize, tx_size: TxSize,
  ) {
    let n4_w = bsize.width_mi();
    let n4_h = bsize.height_mi();

    let tx_w = tx_size.width() as u8;
    let tx_h = tx_size.height() as u8;

    let above_ctx = &mut self.above_tx_context[bo.0.x..bo.0.x + n4_w];
    let left_ctx =
      &mut self.left_tx_context[bo.y_in_sb()..bo.y_in_sb() + n4_h];

    for v in above_ctx[0..n4_w].iter_mut() {
      *v = tx_w;
    }

    for v in left_ctx[0..n4_h].iter_mut() {
      *v = tx_h;
    }
  }

  fn reset_left_tx_context(&mut self) {
    for c in &mut self.left_tx_context {
      *c = 0;
    }
  }

  pub fn reset_left_contexts(&mut self, planes: usize) {
    for p in 0..planes {
      BlockContext::reset_left_coeff_context(self, p);
    }
    BlockContext::reset_left_partition_context(self);

    BlockContext::reset_left_tx_context(self);
  }

  pub fn get_txb_ctx(
    &self, plane_bsize: BlockSize, tx_size: TxSize, plane: usize,
    bo: TileBlockOffset, xdec: usize, ydec: usize, frame_clipped_txw: usize,
    frame_clipped_txh: usize,
  ) -> TXB_CTX {
    let mut txb_ctx = TXB_CTX { txb_skip_ctx: 0, dc_sign_ctx: 0 };
    const MAX_TX_SIZE_UNIT: usize = 16;
    const signs: [i8; 3] = [0, -1, 1];
    const dc_sign_contexts: [usize; 4 * MAX_TX_SIZE_UNIT + 1] = [
      1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
      1, 1, 1, 1, 1, 1, 1, 1, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
      2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    ];
    let mut dc_sign: i16 = 0;

    let above_ctxs = &self.above_coeff_context[plane][(bo.0.x >> xdec)..]
      [..frame_clipped_txw >> 2];
    let left_ctxs = &self.left_coeff_context[plane][(bo.y_in_sb() >> ydec)..]
      [..frame_clipped_txh >> 2];

    // Decide txb_ctx.dc_sign_ctx
    for &ctx in above_ctxs {
      let sign = ctx >> COEFF_CONTEXT_BITS;
      dc_sign += signs[sign as usize] as i16;
    }

    for &ctx in left_ctxs {
      let sign = ctx >> COEFF_CONTEXT_BITS;
      dc_sign += signs[sign as usize] as i16;
    }

    txb_ctx.dc_sign_ctx =
      dc_sign_contexts[(dc_sign + 2 * MAX_TX_SIZE_UNIT as i16) as usize];

    // Decide txb_ctx.txb_skip_ctx
    if plane == 0 {
      if plane_bsize == tx_size.block_size() {
        txb_ctx.txb_skip_ctx = 0;
      } else {
        // This is the algorithm to generate table skip_contexts[min][max].
        //    if (!max)
        //      txb_skip_ctx = 1;
        //    else if (!min)
        //      txb_skip_ctx = 2 + (max > 3);
        //    else if (max <= 3)
        //      txb_skip_ctx = 4;
        //    else if (min <= 3)
        //      txb_skip_ctx = 5;
        //    else
        //      txb_skip_ctx = 6;
        const skip_contexts: [[u8; 5]; 5] = [
          [1, 2, 2, 2, 3],
          [1, 4, 4, 4, 5],
          [1, 4, 4, 4, 5],
          [1, 4, 4, 4, 5],
          [1, 4, 4, 4, 6],
        ];

        let top: u8 = above_ctxs.iter().fold(0, |acc, ctx| acc | *ctx)
          & COEFF_CONTEXT_MASK as u8;

        let left: u8 = left_ctxs.iter().fold(0, |acc, ctx| acc | *ctx)
          & COEFF_CONTEXT_MASK as u8;

        let max = cmp::min(top | left, 4);
        let min = cmp::min(cmp::min(top, left), 4);
        txb_ctx.txb_skip_ctx =
          skip_contexts[min as usize][max as usize] as usize;
      }
    } else {
      let top: u8 = above_ctxs.iter().fold(0, |acc, ctx| acc | *ctx);
      let left: u8 = left_ctxs.iter().fold(0, |acc, ctx| acc | *ctx);
      let ctx_base = (top != 0) as usize + (left != 0) as usize;
      let ctx_offset = if num_pels_log2_lookup[plane_bsize as usize]
        > num_pels_log2_lookup[tx_size.block_size() as usize]
      {
        10
      } else {
        7
      };
      txb_ctx.txb_skip_ctx = ctx_base + ctx_offset;
    }

    txb_ctx
  }
}

#[derive(Clone)]
pub struct FrameBlocks {
  blocks: Vec<Block>,
  pub cols: usize,
  pub rows: usize,
}

impl FrameBlocks {
  pub fn new(cols: usize, rows: usize) -> Self {
    Self { blocks: vec![Block::default(); cols * rows], cols, rows }
  }

  /// Makes this what `new` gives, in the memory it has.
  pub fn reset(&mut self, cols: usize, rows: usize) {
    self.blocks.clear();
    self.blocks.resize(cols * rows, Block::default());
    self.cols = cols;
    self.rows = rows;
  }

  pub(crate) const fn len(&self) -> usize {
    self.blocks.len()
  }

  pub(crate) const fn as_ptr(&self) -> *const Block {
    self.blocks.as_ptr()
  }

  pub(crate) const fn as_mut_ptr(&mut self) -> *mut Block {
    self.blocks.as_mut_ptr()
  }

  #[inline(always)]
  pub fn as_tile_blocks(&self) -> TileBlocks<'_> {
    TileBlocks::new(self, 0, 0, self.cols, self.rows)
  }

  #[inline(always)]
  pub fn as_tile_blocks_mut(&mut self) -> TileBlocksMut<'_> {
    TileBlocksMut::new(self, 0, 0, self.cols, self.rows)
  }
}

impl Index<usize> for FrameBlocks {
  type Output = [Block];
  #[inline]
  fn index(&self, index: usize) -> &Self::Output {
    &self.blocks[index * self.cols..(index + 1) * self.cols]
  }
}

impl IndexMut<usize> for FrameBlocks {
  #[inline]
  fn index_mut(&mut self, index: usize) -> &mut Self::Output {
    &mut self.blocks[index * self.cols..(index + 1) * self.cols]
  }
}

// for convenience, also index by BlockOffset

impl Index<PlaneBlockOffset> for FrameBlocks {
  type Output = Block;
  #[inline]
  fn index(&self, bo: PlaneBlockOffset) -> &Self::Output {
    &self[bo.0.y][bo.0.x]
  }
}

impl IndexMut<PlaneBlockOffset> for FrameBlocks {
  #[inline]
  fn index_mut(&mut self, bo: PlaneBlockOffset) -> &mut Self::Output {
    &mut self[bo.0.y][bo.0.x]
  }
}

impl ContextWriter<'_> {
  pub fn get_cdf_intra_mode_kf(
    &self, bo: TileBlockOffset,
  ) -> &[u16; INTRA_MODES] {
    static intra_mode_context: [usize; INTRA_MODES] =
      [0, 1, 2, 3, 4, 4, 4, 4, 3, 0, 1, 2, 0];
    let above_mode = if bo.0.y > 0 {
      self.bc.blocks.above_of(bo).mode
    } else {
      PredictionMode::DC_PRED
    };
    let left_mode = if bo.0.x > 0 {
      self.bc.blocks.left_of(bo).mode
    } else {
      PredictionMode::DC_PRED
    };
    let above_ctx = intra_mode_context[above_mode as usize];
    let left_ctx = intra_mode_context[left_mode as usize];
    &self.fc.kf_y_cdf[above_ctx][left_ctx]
  }

  pub fn write_intra_mode_kf<W: Writer>(
    &mut self, w: &mut W, bo: TileBlockOffset, mode: PredictionMode,
  ) {
    static intra_mode_context: [usize; INTRA_MODES] =
      [0, 1, 2, 3, 4, 4, 4, 4, 3, 0, 1, 2, 0];
    let above_mode = if bo.0.y > 0 {
      self.bc.blocks.above_of(bo).mode
    } else {
      PredictionMode::DC_PRED
    };
    let left_mode = if bo.0.x > 0 {
      self.bc.blocks.left_of(bo).mode
    } else {
      PredictionMode::DC_PRED
    };
    let above_ctx = intra_mode_context[above_mode as usize];
    let left_ctx = intra_mode_context[left_mode as usize];
    let cdf = &self.fc.kf_y_cdf[above_ctx][left_ctx];
    symbol_with_update!(self, w, mode as u32, cdf);
  }

  #[inline]
  pub fn write_intra_uv_mode<W: Writer>(
    &mut self, w: &mut W, uv_mode: PredictionMode, y_mode: PredictionMode,
    bs: BlockSize,
  ) {
    if bs.cfl_allowed() {
      let cdf = &self.fc.uv_mode_cfl_cdf[y_mode as usize];
      symbol_with_update!(self, w, uv_mode as u32, cdf);
    } else {
      let cdf = &self.fc.uv_mode_cdf[y_mode as usize];
      symbol_with_update!(self, w, uv_mode as u32, cdf);
    }
  }

  #[inline]
  pub fn write_angle_delta<W: Writer>(
    &mut self, w: &mut W, angle: i8, mode: PredictionMode,
  ) {
    symbol_with_update!(
      self,
      w,
      (angle + MAX_ANGLE_DELTA as i8) as u32,
      &self.fc.angle_delta_cdf
        [mode as usize - PredictionMode::V_PRED as usize]
    );
  }

  /// The colour cache of plane 0 (Y) or 1 (U) for the block at `bo`.
  // libaom: av1_get_palette_cache
  pub fn palette_cache(
    &self, bo: TileBlockOffset, plane: usize,
  ) -> ArrayVec<u16, { 2 * PALETTE_MAX_SIZE }> {
    // The row above a superblock is not used.
    let above =
      (bo.0.y % MIB_SIZE != 0).then(|| self.bc.palette(bo.with_offset(0, -1)));
    let left = (bo.0.x > 0).then(|| self.bc.palette(bo.with_offset(-1, 0)));
    palette_cache(above.as_ref(), left.as_ref(), plane)
  }

  /// Writes whether the luma of a block of DC prediction is filtered, and how.
  pub fn write_filter_intra<W: Writer>(
    &mut self, w: &mut W, bsize: BlockSize,
  ) {
    let filter = self.bc.filter_intra;
    let cdf = &self.fc.filter_intra_cdfs[bsize as usize];
    symbol_with_update!(self, w, filter.is_some() as u32, cdf);
    if let Some(filter) = filter {
      let cdf = &self.fc.filter_intra_mode_cdf;
      symbol_with_update!(self, w, filter as u32, cdf);
    }
  }

  /// Writes whether luma and chroma use a palette, and its colours.
  // libaom: write_palette_mode_info, av1_get_palette_mode_ctx
  pub fn write_palette_mode_info<W: Writer>(
    &mut self, w: &mut W, bsize: BlockSize, bo: TileBlockOffset,
    luma_mode: PredictionMode, chroma_mode: PredictionMode, has_chroma: bool,
    bit_depth: usize,
  ) {
    let palette = self.bc.palette(bo);
    let bsize_ctx = bsize_ctx(bsize);

    if luma_mode == PredictionMode::DC_PRED {
      let n = palette.size[0] as u32;
      let above = bo.0.y > 0 && self.bc.blocks.above_of(bo).luma_palette;
      let left = bo.0.x > 0 && self.bc.blocks.left_of(bo).luma_palette;
      let ctx = above as usize + left as usize;
      let cdf = &self.fc.palette_y_mode_cdfs[bsize_ctx][ctx];
      symbol_with_update!(self, w, (n > 0) as u32, cdf);
      if n > 0 {
        let cdf = &self.fc.palette_size_cdf[0][bsize_ctx];
        symbol_with_update!(self, w, n - PALETTE_MIN_SIZE as u32, cdf);
        let cache = self.palette_cache(bo, 0);
        for (bits, v) in color_literals_y(&cache, palette.colors(0), bit_depth)
        {
          w.literal(bits, v);
        }
      }
    }

    if has_chroma && chroma_mode == PredictionMode::DC_PRED {
      let n = palette.size[1] as u32;
      let cdf = &self.fc.palette_uv_mode_cdfs[(palette.size[0] > 0) as usize];
      symbol_with_update!(self, w, (n > 0) as u32, cdf);
      if n > 0 {
        let cdf = &self.fc.palette_size_cdf[1][bsize_ctx];
        symbol_with_update!(self, w, n - PALETTE_MIN_SIZE as u32, cdf);
        let cache = self.palette_cache(bo, 1);
        let lits = color_literals_uv(
          &cache,
          palette.colors(1),
          palette.colors(2),
          bit_depth,
        );
        for (bits, v) in lits {
          w.literal(bits, v);
        }
      }
    }
  }

  /// Writes the colour index map of one plane type: the first index, then
  /// the rest in wavefront order with their neighbour contexts.
  // libaom: pack_map_tokens, av1_get_palette_color_index_context
  pub fn write_palette_tokens<W: Writer>(
    &mut self, w: &mut W, plane_type: usize, n: usize, map: &[u8],
    dims: BlockDims,
  ) {
    w.write_quniform(n as u32, map[0] as u32);
    wavefront(dims.rows, dims.cols, |r, c| {
      let (ctx, s) = color_context(map, dims.width, r, c, n);
      match n {
        2 => {
          let cdf = &self.fc.palette_color_2_cdf[plane_type][ctx];
          symbol_with_update!(self, w, s, cdf);
        }
        3 => {
          let cdf = &self.fc.palette_color_3_cdf[plane_type][ctx];
          symbol_with_update!(self, w, s, cdf);
        }
        4 => {
          let cdf = &self.fc.palette_color_4_cdf[plane_type][ctx];
          symbol_with_update!(self, w, s, cdf);
        }
        5 => {
          let cdf = &self.fc.palette_color_5_cdf[plane_type][ctx];
          symbol_with_update!(self, w, s, cdf);
        }
        6 => {
          let cdf = &self.fc.palette_color_6_cdf[plane_type][ctx];
          symbol_with_update!(self, w, s, cdf);
        }
        7 => {
          let cdf = &self.fc.palette_color_7_cdf[plane_type][ctx];
          symbol_with_update!(self, w, s, cdf);
        }
        _ => {
          let cdf = &self.fc.palette_color_8_cdf[plane_type][ctx];
          symbol_with_update!(self, w, s, cdf);
        }
      }
    });
  }

  pub fn write_coeffs_lv_map<T: Coefficient, W: Writer>(
    &mut self, w: &mut W, plane: usize, bo: TileBlockOffset, coeffs_in: &[T],
    eob: u16, pred_mode: PredictionMode, tx_size: TxSize, tx_type: TxType,
    plane_bsize: BlockSize, xdec: usize, ydec: usize,
    use_reduced_tx_set: bool, frame_clipped_txw: usize,
    frame_clipped_txh: usize, cpu: CpuFeatureLevel,
  ) -> bool {
    debug_assert!(frame_clipped_txw != 0);
    debug_assert!(frame_clipped_txh != 0);

    // Note: Both intra and inter mode uses inter scan order. Surprised?
    let scan: &[u16] = &av1_scan_orders[tx_size as usize][tx_type as usize]
      .scan[..usize::from(eob)];
    let height = av1_get_coded_tx_size(tx_size).height();

    let txs_ctx = Self::get_txsize_entropy_ctx(tx_size);
    let txb_ctx = self.bc.get_txb_ctx(
      plane_bsize,
      tx_size,
      plane,
      bo,
      xdec,
      ydec,
      frame_clipped_txw,
      frame_clipped_txh,
    );

    {
      let cdf = &self.fc.txb_skip_cdf[txs_ctx][txb_ctx.txb_skip_ctx];
      symbol_with_update!(self, w, (eob == 0) as u32, cdf);
    }

    if eob == 0 {
      self.bc.set_coeff_context(plane, bo, tx_size, xdec, ydec, 0);
      return false;
    }
    // A block with coefficients is not coded again without.
    self.fc_log.settle();

    let mut levels_buf = [MaybeUninit::uninit(); TX_PAD_2D];
    let levels = Self::zeroed_levels(&mut levels_buf, tx_size);

    self.txb_init_levels(coeffs_in, height, levels, height + TX_PAD_HOR, cpu);

    let tx_class = tx_type_to_class[tx_type as usize];
    let plane_type = usize::from(plane != 0);

    // Signal tx_type for luma plane only
    if plane == 0 {
      self.write_tx_type(w, tx_size, tx_type, pred_mode, use_reduced_tx_set);
    }

    self.encode_eob(eob, tx_size, tx_class, txs_ctx, plane_type, w);
    let block = CoeffBlock {
      coeffs: coeffs_in,
      levels,
      scan,
      tx_size,
      tx_class,
      txs_ctx,
      plane_type,
      dc_sign_ctx: txb_ctx.dc_sign_ctx,
    };
    let cul_level = if w.counts_only() || self.fc_log.keeps() {
      self.encode_coeffs::<T, W, true>(&block, w, cpu)
    } else {
      self.encode_coeffs::<T, W, false>(&block, w, cpu)
    };
    self.bc.set_coeff_context(plane, bo, tx_size, xdec, ydec, cul_level as u8);
    true
  }

  fn encode_eob<W: Writer>(
    &mut self, eob: u16, tx_size: TxSize, tx_class: TxClass, txs_ctx: usize,
    plane_type: usize, w: &mut W,
  ) {
    let (eob_pt, eob_extra) = Self::get_eob_pos_token(eob);
    let eob_multi_ctx: usize = usize::from(tx_class != TX_CLASS_2D);

    match eob_multi_size(tx_size) {
      0 => {
        let cdf = &self.fc.eob_flag_cdf16[plane_type][eob_multi_ctx];
        symbol_with_update!(self, w, eob_pt - 1, cdf);
      }
      1 => {
        let cdf = &self.fc.eob_flag_cdf32[plane_type][eob_multi_ctx];
        symbol_with_update!(self, w, eob_pt - 1, cdf);
      }
      2 => {
        let cdf = &self.fc.eob_flag_cdf64[plane_type][eob_multi_ctx];
        symbol_with_update!(self, w, eob_pt - 1, cdf);
      }
      3 => {
        let cdf = &self.fc.eob_flag_cdf128[plane_type][eob_multi_ctx];
        symbol_with_update!(self, w, eob_pt - 1, cdf);
      }
      4 => {
        let cdf = &self.fc.eob_flag_cdf256[plane_type][eob_multi_ctx];
        symbol_with_update!(self, w, eob_pt - 1, cdf);
      }
      5 => {
        let cdf = &self.fc.eob_flag_cdf512[plane_type][eob_multi_ctx];
        symbol_with_update!(self, w, eob_pt - 1, cdf);
      }
      _ => {
        let cdf = &self.fc.eob_flag_cdf1024[plane_type][eob_multi_ctx];
        symbol_with_update!(self, w, eob_pt - 1, cdf);
      }
    }

    let eob_offset_bits = k_eob_offset_bits[eob_pt as usize];

    if eob_offset_bits > 0 {
      let mut eob_shift = eob_offset_bits - 1;
      let mut bit: u32 = u32::from((eob_extra & (1 << eob_shift)) != 0);
      let cdf =
        &self.fc.eob_extra_cdf[txs_ctx][plane_type][(eob_pt - 3) as usize];
      symbol_with_update!(self, w, bit, cdf);
      for i in 1..eob_offset_bits {
        eob_shift = eob_offset_bits - 1 - i;
        bit = u32::from((eob_extra & (1 << eob_shift)) != 0);
        w.bit(bit as u16);
      }
    }
  }

  /// Codes the coefficients of a block, for symbols that are `KEPT` in the log
  /// or not, and returns the context that they are to the blocks after it.
  #[inline(never)]
  fn encode_coeffs<T: Coefficient, W: Writer, const KEPT: bool>(
    &mut self, block: &CoeffBlock<'_, T>, w: &mut W, cpu: CpuFeatureLevel,
  ) -> u32 {
    let area = av1_get_coded_tx_size(block.tx_size).area();
    let mut contexts =
      Aligned::<[MaybeUninit<u8>; MAX_CODED_TX_SQUARE]>::uninit_array();
    let contexts = init_slice_repeat_mut(&mut contexts.data[..area], 0);
    Self::nz_map_contexts_raster(
      block.levels,
      block.scan,
      block.tx_size,
      block.tx_class,
      contexts,
      cpu,
    );

    let mut coder = CoeffCoder::<W, KEPT> {
      run: w.start_run(),
      w,
      fc: &mut *self.fc,
      log: &mut self.fc_log,
    };
    let level =
      coder.levels(block, contexts, Self::eob_ctx(area, block.last()));
    coder.signs(block);
    if !KEPT {
      coder.w.end_run(coder.run);
    }

    let mut cul_level = cmp::min(COEFF_CONTEXT_MASK as u32, level);
    BlockContext::set_dc_sign(&mut cul_level, i32::cast_from(block.coeffs[0]));
    cul_level
  }
}

/// What there is to code of a transform block with coefficients
struct CoeffBlock<'b, T> {
  /// In raster order
  coeffs: &'b [T],
  /// Their padded magnitudes, each of which counts for 127 at most
  levels: &'b [u8],
  /// The positions up to the last coefficient that is not zero
  scan: &'b [u16],
  tx_size: TxSize,
  tx_class: TxClass,
  txs_ctx: usize,
  plane_type: usize,
  dc_sign_ctx: usize,
}

impl<T> CoeffBlock<'_, T> {
  const fn last(&self) -> usize {
    self.scan.len() - 1
  }
}

/// Writes the coefficients of a block, in a run of the writer unless its
/// symbols are `KEPT` in the log.
struct CoeffCoder<'c, W: Writer, const KEPT: bool> {
  run: W::Run,
  w: &'c mut W,
  fc: &'c mut CDFContext,
  log: &'c mut CDFContextLog,
}

impl<W: Writer, const KEPT: bool> CoeffCoder<'_, W, KEPT> {
  #[inline(always)]
  fn symbol<const CDF_LEN: usize>(&mut self, s: u32, cdf: CDFOffset<CDF_LEN>) {
    if KEPT {
      self.w.symbol_with_update(s, cdf, self.log, self.fc);
    } else {
      self.w.symbol_in(&mut self.run, s, self.log.pass(self.fc, cdf));
    }
  }

  #[inline(always)]
  fn bit(&mut self, bit: bool) {
    if KEPT {
      self.w.bit(bit.into());
    } else {
      self.w.bit_in(&mut self.run, bit);
    }
  }

  /// Codes `level` as an Exp-Golomb code: one zero for each bit after the
  /// first of what is one more than it, then those bits.
  #[inline(always)]
  fn golomb(&mut self, level: u32) {
    let x = level + 1;
    let length = 32 - x.leading_zeros();
    for i in (0..2 * length - 1).rev() {
      self.bit(u64::from(x) >> i & 1 == 1);
    }
  }

  /// Codes the levels up to 14 and returns the sum of the levels.
  #[inline(always)]
  fn levels<T>(
    &mut self, block: &CoeffBlock<'_, T>, contexts: &[u8], eob_ctx: usize,
  ) -> u32 {
    let &CoeffBlock { levels, tx_size, txs_ctx, plane_type, .. } = block;
    let bhl = ContextWriter::get_txb_bhl(tx_size);
    let br_txs_ctx = txs_ctx.min(TxSize::TX_32X32 as usize);
    let br_contexts = BrContexts::new(bhl, block.tx_class);
    let last = block.last();
    let mut sum = 0;

    for (c, &pos) in block.scan.iter().enumerate().rev() {
      let pos = usize::from(pos);
      let level = u32::from(levels[pos + ((pos >> bhl) << TX_PAD_HOR_LOG2)]);
      sum += level;

      if c == last {
        let cdf = &self.fc.coeff_base_eob_cdf[txs_ctx][plane_type][eob_ctx];
        self.symbol(level.min(3) - 1, self.fc.offset(cdf));
      } else {
        let ctx = usize::from(contexts[pos]);
        let cdf = &self.fc.coeff_base_cdf[txs_ctx][plane_type][ctx];
        self.symbol(level.min(3), self.fc.offset(cdf));
      }

      if level > NUM_BASE_LEVELS as u32 {
        let ctx = br_contexts.get(levels, pos);
        let cdf = &self.fc.coeff_br_cdf[br_txs_ctx][plane_type][ctx];
        let cdf = self.fc.offset(cdf);
        let mut rest =
          (level - 1 - NUM_BASE_LEVELS as u32).min(COEFF_BASE_RANGE as u32);
        for _ in 0..COEFF_BASE_RANGE / (BR_CDF_SIZE - 1) {
          let k = rest.min(BR_CDF_SIZE as u32 - 1);
          self.symbol(k, cdf);
          if k < BR_CDF_SIZE as u32 - 1 {
            break;
          }
          rest -= k;
        }
      }
    }
    sum
  }

  /// Codes the signs, starting with that of DC, each with what the level is
  /// over 14.
  #[inline(always)]
  fn signs<T: Coefficient>(&mut self, block: &CoeffBlock<'_, T>) {
    let base = T::cast_from(COEFF_BASE_RANGE + NUM_BASE_LEVELS);
    let zero = T::cast_from(0);
    let Some((&first, scan)) = block.scan.split_first() else {
      return;
    };
    let dc = block.coeffs[usize::from(first)];
    if dc != zero {
      let cdf = &self.fc.dc_sign_cdf[block.plane_type][block.dc_sign_ctx];
      self.symbol(u32::from(dc < zero), self.fc.offset(cdf));
      if dc.abs() > base {
        self.golomb(u32::cast_from(dc.abs() - base) - 1);
      }
    }

    // Which levels are zero is hard to predict, so the others are gathered
    // without a branch.
    const GATHERED: usize = 64;
    let mut gathered = [zero; GATHERED];
    for scan in scan.chunks(GATHERED) {
      let mut len = 0;
      for &pos in scan {
        let v = block.coeffs[usize::from(pos)];
        gathered[len % GATHERED] = v;
        len += usize::from(v != zero);
      }
      for &v in &gathered[..len] {
        self.bit(v < zero);
        if v.abs() > base {
          self.golomb(u32::cast_from(v.abs() - base) - 1);
        }
      }
    }
  }
}
