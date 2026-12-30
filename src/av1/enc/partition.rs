// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

#![allow(non_camel_case_types)]

use self::BlockSize::*;
use self::TxSize::*;
use crate::av1::enc::context::*;
use crate::av1::enc::frame::*;
use crate::av1::enc::predict::*;
use crate::av1::enc::recon_intra::*;
use crate::av1::enc::tiling::*;
use crate::av1::enc::transform::TxSize;
use crate::av1::enc::util::*;
use arrayvec::ArrayVec;
use thiserror::Error;

use std::mem::MaybeUninit;

use std::fmt;
use std::fmt::Display;

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Debug)]
pub enum PartitionType {
  PARTITION_NONE,
  PARTITION_HORZ,
  PARTITION_VERT,
  PARTITION_SPLIT,
  PARTITION_HORZ_A, // HORZ split and the top partition is split again
  PARTITION_HORZ_B, // HORZ split and the bottom partition is split again
  PARTITION_VERT_A, // VERT split and the left partition is split again
  PARTITION_VERT_B, // VERT split and the right partition is split again
  PARTITION_HORZ_4, // 4:1 horizontal partition
  PARTITION_VERT_4, // 4:1 vertical partition
  PARTITION_INVALID,
}

impl PartitionType {
  /// Whether this divides a block into halves of which one is divided again,
  /// or into four strips.
  pub const fn is_extended(self) -> bool {
    use PartitionType::*;
    matches!(
      self,
      PARTITION_HORZ_A
        | PARTITION_HORZ_B
        | PARTITION_VERT_A
        | PARTITION_VERT_B
        | PARTITION_HORZ_4
        | PARTITION_VERT_4
    )
  }

  /// Whether the squares in this are coded column by column, not row by row.
  /// That decides which samples there are to predict them from.
  pub const fn goes_by_columns(self) -> bool {
    use PartitionType::*;
    matches!(self, PARTITION_VERT_A | PARTITION_VERT_B)
  }

  /// The blocks that this extended shape divides the square block at `bo`
  /// into, in coding order, as `decode_partition` in the AV1 specification
  /// has them. Those of four strips may start outside the picture.
  ///
  /// # Panics
  ///
  /// - If this is no extended shape, or the block cannot be divided so.
  pub fn parts(
    self, bo: TileBlockOffset, bsize: BlockSize,
  ) -> ArrayVec<(TileBlockOffset, BlockSize), 4> {
    use PartitionType::*;
    let long = bsize.subsize(self).unwrap();
    let square = bsize.subsize(PARTITION_SPLIT).unwrap();
    let half = bsize.width_mi() / 2;
    let halves = |parts: [(usize, usize, BlockSize); 3]| {
      parts.into_iter().collect::<ArrayVec<_, 4>>()
    };
    let parts = match self {
      PARTITION_HORZ_A => {
        halves([(0, 0, square), (half, 0, square), (0, half, long)])
      }
      PARTITION_HORZ_B => {
        halves([(0, 0, long), (0, half, square), (half, half, square)])
      }
      PARTITION_VERT_A => {
        halves([(0, 0, square), (0, half, square), (half, 0, long)])
      }
      PARTITION_VERT_B => {
        halves([(0, 0, long), (half, 0, square), (half, half, square)])
      }
      PARTITION_HORZ_4 => (0..4).map(|i| (0, i * half / 2, long)).collect(),
      PARTITION_VERT_4 => (0..4).map(|i| (i * half / 2, 0, long)).collect(),
      _ => panic!("{self:?} is no extended shape"),
    };
    let at =
      |x, y| TileBlockOffset(BlockOffset { x: bo.0.x + x, y: bo.0.y + y });
    parts.into_iter().map(|(x, y, size)| (at(x, y), size)).collect()
  }

  /// Whether chroma of this subsampling has a block size for every part.
  pub fn allows_chroma(
    self, bsize: BlockSize, xdec: usize, ydec: usize,
  ) -> bool {
    self
      .parts(TileBlockOffset::default(), bsize)
      .iter()
      .all(|(_, size)| size.subsampled_size(xdec, ydec).is_ok())
  }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
#[cfg_attr(test, derive(Default))]
pub enum BlockSize {
  BLOCK_4X4,
  BLOCK_4X8,
  BLOCK_8X4,
  BLOCK_8X8,
  BLOCK_8X16,
  BLOCK_16X8,
  BLOCK_16X16,
  BLOCK_16X32,
  BLOCK_32X16,
  BLOCK_32X32,
  BLOCK_32X64,
  BLOCK_64X32,
  #[cfg_attr(test, default)]
  BLOCK_64X64,
  BLOCK_64X128,
  BLOCK_128X64,
  BLOCK_128X128,
  BLOCK_4X16,
  BLOCK_16X4,
  BLOCK_8X32,
  BLOCK_32X8,
  BLOCK_16X64,
  BLOCK_64X16,
}

#[derive(Debug, Error, Copy, Clone, Eq, PartialEq)]
pub struct InvalidBlockSize;

impl Display for InvalidBlockSize {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str("invalid block size")
  }
}

impl PartialOrd for BlockSize {
  #[inline(always)]
  fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
    use std::cmp::Ordering::{Equal, Greater, Less};
    match (
      self.width().cmp(&other.width()),
      self.height().cmp(&other.height()),
    ) {
      (Greater, Less) | (Less, Greater) => None,
      (Equal, Equal) => Some(Equal),
      (Greater, _) | (_, Greater) => Some(Greater),
      (Less, _) | (_, Less) => Some(Less),
    }
  }
}

impl BlockSize {
  pub const BLOCK_SIZES_ALL: usize = 22;
  pub const BLOCK_SIZES: usize = BlockSize::BLOCK_SIZES_ALL - 6; // BLOCK_SIZES_ALL minus 4:1 non-squares, six of them

  #[inline]
  /// # Errors
  ///
  /// - Returns `InvalidBlockSize` if the given `w` and `h` do not produce
  ///   a valid block size.
  pub fn from_width_and_height_opt(
    w: usize, h: usize,
  ) -> Result<BlockSize, InvalidBlockSize> {
    const NONE: Option<BlockSize> = None;
    // By the binary logarithms of the width and the height, less two.
    #[rustfmt::skip]
    static SIZES: [[Option<BlockSize>; 6]; 6] = [
      [Some(BLOCK_4X4), Some(BLOCK_4X8), Some(BLOCK_4X16), NONE, NONE, NONE],
      [Some(BLOCK_8X4), Some(BLOCK_8X8), Some(BLOCK_8X16), Some(BLOCK_8X32),
        NONE, NONE],
      [Some(BLOCK_16X4), Some(BLOCK_16X8), Some(BLOCK_16X16),
        Some(BLOCK_16X32), Some(BLOCK_16X64), NONE],
      [NONE, Some(BLOCK_32X8), Some(BLOCK_32X16), Some(BLOCK_32X32),
        Some(BLOCK_32X64), NONE],
      [NONE, NONE, Some(BLOCK_64X16), Some(BLOCK_64X32), Some(BLOCK_64X64),
        Some(BLOCK_64X128)],
      [NONE, NONE, NONE, NONE, Some(BLOCK_128X64), Some(BLOCK_128X128)],
    ];
    if !w.is_power_of_two() || !h.is_power_of_two() {
      return Err(InvalidBlockSize);
    }
    let index = |v: usize| (v.trailing_zeros() as usize).wrapping_sub(2);
    SIZES
      .get(index(w))
      .and_then(|row| row.get(index(h)).copied().flatten())
      .ok_or(InvalidBlockSize)
  }

  /// # Panics
  ///
  /// - If the given `w` and `h` do not produce a valid block size.
  pub fn from_width_and_height(w: usize, h: usize) -> BlockSize {
    Self::from_width_and_height_opt(w, h).unwrap()
  }

  #[inline]
  pub fn cfl_allowed(self) -> bool {
    // TODO: fix me when enabling EXT_PARTITION_TYPES
    self <= BlockSize::BLOCK_32X32
  }

  #[inline]
  pub const fn width(self) -> usize {
    1 << self.width_log2()
  }

  /// width * height
  #[inline]
  pub const fn area(self) -> usize {
    self.width() * self.height()
  }

  #[inline]
  pub const fn width_log2(self) -> usize {
    match self {
      BLOCK_4X4 | BLOCK_4X8 | BLOCK_4X16 => 2,
      BLOCK_8X4 | BLOCK_8X8 | BLOCK_8X16 | BLOCK_8X32 => 3,
      BLOCK_16X4 | BLOCK_16X8 | BLOCK_16X16 | BLOCK_16X32 | BLOCK_16X64 => 4,
      BLOCK_32X8 | BLOCK_32X16 | BLOCK_32X32 | BLOCK_32X64 => 5,
      BLOCK_64X16 | BLOCK_64X32 | BLOCK_64X64 | BLOCK_64X128 => 6,
      BLOCK_128X64 | BLOCK_128X128 => 7,
    }
  }

  #[inline]
  pub const fn width_mi_log2(self) -> usize {
    self.width_log2() - 2
  }

  #[inline]
  pub const fn width_mi(self) -> usize {
    self.width() >> MI_SIZE_LOG2
  }

  #[inline]
  pub fn width_imp_b(self) -> usize {
    (self.width() >> (IMPORTANCE_BLOCK_TO_BLOCK_SHIFT + BLOCK_TO_PLANE_SHIFT))
      .max(1)
  }

  #[inline]
  pub const fn height(self) -> usize {
    1 << self.height_log2()
  }

  #[inline]
  pub const fn height_log2(self) -> usize {
    match self {
      BLOCK_4X4 | BLOCK_8X4 | BLOCK_16X4 => 2,
      BLOCK_4X8 | BLOCK_8X8 | BLOCK_16X8 | BLOCK_32X8 => 3,
      BLOCK_4X16 | BLOCK_8X16 | BLOCK_16X16 | BLOCK_32X16 | BLOCK_64X16 => 4,
      BLOCK_8X32 | BLOCK_16X32 | BLOCK_32X32 | BLOCK_64X32 => 5,
      BLOCK_16X64 | BLOCK_32X64 | BLOCK_64X64 | BLOCK_128X64 => 6,
      BLOCK_64X128 | BLOCK_128X128 => 7,
    }
  }

  #[inline]
  pub const fn height_mi_log2(self) -> usize {
    self.height_log2() - 2
  }

  #[inline]
  pub const fn height_mi(self) -> usize {
    self.height() >> MI_SIZE_LOG2
  }

  #[inline]
  pub fn height_imp_b(self) -> usize {
    (self.height() >> (IMPORTANCE_BLOCK_TO_BLOCK_SHIFT + BLOCK_TO_PLANE_SHIFT))
      .max(1)
  }

  #[inline]
  pub const fn tx_size(self) -> TxSize {
    match self {
      BLOCK_4X4 => TX_4X4,
      BLOCK_4X8 => TX_4X8,
      BLOCK_8X4 => TX_8X4,
      BLOCK_8X8 => TX_8X8,
      BLOCK_8X16 => TX_8X16,
      BLOCK_16X8 => TX_16X8,
      BLOCK_16X16 => TX_16X16,
      BLOCK_16X32 => TX_16X32,
      BLOCK_32X16 => TX_32X16,
      BLOCK_32X32 => TX_32X32,
      BLOCK_32X64 => TX_32X64,
      BLOCK_64X32 => TX_64X32,
      BLOCK_4X16 => TX_4X16,
      BLOCK_16X4 => TX_16X4,
      BLOCK_8X32 => TX_8X32,
      BLOCK_32X8 => TX_32X8,
      BLOCK_16X64 => TX_16X64,
      BLOCK_64X16 => TX_64X16,
      _ => TX_64X64,
    }
  }

  /// Source: `Subsampled_Size` (AV1 specification section 5.11.38)
  ///
  /// # Errors
  ///
  /// - Returns `InvalidBlockSize` if the given block size cannot
  ///   be subsampled in the requested way.
  #[inline]
  pub const fn subsampled_size(
    self, xdec: usize, ydec: usize,
  ) -> Result<BlockSize, InvalidBlockSize> {
    Ok(match (xdec, ydec) {
      (0, 0) /* 4:4:4 */ => self,
      (1, 0) /* 4:2:2 */ => match self {
        BLOCK_4X4 | BLOCK_8X4 => BLOCK_4X4,
        BLOCK_8X8 => BLOCK_4X8,
        BLOCK_16X4 => BLOCK_8X4,
        BLOCK_16X8 => BLOCK_8X8,
        BLOCK_16X16 => BLOCK_8X16,
        BLOCK_32X8 => BLOCK_16X8,
        BLOCK_32X16 => BLOCK_16X16,
        BLOCK_32X32 => BLOCK_16X32,
        BLOCK_64X16 => BLOCK_32X16,
        BLOCK_64X32 => BLOCK_32X32,
        BLOCK_64X64 => BLOCK_32X64,
        BLOCK_128X64 => BLOCK_64X64,
        BLOCK_128X128 => BLOCK_64X128,
        _ => return Err(InvalidBlockSize),
      },
      (1, 1) /* 4:2:0 */ => match self {
        BLOCK_4X4 | BLOCK_4X8 | BLOCK_8X4 | BLOCK_8X8 => BLOCK_4X4,
        BLOCK_4X16 | BLOCK_8X16 => BLOCK_4X8,
        BLOCK_8X32 => BLOCK_4X16,
        BLOCK_16X4 | BLOCK_16X8 => BLOCK_8X4,
        BLOCK_16X16 => BLOCK_8X8,
        BLOCK_16X32 => BLOCK_8X16,
        BLOCK_16X64 => BLOCK_8X32,
        BLOCK_32X8 => BLOCK_16X4,
        BLOCK_32X16 => BLOCK_16X8,
        BLOCK_32X32 => BLOCK_16X16,
        BLOCK_32X64 => BLOCK_16X32,
        BLOCK_64X16 => BLOCK_32X8,
        BLOCK_64X32 => BLOCK_32X16,
        BLOCK_64X64 => BLOCK_32X32,
        BLOCK_64X128 => BLOCK_32X64,
        BLOCK_128X64 => BLOCK_64X32,
        BLOCK_128X128 => BLOCK_64X64,
      },
      _ => return Err(InvalidBlockSize),
    })
  }

  /// # Panics
  ///
  /// Will panic if the subsampling is not possible
  #[inline]
  pub fn largest_chroma_tx_size(self, xdec: usize, ydec: usize) -> TxSize {
    let plane_bsize = self
      .subsampled_size(xdec, ydec)
      .expect("invalid block size for this subsampling mode");

    let chroma_tx_size = max_txsize_rect_lookup[plane_bsize as usize];

    av1_get_coded_tx_size(chroma_tx_size)
  }

  #[inline]
  pub const fn is_sqr(self) -> bool {
    self.width_log2() == self.height_log2()
  }

  #[inline]
  pub const fn is_sub8x8(self, xdec: usize, ydec: usize) -> bool {
    xdec != 0 && self.width_log2() == 2 || ydec != 0 && self.height_log2() == 2
  }

  #[inline]
  pub const fn sub8x8_offset(
    self, xdec: usize, ydec: usize,
  ) -> (isize, isize) {
    let offset_x = if xdec != 0 && self.width_log2() == 2 { -1 } else { 0 };
    let offset_y = if ydec != 0 && self.height_log2() == 2 { -1 } else { 0 };

    (offset_x, offset_y)
  }

  /// # Errors
  ///
  /// - Returns `InvalidBlockSize` if the block size cannot be split
  ///   in the requested way.
  pub const fn subsize(
    self, partition: PartitionType,
  ) -> Result<BlockSize, InvalidBlockSize> {
    use PartitionType::*;

    Ok(match partition {
      PARTITION_NONE => self,
      PARTITION_SPLIT => match self {
        BLOCK_8X8 => BLOCK_4X4,
        BLOCK_16X16 => BLOCK_8X8,
        BLOCK_32X32 => BLOCK_16X16,
        BLOCK_64X64 => BLOCK_32X32,
        BLOCK_128X128 => BLOCK_64X64,
        _ => return Err(InvalidBlockSize),
      },
      PARTITION_HORZ | PARTITION_HORZ_A | PARTITION_HORZ_B => match self {
        BLOCK_8X8 => BLOCK_8X4,
        BLOCK_16X16 => BLOCK_16X8,
        BLOCK_32X32 => BLOCK_32X16,
        BLOCK_64X64 => BLOCK_64X32,
        BLOCK_128X128 => BLOCK_128X64,
        _ => return Err(InvalidBlockSize),
      },
      PARTITION_VERT | PARTITION_VERT_A | PARTITION_VERT_B => match self {
        BLOCK_8X8 => BLOCK_4X8,
        BLOCK_16X16 => BLOCK_8X16,
        BLOCK_32X32 => BLOCK_16X32,
        BLOCK_64X64 => BLOCK_32X64,
        BLOCK_128X128 => BLOCK_64X128,
        _ => return Err(InvalidBlockSize),
      },
      PARTITION_HORZ_4 => match self {
        BLOCK_16X16 => BLOCK_16X4,
        BLOCK_32X32 => BLOCK_32X8,
        BLOCK_64X64 => BLOCK_64X16,
        _ => return Err(InvalidBlockSize),
      },
      PARTITION_VERT_4 => match self {
        BLOCK_16X16 => BLOCK_4X16,
        BLOCK_32X32 => BLOCK_8X32,
        BLOCK_64X64 => BLOCK_16X64,
        _ => return Err(InvalidBlockSize),
      },
      _ => return Err(InvalidBlockSize),
    })
  }

  pub const fn is_rect_tx_allowed(self) -> bool {
    !matches!(
      self,
      BLOCK_4X4
        | BLOCK_8X8
        | BLOCK_16X16
        | BLOCK_32X32
        | BLOCK_64X64
        | BLOCK_64X128
        | BLOCK_128X64
        | BLOCK_128X128
    )
  }
}

impl fmt::Display for BlockSize {
  fn fmt(&self, f: &mut fmt::Formatter) -> Result<(), fmt::Error> {
    write!(
      f,
      "{}",
      match self {
        BlockSize::BLOCK_4X4 => "4x4",
        BlockSize::BLOCK_4X8 => "4x8",
        BlockSize::BLOCK_8X4 => "8x4",
        BlockSize::BLOCK_8X8 => "8x8",
        BlockSize::BLOCK_8X16 => "8x16",
        BlockSize::BLOCK_16X8 => "16x8",
        BlockSize::BLOCK_16X16 => "16x16",
        BlockSize::BLOCK_16X32 => "16x32",
        BlockSize::BLOCK_32X16 => "32x16",
        BlockSize::BLOCK_32X32 => "32x32",
        BlockSize::BLOCK_32X64 => "32x64",
        BlockSize::BLOCK_64X32 => "64x32",
        BlockSize::BLOCK_64X64 => "64x64",
        BlockSize::BLOCK_64X128 => "64x128",
        BlockSize::BLOCK_128X64 => "128x64",
        BlockSize::BLOCK_128X128 => "128x128",
        BlockSize::BLOCK_4X16 => "4x16",
        BlockSize::BLOCK_16X4 => "16x4",
        BlockSize::BLOCK_8X32 => "8x32",
        BlockSize::BLOCK_32X8 => "32x8",
        BlockSize::BLOCK_16X64 => "16x64",
        BlockSize::BLOCK_64X16 => "64x16",
      }
    )
  }
}

fn supersample_chroma_bsize(
  bsize: BlockSize, ss_x: usize, ss_y: usize,
) -> BlockSize {
  debug_assert!(ss_x < 2);
  debug_assert!(ss_y < 2);

  match bsize {
    BLOCK_4X4 => match (ss_x, ss_y) {
      (1, 1) => BLOCK_8X8,
      (1, 0) => BLOCK_8X4,
      (0, 1) => BLOCK_4X8,
      _ => bsize,
    },
    BLOCK_4X8 => match (ss_x, ss_y) {
      (1, 1) => BLOCK_8X8,
      (1, 0) => BLOCK_8X8,
      (0, 1) => BLOCK_4X8,
      _ => bsize,
    },
    BLOCK_8X4 => match (ss_x, ss_y) {
      (1, 1) => BLOCK_8X8,
      (1, 0) => BLOCK_8X4,
      (0, 1) => BLOCK_8X8,
      _ => bsize,
    },
    BLOCK_4X16 => match (ss_x, ss_y) {
      (1, 1) => BLOCK_8X16,
      (1, 0) => BLOCK_8X16,
      (0, 1) => BLOCK_4X16,
      _ => bsize,
    },
    BLOCK_16X4 => match (ss_x, ss_y) {
      (1, 1) => BLOCK_16X8,
      (1, 0) => BLOCK_16X4,
      (0, 1) => BLOCK_16X8,
      _ => bsize,
    },
    _ => bsize,
  }
}

pub(crate) type IntraEdgeBuffer<T> =
  Aligned<[MaybeUninit<T>; 4 * MAX_TX_SIZE + 1]>;

#[cfg(test)]
type IntraEdgeMock<T> = Aligned<[T; 4 * MAX_TX_SIZE + 1]>;

pub struct IntraEdge<'a, T: Pixel>(&'a [T], &'a [T], &'a [T]);

impl<'a, T: Pixel> IntraEdge<'a, T> {
  fn new(
    edge_buf: &'a mut IntraEdgeBuffer<T>, init_left: usize, init_above: usize,
  ) -> Self {
    // SAFETY: Initialized in `get_intra_edges`.
    let left = unsafe {
      let begin_left = 2 * MAX_TX_SIZE - init_left;
      let end_above = 2 * MAX_TX_SIZE + 1 + init_above;
      slice_assume_init_mut(&mut edge_buf.data[begin_left..end_above])
    };
    let (left, top_left) = left.split_at(init_left);
    let (top_left, above) = top_left.split_at(1);
    Self(left, top_left, above).aligned()
  }

  /// The x86 intra kernels load the edge in 64-byte vectors aligned at the
  /// top-left sample (dav1d's edge buffer), so it must be 64-byte aligned.
  fn aligned(self) -> Self {
    debug_assert_eq!(self.top_left_ptr() as usize % 64, 0);
    self
  }

  pub const fn as_slices(&self) -> (&'a [T], &'a [T], &'a [T]) {
    (self.0, self.1, self.2)
  }

  pub const fn top_left_ptr(&self) -> *const T {
    self.1.as_ptr()
  }

  #[cfg(test)]
  pub fn mock(edge_buf: &'a IntraEdgeMock<T>) -> Self {
    let left = &edge_buf.data[..];
    let (left, top_left) = left.split_at(2 * MAX_TX_SIZE);
    let (top_left, above) = top_left.split_at(1);
    Self(left, top_left, above).aligned()
  }
}

/// The edges of a block that is one transform block in each plane, read once
/// for all the modes tried on it.
///
/// They lie outside the block, so coding the block in one mode does not change
/// what the next one is predicted from.
#[derive(Debug)]
pub struct BlockEdges<T: Pixel>([PlaneEdge<T>; MAX_PLANES]);

struct PlaneEdge<T: Pixel> {
  buf: IntraEdgeBuffer<T>,
  /// The transform size `buf` was filled for, if it was.
  tx_size: Option<TxSize>,
  /// The top-left sample as it is, and filtered.
  corners: [T; 2],
}

impl<T: Pixel> fmt::Debug for PlaneEdge<T> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_struct("PlaneEdge")
      .field("tx_size", &self.tx_size)
      .finish_non_exhaustive()
  }
}

impl<T: Pixel> Default for BlockEdges<T> {
  fn default() -> Self {
    BlockEdges(std::array::from_fn(|_| PlaneEdge {
      buf: Aligned::uninit_array(),
      tx_size: None,
      corners: [T::cast_from(0); 2],
    }))
  }
}

impl<T: Pixel> BlockEdges<T> {
  /// Forgets the edges, before those of another block are read.
  pub fn clear(&mut self) {
    for plane in &mut self.0 {
      plane.tx_size = None;
    }
  }

  /// What `get_intra_edges` gives for the first transform block of plane `p`,
  /// with the parts that `mode` does not need as well.
  pub fn get(
    &mut self, p: usize, dst: &PlaneRegion<'_, T>,
    partition_bo: TileBlockOffset, partition_size: BlockSize, po: PlaneOffset,
    tx_size: TxSize, bit_depth: usize, mode: Option<PredictionMode>,
    intra_param: IntraParam, by_columns: bool,
  ) -> IntraEdge<'_, T> {
    let plane = &mut self.0[p];
    let (w, h) = (tx_size.width(), tx_size.height());
    if plane.tx_size != Some(tx_size) {
      let IntraEdge(left, top_left, above) = get_intra_edges(
        &mut plane.buf,
        dst,
        partition_bo,
        0,
        0,
        partition_size,
        po,
        tx_size,
        bit_depth,
        None,
        IntraParam::None,
        by_columns,
      );
      assert!(left.len() == w + h && above.len() == w + h);
      let corner = top_left[0];
      plane.corners =
        [corner, filter_corner(left[w + h - 1], corner, above[0])];
      plane.tx_size = Some(tx_size);
    }
    let filtered = w + h >= 24
      && mode.is_some_and(|mode| {
        let delta = match intra_param {
          IntraParam::AngleDelta(delta) => (delta * ANGLE_STEP) as isize,
          _ => 0,
        };
        let angle = intra_mode_to_angle(mode) + delta;
        angle > 90 && angle < 180
      });
    plane.buf.data[2 * MAX_TX_SIZE].write(plane.corners[filtered as usize]);
    // `get_intra_edges` has initialized this much, as asserted above.
    IntraEdge::new(&mut plane.buf, w + h, w + h)
  }
}

/// The top-left sample that directional modes between 90 and 180 degrees
/// predict large blocks from.
fn filter_corner<T: Pixel>(left: T, top_left: T, above: T) -> T {
  let (l, a, tl): (u32, u32, u32) =
    (left.into(), above.into(), top_left.into());
  T::cast_from((l * 5 + tl * 6 + a * 5 + (1 << 3)) >> 4)
}

/// Fills `out`, last element first, from the samples of `region` at `x` and
/// `y` down.
#[inline(always)]
fn read_column<T: Pixel>(
  out: &mut [MaybeUninit<T>], region: &PlaneRegion<'_, T>, x: usize, y: usize,
) {
  let rect = region.rect();
  assert!(x < rect.width && y <= rect.height);
  assert!(out.len() <= rect.height - y);
  let stride = region.plane_cfg.stride;
  // SAFETY: the asserts keep every row and the column inside the region, whose
  // rows lie `stride` apart from `data_ptr` on. `wrapping_add` allows the last
  // step, past the samples that are read.
  unsafe {
    let mut from = region.data_ptr().wrapping_add(y * stride + x);
    for v in out.iter_mut().rev() {
      v.write(*from);
      from = from.wrapping_add(stride);
    }
  }
}

/// Copies `from`, most often a power of two of samples, without a call.
#[inline(always)]
fn copy_edge<T: Pixel>(out: &mut [MaybeUninit<T>], from: &[T]) {
  #[inline(always)]
  fn copy<T: Pixel, const N: usize>(out: &mut [MaybeUninit<T>], from: &[T]) {
    let from: &[T; N] = from.try_into().expect("the length is matched");
    let out: &mut [MaybeUninit<T>; N] =
      out.try_into().expect("the lengths are equal");
    *out = from.map(MaybeUninit::new);
  }
  assert_eq!(out.len(), from.len());
  match from.len() {
    4 => copy::<T, 4>(out, from),
    8 => copy::<T, 8>(out, from),
    16 => copy::<T, 16>(out, from),
    32 => copy::<T, 32>(out, from),
    _ => {
      for (out, &from) in out.iter_mut().zip(from) {
        out.write(from);
      }
    }
  }
}

/// `by_columns` is `PartitionType::goes_by_columns` of the partition that the
/// block is a part of.
pub fn get_intra_edges<'a, T: Pixel>(
  edge_buf: &'a mut IntraEdgeBuffer<T>,
  dst: &PlaneRegion<'_, T>,
  partition_bo: TileBlockOffset, // partition bo, BlockOffset
  bx: usize,
  by: usize,
  partition_size: BlockSize, // partition size, BlockSize
  po: PlaneOffset,
  tx_size: TxSize,
  bit_depth: usize,
  opt_mode: Option<PredictionMode>,
  intra_param: IntraParam,
  by_columns: bool,
) -> IntraEdge<'a, T> {
  let mut init_left: usize = 0;
  let mut init_above: usize = 0;

  let plane_cfg = &dst.plane_cfg;

  let base = 128u16 << (bit_depth - 8);

  {
    // left pixels are ordered from bottom to top and right-aligned
    let (left, not_left) = edge_buf.data.split_at_mut(2 * MAX_TX_SIZE);
    let (top_left, above) = not_left.split_at_mut(1);

    let x = po.x as usize;
    let y = po.y as usize;

    let mut needs_left = true;
    let mut needs_topleft = true;
    let mut needs_top = true;
    let mut needs_topright = true;
    let mut needs_bottomleft = true;
    let mut needs_topleft_filter = false;

    if matches!(intra_param, IntraParam::Filter(_)) {
      needs_topright = false;
      needs_bottomleft = false;
    } else if let Some(mut mode) = opt_mode {
      mode = match mode {
        PredictionMode::PAETH_PRED => match (x, y) {
          (0, 0) => PredictionMode::DC_PRED,
          (0, _) => PredictionMode::V_PRED,
          (_, 0) => PredictionMode::H_PRED,
          _ => PredictionMode::PAETH_PRED,
        },
        _ => mode,
      };

      let p_angle = intra_mode_to_angle(mode)
        + match intra_param {
          IntraParam::AngleDelta(val) => (val * ANGLE_STEP) as isize,
          _ => 0,
        };

      let dc_or_cfl =
        mode == PredictionMode::DC_PRED || mode == PredictionMode::UV_CFL_PRED;

      needs_left = (!dc_or_cfl || x != 0) || (p_angle > 90 && p_angle != 180);
      needs_topleft = mode == PredictionMode::PAETH_PRED
        || (mode.is_directional() && p_angle != 90 && p_angle != 180);
      needs_top = (!dc_or_cfl || y != 0) || (p_angle != 90 && p_angle < 180);
      needs_topright = mode.is_directional() && p_angle < 90;
      needs_bottomleft = mode.is_directional() && p_angle > 180;
      needs_topleft_filter = p_angle > 90 && p_angle < 180;
    }

    let rect_w =
      dst.rect().width.min(dst.plane_cfg.width - dst.rect().x as usize);
    let rect_h =
      dst.rect().height.min(dst.plane_cfg.height - dst.rect().y as usize);

    // Needs left
    if needs_left {
      let txh = if y + tx_size.height() > rect_h {
        rect_h - y
      } else {
        tx_size.height()
      };
      if x != 0 {
        read_column(&mut left[2 * MAX_TX_SIZE - txh..], dst, x - 1, y);
        if txh < tx_size.height() {
          let val = dst[y + txh - 1][x - 1];
          for i in txh..tx_size.height() {
            left[2 * MAX_TX_SIZE - 1 - i].write(val);
          }
        }
      } else {
        let val = if y != 0 { dst[y - 1][0] } else { T::cast_from(base + 1) };
        for v in left[2 * MAX_TX_SIZE - tx_size.height()..].iter_mut() {
          v.write(val);
        }
      }
      init_left += tx_size.height();
    }

    // Needs top
    if needs_top {
      let txw = if x + tx_size.width() > rect_w {
        rect_w - x
      } else {
        tx_size.width()
      };
      if y != 0 {
        copy_edge(&mut above[..txw], &dst[y - 1][x..x + txw]);
        if txw < tx_size.width() {
          let val = dst[y - 1][x + txw - 1];
          for i in txw..tx_size.width() {
            above[i].write(val);
          }
        }
      } else {
        let val = if x != 0 { dst[0][x - 1] } else { T::cast_from(base - 1) };
        for v in above[..tx_size.width()].iter_mut() {
          v.write(val);
        }
      }
      init_above += tx_size.width();
    }

    let bx4 = bx * (tx_size.width() >> MI_SIZE_LOG2); // bx,by are in tx block indices
    let by4 = by * (tx_size.height() >> MI_SIZE_LOG2);

    let have_top = by4 != 0
      || if plane_cfg.ydec != 0 {
        partition_bo.0.y > 1
      } else {
        partition_bo.0.y > 0
      };
    let have_left = bx4 != 0
      || if plane_cfg.xdec != 0 {
        partition_bo.0.x > 1
      } else {
        partition_bo.0.x > 0
      };

    let right_available = x + tx_size.width() < rect_w;
    let bottom_available = y + tx_size.height() < rect_h;

    let scaled_partition_size =
      supersample_chroma_bsize(partition_size, plane_cfg.xdec, plane_cfg.ydec);

    // Needs top right
    if needs_topright {
      debug_assert!(plane_cfg.xdec <= 1 && plane_cfg.ydec <= 1);

      let num_avail = if y != 0
        && has_top_right(
          scaled_partition_size,
          partition_bo,
          have_top,
          right_available,
          tx_size,
          by4,
          bx4,
          plane_cfg.xdec,
          plane_cfg.ydec,
          by_columns,
        ) {
        tx_size.width().min(rect_w - x - tx_size.width())
      } else {
        0
      };
      if num_avail > 0 {
        copy_edge(
          &mut above[tx_size.width()..][..num_avail],
          &dst[y - 1][x + tx_size.width()..][..num_avail],
        );
      }
      if num_avail < tx_size.height() {
        let val = above[tx_size.width() + num_avail - 1];
        for v in above
          [tx_size.width() + num_avail..tx_size.width() + tx_size.height()]
          .iter_mut()
        {
          *v = val;
        }
      }
      init_above += tx_size.height();
    }

    // SAFETY: The blocks above have initialized the first `init_above` items.
    let above = unsafe { slice_assume_init_mut(&mut above[..init_above]) };

    // Needs bottom left
    if needs_bottomleft {
      debug_assert!(plane_cfg.xdec <= 1 && plane_cfg.ydec <= 1);

      let num_avail = if x != 0
        && has_bottom_left(
          scaled_partition_size,
          partition_bo,
          bottom_available,
          have_left,
          tx_size,
          by4,
          bx4,
          plane_cfg.xdec,
          plane_cfg.ydec,
          by_columns,
        ) {
        tx_size.height().min(rect_h - y - tx_size.height())
      } else {
        0
      };
      if num_avail > 0 {
        let end = 2 * MAX_TX_SIZE - tx_size.height();
        read_column(
          &mut left[end - num_avail..end],
          dst,
          x - 1,
          y + tx_size.height(),
        );
      }
      if num_avail < tx_size.width() {
        let val = left[2 * MAX_TX_SIZE - tx_size.height() - num_avail];
        for v in left[(2 * MAX_TX_SIZE - tx_size.height() - tx_size.width())
          ..(2 * MAX_TX_SIZE - tx_size.height() - num_avail)]
          .iter_mut()
        {
          *v = val;
        }
      }
      init_left += tx_size.width();
    }

    // SAFETY: The blocks above have initialized last `init_left` items.
    let left = unsafe {
      slice_assume_init_mut(&mut left[2 * MAX_TX_SIZE - init_left..])
    };

    // Needs top-left
    if needs_topleft {
      let top_left = top_left[0].write(match (x, y) {
        (0, 0) => T::cast_from(base),
        (_, 0) => dst[0][x - 1],
        (0, _) => dst[y - 1][0],
        _ => dst[y - 1][x - 1],
      });

      let (w, h) = (tx_size.width(), tx_size.height());
      if needs_topleft_filter && w + h >= 24 {
        *top_left = filter_corner(left[left.len() - 1], *top_left, above[0]);
      }
    } else {
      top_left[0].write(T::cast_from(base));
    }
  }
  IntraEdge::new(edge_buf, init_left, init_above)
}

#[cfg(test)]
mod tests {
  use crate::av1::enc::context::{BlockOffset, TileBlockOffset};
  use crate::av1::enc::partition::BlockSize::*;
  use crate::av1::enc::partition::PartitionType::{self, *};
  use crate::av1::enc::partition::{BlockSize, InvalidBlockSize};

  #[test]
  fn from_wh_matches_naive() {
    fn from_wh_opt_naive(
      w: usize, h: usize,
    ) -> Result<BlockSize, InvalidBlockSize> {
      match (w, h) {
        (4, 4) => Ok(BLOCK_4X4),
        (4, 8) => Ok(BLOCK_4X8),
        (8, 4) => Ok(BLOCK_8X4),
        (8, 8) => Ok(BLOCK_8X8),
        (8, 16) => Ok(BLOCK_8X16),
        (16, 8) => Ok(BLOCK_16X8),
        (16, 16) => Ok(BLOCK_16X16),
        (16, 32) => Ok(BLOCK_16X32),
        (32, 16) => Ok(BLOCK_32X16),
        (32, 32) => Ok(BLOCK_32X32),
        (32, 64) => Ok(BLOCK_32X64),
        (64, 32) => Ok(BLOCK_64X32),
        (64, 64) => Ok(BLOCK_64X64),
        (64, 128) => Ok(BLOCK_64X128),
        (128, 64) => Ok(BLOCK_128X64),
        (128, 128) => Ok(BLOCK_128X128),
        (4, 16) => Ok(BLOCK_4X16),
        (16, 4) => Ok(BLOCK_16X4),
        (8, 32) => Ok(BLOCK_8X32),
        (32, 8) => Ok(BLOCK_32X8),
        (16, 64) => Ok(BLOCK_16X64),
        (64, 16) => Ok(BLOCK_64X16),
        _ => Err(InvalidBlockSize),
      }
    }

    for w in 0..256 {
      for h in 0..256 {
        let a = BlockSize::from_width_and_height_opt(w, h);
        let b = from_wh_opt_naive(w, h);

        assert_eq!(a, b);
      }
    }
  }

  const EXTENDED: [PartitionType; 6] = [
    PARTITION_HORZ_A,
    PARTITION_HORZ_B,
    PARTITION_VERT_A,
    PARTITION_VERT_B,
    PARTITION_HORZ_4,
    PARTITION_VERT_4,
  ];

  #[test]
  fn parts_cover_the_block_once() {
    let bo = TileBlockOffset(BlockOffset { x: 16, y: 32 });
    for bsize in [BLOCK_16X16, BLOCK_32X32, BLOCK_64X64] {
      for shape in EXTENDED {
        let mut covered = [[0; 16]; 16];
        for (part, size) in shape.parts(bo, bsize) {
          for row in &mut covered[part.0.y - 32..][..size.height_mi()] {
            for times in &mut row[part.0.x - 16..][..size.width_mi()] {
              *times += 1;
            }
          }
        }
        let side = bsize.width_mi();
        for (y, row) in covered.iter().enumerate() {
          for (x, &times) in row.iter().enumerate() {
            let inside = x < side && y < side;
            assert_eq!(times, i32::from(inside), "{shape:?} {bsize}");
          }
        }
      }
    }
  }

  #[test]
  fn chroma_of_422_has_no_upright_parts() {
    for bsize in [BLOCK_16X16, BLOCK_32X32, BLOCK_64X64] {
      for shape in EXTENDED {
        let lying = matches!(
          shape,
          PARTITION_HORZ_A | PARTITION_HORZ_B | PARTITION_HORZ_4
        );
        assert_eq!(shape.allows_chroma(bsize, 1, 0), lying, "{shape:?}");
        assert!(shape.allows_chroma(bsize, 0, 0));
        assert!(shape.allows_chroma(bsize, 1, 1));
      }
    }
  }
}
