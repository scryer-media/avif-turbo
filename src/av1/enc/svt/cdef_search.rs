// SPDX-License-Identifier: BSD-3-Clause-Clear
//
// Derived from SVT-AV1-HDR at 22f52ae62
// (https://github.com/juliobbv-p/svt-av1-hdr):
//
// - `Source/Lib/Codec/enc_cdef.c`: `svt_aom_compute_cdef_dist_8bit_c`,
//   `svt_aom_compute_cdef_dist_16bit_c`, `svt_sb_compute_cdef_list`,
//   `svt_search_one_dual_c`, `joint_strength_search_dual` and
//   `finish_cdef_search`.
//   Copyright (c) 2016, Alliance for Open Media. All rights reserved
// - `Source/Lib/Codec/cdef_process.c`: `cdef_seg_search`.
// - `Source/Lib/Codec/rc_process.c`: `def_kf_rd_multiplier`,
//   `svt_aom_compute_rd_mult_based_on_qindex`, and the factor of a key frame in
//   `update_lambda`.
//   Copyright(c) 2019 Intel Corporation
//   Copyright (c) 2016, Alliance for Open Media. All rights reserved
// - `Source/Lib/Codec/rd_cost.h`: `RDCOST`.
//   Copyright(c) 2019 Intel Corporation
// - `Source/Lib/Codec/enc_mode_config.c`: search level 2 of
//   `set_cdef_search_controls`. The file has no copyright line.
//
// Changes made here:
// - Written in Rust, for one key frame with superblocks of 64x64, without the
//   bias toward no filter and the scaling of the strengths, which are off by
//   default there.
// - A pair is added by what it gains over the pairs there are, which gives the
//   same choice as the sums of what is left. The refinement ends early once a
//   pass over the pairs changes none.
// - A monochrome picture is searched for luma only, and a pair counts as the
//   6 bits it then takes.
// - The blocks are measured on several threads unless the encoder is serial.

//! The strengths of CDEF for a frame and for each block of 64x64, chosen by
//! the squared error against the source that each strength leaves.

use crate::av1::enc::cdef::*;
use crate::av1::enc::color::ChromaSampling::Cs400;
use crate::av1::enc::context::*;
use crate::av1::enc::encoder::FrameInvariants;
use crate::av1::enc::frame::*;
use crate::av1::enc::quantize::dc_q;
use crate::av1::enc::tiling::*;
use crate::av1::enc::util::{CastFromPrimitive, Pixel};
use rayon::prelude::*;

/// The primary strengths tried. Luma has each with every secondary one, and
/// chroma has them without.
const PRIMARIES: [u8; 12] = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14];
const CHROMA: usize = PRIMARIES.len();
const LUMA: usize = CHROMA * CDEF_SEC_STRENGTHS as usize;

/// The strengths of luma in the order they are tried: first those without a
/// secondary one, which are those of chroma. Of equals the first is taken.
const LUMA_STRENGTHS: [u8; LUMA] = {
  let mut list = [0; LUMA];
  let mut i = 0;
  while i < CHROMA {
    let primary = PRIMARIES[i] * CDEF_SEC_STRENGTHS;
    list[i] = primary;
    let mut secondary = 1;
    while secondary < CDEF_SEC_STRENGTHS {
      list[CHROMA + 3 * i + secondary as usize - 1] = primary + secondary;
      secondary += 1;
    }
    i += 1;
  }
  list
};

/// What a bit costs, with a squared error of one costing 2048.
pub(crate) fn rd_mult(base_q_idx: u8, bit_depth: usize) -> u64 {
  let q = f64::from(dc_q(base_q_idx, 0, bit_depth).get());
  // Not fused, so that it is cut off where the original is.
  #[allow(clippy::suboptimal_flops)]
  let mut mult = ((3.3 + 0.0015 * q) * q * q) as u64;
  if bit_depth > 8 {
    let shift = 2 * (bit_depth - 8);
    mult = (mult + (1 << (shift - 1))) >> shift;
  }
  let factor = if bit_depth == 8 { 150 } else { 128 };
  (mult.max(1) * factor) >> 7
}

/// The squared error a block of 64x64 has with each strength, on the scale of
/// 8 bits. That of chroma is the sum of both planes.
struct Errors {
  y: [u64; LUMA],
  uv: [u64; CHROMA],
}

/// Strengths of luma and chroma, by their place in the lists.
type Pair = (usize, usize);

impl Errors {
  fn of(&self, (y, uv): Pair) -> u64 {
    self.y[y] + self.uv[uv]
  }

  /// Which of the pairs is best, and its error.
  fn closest(&self, pairs: &[Pair]) -> (usize, u64) {
    let errors = pairs.iter().map(|&pair| self.of(pair)).enumerate();
    errors.min_by_key(|&(_, error)| error).unwrap_or((0, u64::MAX))
  }
}

/// The squared error in the blocks of 8x8 luma samples that `units` names.
fn units_sse<T: Pixel>(
  source: &PlaneRegion<'_, T>, filtered: &PlaneRegion<'_, T>,
  units: &[(usize, usize)], bit_depth: usize,
) -> u64 {
  let PlaneConfig { xdec, ydec, .. } = *source.plane_cfg;
  let (w, h) = (8 >> xdec, 8 >> ydec);
  let mut sum = 0u64;
  for &(bx, by) in units {
    let mut unit = 0u32;
    for y in by * h..(by + 1) * h {
      let (a, b) = (&source[y][bx * w..][..w], &filtered[y][bx * w..][..w]);
      for (&a, &b) in a.iter().zip(b) {
        let d = i32::from(u16::cast_from(a)) - i32::from(u16::cast_from(b));
        unit += (d * d) as u32;
      }
    }
    sum += u64::from(unit);
  }
  sum >> (2 * (bit_depth - 8))
}

/// The errors of the block at `sbo`, or none where nothing in it is filtered.
fn measure<T: Pixel>(
  fi: &FrameInvariants<T>, input: &Frame<T>, source: &Tile<'_, T>,
  frame_blocks: &FrameBlocks, sbo: SuperBlockOffset, damping: u8,
) -> Option<Errors> {
  const HERE: TileSuperBlockOffset =
    TileSuperBlockOffset(SuperBlockOffset { x: 0, y: 0 });
  let bo = TileSuperBlockOffset(sbo).block_offset(0, 0).0;
  let cols = (frame_blocks.cols - bo.x).min(MIB_SIZE);
  let rows = (frame_blocks.rows - bo.y).min(MIB_SIZE);
  let blocks = TileBlocks::new(frame_blocks, bo.x, bo.y, cols, rows);
  let skipped = |x: usize, y: usize| {
    blocks[y][x].skip
      & blocks[y][x + 1].skip
      & blocks[y + 1][x].skip
      & blocks[y + 1][x + 1].skip
  };
  let units: Vec<_> = (0..rows / 2)
    .flat_map(|by| (0..cols / 2).map(move |bx| (bx, by)))
    .filter(|&(bx, by)| !skipped(2 * bx, 2 * by))
    .collect();
  if units.is_empty() {
    return None;
  }

  let rect = TileRect {
    x: bo.x << MI_SIZE_LOG2,
    y: bo.y << MI_SIZE_LOG2,
    width: cols << MI_SIZE_LOG2,
    height: rows << MI_SIZE_LOG2,
  };
  let source = source.subregion(Area::Rect {
    x: rect.x as isize,
    y: rect.y as isize,
    width: rect.width,
    height: rect.height,
  });
  let origin = PlaneOffset { x: rect.x as isize, y: rect.y as isize };
  let directions = cdef_analyze_superblock(
    fi,
    input,
    &frame_blocks.as_tile_blocks(),
    TileSuperBlockOffset(sbo),
  );
  let bit_depth = fi.sequence.bit_depth;
  let mut filtered: Frame<T> =
    FrameAlloc::new(rect.width, rect.height, fi.sequence.chroma_sampling);
  let filtered_rect = TileRect { x: 0, y: 0, ..rect };
  let mut errors = Errors { y: [0; LUMA], uv: [0; CHROMA] };
  for (i, &strength) in LUMA_STRENGTHS.iter().enumerate() {
    let chroma = i < CHROMA && fi.sequence.chroma_sampling != Cs400;
    cdef_filter_superblock(
      fi,
      input,
      origin,
      &mut TileMut::new(&mut filtered, filtered_rect),
      &blocks,
      HERE,
      &directions,
      damping,
      CdefStrengths { y: strength, uv: strength },
      if chroma { 3 } else { 1 },
    );
    let filtered = Tile::new(&filtered, filtered_rect);
    let error = |p: usize| {
      units_sse(&source.planes[p], &filtered.planes[p], &units, bit_depth)
    };
    errors.y[i] = error(0);
    if chroma {
      errors.uv[i] = error(1) + error(2);
    }
  }
  Some(errors)
}

/// The pair that leaves the least error beside those there are, when each
/// block has the best for it.
fn best_addition(blocks: &[&Errors], existing: &[Pair], chroma: bool) -> Pair {
  let uv_count = if chroma { CHROMA } else { 1 };
  if existing.is_empty() {
    // All blocks have this one, so that luma and chroma add up separately.
    let y =
      (0..LUMA).min_by_key(|&i| blocks.iter().map(|b| b.y[i]).sum::<u64>());
    let uv = (0..uv_count)
      .min_by_key(|&i| blocks.iter().map(|b| b.uv[i]).sum::<u64>());
    return (y.unwrap_or(0), uv.unwrap_or(0));
  }
  let mut gains = [[0u64; CHROMA]; LUMA];
  for block in blocks {
    let (_, now) = block.closest(existing);
    for (gains, &y) in gains.iter_mut().zip(&block.y) {
      let left = now.saturating_sub(y);
      if left > 0 {
        for (gain, &uv) in gains[..uv_count].iter_mut().zip(&block.uv) {
          *gain += left.saturating_sub(uv);
        }
      }
    }
  }
  let (mut best, mut most) = ((0, 0), 0);
  for (y, gains) in gains.iter().enumerate() {
    for (uv, &gain) in gains[..uv_count].iter().enumerate() {
      if gain > most {
        (best, most) = ((y, uv), gain);
      }
    }
  }
  best
}

/// The cost of the best strengths for these blocks, the bits that name one of
/// them, and the strengths.
fn select(
  blocks: &[&Errors], rd_mult: u64, chroma: bool,
) -> (u64, u8, [Pair; 8]) {
  let mut best = (u64::MAX, 0, [(0, 0); 8]);
  // Each size starts with the pairs that were added for the one before.
  let mut added = [(0, 0); 8];
  let mut len = 0;
  for bits in 0..=3 {
    let n = 1 << bits;
    while len < n {
      added[len] = best_addition(blocks, &added[..len], chroma);
      len += 1;
    }
    let mut pairs = added;
    // Each pair is chosen again beside the others, four times over.
    if n > 1 {
      for _ in 0..4 {
        let before = pairs;
        for _ in 0..n {
          pairs[..n].rotate_left(1);
          pairs[n - 1] = best_addition(blocks, &pairs[..n - 1], chroma);
        }
        if pairs == before {
          break;
        }
      }
    }
    let error: u64 = blocks.iter().map(|b| b.closest(&pairs[..n]).1).sum();
    let pair_bits = if chroma { 12 } else { 6 };
    let rate = (blocks.len() * bits + n * pair_bits) as u64;
    let cost = rate * rd_mult + ((error * 16) << 7);
    if cost < best.0 {
      best = (cost, bits as u8, pairs);
    }
  }
  best
}

/// Chooses the strengths of a frame. `input` is its reconstruction as the
/// deblocking filter leaves it.
pub(crate) fn search<T: Pixel>(
  fi: &FrameInvariants<T>, input: &Frame<T>, source: &Tile<'_, T>,
  blocks: &FrameBlocks,
) -> CdefTable {
  let damping = 3 + (fi.base_q_idx >> 6);
  let (cols, rows) = (fi.sb_width, fi.sb_height);
  let measure = |i: usize| {
    let sbo = SuperBlockOffset { x: i % cols, y: i / cols };
    measure(fi, input, source, blocks, sbo, damping)
  };
  let errors: Vec<Option<Errors>> = if fi.config.serial {
    (0..cols * rows).map(measure).collect()
  } else {
    (0..cols * rows).into_par_iter().map(measure).collect()
  };
  let filtered: Vec<_> = errors.iter().flatten().collect();
  let chroma = fi.sequence.chroma_sampling != Cs400;
  let rd_mult = rd_mult(fi.base_q_idx, fi.sequence.bit_depth);
  let (_, bits, pairs) = select(&filtered, rd_mult, chroma);
  let index = |errors: &Option<Errors>| {
    errors.as_ref().map_or(0, |e| e.closest(&pairs[..1 << bits]).0 as u8)
  };
  CdefTable {
    damping,
    bits,
    strengths: pairs.map(|(y, uv)| CdefStrengths {
      y: LUMA_STRENGTHS[y],
      uv: LUMA_STRENGTHS[uv],
    }),
    indices: errors.iter().map(index).collect(),
    cols,
  }
}

#[cfg(test)]
mod test {
  use super::*;

  fn preferring(y: usize, uv: usize) -> Errors {
    let mut errors = Errors { y: [1000; LUMA], uv: [1000; CHROMA] };
    errors.y[y] = 0;
    errors.uv[uv] = 0;
    errors
  }

  #[test]
  fn strengths_without_a_secondary_one_come_first() {
    assert_eq!(LUMA_STRENGTHS[..5], [0, 4, 8, 16, 20]);
    assert_eq!(LUMA_STRENGTHS[CHROMA..][..5], [1, 2, 3, 5, 6]);
    assert_eq!(LUMA_STRENGTHS[LUMA - 1], 59);
  }

  #[test]
  fn a_bit_costs_what_it_does_for_a_key_frame() {
    // Steps of 32 at 8 bits and of 369 at 10.
    assert_eq!(rd_mult(30, 8), 4017);
    assert_eq!(rd_mult(100, 10), 32794);
  }

  #[test]
  fn errors_are_those_of_the_named_units_at_8_bits() {
    let mut planes =
      [0, 1].map(|_| Plane::<u16>::from_slice(&[100u16; 16 * 16], 16));
    for (y, row) in planes[1].rows_iter_mut().enumerate() {
      for (x, sample) in row.iter_mut().enumerate() {
        *sample += [[3, 7], [7, 5]][y / 8][x / 8];
      }
    }
    let [a, b] = planes.each_ref().map(|plane| plane.as_region());
    // 64 times 9, and 64 times 25.
    assert_eq!(units_sse(&a, &b, &[(0, 0), (1, 1)], 8), 2176);
    assert_eq!(units_sse(&a, &b, &[(0, 0), (1, 1)], 10), 2176 >> 4);
    assert_eq!(units_sse(&a, &b, &[], 8), 0);
  }

  #[test]
  fn more_strengths_are_kept_when_they_pay() {
    let (first, second) = (preferring(6, 3), preferring(40, 9));
    let blocks = [&first, &second, &second, &first];
    // One pair leaves 4000 for 12 bits, and two leave nothing for 28.
    let even = 4000 * 2048 / 16;
    let (cost, bits, pairs) = select(&blocks, even, true);
    assert_eq!((cost, bits, pairs[0]), (28 * even, 0, (6, 3)));
    let (_, bits, pairs) = select(&blocks, even - 1, true);
    assert_eq!(bits, 1);
    assert!(blocks.iter().all(|b| b.closest(&pairs[..2]).1 == 0));
  }

  #[test]
  fn monochrome_pairs_cost_no_chroma() {
    let mut block = preferring(20, 0);
    block.uv = [0; CHROMA];
    let (cost, bits, pairs) = select(&[&block; 3], 2, false);
    assert_eq!((cost, bits, pairs[0]), (12, 0, (20, 0)));
  }

  #[test]
  fn nothing_to_gain_leaves_the_frame_unfiltered() {
    let level = Errors { y: [2; LUMA], uv: [3; CHROMA] };
    for blocks in [&[&level][..], &[]] {
      for chroma in [false, true] {
        let (_, bits, pairs) = select(blocks, 1, chroma);
        assert_eq!((bits, pairs[0]), (0, (0, 0)));
      }
    }
  }

  /// An addition leaves the least that any pair can, and is the first to.
  #[test]
  fn an_addition_is_the_best_of_all_pairs() {
    let measured: Vec<_> = (0..21)
      .map(|i| Errors {
        y: std::array::from_fn(|y| ((i * 3 + y % 23) % 17 * 3) as u64),
        uv: std::array::from_fn(|uv| ((i * 7 + uv) % 19 * 2) as u64),
      })
      .collect();
    let blocks: Vec<_> = measured.iter().collect();
    for existing in [&[][..], &[(11, 4)], &[(11, 4), (22, 7)]] {
      let left = |pair: Pair| -> u64 {
        let of = |b: &&Errors| b.of(pair).min(b.closest(existing).1);
        blocks.iter().map(of).sum()
      };
      let expected = (0..LUMA)
        .flat_map(|y| (0..CHROMA).map(move |uv| (y, uv)))
        .min_by_key(|&pair| left(pair));
      assert_eq!(Some(best_addition(&blocks, existing, true)), expected);
    }
  }
}
