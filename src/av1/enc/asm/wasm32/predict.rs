// Copyright (c) 2026, The avif-turbo contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Intra prediction of 8-bit samples. Others are left to the portable code.

pub(crate) use crate::av1::enc::predict::rust::pred_cfl_ac;

use super::{zip16, zip32, zip8};
use crate::av1::enc::context::MAX_TX_SIZE;
use crate::av1::enc::cpu_features::CpuFeatureLevel;
use crate::av1::enc::partition::IntraEdge;
use crate::av1::enc::predict::{
  rust, sm_weight_arrays, IntraEdgeFilterParameters, PredictionMode,
  PredictionVariant,
};
use crate::av1::enc::tiling::PlaneRegionMut;
use crate::av1::enc::transform::TxSize;
use crate::av1::enc::util::{init_slice_repeat_mut, Pixel, PixelType};
use std::arch::wasm32::*;
use std::mem::MaybeUninit;

/// The block to write, eight or sixteen samples at a time.
#[derive(Clone, Copy)]
struct Block {
  dst: *mut u8,
  stride: usize,
  /// A power of two from 4 to 64, as is `height`.
  width: usize,
  height: usize,
}

impl Block {
  /// Writes a row of vectors of sixteen samples, given the column of their
  /// first. Lanes past the width are left out.
  ///
  /// # Safety
  ///
  /// `dst` is writable for `height` rows of `width` samples, each `stride`
  /// after the last, and `y` is below the height.
  #[inline(always)]
  unsafe fn row(self, y: usize, mut samples: impl FnMut(usize) -> v128) {
    debug_assert!(y < self.height);
    let to = self.dst.add(y * self.stride);
    match self.width {
      4 => v128_store32_lane::<0>(samples(0), to.cast()),
      8 => v128_store64_lane::<0>(samples(0), to.cast()),
      _ => {
        for x in (0..self.width).step_by(16) {
          v128_store(to.add(x).cast(), samples(x));
        }
      }
    }
  }

  /// [`Self::row`], of the samples it may keep, which it gives as well.
  ///
  /// # Safety
  ///
  /// As for [`Self::row`], with `dst` readable too.
  #[inline(always)]
  unsafe fn change_row(
    self, y: usize, mut samples: impl FnMut(usize, v128) -> v128,
  ) {
    debug_assert!(y < self.height);
    let to = self.dst.add(y * self.stride);
    match self.width {
      4 => {
        let v = samples(0, v128_load32_zero(to.cast()));
        v128_store32_lane::<0>(v, to.cast());
      }
      8 => {
        let v = samples(0, v128_load64_zero(to.cast()));
        v128_store64_lane::<0>(v, to.cast());
      }
      _ => {
        for x in (0..self.width).step_by(16) {
          let to: *mut v128 = to.add(x).cast();
          v128_store(to, samples(x, v128_load(to)));
        }
      }
    }
  }

  /// Gives every sample one value.
  ///
  /// # Safety
  ///
  /// As for [`Self::row`].
  #[inline(always)]
  unsafe fn fill(self, value: u8) {
    let v = u8x16_splat(value);
    for y in 0..self.height {
      self.row(y, |_| v);
    }
  }
}

/// Sixteen samples from `at` on.
///
/// # Panics
///
/// - If `from` ends before
#[inline(always)]
fn load(from: &[u8], at: usize) -> v128 {
  let from = &from[at..at + 16];
  // SAFETY: the slice holds the sixteen bytes read.
  unsafe { v128_load(from.as_ptr().cast()) }
}

/// Writes sixteen samples from `at` on.
///
/// # Panics
///
/// - If `to` ends before
#[inline(always)]
fn store(to: &mut [u8], at: usize, v: v128) {
  let to = &mut to[at..at + 16];
  // SAFETY: the slice holds the sixteen bytes written.
  unsafe { v128_store(to.as_mut_ptr().cast(), v) }
}

/// The lanes whose index is below `n`.
#[inline(always)]
fn lanes_below(n: usize) -> v128 {
  const INDICES: v128 =
    u8x16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  u8x16_lt(INDICES, u8x16_splat(n.min(16) as u8))
}

/// The samples of an edge, or the weights of one, with room for whole
/// vectors after them.
#[inline(always)]
fn padded(edge: &[u8]) -> [u8; MAX_TX_SIZE] {
  let mut out = [0; MAX_TX_SIZE];
  match edge.len() {
    4 => out[..4].copy_from_slice(&edge[..4]),
    8 => out[..8].copy_from_slice(&edge[..8]),
    n => {
      for x in (0..n).step_by(16) {
        store(&mut out, x, load(edge, x));
      }
    }
  }
  out
}

fn sum(edge: &[u8]) -> u32 {
  let (chunks, rest) = edge.as_chunks::<16>();
  let mut sum = i32x4_splat(0);
  for chunk in chunks {
    let pairs = u16x8_extadd_pairwise_u8x16(load(chunk, 0));
    sum = i32x4_add(sum, u32x4_extadd_pairwise_u16x8(pairs));
  }
  let sum = i32x4_add(sum, i64x2_shuffle::<1, 0>(sum, sum));
  u32x4_extract_lane::<0>(sum)
    + u32x4_extract_lane::<1>(sum)
    + rest.iter().map(|&v| u32::from(v)).sum::<u32>()
}

/// The sample of a flat prediction.
fn dc(variant: PredictionVariant, above: &[u8], left: &[u8]) -> u8 {
  let (sum, n) = match variant {
    PredictionVariant::NONE => return 128,
    PredictionVariant::LEFT => (sum(left), left.len()),
    PredictionVariant::TOP => (sum(above), above.len()),
    PredictionVariant::BOTH => {
      (sum(left) + sum(above), left.len() + above.len())
    }
  };
  let n = n as u32;
  ((sum + n / 2) / n) as u8
}

/// The magnitudes of the differences of unsigned lanes.
#[inline(always)]
fn absdiff(a: v128, b: v128) -> v128 {
  v128_or(u8x16_sub_sat(a, b), u8x16_sub_sat(b, a))
}

/// Each sample is the one of its left, upper and upper left neighbours on the
/// edges that is nearest to `left + above - top_left`.
///
/// # Safety
///
/// As for [`Block::row`]. The edges are as long as the sides of the block.
unsafe fn paeth(b: Block, above: &[u8], left: &[u8], top_left: u8) {
  let above = padded(above);
  let corner = u8x16_splat(top_left);
  for (y, &left) in left.iter().rev().enumerate() {
    let left = u8x16_splat(left);
    let top_distance = absdiff(left, corner);
    b.row(y, |x| {
      let above = load(&above, x);
      let left_distance = absdiff(above, corner);
      // With both on one side of the corner the distance to it is the sum of
      // the others, else their difference. A sum that saturates stays the
      // largest.
      let same_side =
        v128_not(v128_xor(u8x16_ge(above, corner), u8x16_ge(left, corner)));
      let corner_distance = v128_bitselect(
        u8x16_add_sat(left_distance, top_distance),
        absdiff(left_distance, top_distance),
        same_side,
      );
      let is_left = v128_and(
        u8x16_le(left_distance, top_distance),
        u8x16_le(left_distance, corner_distance),
      );
      let is_top = u8x16_le(top_distance, corner_distance);
      v128_bitselect(left, v128_bitselect(above, corner, is_top), is_left)
    });
  }
}

/// `(a * w + b * (256 - w))` in 16-bit lanes, for the first or last eight
/// samples. It is below 2^16, as `w` is not zero.
#[inline(always)]
fn blend<const HIGH: bool>(a: v128, b: v128, w: v128) -> v128 {
  // 256 - w, below 256
  let rest = i8x16_neg(w);
  if HIGH {
    i16x8_add(u16x8_extmul_high_u8x16(a, w), u16x8_extmul_high_u8x16(b, rest))
  } else {
    i16x8_add(u16x8_extmul_low_u8x16(a, w), u16x8_extmul_low_u8x16(b, rest))
  }
}

/// `(v + 128) >> 8` for both halves
#[inline(always)]
fn round8(low: v128, high: v128) -> v128 {
  let half = i16x8_splat(128);
  u8x16_narrow_i16x8(
    u16x8_shr(i16x8_add(low, half), 8),
    u16x8_shr(i16x8_add(high, half), 8),
  )
}

/// # Safety
///
/// As for [`Block::row`]. The edges are as long as the sides of the block.
unsafe fn smooth(b: Block, above: &[u8], left: &[u8]) {
  let right = u8x16_splat(above[b.width - 1]);
  let below = u8x16_splat(left[0]);
  let above = padded(above);
  let weights_w = padded(&sm_weight_arrays[b.width..2 * b.width]);
  let weights_h = &sm_weight_arrays[b.height..2 * b.height];
  // The halved sum, rounded down, rounds as the sum does.
  let half_sum = |a: v128, b: v128| {
    let odd = v128_and(v128_xor(a, b), i16x8_splat(1));
    i16x8_sub(u16x8_avgr(a, b), odd)
  };
  for (y, (&left, &w)) in left.iter().rev().zip(weights_h).enumerate() {
    let (left, weight_h) = (u8x16_splat(left), u8x16_splat(w));
    b.row(y, |x| {
      let (above, weight_w) = (load(&above, x), load(&weights_w, x));
      let low = half_sum(
        blend::<false>(above, below, weight_h),
        blend::<false>(left, right, weight_w),
      );
      let high = half_sum(
        blend::<true>(above, below, weight_h),
        blend::<true>(left, right, weight_w),
      );
      round8(low, high)
    });
  }
}

/// # Safety
///
/// As for [`Block::row`]. The edges are as long as the sides of the block.
unsafe fn smooth_h(b: Block, above: &[u8], left: &[u8]) {
  let right = u8x16_splat(above[b.width - 1]);
  let weights = padded(&sm_weight_arrays[b.width..2 * b.width]);
  for (y, &left) in left.iter().rev().enumerate() {
    let left = u8x16_splat(left);
    b.row(y, |x| {
      let w = load(&weights, x);
      round8(blend::<false>(left, right, w), blend::<true>(left, right, w))
    });
  }
}

/// # Safety
///
/// As for [`Block::row`]. The edges are as long as the sides of the block.
unsafe fn smooth_v(b: Block, above: &[u8], left: &[u8]) {
  let below = u8x16_splat(left[0]);
  let above = padded(above);
  let weights = &sm_weight_arrays[b.height..2 * b.height];
  for (y, &w) in weights.iter().enumerate() {
    let w = u8x16_splat(w);
    b.row(y, |x| {
      let above = load(&above, x);
      round8(blend::<false>(above, below, w), blend::<true>(above, below, w))
    });
  }
}

/// Adds the luma differences `ac`, times `alpha` over 64, to a flat block.
///
/// # Safety
///
/// As for [`Block::row`]. `ac` holds as many values as the block.
unsafe fn cfl(b: Block, average: u8, ac: &[i16], alpha: i16) {
  // The rounding multiply shifts right by fifteen, so nine more bits go into
  // the factor.
  let factor = u16x8_splat(alpha.unsigned_abs() << 9);
  let average = u16x8_splat(average.into());
  let alpha = i16x8_splat(alpha);
  let eight = |at: usize| {
    let ac = v128_load(ac[at..at + 8].as_ptr().cast());
    let scaled = i16x8_q15mulr_sat(i16x8_abs(ac), factor);
    let sign = i16x8_shr(v128_xor(ac, alpha), 15);
    i16x8_add(average, i16x8_sub(v128_xor(scaled, sign), sign))
  };
  if b.width == 4 {
    for y in (0..b.height).step_by(2) {
      let two = eight(4 * y);
      let two = u8x16_narrow_i16x8(two, two);
      b.row(y, |_| two);
      b.row(y + 1, |_| i32x4_shuffle::<1, 1, 1, 1>(two, two));
    }
    return;
  }
  for y in 0..b.height {
    let at = y * b.width;
    b.row(y, |x| {
      let low = eight(at + x);
      let high = if b.width == 8 { low } else { eight(at + x + 8) };
      u8x16_narrow_i16x8(low, high)
    });
  }
}

/// Samples of room before the first of an edge. An edge that is not on the
/// grid of vectors is read from this far before it.
const BEFORE: usize = 32;

/// An edge of a directional prediction, from the corner outwards.
///
/// Position 0 is the first sample next to the block. The corner is at -1, or
/// at -2 if the edge holds twice as many samples, as interpolated ones are
/// between those of the picture.
struct Edge {
  /// Position 0 is at [`BEFORE`]. The end allows for a row read from any
  /// position of the edge on.
  samples: [u8; BEFORE + 4 * MAX_TX_SIZE + 32],
  upsample: u32,
}

impl Edge {
  /// The edge of `samples`, which follow `corner`, for a prediction that
  /// needs `n` of them. The block has `visible` samples or fewer of the
  /// `side` next to this edge in the picture. `angle` is that of the
  /// prediction from the direction straight across the edge.
  fn new(
    corner: u8, samples: impl Iterator<Item = u8>, n: usize,
    (side, visible): (usize, usize), sides: (usize, usize), angle: isize,
    filter: Option<IntraEdgeFilterParameters>,
  ) -> Self {
    let mut edge =
      Edge { samples: [0; BEFORE + 4 * MAX_TX_SIZE + 32], upsample: 0 };
    if let Some(params) = filter {
      let smooth = params.use_smooth_filter();
      let (w, h) = sides;
      edge.upsample = rust::select_ief_upsample(w, h, smooth, angle).into();
      let first = BEFORE - (1 << edge.upsample);
      edge.samples[first] = corner;
      for (to, v) in edge.samples[first + 1..].iter_mut().zip(samples.take(n))
      {
        *to = v;
      }
      let strength = rust::select_ief_strength(w, h, smooth, angle);
      let filtered = visible.min(side) + n - side + 1;
      filter_edge(&mut edge.samples, first, filtered, strength);
      if edge.upsample != 0 {
        rust::upsample_edge(n, &mut edge.samples[first..], 8);
      }
    } else {
      edge.samples[BEFORE - 1] = corner;
      for (to, v) in edge.samples[BEFORE..].iter_mut().zip(samples.take(n)) {
        *to = v;
      }
    }
    // What is read past the end is the last sample.
    let last = (n - 1) << edge.upsample;
    let end = edge.samples[BEFORE + last];
    edge.samples[BEFORE + last + 1..].fill(end);
    edge
  }

  /// Sixteen samples (eight of an interpolated edge) from a position on, each
  /// `shift` / 32 of the way to the next.
  #[inline(always)]
  fn between(&self, position: isize, shift: v128) -> v128 {
    let at = (position + BEFORE as isize) as usize;
    let v = load(&self.samples, at);
    // 32 a + shift (b - a) + 16, below 2^14
    let lane = |a: v128, b: v128| {
      let sum = i16x8_add(i16x8_shl(a, 5), i16x8_mul(i16x8_sub(b, a), shift));
      u16x8_shr(i16x8_add(sum, i16x8_splat(16)), 5)
    };
    if self.upsample != 0 {
      let a = v128_and(v, i16x8_splat(0xff));
      let v = lane(a, u16x8_shr(v, 8));
      u8x16_narrow_i16x8(v, v)
    } else {
      let next = load(&self.samples, at + 1);
      u8x16_narrow_i16x8(
        lane(u16x8_extend_low_u8x16(v), u16x8_extend_low_u8x16(next)),
        lane(u16x8_extend_high_u8x16(v), u16x8_extend_high_u8x16(next)),
      )
    }
  }

  /// The first position and the fraction for the line `k` of samples along
  /// the edge, `step` / 64 samples further for each line. A negative step
  /// goes towards the corner.
  #[inline(always)]
  fn line(&self, k: usize, step: isize) -> (isize, v128) {
    let at = (k as isize + 1) * step;
    let shift = ((at << self.upsample) >> 1) & 31;
    (at >> (6 - self.upsample), i16x8_splat(shift as i16))
  }
}

/// `rust::filter_edge` on the `size` samples from `first` on. The samples
/// have room for a vector after those.
fn filter_edge(samples: &mut [u8], first: usize, size: usize, strength: u8) {
  if strength == 0 || size < 2 {
    return;
  }
  // The weights of the sample, of its neighbours and of theirs
  let (w0, w1, w2) = [(8, 4, 0), (6, 5, 0), (4, 4, 2)][strength as usize - 1];
  let (w0, w1) = (u8x16_splat(w0), u8x16_splat(w1));
  // The first and last samples are repeated: `edge[k + 1]` is sample `k`.
  let mut edge = [0u8; 2 * MAX_TX_SIZE + 1 + 48];
  for k in (0..size).step_by(16) {
    store(&mut edge, k + 1, load(samples, first + k));
  }
  edge[0] = edge[1];
  let last = edge[size];
  (edge[size + 1], edge[size + 2]) = (last, last);

  for i in (1..size).step_by(16) {
    let near = [load(&edge, i), load(&edge, i + 2)];
    let far = [load(&edge, i - 1), load(&edge, i + 3)];
    let at = load(&edge, i + 1);
    let round = i16x8_splat(8);
    let add = i16x8_add;
    let low = add(
      add(u16x8_extmul_low_u8x16(at, w0), round),
      add(
        u16x8_extmul_low_u8x16(near[0], w1),
        u16x8_extmul_low_u8x16(near[1], w1),
      ),
    );
    let high = add(
      add(u16x8_extmul_high_u8x16(at, w0), round),
      add(
        u16x8_extmul_high_u8x16(near[0], w1),
        u16x8_extmul_high_u8x16(near[1], w1),
      ),
    );
    let (low, high) = if w2 == 0 {
      (low, high)
    } else {
      let [a, b] = far;
      let pair_low = add(u16x8_extend_low_u8x16(a), u16x8_extend_low_u8x16(b));
      let pair_high =
        add(u16x8_extend_high_u8x16(a), u16x8_extend_high_u8x16(b));
      (add(low, i16x8_shl(pair_low, 1)), add(high, i16x8_shl(pair_high, 1)))
    };
    let v = u8x16_narrow_i16x8(u16x8_shr(low, 4), u16x8_shr(high, 4));
    // Samples past the size are kept.
    let old = load(samples, first + i);
    let v = v128_bitselect(v, old, lanes_below(size - i));
    store(samples, first + i, v);
  }
}

/// The columns of a block, as rows of `stride` samples.
struct Columns<'a> {
  samples: &'a mut [u8],
  stride: usize,
}

impl<'a> Columns<'a> {
  /// Zeroed room for `count` columns of `height` samples, up to a multiple of
  /// eight and of sixteen.
  fn new(
    buf: &'a mut [MaybeUninit<u8>; MAX_TX_SIZE * MAX_TX_SIZE], count: usize,
    height: usize,
  ) -> Self {
    let stride = height.next_multiple_of(16);
    let len = count.next_multiple_of(8) * stride;
    Columns { samples: init_slice_repeat_mut(&mut buf[..len], 0), stride }
  }
}

/// Writes the first `width` columns of the block, rounded up to eight.
///
/// # Safety
///
/// As for [`Block::row`]. `width` is at most that of the block.
unsafe fn write_columns(b: Block, width: usize, columns: &Columns) {
  for x in (0..width).step_by(8) {
    for y in (0..b.height).step_by(8) {
      let line = |k: usize| {
        let at = (x + k) * columns.stride + y;
        v128_load64_zero(columns.samples[at..at + 8].as_ptr().cast())
      };
      let (a, _) = zip8(line(0), line(1));
      let (c, _) = zip8(line(2), line(3));
      let (e, _) = zip8(line(4), line(5));
      let (g, _) = zip8(line(6), line(7));
      let (ac0, ac1) = zip16(a, c);
      let (eg0, eg1) = zip16(e, g);
      let (r01, r23) = zip32(ac0, eg0);
      let (r45, r67) = zip32(ac1, eg1);
      let rows = [r01, r23, r45, r67];
      for k in 0..b.height.min(8) {
        let pair = rows[k / 2];
        let to = b.dst.add((y + k) * b.stride + x);
        match (b.width, k % 2) {
          (4, 0) => v128_store32_lane::<0>(pair, to.cast()),
          (4, _) => v128_store32_lane::<2>(pair, to.cast()),
          (_, 0) => v128_store64_lane::<0>(pair, to.cast()),
          (_, _) => v128_store64_lane::<1>(pair, to.cast()),
        }
      }
    }
  }
}

/// The prediction at `angle` degrees, none of 0, 90, 180 and 270. `left` runs
/// from the bottom to the top, and `visible` is how far the picture reaches
/// from the first sample of the block.
///
/// # Safety
///
/// As for [`Block::change_row`].
unsafe fn directional(
  b: Block, above: &[u8], left: &[u8], top_left: u8, angle: usize,
  visible: (usize, usize), filter: Option<IntraEdgeFilterParameters>,
) {
  let (w, h) = (b.width, b.height);
  let derivative = |angle| rust::dr_intra_derivative(angle) as isize;
  let above_edge = |n| {
    let angle = angle as isize - 90;
    let samples = above.iter().copied();
    Edge::new(top_left, samples, n, (w, visible.0), (w, h), angle, filter)
  };
  let left_edge = |n| {
    let angle = angle as isize - 180;
    let samples = left.iter().rev().copied();
    Edge::new(top_left, samples, n, (h, visible.1), (w, h), angle, filter)
  };

  if angle < 90 {
    let edge = above_edge(w + h);
    let step = derivative(angle);
    let last = ((w + h - 1) << edge.upsample) as isize;
    for y in 0..h {
      let (base, shift) = edge.line(y, step);
      // From the last sample on, all are that one.
      let base = base.min(last);
      b.row(y, |x| {
        edge.between(base + ((x as isize) << edge.upsample), shift)
      });
    }
    return;
  }

  // The part predicted from the left edge is made column by column.
  let mut buf = [MaybeUninit::uninit(); MAX_TX_SIZE * MAX_TX_SIZE];
  if angle > 180 {
    let edge = left_edge(w + h);
    let step = derivative(270 - angle);
    let last = ((w + h - 1) << edge.upsample) as isize;
    let columns = Columns::new(&mut buf, w, h);
    let lines = columns.samples.chunks_exact_mut(columns.stride);
    for (x, column) in lines.take(w).enumerate() {
      let (base, shift) = edge.line(x, step);
      let base = base.min(last);
      for y in (0..h).step_by(16) {
        let at = base + ((y as isize) << edge.upsample);
        store(column, y, edge.between(at, shift));
      }
    }
    write_columns(b, w, &columns);
    return;
  }

  let (above, left) = (above_edge(w), left_edge(h));
  let dx = -derivative(180 - angle);
  let dy = -derivative(angle - 90);
  // How many samples of a row lie before the corner as seen from above
  let from_left = |y: usize| {
    let (base, _) = above.line(y, dx);
    let reach = -(1 << above.upsample) - base;
    let samples = (reach + above.upsample as isize) >> above.upsample;
    (samples.max(0) as usize).min(w)
  };
  let most = from_left(h - 1);
  let columns = Columns::new(&mut buf, most, h);
  let lines = columns.samples.chunks_exact_mut(columns.stride);
  for (x, column) in lines.take(most).enumerate() {
    let (base, shift) = left.line(x, dy);
    for y in (0..h).step_by(16) {
      let at = base + ((y as isize) << left.upsample);
      // Before this no sample of the vector is on the edge, and each is
      // predicted from above.
      if at >= -(BEFORE as isize) {
        store(column, y, left.between(at, shift));
      }
    }
  }
  write_columns(b, most, &columns);
  for y in 0..h {
    let (base, shift) = above.line(y, dx);
    let before = from_left(y);
    b.change_row(y, |x, old| {
      if before >= x + 16 {
        return old;
      }
      let at = base + ((x as isize) << above.upsample);
      let v = above.between(at.max(-(BEFORE as isize)), shift);
      v128_bitselect(old, v, lanes_below(before.saturating_sub(x)))
    });
  }
}

/// # Panics
///
/// - If an edge or `ac` is too short for the block
#[inline(always)]
pub fn dispatch_predict_intra<T: Pixel>(
  mode: PredictionMode, variant: PredictionVariant,
  dst: &mut PlaneRegionMut<'_, T>, tx_size: TxSize, bit_depth: usize,
  ac: &[i16], angle: isize, ief_params: Option<IntraEdgeFilterParameters>,
  edge_buf: &IntraEdge<T>, cpu: CpuFeatureLevel,
) {
  let (width, height) = (tx_size.width(), tx_size.height());
  let whole = dst.rect().width >= width && dst.rect().height >= height;
  // A block this small, from both edges, is done before they are prepared.
  let small = tx_size == TxSize::TX_4X4
    && mode.is_directional()
    && angle > 90
    && angle < 180;
  if cpu < CpuFeatureLevel::SIMD128
    || !matches!(T::type_enum(), PixelType::U8)
    || !whole
    || small
  {
    return rust::dispatch_predict_intra(
      mode, variant, dst, tx_size, bit_depth, ac, angle, ief_params, edge_buf,
      cpu,
    );
  }
  let (left, top_left, above) = edge_buf.as_slices();
  // SAFETY: the type of the samples is `u8`, which these hold as they are.
  let [left, top_left, above] = [left, top_left, above].map(|edge| unsafe {
    std::slice::from_raw_parts(edge.as_ptr().cast::<u8>(), edge.len())
  });
  let stride = dst.plane_cfg.stride;
  let visible = (
    (dst.plane_cfg.width as isize - dst.rect().x).max(0) as usize,
    (dst.plane_cfg.height as isize - dst.rect().y).max(0) as usize,
  );
  let b = Block { dst: dst.data_ptr_mut().cast(), stride, width, height };
  // SAFETY: the region is of `u8`, holds the block, and is borrowed for
  // writing.
  unsafe {
    predict(
      b,
      mode,
      variant,
      ac,
      angle,
      ief_params,
      visible,
      [left, top_left, above],
    );
  }
}

/// `rust::dispatch_predict_intra` for a block of 8-bit samples.
///
/// # Safety
///
/// As for [`Block::change_row`].
unsafe fn predict(
  b: Block, mode: PredictionMode, variant: PredictionVariant, ac: &[i16],
  angle: isize, filter: Option<IntraEdgeFilterParameters>,
  visible: (usize, usize), [left, top_left, above]: [&[u8]; 3],
) {
  let (w, h) = (b.width, b.height);
  // The left samples run from the bottom to the top and end at the corner.
  let beside = &left[left.len().saturating_sub(h)..];
  match mode {
    PredictionMode::DC_PRED => b.fill(dc_of(variant, above, beside, w)),
    PredictionMode::UV_CFL_PRED => {
      let average = dc_of(variant, above, beside, w);
      let alpha = angle as i16;
      // The factor of the kernel has this many bits.
      assert!(alpha.unsigned_abs() < 64);
      if alpha == 0 {
        b.fill(average);
      } else {
        cfl(b, average, &ac[..w * h], alpha);
      }
    }
    PredictionMode::V_PRED if angle == 90 => {
      let above = padded(&above[..w]);
      for y in 0..h {
        b.row(y, |x| load(&above, x));
      }
    }
    PredictionMode::H_PRED if angle == 180 => {
      for (y, &v) in beside[..h].iter().rev().enumerate() {
        b.row(y, |_| u8x16_splat(v));
      }
    }
    PredictionMode::SMOOTH_PRED => smooth(b, &above[..w], &beside[..h]),
    PredictionMode::SMOOTH_H_PRED => smooth_h(b, &above[..w], &beside[..h]),
    PredictionMode::SMOOTH_V_PRED => smooth_v(b, &above[..w], &beside[..h]),
    PredictionMode::PAETH_PRED => {
      paeth(b, &above[..w], &beside[..h], top_left[0]);
    }
    PredictionMode::H_PRED
    | PredictionMode::V_PRED
    | PredictionMode::D45_PRED
    | PredictionMode::D135_PRED
    | PredictionMode::D113_PRED
    | PredictionMode::D157_PRED
    | PredictionMode::D203_PRED
    | PredictionMode::D67_PRED => {
      directional(b, above, left, top_left[0], angle as usize, visible, filter)
    }
  }
}

/// [`dc`], of the edges the variant reads.
#[inline(always)]
fn dc_of(
  variant: PredictionVariant, above: &[u8], left: &[u8], width: usize,
) -> u8 {
  match variant {
    PredictionVariant::NONE | PredictionVariant::LEFT => {
      dc(variant, &[], left)
    }
    PredictionVariant::TOP | PredictionVariant::BOTH => {
      dc(variant, &above[..width], left)
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::av1::enc::frame::{AsRegion, Plane};
  use crate::av1::enc::tiling::Area;
  use crate::av1::enc::util::Aligned;
  use rand::{Rng, SeedableRng};
  use rand_chacha::ChaCha8Rng;

  /// The prediction of a block at a place in a plane, and all around it.
  fn predicted(
    cpu: CpuFeatureLevel, (x, y): (isize, isize), tx_size: TxSize,
    mode: PredictionMode, variant: PredictionVariant, angle: isize,
    filter: Option<IntraEdgeFilterParameters>, ac: &[i16],
    edge: &IntraEdge<u8>,
  ) -> Vec<u8> {
    let mut plane = Plane::<u8>::new(80, 80, 0, 0, 72, 72);
    plane.data.fill(0xa5);
    dispatch_predict_intra(
      mode,
      variant,
      &mut plane.region_mut(Area::StartingAt { x, y }),
      tx_size,
      8,
      ac,
      angle,
      filter,
      edge,
      cpu,
    );
    plane.data.to_vec()
  }

  /// Every mode, angle and size, with and without the filters of the edges,
  /// inside the picture and across its corner.
  #[test]
  fn blocks_are_predicted_as_by_the_portable_code() {
    use PredictionMode::*;
    use PredictionVariant as V;
    let mut rng = ChaCha8Rng::seed_from_u64(9);
    let smooth = IntraEdgeFilterParameters {
      above_mode: Some(SMOOTH_PRED),
      ..Default::default()
    };
    let filters = [None, Some(Default::default()), Some(smooth)];
    let sizes = [4, 8, 16, 32, 64];
    for (w, h) in sizes.iter().flat_map(|&w| sizes.map(|h| (w, h))) {
      if w > 4 * h || h > 4 * w {
        continue;
      }
      let tx_size = TxSize::by_dims(w, h);
      for round in 0..6 {
        let base = rng.random_range(0..=255i32);
        let samples: Aligned<[u8; 4 * MAX_TX_SIZE + 1]> =
          Aligned::from_fn(|_| match round % 3 {
            0 => rng.random(),
            1 => [0, 255][rng.random_range(0..2)],
            _ => (base + rng.random_range(-9..=9)).clamp(0, 255) as u8,
          });
        let edge = IntraEdge::mock(&samples);
        let ac: Vec<i16> =
          (0..w * h).map(|_| rng.random_range(-2040..=2040)).collect();
        let compare = |mode, variant, angle, filter| {
          for at in [(0, 0), (64, 72)] {
            let run = |cpu| {
              predicted(
                cpu, at, tx_size, mode, variant, angle, filter, &ac, &edge,
              )
            };
            assert!(
              run(CpuFeatureLevel::SIMD128) == run(CpuFeatureLevel::RUST),
              "{mode:?} {tx_size:?} at {at:?}, angle {angle}"
            );
          }
        };
        for (mode, angle) in [
          (V_PRED, 90),
          (H_PRED, 180),
          (SMOOTH_PRED, 0),
          (SMOOTH_V_PRED, 0),
          (SMOOTH_H_PRED, 0),
          (PAETH_PRED, 0),
        ] {
          compare(mode, V::BOTH, angle, None);
        }
        for variant in [V::NONE, V::TOP, V::LEFT, V::BOTH] {
          compare(DC_PRED, variant, 0, None);
          for alpha in [-16, -7, -1, 0, 1, 5, 16] {
            compare(UV_CFL_PRED, variant, alpha, None);
          }
        }
        for (mode, straight) in [
          (V_PRED, 90),
          (H_PRED, 180),
          (D45_PRED, 45),
          (D135_PRED, 135),
          (D113_PRED, 113),
          (D157_PRED, 157),
          (D203_PRED, 203),
          (D67_PRED, 67),
        ] {
          for delta in (-9..=9).step_by(3) {
            let angle = straight + delta;
            if angle != 90 && angle != 180 {
              for filter in filters {
                compare(mode, V::BOTH, angle, filter);
              }
            }
          }
        }
      }
    }
  }
}
