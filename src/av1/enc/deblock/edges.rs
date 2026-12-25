// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! The edge filters of the parent module on vectors.
//!
//! An edge is four pixels long. A vector holds the pixels at one distance
//! from it, one lane for each position along the edge, so both directions
//! share one filter and differ only in how the taps are loaded and stored.
//! Sixteen-bit lanes hold every value up to 12 bits a sample: the largest is
//! the sum of the 14-tap filter, 16 * 4095 + 8.
//!
//! The operations on lanes come from `lanes`, the module of the architecture
//! built for. Everything here is inlined into the entry points there, which
//! select the instructions.

use super::lanes::*;
use super::Tally;
use crate::av1::enc::context::MAX_LOOP_FILTER;
use crate::av1::enc::tiling::{PlaneRegion, PlaneRegionMut};
use crate::av1::enc::util::Pixel;

/// Filters four pixels along an edge, as `filter_edge_rust` does.
///
/// # Safety
///
/// The CPU has what the lane operations use.
#[inline(always)]
pub(super) unsafe fn filter<T: Pixel>(
  rec: &mut PlaneRegionMut<'_, T>, size: usize, vertical: bool, level: usize,
  bd: usize,
) {
  match size {
    4 => filter_taps::<T, 4>(rec, vertical, level, bd),
    6 => filter_taps::<T, 6>(rec, vertical, level, bd),
    8 => filter_taps::<T, 8>(rec, vertical, level, bd),
    14 => filter_taps::<T, 14>(rec, vertical, level, bd),
    _ => unreachable!(),
  }
}

/// Tallies the distortion of four pixels, as `edge_sse_rust` does.
///
/// # Safety
///
/// The CPU has what the lane operations use.
#[inline(always)]
pub(super) unsafe fn sse<T: Pixel>(
  rec: &PlaneRegion<'_, T>, src: &PlaneRegion<'_, T>, tally: &mut Tally,
  size: usize, vertical: bool, bd: usize,
) {
  match size {
    4 => sse_taps::<T, 4>(rec, src, tally, vertical, bd),
    6 => sse_taps::<T, 6>(rec, src, tally, vertical, bd),
    8 => sse_taps::<T, 8>(rec, src, tally, vertical, bd),
    14 => sse_taps::<T, 14>(rec, src, tally, vertical, bd),
    _ => unreachable!(),
  }
}

/// Width and height of the region an edge function works on.
const fn region_size(taps: usize, vertical: bool) -> (usize, usize) {
  if vertical {
    (taps, 4)
  } else {
    (4, taps)
  }
}

/// # Safety
///
/// The CPU has what the lane operations use.
#[inline(always)]
unsafe fn filter_taps<T: Pixel, const N: usize>(
  rec: &mut PlaneRegionMut<'_, T>, vertical: bool, level: usize, bd: usize,
) {
  let rect = rec.rect();
  assert_eq!((rect.width, rect.height), region_size(N, vertical));
  let stride = rec.plane_cfg.stride;
  let ptr = rec.data_ptr_mut();
  // SAFETY: The caller answers for the CPU. The region holds `N` by 4 or 4 by
  // `N` pixels, as asserted, and the loads and stores cover exactly those.
  unsafe {
    let mut taps = load::<T, N>(ptr, stride, vertical);
    if !filter_lanes(&mut taps, level, bd) {
      return;
    }
    // The outermost pixels are read only, except in the 4-tap filter.
    let skip = usize::from(N > 4);
    if vertical {
      store_columns(ptr, stride, &taps, skip);
    } else {
      for (i, &row) in taps.iter().enumerate().take(N - skip).skip(skip) {
        store4(ptr.add(i * stride), row);
      }
    }
  }
}

/// Loads the taps across an edge, the first at `ptr`: `N` columns of four
/// rows for a vertical edge, `N` rows of four columns for a horizontal one.
#[inline(always)]
unsafe fn load<T: Pixel, const N: usize>(
  ptr: *const T, stride: usize, vertical: bool,
) -> [U16x4; N] {
  let mut taps = [splat(0); N];
  if vertical {
    let mut from = 0;
    while from < N {
      // The last group overlaps the one before where `N` is no multiple of 4.
      let x = from.min(N - 4);
      let columns = transpose([
        load4(ptr.add(x)),
        load4(ptr.add(stride + x)),
        load4(ptr.add(2 * stride + x)),
        load4(ptr.add(3 * stride + x)),
      ]);
      taps[x..x + 4].copy_from_slice(&columns);
      from += 4;
    }
  } else {
    for (i, tap) in taps.iter_mut().enumerate() {
      *tap = load4(ptr.add(i * stride));
    }
  }
  taps
}

/// Stores the columns `skip..N - skip`.
#[inline(always)]
unsafe fn store_columns<T: Pixel, const N: usize>(
  ptr: *mut T, stride: usize, taps: &[U16x4; N], skip: usize,
) {
  let end = N - skip;
  let mut from = skip;
  while from < end {
    let x = from.min(end - 4);
    let rows = transpose([taps[x], taps[x + 1], taps[x + 2], taps[x + 3]]);
    for (y, &row) in rows.iter().enumerate() {
      store4(ptr.add(y * stride + x), row);
    }
    from += 4;
  }
}

/// The largest difference between neighbouring taps, on either side of the
/// edge, among the `reach` taps nearest to it.
#[inline(always)]
unsafe fn step<const N: usize>(t: &[U16x4; N], reach: usize) -> U16x4 {
  let (p0, q0) = (N / 2 - 1, N / 2);
  let mut widest = splat(0);
  for i in 1..reach {
    widest = max(widest, abs_diff(t[p0 - i], t[p0 - i + 1]));
    widest = max(widest, abs_diff(t[q0 + i], t[q0 + i - 1]));
  }
  widest
}

/// The largest difference between the tap next to the edge and the taps
/// `from..to` places from it, on either side.
#[inline(always)]
unsafe fn spread<const N: usize>(
  t: &[U16x4; N], from: usize, to: usize,
) -> U16x4 {
  let (p0, q0) = (N / 2 - 1, N / 2);
  let mut widest = splat(0);
  for i in from..to {
    widest = max(widest, abs_diff(t[p0 - i], t[p0]));
    widest = max(widest, abs_diff(t[q0 + i], t[q0]));
  }
  widest
}

/// `|p0 - q0| * 2 + |p1 - q1| / 2`
#[inline(always)]
unsafe fn across<const N: usize>(t: &[U16x4; N]) -> U16x4 {
  let (p0, q0) = (N / 2 - 1, N / 2);
  let inner = abs_diff(t[p0], t[q0]);
  let outer = abs_diff(t[p0 - 1], t[q0 + 1]);
  add(shl::<1>(inner), shr::<1>(outer))
}

/// Taps on each side of the edge that the filter mask compares.
const fn mask_reach(taps: usize) -> usize {
  if taps < 8 {
    taps / 2
  } else {
    4
  }
}

/// The narrow filter on `p1, p0, q0, q1`. Where `hev` is set it is the scalar
/// `filter_narrow2_4`, elsewhere `filter_narrow4_4`.
#[inline(always)]
unsafe fn narrow<const N: usize>(
  t: &[U16x4; N], hev: U16x4, bd: usize,
) -> [U16x4; 4] {
  let mid = N / 2;
  let (p1, p0, q0, q1) = (t[mid - 2], t[mid - 1], t[mid], t[mid + 1]);
  // These differences are signed, and fit 16 bits up to 12 bits a sample.
  let low = -128 << (bd - 8);
  let high = (128 << (bd - 8)) - 1;
  let max = (256 << (bd - 8)) - 1;

  let filter0 = and(clamp_signed(sub(p1, q1), low, high), hev);
  let base = add_triple(filter0, sub(q0, p0));
  let filter1 = shr_signed::<3>(clamp_signed(add(base, splat(4)), low, high));
  let filter2 = shr_signed::<3>(clamp_signed(add(base, splat(3)), low, high));
  let filter3 = and_not(round_halve_signed(filter1), hev);
  [
    clamp_signed(add(p1, filter3), 0, max),
    clamp_signed(add(p0, filter2), 0, max),
    clamp_signed(sub(q0, filter1), 0, max),
    clamp_signed(sub(q1, filter3), 0, max),
  ]
}

#[inline(always)]
unsafe fn sum<const K: usize>(terms: [U16x4; K]) -> U16x4 {
  let mut total = terms[0];
  for &term in &terms[1..] {
    total = add(total, term);
  }
  total
}

/// The next sum of a wide filter: `s` without `a` and `b`, with `c` and `d`.
#[inline(always)]
unsafe fn slide(s: U16x4, a: U16x4, b: U16x4, c: U16x4, d: U16x4) -> U16x4 {
  add(sub(sub(s, a), b), add(c, d))
}

/// Scalar: `filter_wide6_4`
#[inline(always)]
unsafe fn wide6(t: &[U16x4; 6]) -> [U16x4; 4] {
  let &[p2, p1, p0, q0, q1, q2] = t;
  let s0 = sum([p2, p2, p2, p1, p1, p0, p0, q0]);
  let s1 = slide(s0, p2, p2, q0, q1);
  let s2 = slide(s1, p2, p1, q1, q2);
  let s3 = slide(s2, p1, p0, q2, q2);
  [
    round_shr::<3>(s0),
    round_shr::<3>(s1),
    round_shr::<3>(s2),
    round_shr::<3>(s3),
  ]
}

/// Scalar: `filter_wide8_6`
#[inline(always)]
unsafe fn wide8(t: &[U16x4; 8]) -> [U16x4; 6] {
  let &[p3, p2, p1, p0, q0, q1, q2, q3] = t;
  let s0 = sum([p3, p3, p3, p2, p2, p1, p0, q0]);
  let s1 = slide(s0, p3, p2, p1, q1);
  let s2 = slide(s1, p3, p1, p0, q2);
  let s3 = slide(s2, p3, p0, q0, q3);
  let s4 = slide(s3, p2, q0, q1, q3);
  let s5 = slide(s4, p1, q1, q2, q3);
  [
    round_shr::<3>(s0),
    round_shr::<3>(s1),
    round_shr::<3>(s2),
    round_shr::<3>(s3),
    round_shr::<3>(s4),
    round_shr::<3>(s5),
  ]
}

/// Scalar: `filter_wide14_12`
#[inline(always)]
unsafe fn wide14(t: &[U16x4; 14]) -> [U16x4; 12] {
  let &[p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6] = t;
  let mut s = sum([shl::<3>(p6), p5, p5, p4, p4, p3, p2, p1, p0, q0]);
  s = sub(s, p6);
  let mut out = [round_shr::<4>(s); 12];
  let slides = [
    (p6, p6, p3, q1),
    (p6, p5, p2, q2),
    (p6, p4, p1, q3),
    (p6, p3, p0, q4),
    (p6, p2, q0, q5),
    (p6, p1, q1, q6),
    (p5, p0, q2, q6),
    (p4, q0, q3, q6),
    (p3, q1, q4, q6),
    (p2, q2, q5, q6),
    (p1, q3, q6, q6),
  ];
  for (out, (a, b, c, d)) in out[1..].iter_mut().zip(slides) {
    s = slide(s, a, b, c, d);
    *out = round_shr::<4>(s);
  }
  out
}

/// The `K` taps nearest to the edge.
#[inline(always)]
unsafe fn middle<const N: usize, const K: usize>(
  t: &[U16x4; N],
) -> [U16x4; K] {
  let mut out = [splat(0); K];
  out.copy_from_slice(&t[(N - K) / 2..(N + K) / 2]);
  out
}

/// Replaces the `K` taps nearest to the edge by `from` where `mask` is set.
#[inline(always)]
unsafe fn select<const N: usize, const K: usize>(
  t: &mut [U16x4; N], mask: U16x4, from: &[U16x4; K],
) {
  for (tap, &new) in t[(N - K) / 2..].iter_mut().zip(from) {
    *tap = select_lanes(mask, new, *tap);
  }
}

/// Filters the taps across an edge at `level`. Returns whether any of the
/// four positions passed the filter mask; the taps are unchanged if not.
#[inline(always)]
unsafe fn filter_lanes<const N: usize>(
  t: &mut [U16x4; N], level: usize, bd: usize,
) -> bool {
  let shift = bd - 8;
  // The scalar code turns a difference into the lowest level that filters
  // it. These are the same comparisons, made against the limits of `level`.
  let limit = splat((level << shift) as u16);
  let blimit = splat(((3 * level + 4) << shift) as u16);
  let thresh = splat((level >> 4 << shift) as u16);
  let one = splat(1 << shift);

  let mask =
    and(at_most(step(t, mask_reach(N)), limit), at_most(across(t), blimit));
  if !any(mask) {
    return false;
  }
  let flat = if N == 4 {
    splat(0)
  } else {
    and(mask, at_most(spread(t, 1, mask_reach(N)), one))
  };
  let before = *t;
  if !all(flat) {
    let hev = above(step(&before, 2), thresh);
    select(t, mask, &narrow(&before, hev, bd));
  }
  if !any(flat) {
    return true;
  }
  if N == 6 {
    select(t, flat, &wide6(&middle(&before)));
  } else {
    // The narrow filter leaves p2 and q2 alone, which `flat` keeps apart.
    select(t, flat, &wide8(&middle(&before)));
  }
  if N == 14 {
    let flat14 = and(flat, at_most(spread(&before, 4, 7), one));
    if any(flat14) {
      select(t, flat14, &wide14(&middle(&before)));
    }
  }
  true
}

/// Adds the squared differences of `a` and `b` to `sse`.
#[inline(always)]
unsafe fn add_sse(mut sse: U32x4, a: &[U16x4], b: &[U16x4]) -> U32x4 {
  for (&a, &b) in a.iter().zip(b) {
    sse = add_square(sse, abs_diff(a, b));
  }
  sse
}

/// Squared differences to the source where the `K` taps nearest to the edge
/// are `new` and the others that a filter may write are as they were.
#[inline(always)]
unsafe fn filtered_sse<const N: usize, const K: usize>(
  t: &[U16x4; N], a: &[U16x4; N], new: &[U16x4; K],
) -> U32x4 {
  let edge = usize::from(N > 4);
  let (from, to) = ((N - K) / 2, (N + K) / 2);
  let mut sse = zero_wide();
  sse = add_sse(sse, &a[edge..from], &t[edge..from]);
  sse = add_sse(sse, &a[from..to], new);
  add_sse(sse, &a[to..N - edge], &t[to..N - edge])
}

/// Divides by `1 << shift`, rounding up.
#[inline(always)]
unsafe fn ceil_shift(v: U16x4, shift: usize) -> U16x4 {
  shr_by(add(v, splat((1 << shift) - 1)), shift)
}

/// # Safety
///
/// The CPU has what the lane operations use.
#[inline(always)]
unsafe fn sse_taps<T: Pixel, const N: usize>(
  rec: &PlaneRegion<'_, T>, src: &PlaneRegion<'_, T>, tally: &mut Tally,
  vertical: bool, bd: usize,
) {
  const NONE: u16 = MAX_LOOP_FILTER as u16 + 1;
  for region in [rec, src] {
    let rect = region.rect();
    assert_eq!((rect.width, rect.height), region_size(N, vertical));
  }
  let (mask, nhev): ([u16; 4], [u16; 4]);
  // Distortion unfiltered, from the level `mask` on, and from `nhev` on.
  let (none, first, second): ([u32; 4], [u32; 4], [u32; 4]);
  // SAFETY: The caller answers for the CPU. Both regions hold `N` by 4 or 4
  // by `N` pixels, as asserted, and the loads cover exactly those.
  unsafe {
    let t: [_; N] = load(rec.data_ptr(), rec.plane_cfg.stride, vertical);
    let a: [_; N] = load(src.data_ptr(), src.plane_cfg.stride, vertical);
    let shift = bd - 8;

    // The lowest level that filters each position. Multiplying by 21846 and
    // keeping the high half divides by 3 exactly below 32768.
    let limit = ceil_shift(step(&t, mask_reach(N)), shift);
    let blimit = sub_saturating(ceil_shift(across(&t), shift), splat(2));
    let blimit = high_product(blimit, 21846);
    let top = splat(NONE);
    let mask_v = min(max(max(limit, blimit), splat(1)), top);
    // The lowest level without high edge variance.
    let thresh = shl::<4>(ceil_shift(step(&t, 2), shift));
    let mut nhev_v = min(max(thresh, mask_v), top);

    let sse_none = filtered_sse(&t, &a, &middle::<N, 4>(&t));
    let one = splat(1 << shift);
    let flat = if N == 4 {
      splat(0)
    } else {
      at_most(spread(&t, 1, mask_reach(N)), one)
    };
    let (mut first_v, mut second_v) = (sse_none, sse_none);
    if !all(flat) {
      let ones = splat(u16::MAX);
      first_v = filtered_sse(&t, &a, &narrow(&t, ones, bd));
      second_v = filtered_sse(&t, &a, &narrow(&t, splat(0), bd));
    }
    if any(flat) {
      let mut wide = if N == 6 {
        filtered_sse(&t, &a, &wide6(&middle(&t)))
      } else {
        filtered_sse(&t, &a, &wide8(&middle(&t)))
      };
      if N == 14 {
        let flat14 = at_most(spread(&t, 4, 7), one);
        if any(and(flat, flat14)) {
          let sse = filtered_sse(&t, &a, &wide14(&middle(&t)));
          wide = select_wide(widen_mask(flat14), sse, wide);
        }
      }
      // A wide filter serves every level from `mask` on.
      first_v = select_wide(widen_mask(flat), wide, first_v);
      second_v = select_wide(widen_mask(flat), wide, second_v);
      nhev_v = select_lanes(flat, mask_v, nhev_v);
    }
    mask = lanes(mask_v);
    nhev = lanes(nhev_v);
    none = wide_lanes(sse_none);
    first = wide_lanes(first_v);
    second = wide_lanes(second_v);
  }

  for i in 0..4 {
    let [none, first, second] = [none[i], first[i], second[i]].map(i64::from);
    // Levels stop before `NONE`, so nothing reads that entry.
    tally[0] += none;
    if mask[i] < NONE {
      tally[mask[i] as usize] += first - none;
    }
    if nhev[i] < NONE {
      tally[nhev[i] as usize] += second - first;
    }
  }
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::av1::enc::cpu_features::CpuFeatureLevel;
  use crate::av1::enc::deblock::{edge_sse, filter_edge};
  use crate::av1::enc::frame::{AsRegion, Plane};
  use crate::av1::enc::tiling::Area;
  use rand::{Rng, SeedableRng};
  use rand_chacha::ChaCha8Rng;

  const SIDE: usize = 24;

  /// A plane whose two halves lie either side of an edge at the middle, each
  /// flat up to `noise`, `step` apart.
  fn plane<T: Pixel>(
    rng: &mut ChaCha8Rng, bd: usize, vertical: bool,
  ) -> Plane<T> {
    let max = (1i32 << bd) - 1;
    let shift = bd - 8;
    let noise = [0, 1, 2, 6, 40, 255][rng.random_range(0..6)] << shift;
    let step = [0, 1, 4, 20, 80, 255][rng.random_range(0..6)] << shift;
    // The noise near the edge alone, or everywhere.
    let reach = [2, 3, 4, SIDE][rng.random_range(0..4)];
    let base = rng.random_range(0..=max);
    let mut p = Plane::new(SIDE, SIDE, 0, 0, 0, 0);
    for y in 0..SIDE {
      for x in 0..SIDE {
        let at = if vertical { x } else { y };
        let near = at + reach >= SIDE / 2 && at < SIDE / 2 + reach;
        let jitter = if near && noise > 0 {
          rng.random_range(-noise..=noise)
        } else {
          rng.random_range(0..=1)
        };
        let side = if at < SIDE / 2 { 0 } else { step };
        let v = (base + side + jitter).clamp(0, max);
        let at = y * p.cfg.stride + x;
        p.data[at] = T::cast_from(v);
      }
    }
    p
  }

  fn area(size: usize, vertical: bool) -> Area {
    let (width, height) = region_size(size, vertical);
    Area::Rect {
      x: (SIDE / 2 - if vertical { size / 2 } else { 2 }) as isize,
      y: (SIDE / 2 - if vertical { 2 } else { size / 2 }) as isize,
      width,
      height,
    }
  }

  /// Every level this machine runs, against the scalar functions.
  fn compare<T: Pixel>(bd: usize) {
    let levels =
      &CpuFeatureLevel::all()[1..=CpuFeatureLevel::default().as_index()];
    let mut rng = ChaCha8Rng::seed_from_u64(bd as u64);
    let mut changed = 0;
    for size in [4, 6, 8, 14] {
      for vertical in [false, true] {
        for _ in 0..4000 {
          let rec = plane::<T>(&mut rng, bd, vertical);
          let src = plane::<T>(&mut rng, bd, vertical);
          let level = rng.random_range(1..=MAX_LOOP_FILTER);
          let filtered = |cpu| {
            let mut p = rec.clone();
            let mut region = p.region_mut(area(size, vertical));
            filter_edge(&mut region, size, vertical, level, bd, cpu);
            p
          };
          let sse = |cpu| {
            let mut tally: Tally = [0; MAX_LOOP_FILTER + 2];
            edge_sse(
              &rec.region(area(size, vertical)),
              &src.region(area(size, vertical)),
              &mut tally,
              size,
              vertical,
              bd,
              cpu,
            );
            // Nothing reads the last entry.
            tally[..=MAX_LOOP_FILTER].to_vec()
          };
          let scalar = filtered(CpuFeatureLevel::RUST);
          let scalar_sse = sse(CpuFeatureLevel::RUST);
          changed += usize::from(scalar.data[..] != rec.data[..]);
          for &cpu in levels {
            assert_eq!(
              &scalar.data[..],
              &filtered(cpu).data[..],
              "filter: {cpu:?}, {bd} bits, {size} taps, \
               vertical {vertical}, {level}"
            );
            assert_eq!(
              scalar_sse,
              sse(cpu),
              "sse: {cpu:?}, {bd} bits, {size} taps, vertical {vertical}"
            );
          }
        }
      }
    }
    assert!(changed > 8000, "only {changed} edges were filtered");
  }

  #[test]
  fn edge_kernels_are_the_scalar_ones() {
    compare::<u8>(8);
    compare::<u16>(8);
    compare::<u16>(10);
    compare::<u16>(12);
  }
}
