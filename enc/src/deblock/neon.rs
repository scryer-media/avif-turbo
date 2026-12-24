// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! NEON versions of the scalar edge functions in the parent module.
//!
//! An edge is four pixels long. A vector holds the pixels at one distance
//! from it, one lane for each position along the edge, so both directions
//! share one filter and differ only in how the taps are loaded and stored.
//! Sixteen-bit lanes hold every value up to 12 bits a sample: the largest is
//! the sum of the 14-tap filter, 16 * 4095 + 8.

use super::{edge_sse_rust, filter_edge_rust, Tally};
use crate::context::MAX_LOOP_FILTER;
use crate::cpu_features::CpuFeatureLevel;
use crate::tiling::{PlaneRegion, PlaneRegionMut};
use crate::util::Pixel;
use std::arch::aarch64::*;
use std::mem::size_of;

pub(super) fn filter_edge<T: Pixel>(
  rec: &mut PlaneRegionMut<'_, T>, size: usize, vertical: bool, level: usize,
  bd: usize, cpu: CpuFeatureLevel,
) {
  if cpu < CpuFeatureLevel::NEON {
    return filter_edge_rust(rec, size, vertical, level, bd, cpu);
  }
  match size {
    4 => filter_taps::<T, 4>(rec, vertical, level, bd),
    6 => filter_taps::<T, 6>(rec, vertical, level, bd),
    8 => filter_taps::<T, 8>(rec, vertical, level, bd),
    14 => filter_taps::<T, 14>(rec, vertical, level, bd),
    _ => unreachable!(),
  }
}

pub(super) fn edge_sse<T: Pixel>(
  rec: &PlaneRegion<'_, T>, src: &PlaneRegion<'_, T>, tally: &mut Tally,
  size: usize, vertical: bool, bd: usize, cpu: CpuFeatureLevel,
) {
  if cpu < CpuFeatureLevel::NEON {
    return edge_sse_rust(rec, src, tally, size, vertical, bd, cpu);
  }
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

fn filter_taps<T: Pixel, const N: usize>(
  rec: &mut PlaneRegionMut<'_, T>, vertical: bool, level: usize, bd: usize,
) {
  let rect = rec.rect();
  assert_eq!((rect.width, rect.height), region_size(N, vertical));
  let stride = rec.plane_cfg.stride;
  let ptr = rec.data_ptr_mut();
  // SAFETY: NEON is part of the AArch64 baseline. The region holds `N` by 4
  // or 4 by `N` pixels, as asserted, and the loads and stores cover exactly
  // those.
  unsafe {
    let mut taps = load::<T, N>(ptr, stride, vertical);
    if !filter(&mut taps, level, bd) {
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

/// Reads four pixels at `ptr`.
#[inline(always)]
unsafe fn load4<T: Pixel>(ptr: *const T) -> uint16x4_t {
  if size_of::<T>() == 1 {
    let bits = ptr.cast::<u32>().read_unaligned();
    vget_low_u16(vmovl_u8(vcreate_u8(u64::from(bits))))
  } else {
    vld1_u16(ptr.cast())
  }
}

/// Writes four pixels at `ptr`.
#[inline(always)]
unsafe fn store4<T: Pixel>(ptr: *mut T, v: uint16x4_t) {
  if size_of::<T>() == 1 {
    let bytes = vmovn_u16(vcombine_u16(v, v));
    let bits = vget_lane_u32::<0>(vreinterpret_u32_u8(bytes));
    ptr.cast::<u32>().write_unaligned(bits);
  } else {
    vst1_u16(ptr.cast(), v);
  }
}

#[inline(always)]
unsafe fn transpose([a, b, c, d]: [uint16x4_t; 4]) -> [uint16x4_t; 4] {
  let ab = vtrn_u16(a, b);
  let cd = vtrn_u16(c, d);
  let even = vtrn_u32(vreinterpret_u32_u16(ab.0), vreinterpret_u32_u16(cd.0));
  let odd = vtrn_u32(vreinterpret_u32_u16(ab.1), vreinterpret_u32_u16(cd.1));
  [
    vreinterpret_u16_u32(even.0),
    vreinterpret_u16_u32(odd.0),
    vreinterpret_u16_u32(even.1),
    vreinterpret_u16_u32(odd.1),
  ]
}

/// Loads the taps across an edge, the first at `ptr`: `N` columns of four
/// rows for a vertical edge, `N` rows of four columns for a horizontal one.
#[inline(always)]
unsafe fn load<T: Pixel, const N: usize>(
  ptr: *const T, stride: usize, vertical: bool,
) -> [uint16x4_t; N] {
  let mut taps = [vdup_n_u16(0); N];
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
  ptr: *mut T, stride: usize, taps: &[uint16x4_t; N], skip: usize,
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
unsafe fn step<const N: usize>(
  t: &[uint16x4_t; N], reach: usize,
) -> uint16x4_t {
  let (p0, q0) = (N / 2 - 1, N / 2);
  let mut max = vdup_n_u16(0);
  for i in 1..reach {
    max = vmax_u16(max, vabd_u16(t[p0 - i], t[p0 - i + 1]));
    max = vmax_u16(max, vabd_u16(t[q0 + i], t[q0 + i - 1]));
  }
  max
}

/// The largest difference between the tap next to the edge and the taps
/// `from..to` places from it, on either side.
#[inline(always)]
unsafe fn spread<const N: usize>(
  t: &[uint16x4_t; N], from: usize, to: usize,
) -> uint16x4_t {
  let (p0, q0) = (N / 2 - 1, N / 2);
  let mut max = vdup_n_u16(0);
  for i in from..to {
    max = vmax_u16(max, vabd_u16(t[p0 - i], t[p0]));
    max = vmax_u16(max, vabd_u16(t[q0 + i], t[q0]));
  }
  max
}

/// `|p0 - q0| * 2 + |p1 - q1| / 2`
#[inline(always)]
unsafe fn across<const N: usize>(t: &[uint16x4_t; N]) -> uint16x4_t {
  let (p0, q0) = (N / 2 - 1, N / 2);
  let inner = vabd_u16(t[p0], t[q0]);
  let outer = vabd_u16(t[p0 - 1], t[q0 + 1]);
  vadd_u16(vshl_n_u16::<1>(inner), vshr_n_u16::<1>(outer))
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
  t: &[uint16x4_t; N], hev: uint16x4_t, bd: usize,
) -> [uint16x4_t; 4] {
  let mid = N / 2;
  let p1 = vreinterpret_s16_u16(t[mid - 2]);
  let p0 = vreinterpret_s16_u16(t[mid - 1]);
  let q0 = vreinterpret_s16_u16(t[mid]);
  let q1 = vreinterpret_s16_u16(t[mid + 1]);
  let hev = vreinterpret_s16_u16(hev);
  let low = vdup_n_s16(-128 << (bd - 8));
  let high = vdup_n_s16((128 << (bd - 8)) - 1);
  let zero = vdup_n_s16(0);
  let max = vdup_n_s16((256 << (bd - 8)) - 1);
  let clamp = |v| vmin_s16(vmax_s16(v, low), high);
  let pixel = |v| vreinterpret_u16_s16(vmin_s16(vmax_s16(v, zero), max));

  let filter0 = vand_s16(clamp(vsub_s16(p1, q1)), hev);
  let base = vmla_n_s16(filter0, vsub_s16(q0, p0), 3);
  let filter1 = vshr_n_s16::<3>(clamp(vadd_s16(base, vdup_n_s16(4))));
  let filter2 = vshr_n_s16::<3>(clamp(vadd_s16(base, vdup_n_s16(3))));
  let filter3 = vbic_s16(vrshr_n_s16::<1>(filter1), hev);
  [
    pixel(vadd_s16(p1, filter3)),
    pixel(vadd_s16(p0, filter2)),
    pixel(vsub_s16(q0, filter1)),
    pixel(vsub_s16(q1, filter3)),
  ]
}

#[inline(always)]
unsafe fn sum<const K: usize>(terms: [uint16x4_t; K]) -> uint16x4_t {
  let mut total = terms[0];
  for &term in &terms[1..] {
    total = vadd_u16(total, term);
  }
  total
}

/// The next sum of a wide filter: `s` without `a` and `b`, with `c` and `d`.
#[inline(always)]
unsafe fn slide(
  s: uint16x4_t, a: uint16x4_t, b: uint16x4_t, c: uint16x4_t, d: uint16x4_t,
) -> uint16x4_t {
  vadd_u16(vsub_u16(vsub_u16(s, a), b), vadd_u16(c, d))
}

/// Scalar: `filter_wide6_4`
#[inline(always)]
unsafe fn wide6(t: &[uint16x4_t; 6]) -> [uint16x4_t; 4] {
  let &[p2, p1, p0, q0, q1, q2] = t;
  let s0 = sum([p2, p2, p2, p1, p1, p0, p0, q0]);
  let s1 = slide(s0, p2, p2, q0, q1);
  let s2 = slide(s1, p2, p1, q1, q2);
  let s3 = slide(s2, p1, p0, q2, q2);
  [
    vrshr_n_u16::<3>(s0),
    vrshr_n_u16::<3>(s1),
    vrshr_n_u16::<3>(s2),
    vrshr_n_u16::<3>(s3),
  ]
}

/// Scalar: `filter_wide8_6`
#[inline(always)]
unsafe fn wide8(t: &[uint16x4_t; 8]) -> [uint16x4_t; 6] {
  let &[p3, p2, p1, p0, q0, q1, q2, q3] = t;
  let s0 = sum([p3, p3, p3, p2, p2, p1, p0, q0]);
  let s1 = slide(s0, p3, p2, p1, q1);
  let s2 = slide(s1, p3, p1, p0, q2);
  let s3 = slide(s2, p3, p0, q0, q3);
  let s4 = slide(s3, p2, q0, q1, q3);
  let s5 = slide(s4, p1, q1, q2, q3);
  [
    vrshr_n_u16::<3>(s0),
    vrshr_n_u16::<3>(s1),
    vrshr_n_u16::<3>(s2),
    vrshr_n_u16::<3>(s3),
    vrshr_n_u16::<3>(s4),
    vrshr_n_u16::<3>(s5),
  ]
}

/// Scalar: `filter_wide14_12`
#[inline(always)]
unsafe fn wide14(t: &[uint16x4_t; 14]) -> [uint16x4_t; 12] {
  let &[p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6] = t;
  let mut s = sum([vshl_n_u16::<3>(p6), p5, p5, p4, p4, p3, p2, p1, p0, q0]);
  s = vsub_u16(s, p6);
  let mut out = [vrshr_n_u16::<4>(s); 12];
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
    *out = vrshr_n_u16::<4>(s);
  }
  out
}

/// The `K` taps nearest to the edge.
#[inline(always)]
unsafe fn middle<const N: usize, const K: usize>(
  t: &[uint16x4_t; N],
) -> [uint16x4_t; K] {
  let mut out = [vdup_n_u16(0); K];
  out.copy_from_slice(&t[(N - K) / 2..(N + K) / 2]);
  out
}

/// Replaces the `K` taps nearest to the edge by `from` where `mask` is set.
#[inline(always)]
unsafe fn select<const N: usize, const K: usize>(
  t: &mut [uint16x4_t; N], mask: uint16x4_t, from: &[uint16x4_t; K],
) {
  for (tap, &new) in t[(N - K) / 2..].iter_mut().zip(from) {
    *tap = vbsl_u16(mask, new, *tap);
  }
}

#[inline(always)]
unsafe fn any(mask: uint16x4_t) -> bool {
  vget_lane_u64::<0>(vreinterpret_u64_u16(mask)) != 0
}

#[inline(always)]
unsafe fn all(mask: uint16x4_t) -> bool {
  vget_lane_u64::<0>(vreinterpret_u64_u16(mask)) == u64::MAX
}

/// Filters the taps across an edge at `level`. Returns whether any of the
/// four positions passed the filter mask; the taps are unchanged if not.
#[inline(always)]
unsafe fn filter<const N: usize>(
  t: &mut [uint16x4_t; N], level: usize, bd: usize,
) -> bool {
  let shift = bd - 8;
  // The scalar code turns a difference into the lowest level that filters
  // it. These are the same comparisons, made against the limits of `level`.
  let limit = vdup_n_u16((level << shift) as u16);
  let blimit = vdup_n_u16(((3 * level + 4) << shift) as u16);
  let thresh = vdup_n_u16((level >> 4 << shift) as u16);
  let one = vdup_n_u16(1 << shift);

  let mask = vand_u16(
    vcle_u16(step(t, mask_reach(N)), limit),
    vcle_u16(across(t), blimit),
  );
  if !any(mask) {
    return false;
  }
  let flat = if N == 4 {
    vdup_n_u16(0)
  } else {
    vand_u16(mask, vcle_u16(spread(t, 1, mask_reach(N)), one))
  };
  let before = *t;
  if !all(flat) {
    let hev = vcgt_u16(step(&before, 2), thresh);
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
    let flat14 = vand_u16(flat, vcle_u16(spread(&before, 4, 7), one));
    if any(flat14) {
      select(t, flat14, &wide14(&middle(&before)));
    }
  }
  true
}

/// Adds the squared differences of `a` and `b` to `sse`.
#[inline(always)]
unsafe fn add_sse(
  mut sse: uint32x4_t, a: &[uint16x4_t], b: &[uint16x4_t],
) -> uint32x4_t {
  for (&a, &b) in a.iter().zip(b) {
    let d = vabd_u16(a, b);
    sse = vmlal_u16(sse, d, d);
  }
  sse
}

/// Squared differences to the source where the `K` taps nearest to the edge
/// are `new` and the others that a filter may write are as they were.
#[inline(always)]
unsafe fn filtered_sse<const N: usize, const K: usize>(
  t: &[uint16x4_t; N], a: &[uint16x4_t; N], new: &[uint16x4_t; K],
) -> uint32x4_t {
  let edge = usize::from(N > 4);
  let (from, to) = ((N - K) / 2, (N + K) / 2);
  let mut sse = vdupq_n_u32(0);
  sse = add_sse(sse, &a[edge..from], &t[edge..from]);
  sse = add_sse(sse, &a[from..to], new);
  add_sse(sse, &a[to..N - edge], &t[to..N - edge])
}

/// Divides by `1 << shift`, rounding up.
#[inline(always)]
unsafe fn ceil_shift(v: uint16x4_t, shift: usize) -> uint16x4_t {
  vshl_u16(
    vadd_u16(v, vdup_n_u16((1 << shift) - 1)),
    vdup_n_s16(-(shift as i16)),
  )
}

fn sse_taps<T: Pixel, const N: usize>(
  rec: &PlaneRegion<'_, T>, src: &PlaneRegion<'_, T>, tally: &mut Tally,
  vertical: bool, bd: usize,
) {
  const NONE: u16 = MAX_LOOP_FILTER as u16 + 1;
  for region in [rec, src] {
    let rect = region.rect();
    assert_eq!((rect.width, rect.height), region_size(N, vertical));
  }
  let mut mask = [0u16; 4];
  let mut nhev = [0u16; 4];
  let mut none = [0u32; 4];
  // Distortion from the level `mask` on, and from the level `nhev` on.
  let mut first = [0u32; 4];
  let mut second = [0u32; 4];
  // SAFETY: NEON is part of the AArch64 baseline. Both regions hold `N` by 4
  // or 4 by `N` pixels, as asserted, and the loads cover exactly those. The
  // stores write four lanes to arrays of four.
  unsafe {
    let t: [_; N] = load(rec.data_ptr(), rec.plane_cfg.stride, vertical);
    let a: [_; N] = load(src.data_ptr(), src.plane_cfg.stride, vertical);
    let shift = bd - 8;

    // The lowest level that filters each position. Multiplying by 21846 and
    // keeping the high half divides by 3 exactly below 32768.
    let limit = ceil_shift(step(&t, mask_reach(N)), shift);
    let blimit = vqsub_u16(ceil_shift(across(&t), shift), vdup_n_u16(2));
    let blimit = vshrn_n_u32::<16>(vmull_n_u16(blimit, 21846));
    let top = vdup_n_u16(NONE);
    let mask_v =
      vmin_u16(vmax_u16(vmax_u16(limit, blimit), vdup_n_u16(1)), top);
    // The lowest level without high edge variance.
    let thresh = vshl_n_u16::<4>(ceil_shift(step(&t, 2), shift));
    let mut nhev_v = vmin_u16(vmax_u16(thresh, mask_v), top);

    let sse_none = filtered_sse(&t, &a, &middle::<N, 4>(&t));
    let one = vdup_n_u16(1 << shift);
    let flat = if N == 4 {
      vdup_n_u16(0)
    } else {
      vcle_u16(spread(&t, 1, mask_reach(N)), one)
    };
    let (mut first_v, mut second_v) = (sse_none, sse_none);
    if !all(flat) {
      let ones = vdup_n_u16(u16::MAX);
      first_v = filtered_sse(&t, &a, &narrow(&t, ones, bd));
      second_v = filtered_sse(&t, &a, &narrow(&t, vdup_n_u16(0), bd));
    }
    if any(flat) {
      let widen = |m: uint16x4_t| {
        vreinterpretq_u32_s32(vmovl_s16(vreinterpret_s16_u16(m)))
      };
      let mut wide = if N == 6 {
        filtered_sse(&t, &a, &wide6(&middle(&t)))
      } else {
        filtered_sse(&t, &a, &wide8(&middle(&t)))
      };
      if N == 14 {
        let flat14 = vcle_u16(spread(&t, 4, 7), one);
        if any(vand_u16(flat, flat14)) {
          let sse = filtered_sse(&t, &a, &wide14(&middle(&t)));
          wide = vbslq_u32(widen(flat14), sse, wide);
        }
      }
      // A wide filter serves every level from `mask` on.
      first_v = vbslq_u32(widen(flat), wide, first_v);
      second_v = vbslq_u32(widen(flat), wide, second_v);
      nhev_v = vbsl_u16(flat, mask_v, nhev_v);
    }
    vst1_u16(mask.as_mut_ptr(), mask_v);
    vst1_u16(nhev.as_mut_ptr(), nhev_v);
    vst1q_u32(none.as_mut_ptr(), sse_none);
    vst1q_u32(first.as_mut_ptr(), first_v);
    vst1q_u32(second.as_mut_ptr(), second_v);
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
  use crate::frame::{AsRegion, Plane};
  use crate::tiling::Area;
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

  fn compare<T: Pixel>(bd: usize) {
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
          let scalar = filtered(CpuFeatureLevel::RUST);
          let neon = filtered(CpuFeatureLevel::NEON);
          assert_eq!(
            &scalar.data[..],
            &neon.data[..],
            "filter: {bd} bits, {size} taps, vertical {vertical}, {level}"
          );
          changed += usize::from(scalar.data[..] != rec.data[..]);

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
          assert_eq!(
            sse(CpuFeatureLevel::RUST),
            sse(CpuFeatureLevel::NEON),
            "sse: {bd} bits, {size} taps, vertical {vertical}"
          );
        }
      }
    }
    assert!(changed > 8000, "only {changed} edges were filtered");
  }

  #[test]
  fn neon_edges_are_the_scalar_ones() {
    compare::<u8>(8);
    compare::<u16>(8);
    compare::<u16>(10);
    compare::<u16>(12);
  }
}
