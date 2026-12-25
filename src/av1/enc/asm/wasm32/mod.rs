// Copyright (c) 2026, The avif-turbo contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Kernels for the 128-bit vectors of WebAssembly, in a build whose target
//! has the `simd128` feature. Each gives the result of the portable code, bit
//! for bit.
//!
//! The feature is part of the target, so the intrinsics are safe to call and
//! only what goes through a pointer is `unsafe`.

pub mod dist;
pub mod predict;
pub mod quantize;
pub mod transform;

use std::arch::wasm32::*;

/// The first lanes of two vectors in turn, and the last.
#[inline(always)]
fn zip8(a: v128, b: v128) -> (v128, v128) {
  (
    i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(
      a, b,
    ),
    i8x16_shuffle::<
      8,
      24,
      9,
      25,
      10,
      26,
      11,
      27,
      12,
      28,
      13,
      29,
      14,
      30,
      15,
      31,
    >(a, b),
  )
}

/// [`zip8`], for lanes of 16 bits.
#[inline(always)]
fn zip16(a: v128, b: v128) -> (v128, v128) {
  (
    i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(a, b),
    i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(a, b),
  )
}

/// [`zip8`], for lanes of 32 bits.
#[inline(always)]
fn zip32(a: v128, b: v128) -> (v128, v128) {
  (i32x4_shuffle::<0, 4, 1, 5>(a, b), i32x4_shuffle::<2, 6, 3, 7>(a, b))
}

/// [`zip8`], for lanes of 64 bits.
#[inline(always)]
fn zip64(a: v128, b: v128) -> (v128, v128) {
  (i64x2_shuffle::<0, 2>(a, b), i64x2_shuffle::<1, 3>(a, b))
}

/// The columns of eight rows of 16-bit lanes.
#[inline(always)]
fn transpose8x8(r: [v128; 8]) -> [v128; 8] {
  let (lo01, hi01) = zip16(r[0], r[1]);
  let (lo23, hi23) = zip16(r[2], r[3]);
  let (lo45, hi45) = zip16(r[4], r[5]);
  let (lo67, hi67) = zip16(r[6], r[7]);
  let (top01, top23) = zip32(lo01, lo23);
  let (top45, top67) = zip32(hi01, hi23);
  let (bottom01, bottom23) = zip32(lo45, lo67);
  let (bottom45, bottom67) = zip32(hi45, hi67);
  let (c0, c1) = zip64(top01, bottom01);
  let (c2, c3) = zip64(top23, bottom23);
  let (c4, c5) = zip64(top45, bottom45);
  let (c6, c7) = zip64(top67, bottom67);
  [c0, c1, c2, c3, c4, c5, c6, c7]
}

/// The largest of eight unsigned lanes.
#[inline(always)]
fn max_lane_u16(v: v128) -> u16 {
  let v = u16x8_max(v, i64x2_shuffle::<1, 0>(v, v));
  let v = u16x8_max(v, i32x4_shuffle::<1, 0, 3, 2>(v, v));
  u16x8_extract_lane::<0>(v).max(u16x8_extract_lane::<1>(v))
}
