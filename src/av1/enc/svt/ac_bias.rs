// SPDX-License-Identifier: BSD-3-Clause-Clear
//
// Derived from SVT-AV1-HDR at 22f52ae62
// (https://github.com/juliobbv-p/svt-av1-hdr):
//
// - `Source/Lib/Codec/ac_bias.c`: `psy_energy_4x4_c`, `psy_energy_8x8_c`,
//   their high bit depth forms, `svt_psy_distortion_c`,
//   `svt_psy_distortion_hbd_c`, `get_svt_psy_full_dist` and
//   `get_effective_ac_bias`.
//   Copyright(c) 2024-2025 Psychovisual Experts Group
// - `Source/Lib/C_DEFAULT/picture_operators_c.c`: `svt_aom_hadamard_4x4_c`
//   and `svt_aom_hadamard_8x8_c`.
//   Copyright(c) 2019 Intel Corporation
// - `Source/Lib/C_DEFAULT/highbd_picture_operators_c.c`:
//   `svt_aom_highbd_hadamard_8x8_c`.
//   Copyright(c) 2019 Intel Corporation
// - `Source/Lib/Codec/common_dsp_rtcd.c`: `svt_aom_satd_c`.
//   Copyright(c) 2019 Intel Corporation
//   Copyright (c) 2016, Alliance for Open Media. All rights reserved
//
// The Rust form is that of scryer-rav1e at 45c14b07, `src/ac_bias.rs`.
// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// Changes made here:
// - Written in Rust, with every butterfly applied to whole rows in 32 bits.
//   The coefficients of the 8x8 transform come in another order, which their
//   sum does not depend on.
// - One function serves every bit depth. The energy gap is scaled by the bit
//   depth, which for 10 bits is the shift of two of the original.
// - An area may be of any size: what is left of the 8x8 blocks at the edge of
//   a picture is compared in 4x4 blocks, and less than that is not.
// - Only the strength of an intra frame is here.
// - The energies of the source are kept, as its blocks are compared with one
//   reconstruction after another.

//! A term of the distortion for texture that is lost or added.

use crate::av1::enc::tiling::PlaneRegion;
use crate::av1::enc::util::{CastFromPrimitive, Pixel};
use std::cell::{Cell, OnceCell};

/// One pass of the 4x4 Hadamard transform, down the columns of `r`.
#[inline(always)]
fn hadamard4(r: &[[i32; 4]; 4]) -> [[i32; 4]; 4] {
  let mut out = [[0; 4]; 4];
  for x in 0..4 {
    let b0 = (r[0][x] + r[1][x]) >> 1;
    let b1 = (r[0][x] - r[1][x]) >> 1;
    let b2 = (r[2][x] + r[3][x]) >> 1;
    let b3 = (r[2][x] - r[3][x]) >> 1;
    out[0][x] = b0 + b2;
    out[1][x] = b1 + b3;
    out[2][x] = b0 - b2;
    out[3][x] = b1 - b3;
  }
  out
}

/// One pass of the 8x8 Hadamard transform, down the columns of `r`.
#[inline(always)]
fn hadamard8(r: &[[i32; 8]; 8]) -> [[i32; 8]; 8] {
  let mut out = [[0; 8]; 8];
  for x in 0..8 {
    let b0 = r[0][x] + r[1][x];
    let b1 = r[0][x] - r[1][x];
    let b2 = r[2][x] + r[3][x];
    let b3 = r[2][x] - r[3][x];
    let b4 = r[4][x] + r[5][x];
    let b5 = r[4][x] - r[5][x];
    let b6 = r[6][x] + r[7][x];
    let b7 = r[6][x] - r[7][x];
    let c0 = b0 + b2;
    let c1 = b1 + b3;
    let c2 = b0 - b2;
    let c3 = b1 - b3;
    let c4 = b4 + b6;
    let c5 = b5 + b7;
    let c6 = b4 - b6;
    let c7 = b5 - b7;
    out[0][x] = c0 + c4;
    out[1][x] = c0 - c4;
    out[2][x] = c1 + c5;
    out[3][x] = c1 - c5;
    out[4][x] = c2 + c6;
    out[5][x] = c2 - c6;
    out[6][x] = c3 + c7;
    out[7][x] = c3 - c7;
  }
  out
}

#[inline(always)]
fn transpose<const N: usize>(m: &[[i32; N]; N]) -> [[i32; N]; N] {
  std::array::from_fn(|y| std::array::from_fn(|x| m[x][y]))
}

#[inline(always)]
fn sum_of_magnitudes<const N: usize>(coeffs: &[[i32; N]; N]) -> i32 {
  coeffs.iter().flatten().map(|c| c.abs()).sum()
}

/// How much a 4x4 block varies, with its mean counted once.
#[inline(always)]
fn energy_4x4(rows: &[[i32; 4]; 4]) -> i32 {
  let coeffs = hadamard4(&transpose(&hadamard4(rows)));
  (sum_of_magnitudes(&coeffs) << 1) - coeffs[0][0]
}

/// How much an 8x8 block varies.
#[inline(always)]
fn energy_8x8(rows: &[[i32; 8]; 8]) -> i32 {
  let coeffs = hadamard8(&transpose(&hadamard8(rows)));
  ((sum_of_magnitudes(&coeffs) + 2) >> 2) - ((coeffs[0][0] + 2) >> 2)
}

#[inline(always)]
fn load<T: Pixel, const N: usize>(
  region: &PlaneRegion<'_, T>, x: usize, y: usize,
) -> [[i32; N]; N] {
  std::array::from_fn(|j| {
    let row = &region[y + j][x..x + N];
    std::array::from_fn(|i| i32::cast_from(row[i]))
  })
}

/// Which block of a plane an energy is of, or zero for none, and the energy.
type KnownEnergy = Cell<(u32, i32)>;

/// The energies last worked out for the blocks of one plane of the source,
/// with a place for each block of an area of 64x64. The plane is not to change
/// while this is in use.
#[derive(Debug, Default)]
pub(crate) struct SourceEnergies(OnceCell<Box<KnownEnergies>>);

#[derive(Debug)]
struct KnownEnergies {
  of_8x8: [KnownEnergy; 64],
  of_4x4: [KnownEnergy; 256],
}

impl SourceEnergies {
  fn get(&self) -> &KnownEnergies {
    self.0.get_or_init(|| {
      Box::new(KnownEnergies {
        of_8x8: std::array::from_fn(|_| Cell::default()),
        of_4x4: std::array::from_fn(|_| Cell::default()),
      })
    })
  }
}

/// The energy of the `N`x`N` block at `x` and `y` in the plane, from its place
/// in `known` if it is there. A block that is not at a multiple of its size
/// has no place.
#[inline(always)]
fn recall<const N: usize>(
  known: &[KnownEnergy], x: usize, y: usize, energy: impl FnOnce() -> i32,
) -> i32 {
  if (x | y) % N != 0 {
    return energy();
  }
  let (x, y, side) = (x / N, y / N, 64 / N);
  // A side of a picture is at most 65536 samples.
  let block = ((y as u32) << 16 | x as u32) + 1;
  let place = &known[y % side * side + x % side];
  let (of, energy_of) = place.get();
  if of == block {
    return energy_of;
  }
  let energy = energy();
  place.set((block, energy));
  energy
}

/// The sum over the blocks of a `w`x`h` area of how far the energy of the
/// reconstruction is from that of the source, in the units of a squared error.
/// `known` has energies of the plane that `src` is of.
fn energy_gap<T: Pixel>(
  src: &PlaneRegion<'_, T>, rec: &PlaneRegion<'_, T>, w: usize, h: usize,
  bit_depth: usize, known: &SourceEnergies,
) -> u64 {
  let known = known.get();
  let left = src.rect().x as usize;
  let top = src.rect().y as usize;
  let gap_4x4 = |x, y| {
    let of_src = recall::<4>(&known.of_4x4, left + x, top + y, || {
      energy_4x4(&load(src, x, y))
    });
    u64::from(of_src.abs_diff(energy_4x4(&load(rec, x, y))))
  };
  let gap_8x8 = |x, y| {
    let of_src = recall::<8>(&known.of_8x8, left + x, top + y, || {
      energy_8x8(&load(src, x, y))
    });
    u64::from(of_src.abs_diff(energy_8x8(&load(rec, x, y))))
  };

  let (w4, h4) = (w & !3, h & !3);
  let (w8, h8) = if w >= 8 && h >= 8 { (w & !7, h & !7) } else { (0, 0) };
  let mut gap = 0;
  for y in (0..h8).step_by(8) {
    for x in (0..w8).step_by(8) {
      gap += gap_8x8(x, y);
    }
  }
  for y in (0..h4).step_by(4) {
    let from = if y < h8 { w8 } else { 0 };
    for x in (from..w4).step_by(4) {
      gap += gap_4x4(x, y);
    }
  }
  gap << (bit_depth - 8)
}

/// What the difference in energy between a `w`x`h` area of the source and its
/// reconstruction adds to the squared error, at a strength of `ac_bias`.
pub(crate) fn distortion<T: Pixel>(
  src: &PlaneRegion<'_, T>, rec: &PlaneRegion<'_, T>, w: usize, h: usize,
  bit_depth: usize, ac_bias: f32, known: &SourceEnergies,
) -> u64 {
  let of_intra_frame = f64::from(ac_bias) * 0.3;
  let gap = energy_gap(src, rec, w, h, bit_depth, known);
  (gap as f64 * of_intra_frame).round_ties_even() as u64
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::av1::enc::frame::Plane;
  use crate::av1::enc::tiling::Rect;

  const SIDE: usize = 40;

  fn plane<T: Pixel>(f: impl Fn(usize, usize) -> usize) -> Plane<T> {
    let mut plane = Plane::new(SIDE, SIDE, 0, 0, 0, 0);
    let stride = plane.cfg.stride;
    for y in 0..SIDE {
      for x in 0..SIDE {
        plane.data_origin_mut()[y * stride + x] = T::cast_from(f(x, y) as u16);
      }
    }
    plane
  }

  fn source(x: usize, y: usize) -> usize {
    (x * 29 + y * 47 + x * y * 3) % 251
  }

  fn reconstruction(x: usize, y: usize) -> usize {
    (x * 31 + y * 43) % 240 + 5
  }

  const ALL: Rect = Rect { x: 0, y: 0, width: SIDE, height: SIDE };

  fn gap<T: Pixel>(w: usize, h: usize, bit_depth: usize) -> u64 {
    let src: Plane<T> = plane(|x, y| source(x, y) << (bit_depth - 8));
    let rec: Plane<T> = plane(|x, y| reconstruction(x, y) << (bit_depth - 8));
    energy_gap(
      &PlaneRegion::new(&src, ALL),
      &PlaneRegion::new(&rec, ALL),
      w,
      h,
      bit_depth,
      &SourceEnergies::default(),
    )
  }

  /// What the C functions give for the same blocks.
  #[test]
  fn energy_gaps_are_those_of_the_original() {
    assert_eq!(gap::<u8>(16, 16, 8), 1145);
    assert_eq!(gap::<u8>(8, 8, 8), 30);
    assert_eq!(gap::<u8>(4, 4, 8), 915);
    assert_eq!(gap::<u8>(8, 4, 8), 957);
    assert_eq!(gap::<u8>(4, 16, 8), 1712);
    assert_eq!(gap::<u16>(16, 16, 10), 18344);
    assert_eq!(gap::<u16>(8, 8, 10), 488);
    assert_eq!(gap::<u16>(4, 4, 10), 14604);
  }

  #[test]
  fn a_flat_block_has_no_energy_but_its_mean_in_4x4() {
    for level in [0, 1, 255, 4095] {
      assert_eq!(energy_8x8(&[[level; 8]; 8]), 0);
      assert_eq!(energy_4x4(&[[level; 4]; 4]), 4 * level);
    }
  }

  #[test]
  fn an_area_cut_by_the_picture_is_the_sum_of_its_blocks() {
    let src: Plane<u8> = plane(source);
    let rec: Plane<u8> = plane(reconstruction);
    let at = |x: usize, y: usize, w: usize, h: usize| {
      let rect = Rect { x: x as isize, y: y as isize, width: w, height: h };
      let (src, rec) =
        (PlaneRegion::new(&src, rect), PlaneRegion::new(&rec, rect));
      energy_gap(&src, &rec, w, h, 8, &SourceEnergies::default())
    };
    for (w, h) in [(32, 32), (16, 8), (4, 16), (13, 21), (5, 30), (30, 6)] {
      let mut parts = 0;
      for y in (0..h).step_by(8) {
        for x in (0..w).step_by(8) {
          parts += at(x, y, (w - x).min(8), (h - y).min(8));
        }
      }
      assert_eq!(at(0, 0, w, h), parts, "{w}x{h}");
    }
    assert_eq!(at(0, 0, 3, 40), 0);
    assert_eq!(at(0, 0, 40, 2), 0);
  }

  #[test]
  fn a_block_like_its_source_costs_nothing_more() {
    let src: Plane<u8> = plane(source);
    let rec: Plane<u8> = plane(reconstruction);
    let (src, rec) =
      (PlaneRegion::new(&src, ALL), PlaneRegion::new(&rec, ALL));
    let known = SourceEnergies::default();
    let distortion =
      |src: &PlaneRegion<'_, u8>, rec: &PlaneRegion<'_, u8>, s| {
        distortion(src, rec, 16, 16, 8, s, &known)
      };
    assert_eq!(distortion(&src, &src, 1.), 0);
    assert_eq!(distortion(&src, &rec, 0.), 0);
    // 1145 * 0.3 = 343.5, or just above it as the factor is rounded.
    assert!([343, 344].contains(&distortion(&src, &rec, 1.)));
    assert_eq!(distortion(&src, &rec, 2.), 687);
  }

  /// Blocks that share a place, at any position and in any order, have the
  /// energies they have on their own.
  #[test]
  fn known_energies_are_those_of_the_block() {
    const WIDE: usize = 200;
    let filled = |f: fn(usize, usize) -> usize| {
      let mut plane: Plane<u8> = Plane::new(WIDE, WIDE, 0, 0, 0, 0);
      let stride = plane.cfg.stride;
      for (at, sample) in plane.data_origin_mut().iter_mut().enumerate() {
        *sample = f(at % stride, at / stride) as u8;
      }
      plane
    };
    let (src, rec) = (filled(source), filled(reconstruction));
    let known = SourceEnergies::default();
    for _ in 0..2 {
      for (x, y) in [(0, 0), (64, 0), (0, 128), (4, 8), (68, 4), (2, 3)] {
        for (w, h) in [(32, 32), (8, 8), (4, 16), (16, 4)] {
          let rect = Rect { x, y, width: w, height: h };
          let (src, rec) =
            (PlaneRegion::new(&src, rect), PlaneRegion::new(&rec, rect));
          assert_eq!(
            energy_gap(&src, &rec, w, h, 8, &known),
            energy_gap(&src, &rec, w, h, 8, &SourceEnergies::default()),
            "{w}x{h} at {x}, {y}"
          );
        }
      }
    }
  }
}
