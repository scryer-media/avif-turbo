// Copyright (c) 2020-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

pub mod cdef_dist;
pub mod satd;
pub mod sse;

/// Planes for the tests of the distortion kernels, the two of different
/// strides.
#[cfg(test)]
pub mod planes {
  use crate::av1::enc::frame::*;
  use crate::av1::enc::util::Pixel;
  use rand::{Rng, SeedableRng};
  use rand_chacha::ChaChaRng;

  fn planes<T: Pixel>(
    mut input: impl FnMut() -> u16, mut rec: impl FnMut() -> u16,
  ) -> (Plane<T>, Plane<T>) {
    let mut input_plane = Plane::new(640, 480, 0, 0, 128 + 8, 128 + 8);
    let mut rec_plane = Plane::new(640, 480, 0, 0, 2 * 128 + 8, 2 * 128 + 8);
    for row in input_plane.as_region_mut().rows_iter_mut() {
      row.fill_with(|| T::cast_from(input()));
    }
    for row in rec_plane.as_region_mut().rows_iter_mut() {
      row.fill_with(|| T::cast_from(rec()));
    }
    (input_plane, rec_plane)
  }

  pub fn random_planes<T: Pixel>(bd: usize) -> (Plane<T>, Plane<T>) {
    let mut a = ChaChaRng::seed_from_u64(bd as u64);
    let mut b = ChaChaRng::seed_from_u64(100 + bd as u64);
    planes(|| a.random_range(0..1 << bd), || b.random_range(0..1 << bd))
  }

  /// Every sample is black or white.
  pub fn random_extreme_planes<T: Pixel>(bd: usize) -> (Plane<T>, Plane<T>) {
    let max = (1 << bd) - 1;
    let mut a = ChaChaRng::seed_from_u64(200 + bd as u64);
    let mut b = ChaChaRng::seed_from_u64(300 + bd as u64);
    planes(
      || if a.random() { max } else { 0 },
      || if b.random() { max } else { 0 },
    )
  }

  /// Create planes with the max values for pixels.
  pub fn max_planes<T: Pixel>(bd: usize) -> (Plane<T>, Plane<T>) {
    planes(|| (1 << bd) - 1, || (1 << bd) - 1)
  }

  /// Create planes with the max difference between the two values.
  pub fn max_diff_planes<T: Pixel>(bd: usize) -> (Plane<T>, Plane<T>) {
    planes(|| 0, || (1 << bd) - 1)
  }
}
