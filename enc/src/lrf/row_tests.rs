// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! The row kernels of the self-guided filter against the portable ones.

use super::*;
use crate::cpu_features::CpuFeatureLevel;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Width of the widest row, and of the planes.
const WIDTH: usize = 48;
/// Three rows of boxes of radius 2, and one more line of the image.
const ROWS: usize = 8;
const IMAGE_STRIDE: usize = WIDTH + 8;

/// Integral images of the samples and of their squares.
fn integral_images(samples: &[u16]) -> (Vec<u32>, Vec<u32>) {
  let mut sums = vec![0u32; IMAGE_STRIDE * (ROWS + 1)];
  let mut squares = sums.clone();
  for y in 0..ROWS {
    for x in 0..IMAGE_STRIDE - 1 {
      let v = u32::from(samples[y * IMAGE_STRIDE + x]);
      let at = (y + 1) * IMAGE_STRIDE + x + 1;
      for (image, v) in [(&mut sums, v), (&mut squares, v * v)] {
        image[at] = v
          .wrapping_add(image[at - 1])
          .wrapping_add(image[at - IMAGE_STRIDE])
          .wrapping_sub(image[at - IMAGE_STRIDE - 1]);
      }
    }
  }
  // An offset that cancels out, but takes the corners past 32 bits.
  for v in sums.iter_mut().chain(&mut squares) {
    *v = v.wrapping_sub(1 << 12);
  }
  (sums, squares)
}

/// Every output of the row kernels for one set of rows at one level.
fn rows<T: Pixel, const BD: usize>(
  images: &(Vec<u32>, Vec<u32>), plane: &Plane<T>, set: usize, w: usize,
  cpu: CpuFeatureLevel,
) -> Vec<Vec<u32>> {
  let (sums, squares) = images;
  let new = || vec![0u32; WIDTH + 3];
  let mut a1 = [new(), new(), new()];
  let mut b1 = a1.clone();
  let (mut a2, mut b2) = (a1.clone(), a1.clone());
  let [s2, s1] = SGRPROJ_PARAMS_S[set];
  for y in 0..3 {
    let (a, b) = (&mut a1[y], &mut b1[y]);
    sgrproj_box_ab_r1::<BD>(a, b, sums, squares, IMAGE_STRIDE, y, w, s1, cpu);
    let (a, b) = (&mut a2[y], &mut b2[y]);
    sgrproj_box_ab_r2::<BD>(a, b, sums, squares, IMAGE_STRIDE, y, w, s2, cpu);
  }

  let slice = plane.slice(PlaneOffset { x: 0, y: 0 });
  let (mut r0, mut r1) = (new(), new());
  let (mut r2, mut r2_next) = (new(), new());
  sgrproj_box_f_r0(&mut r0, 1, w, &slice, cpu);
  sgrproj_box_f_r1(
    &[&a1[0], &a1[1], &a1[2]],
    &[&b1[0], &b1[1], &b1[2]],
    &mut r1,
    1,
    w,
    &slice,
    cpu,
  );
  sgrproj_box_f_r2(
    &[&a2[0], &a2[2]],
    &[&b2[0], &b2[2]],
    &mut r2,
    &mut r2_next,
    1,
    w,
    &slice,
    cpu,
  );
  let mut out = vec![r0, r1, r2, r2_next];
  out.extend(a1.into_iter().chain(b1).chain(a2).chain(b2));
  // Past the row, a kernel may leave what it likes.
  for row in &mut out[..4] {
    row.truncate(w);
  }
  for row in &mut out[4..] {
    row.truncate(w + 2);
  }
  out
}

/// Every level this machine runs, for every parameter set, over rows of
/// every width.
fn compare<T: Pixel, const BD: usize>() {
  let levels =
    &CpuFeatureLevel::all()[1..=CpuFeatureLevel::default().as_index()];
  let max = (1u16 << BD) - 1;
  let mut rng = ChaCha8Rng::seed_from_u64(BD as u64);
  for set in 0..SGRPROJ_PARAMS_S.len() {
    for w in 1..=WIDTH {
      for kind in 0..4 {
        let base = rng.random_range(0..=max);
        let samples: Vec<u16> = (0..IMAGE_STRIDE * ROWS)
          .map(|_| match kind {
            0 => rng.random_range(0..=max),
            1 => [0, max][rng.random_range(0..2)],
            2 => max,
            _ => (base + rng.random_range(0..=max >> 5)).min(max),
          })
          .collect();
        let images = integral_images(&samples);
        let samples: Vec<T> =
          samples.iter().map(|&v| T::cast_from(v)).collect();
        let plane = Plane::from_slice(&samples, IMAGE_STRIDE);
        let run = |cpu| rows::<T, BD>(&images, &plane, set, w, cpu);
        let want = run(CpuFeatureLevel::RUST);
        for &cpu in levels {
          assert_eq!(run(cpu), want, "{cpu:?} {BD} bits, set {set}, {w} wide");
        }
      }
    }
  }
}

#[test]
fn sgr_row_kernels_are_the_portable_ones() {
  compare::<u8, 8>();
  compare::<u16, 8>();
  compare::<u16, 10>();
  compare::<u16, 12>();
}
