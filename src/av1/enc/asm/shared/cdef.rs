// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! The 8-bit CDEF filters against the portable one.

use crate::av1::enc::cdef::cdef_filter_block;
use crate::av1::enc::cpu_features::CpuFeatureLevel;
use crate::av1::enc::frame::{AsRegion, Plane};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

const STRIDE: usize = 32;
const ROWS: usize = 16;
/// Upper left of the block, with room for two samples on every side.
const AT: usize = 4 * STRIDE + 8;

/// Samples around one value, so that the filter has something to smooth, or
/// anything at all, or the two extremes.
fn samples(rng: &mut ChaCha8Rng) -> Vec<u8> {
  let kind = rng.random_range(0..4);
  let base = rng.random_range(0..=255);
  let mut sample = || match kind {
    0 => rng.random(),
    1 => [0, 255][rng.random_range(0..2)],
    _ => (base + rng.random_range(-20..=20i32)).clamp(0, 255) as u8,
  };
  (0..STRIDE * ROWS).map(|_| sample()).collect()
}

/// Every level this machine runs, for each block size, each combination of
/// edges, and every direction, strength and damping the encoder can pass.
#[test]
fn cdef_filter_kernels_are_the_portable_one() {
  let levels =
    &CpuFeatureLevel::all()[1..=CpuFeatureLevel::default().as_index()];
  let mut rng = ChaCha8Rng::seed_from_u64(8);
  let mut changed = 0;
  for (xdec, ydec) in [(0, 0), (1, 0), (1, 1)] {
    let (w, h) = (8 >> xdec, 8 >> ydec);
    for edges in 0..16u8 {
      for dir in 0..8 {
        for pri in 0..16 {
          for sec in [0, 1, 2, 4] {
            for damping in 2..=6 {
              let src = samples(&mut rng);
              let filtered = |cpu| {
                let mut dst = Plane::from_slice(&vec![0xa5u8; w * h], w);
                // SAFETY: `src` holds two samples on every side of the
                // block, and `dst` holds the block.
                unsafe {
                  cdef_filter_block(
                    &mut dst.as_region_mut(),
                    src[AT..].as_ptr(),
                    STRIDE as isize,
                    pri,
                    sec,
                    dir,
                    damping,
                    8,
                    xdec,
                    ydec,
                    edges,
                    cpu,
                  );
                }
                dst.data_origin().to_vec()
              };
              let want = filtered(CpuFeatureLevel::RUST);
              changed += usize::from(want[..w] != src[AT..AT + w]);
              for &cpu in levels {
                assert_eq!(
                  filtered(cpu),
                  want,
                  "{cpu:?} {w}x{h} edges {edges:#06b} dir {dir} pri {pri} \
                   sec {sec} damping {damping}"
                );
              }
            }
          }
        }
      }
    }
  }
  assert!(changed > 40000, "only {changed} blocks were filtered");
}
