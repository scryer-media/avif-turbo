// Copyright (c) 2022-2023, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

#[cfg(test)]
pub mod test {
  use crate::av1::enc::asm::shared::dist::planes::*;
  use crate::av1::enc::cpu_features::CpuFeatureLevel;
  use crate::av1::enc::dist::*;
  use crate::av1::enc::frame::*;
  use crate::av1::enc::tiling::Area;
  use crate::av1::enc::util::Pixel;

  #[test]
  fn cdef_dist_simd_random() {
    cdef_diff_tester(8, random_planes::<u8>);
  }

  #[test]
  fn cdef_dist_simd_random_hbd() {
    cdef_diff_tester(10, random_planes::<u16>);
    cdef_diff_tester(12, random_planes::<u16>);
  }

  #[test]
  fn cdef_dist_simd_large() {
    cdef_diff_tester(8, max_planes::<u8>);
  }

  #[test]
  fn cdef_dist_simd_large_hbd() {
    cdef_diff_tester(10, max_planes::<u16>);
    cdef_diff_tester(12, max_planes::<u16>);
  }

  #[test]
  fn cdef_dist_simd_large_diff() {
    cdef_diff_tester(8, max_diff_planes::<u8>);
  }

  #[test]
  fn cdef_dist_simd_large_diff_hbd() {
    cdef_diff_tester(10, max_diff_planes::<u16>);
    cdef_diff_tester(12, max_diff_planes::<u16>);
  }

  fn cdef_diff_tester<T: Pixel>(
    bd: usize, gen_planes: fn(bd: usize) -> (Plane<T>, Plane<T>),
  ) {
    let (src_plane, dst_plane) = gen_planes(bd);

    for w in 1..=8 {
      for h in 1..=8 {
        // Test alignment by choosing starting location based on width.
        let area = Area::StartingAt { x: if w <= 4 { 4 } else { 8 }, y: 40 };

        let src_region = src_plane.region(area);
        let dst_region = dst_plane.region(area);

        let rust = rust::cdef_dist_kernel(
          &src_region,
          &dst_region,
          w,
          h,
          bd,
          CpuFeatureLevel::default(),
        );

        for &cpu in
          &CpuFeatureLevel::all()[1..=CpuFeatureLevel::default().as_index()]
        {
          let simd = cdef_dist_kernel(&src_region, &dst_region, w, h, bd, cpu);
          assert_eq!(simd, rust, "CDEF Distortion {w}x{h} {cpu:?} {bd} bits");
        }
      }
    }
  }
}
