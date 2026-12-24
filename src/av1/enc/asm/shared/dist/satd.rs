// Copyright (c) 2026, The rav1e contributors. All rights reserved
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
  use crate::av1::enc::config::CpuFeatureLevel;
  use crate::av1::enc::dist::*;
  use crate::av1::enc::frame::*;
  use crate::av1::enc::partition::BlockSize;
  use crate::av1::enc::tiling::Area;
  use crate::av1::enc::util::Pixel;

  /// Every block size at every level this machine runs, against plain Rust.
  fn satd_matches<T: Pixel>(bd: usize) {
    for gen_planes in
      [random_planes::<T>, random_extreme_planes::<T>, max_diff_planes::<T>]
    {
      let (input_plane, rec_plane) = gen_planes(bd);
      for w in [4, 8, 16, 32, 64, 128] {
        for h in [4, 8, 16, 32, 64, 128] {
          if BlockSize::from_width_and_height_opt(w, h).is_err() {
            continue;
          }
          // Start at block width to test alignment.
          let area = Area::StartingAt { x: w as isize, y: 40 };
          let input = input_plane.region(area);
          let rec = rec_plane.region(area);
          let want =
            rust::get_satd(&input, &rec, w, h, bd, CpuFeatureLevel::RUST);
          for &cpu in
            &CpuFeatureLevel::all()[1..=CpuFeatureLevel::default().as_index()]
          {
            assert_eq!(
              get_satd(&input, &rec, w, h, bd, cpu),
              want,
              "{cpu:?} {w}x{h} {bd} bits"
            );
          }
        }
      }
    }
  }

  #[test]
  fn satd_kernels_match_scalar() {
    satd_matches::<u8>(8);
    satd_matches::<u16>(8);
    satd_matches::<u16>(10);
    satd_matches::<u16>(12);
  }
}
