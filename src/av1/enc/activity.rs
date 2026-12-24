// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use crate::av1::enc::rdo::DistortionScale;
use crate::av1::enc::tiling::*;
use crate::av1::enc::util::*;
use itertools::izip;

/// A [`DistortionScale`] that [`ssim_boost`] gives for two equal variances.
/// None of them needs more bits.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActivityScale(u16);

impl ActivityScale {
  fn new(variance: u32, bit_depth: usize) -> Self {
    let scale = ssim_boost(variance, variance, bit_depth).0;
    debug_assert!(scale <= u16::MAX.into());
    Self(scale as u16)
  }
}

impl Default for ActivityScale {
  /// The scale of 1.
  fn default() -> Self {
    Self(DistortionScale::default().0 as u16)
  }
}

impl From<ActivityScale> for DistortionScale {
  fn from(ActivityScale(scale): ActivityScale) -> Self {
    Self(scale.into())
  }
}

/// Fills in the activity scale of every 8x8 block of the luma plane, and
/// adds the blocks to `texture`.
pub fn fill_activity_scales<T: Pixel>(
  luma: &PlaneRegion<'_, T>, bit_depth: usize,
  activity_scales: &mut [ActivityScale], mut texture: Option<&mut TextureSum>,
) {
  // The plane is padded to a whole number of blocks.
  let w_in_imp_b = luma.rect().width >> 3;

  for (y, row) in activity_scales.chunks_exact_mut(w_in_imp_b).enumerate() {
    for (x, scale) in row.iter_mut().enumerate() {
      let block = luma.subregion(Area::Rect {
        x: (x << 3) as isize,
        y: (y << 3) as isize,
        width: 8,
        height: 8,
      });
      let variance = variance_8x8(&block);
      *scale = ActivityScale::new(variance, bit_depth);
      if let Some(sum) = &mut texture {
        sum.add(&block, variance, bit_depth);
      }
    }
  }
}

/// What the luma of a picture is made of, as shares of its 8x8 blocks.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Texture {
  /// Dark blocks of nothing but grain, as film gives. A brighter block, where
  /// the eye sees less of it, counts as a quarter.
  pub grain: f32,
  /// Blocks that vary a little, and slowly.
  pub smooth: f32,
}

/// The blocks that make a [`Texture`], in whole numbers, so that the order
/// they come in changes nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TextureSum {
  blocks: u32,
  /// In quarters of a block.
  grain: u32,
  smooth: u32,
}

impl TextureSum {
  /// Adds a block, whose `variance_8x8` is `variance`.
  fn add<T: Pixel>(
    &mut self, block: &PlaneRegion<'_, T>, variance: u32, bit_depth: usize,
  ) {
    self.blocks += 1;
    let shift = 2 * (bit_depth - 8);
    // In 64ths of a squared 8-bit step. One step is added to both, so that a
    // flat block has a ratio.
    let variance = (variance >> shift) + 64;
    let detail = (diagonal_detail(block) >> shift) + 64;
    let steps = |n: u32| n * 64;
    if (steps(2)..steps(64)).contains(&variance) && detail < steps(16) {
      self.smooth += 1;
    }
    // Noise has as much of its finest detail as of any other. With a shape
    // in the block, however faint, the variance is well above it.
    if detail >= steps(64) && variance < detail * 2 {
      let dark = mean_8x8(block) >> (bit_depth - 8) < 64;
      self.grain += if dark { 4 } else { 1 };
    }
  }

  /// The shares of the blocks added so far.
  pub fn shares(&self) -> Texture {
    let blocks = self.blocks.max(1) as f32;
    Texture {
      grain: self.grain as f32 / 4. / blocks,
      smooth: self.smooth as f32 / blocks,
    }
  }
}

/// The mean of an 8x8 block, rounded down.
fn mean_8x8<T: Pixel>(src: &PlaneRegion<'_, T>) -> u32 {
  let row = |y: usize| src[y][..8].iter().map(|&p| u32::cast_from(p));
  (0..8).flat_map(row).sum::<u32>() / 64
}

/// The energy of the finest diagonal detail of an 8x8 block. For noise it is
/// 64 times the variance, as `variance_8x8` is.
fn diagonal_detail<T: Pixel>(src: &PlaneRegion<'_, T>) -> u32 {
  let mut sum = 0;
  for y in (0..8).step_by(2) {
    let (above, below) = (&src[y][..8], &src[y + 1][..8]);
    let (above, below) = (above.as_chunks::<2>().0, below.as_chunks::<2>().0);
    for (a, b) in above.iter().zip(below) {
      let at = |p: T| i32::cast_from(p);
      let detail = at(a[0]) - at(a[1]) - at(b[0]) + at(b[1]);
      sum += (detail * detail) as u32;
    }
  }
  sum
}

// Adapted from the source variance calculation in `cdef_dist_wxh_8x8`.
#[inline(never)]
pub(crate) fn variance_8x8<T: Pixel>(src: &PlaneRegion<'_, T>) -> u32 {
  debug_assert!(src.plane_cfg.xdec == 0);
  debug_assert!(src.plane_cfg.ydec == 0);

  // Sum into columns to improve auto-vectorization
  let mut sum_s_cols: [u16; 8] = [0; 8];
  let mut sum_s2_cols: [u32; 8] = [0; 8];

  // Check upfront that 8 rows are available.
  let _row = &src[7];

  for j in 0..8 {
    let row = &src[j][0..8];
    for (sum_s, sum_s2, s) in izip!(&mut sum_s_cols, &mut sum_s2_cols, row) {
      // Don't convert directly to u32 to allow better vectorization
      let s: u16 = u16::cast_from(*s);
      *sum_s += s;

      // Convert to u32 to avoid overflows when multiplying
      let s: u32 = s as u32;
      *sum_s2 += s * s;
    }
  }

  // Sum together the sum of columns
  let sum_s = sum_s_cols.iter().copied().map(u64::from).sum::<u64>();
  let sum_s2 = sum_s2_cols.iter().copied().map(u64::from).sum::<u64>();

  // Use sums to calculate variance
  u32::try_from(sum_s2 - ((sum_s * sum_s + 32) >> 6)).unwrap_or(u32::MAX)
}

/// `rsqrt` result stored in fixed point w/ scaling such that:
///   `rsqrt = output.rsqrt_norm / (1 << output.shift)`
struct RsqrtOutput {
  norm: u16,
  shift: u8,
}

/// Fixed point `rsqrt` for `ssim_boost`
const fn ssim_boost_rsqrt(x: u64) -> RsqrtOutput {
  const INSHIFT: u8 = 16;
  const OUTSHIFT: u8 = 14;

  let k = (x.ilog2() >> 1) as i16;
  /*t is x in the range [0.25, 1) in QINSHIFT, or x*2^(-s).
  Shift by log2(x) - log2(0.25*(1 << INSHIFT)) to ensure 0.25 lower bound.*/
  let s: i16 = 2 * k - (INSHIFT as i16 - 2);
  let t: u16 = if s > 0 { x >> s } else { x << -s } as u16;

  /*We want to express od_rsqrt() in terms of od_rsqrt_norm(), which is
   defined as (2^OUTSHIFT)/sqrt(t*(2^-INSHIFT)) with t=x*(2^-s).
  This simplifies to 2^(OUTSHIFT+(INSHIFT/2)+(s/2))/sqrt(x), so the caller
   needs to shift right by OUTSHIFT + INSHIFT/2 + s/2.*/
  let rsqrt_shift: u8 = (OUTSHIFT as i16 + ((s + INSHIFT as i16) >> 1)) as u8;

  #[inline(always)]
  const fn mult16_16_q15(a: i32, b: i32) -> i32 {
    (a * b) >> 15
  }

  /* Reciprocal sqrt approximation where the input is in the range [0.25,1) in
  Q16 and the output is in the range (1.0, 2.0] in Q14). */

  /* Range of n is [-16384,32767] ([-0.5,1) in Q15). */
  let n: i32 = t as i32 - 32768;
  debug_assert!(n >= -16384);

  /* Get a rough guess for the root.
  The optimal minimax quadratic approximation (using relative error) is
   r = 1.437799046117536+n*(-0.823394375837328+n*0.4096419668459485).
  Coefficients here, and the final result r, are Q14. */
  let rsqrt: i32 = 23557 + mult16_16_q15(n, -13490 + mult16_16_q15(n, 6711));

  debug_assert!(16384 <= rsqrt && rsqrt < 32768);
  RsqrtOutput { norm: rsqrt as u16, shift: rsqrt_shift }
}

#[inline(always)]
pub fn ssim_boost(svar: u32, dvar: u32, bit_depth: usize) -> DistortionScale {
  DistortionScale(apply_ssim_boost(
    DistortionScale::default().0,
    svar,
    dvar,
    bit_depth,
  ))
}

/// Apply ssim boost to a given input
#[inline(always)]
pub const fn apply_ssim_boost(
  input: u32, svar: u32, dvar: u32, bit_depth: usize,
) -> u32 {
  let coeff_shift = bit_depth - 8;

  // Scale dvar and svar to lbd range to prevent overflows.
  let svar = (svar >> (2 * coeff_shift)) as u64;
  let dvar = (dvar >> (2 * coeff_shift)) as u64;

  // The constants are such that when source and destination variance are equal,
  // ssim_boost ~= (x/2)^(-1/3) where x = variance / scale and the scale is
  // (maximum variance / sample range) << (bit depth - 8).
  // C2 is the variance floor, equivalent to a flat block of mean valued samples
  // with a single maximum value sample.
  const C1: u64 = 3355;
  const C2: u64 = 16128;
  const C3: u64 = 12338;
  const RATIO_SHIFT: u8 = 14;
  const RATIO: u64 = (((C1 << (RATIO_SHIFT + 1)) / C3) + 1) >> 1;

  //          C1        (svar + dvar + C2)
  // input * ---- * --------------------------
  //          C3     sqrt(C1^2 + svar * dvar)
  let rsqrt = ssim_boost_rsqrt((C1 * C1) + svar * dvar);
  ((input as u64
    * (((RATIO * (svar + dvar + C2)) * rsqrt.norm as u64) >> RATIO_SHIFT))
    >> rsqrt.shift) as u32
}

#[cfg(test)]
mod ssim_boost_tests {
  use super::*;
  use interpolate_name::interpolate_test;
  use rand::Rng;

  /// Every variance of an 8x8 block has a scale that [`ActivityScale`] holds.
  #[test]
  fn activity_scales_are_whole() {
    for (bit_depth, step) in [(8, 1), (10, 7), (12, 61)] {
      let most = ((1 << bit_depth) - 1) * ((1 << bit_depth) - 1) * 64 / 4;
      for variance in (0..=most).step_by(step) {
        let scale =
          DistortionScale::from(ActivityScale::new(variance, bit_depth));
        assert_eq!(scale.0, ssim_boost(variance, variance, bit_depth).0);
      }
    }
  }

  /// Test to make sure extreme values of `ssim_boost` don't overflow.
  #[test]
  fn overflow_test() {
    // Test variance for 8x8 region with a bit depth of 12
    let max_pix_diff = (1 << 12) - 1;
    let max_pix_sse = max_pix_diff * max_pix_diff;
    let max_variance = max_pix_diff * 8 * 8 / 4;
    apply_ssim_boost(max_pix_sse * 8 * 8, max_variance, max_variance, 12);
  }

  /// Floating point reference version of `ssim_boost`
  fn reference_ssim_boost(svar: u32, dvar: u32, bit_depth: usize) -> f64 {
    let coeff_shift = bit_depth - 8;
    let var_scale = 1f64 / (1 << (2 * coeff_shift)) as f64;
    let svar = svar as f64 * var_scale;
    let dvar = dvar as f64 * var_scale;
    // These constants are from ssim boost and need to be updated if the
    //  constants in ssim boost change.
    const C1: f64 = 3355f64;
    const C2: f64 = 16128f64;
    const C3: f64 = 12338f64;
    const RATIO: f64 = C1 / C3;

    RATIO * (svar + dvar + C2) / f64::sqrt(C1.mul_add(C1, svar * dvar))
  }

  /// Test that `ssim_boost` has sufficient accuracy.
  #[test]
  fn accuracy_test() {
    let mut rng = rand::rng();

    let mut max_relative_error = 0f64;
    let bd = 12;

    // Test different log scale ranges for the variance.
    // Each scale is tested multiple times with randomized variances.
    for scale in 0..(bd + 3 * 2 - 2) {
      for _ in 0..40 {
        let svar = rng.random_range(0..(1 << scale));
        let dvar = rng.random_range(0..(1 << scale));

        let float = reference_ssim_boost(svar, dvar, 12);
        let fixed =
          apply_ssim_boost(1 << 23, svar, dvar, 12) as f64 / (1 << 23) as f64;

        // Compare the two versions
        max_relative_error =
          max_relative_error.max(f64::abs(1f64 - fixed / float));
      }
    }

    assert!(
      max_relative_error < 0.05,
      "SSIM boost error too high. Measured max relative error: {}.",
      max_relative_error
    );
  }

  #[interpolate_test(8, 8)]
  #[interpolate_test(10, 10)]
  #[interpolate_test(12, 12)]
  fn reciprocal_cube_root_test(bd: usize) {
    let mut max_relative_error = 0f64;

    let scale = ((1 << bd) - 1) << (6 - 2 + bd - 8);
    for svar in scale..(scale << 2) {
      let float = ((scale << 1) as f64 / svar as f64).cbrt();
      let fixed =
        apply_ssim_boost(1 << 23, svar, svar, bd) as f64 / (1 << 23) as f64;

      // Compare the two versions
      max_relative_error =
        max_relative_error.max(f64::abs(1f64 - fixed / float));
    }

    assert!(
      max_relative_error < 0.0273,
      "SSIM boost error too high. Measured max relative error: {}.",
      max_relative_error
    );
  }
}

#[cfg(test)]
mod texture_tests {
  use super::*;
  use crate::av1::enc::frame::{AsRegion, Plane};

  /// A plane of `size` by `size` samples.
  fn plane<T: Pixel>(
    size: usize, f: impl Fn(usize, usize) -> u16,
  ) -> Plane<T> {
    let mut plane = Plane::new(size, size, 0, 0, 0, 0);
    let stride = plane.cfg.stride;
    for (y, row) in plane.data_origin_mut().chunks_mut(stride).enumerate() {
      for (x, p) in row[..size].iter_mut().enumerate() {
        *p = T::cast_from(f(x, y));
      }
    }
    plane
  }

  fn measure<T: Pixel>(plane: &Plane<T>, bit_depth: usize) -> TextureSum {
    let mut sum = TextureSum::default();
    let blocks = plane.cfg.width * plane.cfg.height / 64;
    let mut scales = vec![ActivityScale::default(); blocks];
    let region = plane.as_region();
    fill_activity_scales(&region, bit_depth, &mut scales, Some(&mut sum));
    sum
  }

  /// Noise without a pattern, from 0 to 255.
  fn noise(x: usize, y: usize) -> u16 {
    let n = (x * 7919 + y * 104_729 + 1) as u32;
    (n.wrapping_mul(2_654_435_761) >> 13 & 255) as u16
  }

  #[test]
  fn texture_tells_grain_from_slopes_and_edges() {
    let grain = |x, y| 20 + noise(x, y) / 4;
    let grained_edges = |x, y| 100 * (x / 4 % 2) as u16 + noise(x, y) / 8;
    let cases = [
      (measure(&plane::<u8>(64, |_, _| 90), 8), 0., 0.),
      (measure(&plane::<u8>(64, |x, _| 60 + x as u16), 8), 0., 1.),
      (measure(&plane::<u8>(64, |x, _| 200 * (x / 4 % 2) as u16), 8), 0., 0.),
      (measure(&plane::<u8>(64, grain), 8), 1., 0.),
      (measure(&plane::<u8>(64, |x, y| 80 + grain(x, y)), 8), 0.25, 0.),
      (measure(&plane::<u8>(64, grained_edges), 8), 0., 0.),
      (measure(&plane::<u16>(64, |x, y| grain(x, y) * 4), 10), 1., 0.),
    ];
    for (i, (sum, grain, smooth)) in cases.into_iter().enumerate() {
      let texture = sum.shares();
      assert!((texture.grain - grain).abs() < 0.05, "{i}: {texture:?}");
      assert!((texture.smooth - smooth).abs() < 0.02, "{i}: {texture:?}");
    }
  }
}
