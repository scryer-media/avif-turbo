// Copyright (c) 2018-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use crate::av1::enc::api::color::ChromaSampling;
use crate::av1::enc::quantize::{ac_q, dc_q, select_ac_qi, select_dc_qi};
use crate::av1::enc::svt::chroma_offsets::PlaneIndices;
use crate::av1::enc::util::{bexp64, blog64, q57};

// The scale of AV1 quantizer tables (relative to the pixel domain), i.e., Q3.
pub(crate) const QSCALE: i32 = 3;

// The offset applied to the base-2 logarithm of the "linear" quantizer (the
//  actual factor by which coefficients are divided) of a key frame, in Q57.
// The ratio 33_810_170.0 / 86_043_287.0 was derived by approximating the median
// of a change of 15 quantizer steps in the quantizer tables.
const KEY_FRAME_DQP_Q57: i64 =
  (-(33_810_170.0 / 86_043_287.0) * (1i64 << 57) as f64) as i64;

// TODO: Separate qi values for each color plane.
pub struct QuantizerParameters {
  // The full-precision log quantizer upon which our quantizer indices are
  //  based.
  pub log_target_q: i64,
  pub dc_qi: [u8; 3],
  pub ac_qi: [u8; 3],
  pub lambda: f64,
  pub dist_scale: [f64; 3],
}

const Q57_SQUARE_EXP_SCALE: f64 =
  (2.0 * ::std::f64::consts::LN_2) / ((1i64 << 57) as f64);

// Daala style log-offset for chroma quantizers
// TODO: Optimal offsets for more configurations than just BT.709
fn chroma_offset(
  log_target_q: i64, chroma_sampling: ChromaSampling,
) -> (i64, i64) {
  let x = log_target_q.max(0);
  // Gradient optimized for CIEDE2000+PSNR on subset3
  let y = match chroma_sampling {
    ChromaSampling::Cs400 => 0,
    ChromaSampling::Cs420 => (x >> 2) + (x >> 6), // 0.266
    ChromaSampling::Cs422 => (x >> 3) + (x >> 4) - (x >> 7), // 0.180
    ChromaSampling::Cs444 => (x >> 4) + (x >> 5) + (x >> 8), // 0.098
  };
  // blog64(7) - blog64(4); blog64(5) - blog64(4)
  (0x19D_5D9F_D501_0B37 - y, 0xA4_D3C2_5E68_DC58 - y)
}

impl QuantizerParameters {
  /// Picks the quantizers of a key frame from its base quantizer index.
  pub fn new(
    base_qi: u8, bit_depth: usize, chroma_sampling: ChromaSampling,
    log_isqrt_mean_scale: i64, shared_dc: bool,
  ) -> QuantizerParameters {
    Self::new_from_log_q(
      Self::log_target_q(base_qi, bit_depth),
      bit_depth,
      chroma_sampling,
      log_isqrt_mean_scale,
      shared_dc,
    )
  }

  /// Gives the planes of chroma these quantizers. Their distortion counts by
  /// the step of their AC, as it does with the quantizers of `new`.
  pub(crate) fn set_chroma(
    &mut self, planes: [PlaneIndices; 2], bit_depth: usize,
  ) {
    let step = |index| f64::from(ac_q(index, 0, bit_depth).get());
    for (p, PlaneIndices { dc, ac }) in (1..).zip(planes) {
      self.dc_qi[p] = dc;
      self.ac_qi[p] = ac;
      self.dist_scale[p] = (step(self.ac_qi[0]) / step(ac)).powi(2);
    }
  }

  /// Gives every plane there is the index of the AC of luma, and has their
  /// errors count alike.
  // libaom at ff56526e: av1_set_quantizer, without a delta for any plane
  pub(crate) fn share_index(&mut self) {
    let index = self.ac_qi[0];
    for p in 0..3 {
      // A plane that is not there has zero.
      if self.ac_qi[p] != 0 {
        self.dc_qi[p] = index;
        self.ac_qi[p] = index;
      }
    }
    self.dist_scale = [1.; 3];
  }

  // Computes the log quantizer of a key frame directly from the base
  // quantizer index.
  fn log_target_q(base_qi: u8, bit_depth: usize) -> i64 {
    // TODO: Rename "quantizer" something that indicates it is a quantizer
    //  index, and move it somewhere more sensible (or choose a better way to
    //  parameterize a "quality" configuration parameter).

    // We use the AC quantizer as the source quantizer since its quantizer
    //  tables have unique entries, while the DC tables do not.
    let ac_quantizer = ac_q(base_qi, 0, bit_depth).get() as i64;
    // Pick the nearest DC entry since an exact match may be unavailable.
    let dc_qi = select_dc_qi(ac_quantizer, bit_depth);
    let dc_quantizer = dc_q(dc_qi, 0, bit_depth).get() as i64;
    // Get the log quantizers as Q57.
    let log_ac_q = blog64(ac_quantizer) - q57(QSCALE + bit_depth as i32 - 8);
    let log_dc_q = blog64(dc_quantizer) - q57(QSCALE + bit_depth as i32 - 8);
    // Target the midpoint of the chosen entries.
    let log_base_q = (log_ac_q + log_dc_q + 1) >> 1;
    // Adjust the quantizer for the frame type, result is Q57:
    (((log_base_q + (1i64 << 11)) >> 12) << 12) + KEY_FRAME_DQP_Q57
  }

  fn new_from_log_q(
    log_target_q: i64, bit_depth: usize, chroma_sampling: ChromaSampling,
    log_isqrt_mean_scale: i64, shared_dc: bool,
  ) -> QuantizerParameters {
    let scale = log_isqrt_mean_scale + q57(QSCALE + bit_depth as i32 - 8);

    let log_q_y = log_target_q;

    let quantizer = bexp64(log_q_y + scale);
    let (offset_u, offset_v) =
      chroma_offset(log_q_y + log_isqrt_mean_scale, chroma_sampling);
    let mono = chroma_sampling == ChromaSampling::Cs400;
    let log_q_u = log_q_y + offset_u;
    let log_q_v = log_q_y + offset_v;
    let quantizer_u = bexp64(log_q_u + scale);
    let quantizer_v = bexp64(log_q_v + scale);
    // libaom gives the DC of chroma no offset at 4:4:4 when it tunes for image
    // quality.
    let shared_dc = shared_dc && chroma_sampling == ChromaSampling::Cs444;
    let [dc_u, dc_v] =
      if shared_dc { [quantizer; 2] } else { [quantizer_u, quantizer_v] };
    let lambda = (::std::f64::consts::LN_2 / 6.0)
      * (((log_target_q + log_isqrt_mean_scale) as f64)
        * Q57_SQUARE_EXP_SCALE)
        .exp();

    let scale = |q| bexp64((log_target_q - q) * 2 + q57(16)) as f64 / 65536.;
    let dist_scale = [scale(log_q_y), scale(log_q_u), scale(log_q_v)];

    let base_q_idx = select_ac_qi(quantizer, bit_depth).max(1);

    // delta_q only gets 6 bits + a sign bit, so it can differ by 63 at most.
    let min_qi = base_q_idx.saturating_sub(63).max(1);
    let max_qi = base_q_idx.saturating_add(63);
    let clamp_qi = |qi: u8| qi.clamp(min_qi, max_qi);

    QuantizerParameters {
      log_target_q,
      // TODO: Allow lossless mode; i.e. qi == 0.
      dc_qi: [
        clamp_qi(select_dc_qi(quantizer, bit_depth)),
        if mono { 0 } else { clamp_qi(select_dc_qi(dc_u, bit_depth)) },
        if mono { 0 } else { clamp_qi(select_dc_qi(dc_v, bit_depth)) },
      ],
      ac_qi: [
        base_q_idx,
        if mono { 0 } else { clamp_qi(select_ac_qi(quantizer_u, bit_depth)) },
        if mono { 0 } else { clamp_qi(select_ac_qi(quantizer_v, bit_depth)) },
      ],
      lambda,
      dist_scale,
    }
  }
}

#[cfg(test)]
mod test {
  use super::*;

  #[test]
  fn chroma_counts_by_its_own_step() {
    for depth in [8, 10, 12] {
      let sampling = ChromaSampling::Cs444;
      let mut qps = QuantizerParameters::new(100, depth, sampling, 0, true);
      let luma = (qps.dc_qi[0], qps.ac_qi[0], qps.dist_scale[0]);
      let ac = qps.ac_qi[0];
      let planes =
        [PlaneIndices { dc: 90, ac }, PlaneIndices { dc: 80, ac: ac + 20 }];
      qps.set_chroma(planes, depth);
      assert_eq!((qps.dc_qi[0], qps.ac_qi[0], qps.dist_scale[0]), luma);
      assert_eq!(qps.dc_qi[1..], [90, 80]);
      assert_eq!(qps.ac_qi[1..], [ac, ac + 20]);
      assert_eq!(qps.dist_scale[1], 1.);
      assert!(qps.dist_scale[2] < 1.);
    }
  }

  #[test]
  fn planes_can_share_an_index() {
    for (sampling, chroma) in [
      (ChromaSampling::Cs420, true),
      (ChromaSampling::Cs444, true),
      (ChromaSampling::Cs400, false),
    ] {
      let mut qps = QuantizerParameters::new(100, 10, sampling, 0, false);
      let ac = qps.ac_qi[0];
      qps.share_index();
      let other = if chroma { ac } else { 0 };
      assert_eq!(qps.dc_qi, [ac, other, other]);
      assert_eq!(qps.ac_qi, [ac, other, other]);
      assert_eq!(qps.dist_scale, [1.; 3]);
    }
  }
}
