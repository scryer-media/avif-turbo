// SPDX-License-Identifier: BSD-3-Clause-Clear
//
// Derived from SVT-AV1-HDR at 22f52ae62
// (https://github.com/juliobbv-p/svt-av1-hdr):
//
// - `Source/Lib/Codec/rc_crf_cqp.c`: the chroma quantizers that
//   `svt_av1_rc_calc_qindex_crf_cqp` gives `TUNE_IQ`.
//   Copyright(c) 2026 Meta Platforms, Inc. and affiliates.
//
// The Rust form follows that of scryer-rav1e at 45c14b07,
// `src/sah_tune/mod.rs`.
// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// Changes made here:
// - Written in Rust, with only the rule of that tune, for a key frame with no
//   offset of its own.
// - Gives quantizer indices and not their distance from that of luma. They
//   are at least 1, as this encoder does not code without loss, and at most
//   63 from it.

//! How finely chroma is quantized beside luma.

use crate::av1::enc::api::color::{
  ChromaSampling, ColorDescription, ColorPrimaries, TransferCharacteristics,
};

/// The quantizer indices of one plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlaneIndices {
  pub dc: u8,
  pub ac: u8,
}

/// The quantizer indices of the two planes of chroma, for luma of
/// `base_q_idx`.
pub(crate) fn chroma_indices(
  base_q_idx: u8, chroma_sampling: ChromaSampling,
  color: Option<ColorDescription>,
) -> [PlaneIndices; 2] {
  let luma = i32::from(base_q_idx);
  let (mut dc, mut ac) = (luma, luma);
  if chroma_sampling == ChromaSampling::Cs420 {
    let finer = (luma / 2 - 14).clamp(0, 12);
    dc -= finer;
    ac -= finer;
  } else {
    dc -= (luma / 2).clamp(0, 4);
    ac += (luma / 2).clamp(0, 20);
  }

  // Wide ranges of brightness and colour show the steps of chroma more.
  let ramp = luma / 6 - 8;
  if let Some(color) = color {
    let mut finer = 0;
    if color.transfer_characteristics == TransferCharacteristics::SMPTE2084 {
      finer += ramp.clamp(0, 4);
    }
    match color.color_primaries {
      ColorPrimaries::SMPTE431 | ColorPrimaries::SMPTE432 => {
        finer += ramp.clamp(0, 4);
      }
      ColorPrimaries::BT2020 => finer += ramp.clamp(0, 8),
      _ => {}
    }
    dc -= finer;
    ac -= finer;
  }

  let index = |q: i32| {
    let from_luma = (q.clamp(0, 255) - luma).clamp(-63, 63);
    (luma + from_luma).max(1) as u8
  };
  let of_plane = |offset: i32| PlaneIndices {
    dc: index(dc + offset),
    ac: index(ac + offset),
  };
  let ramp = luma / 6;
  [of_plane(ramp.clamp(0, 4)), of_plane(-ramp.clamp(0, 8))]
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::av1::enc::api::color::MatrixCoefficients;

  /// The distance from luma of the DC and AC of U, and of those of V.
  fn offsets(
    q: u8, sampling: ChromaSampling, color: Option<ColorDescription>,
  ) -> [i32; 4] {
    let [u, v] = chroma_indices(q, sampling, color);
    [u.dc, u.ac, v.dc, v.ac].map(|index| i32::from(index) - i32::from(q))
  }

  #[test]
  fn offsets_grow_with_the_quantizer() {
    for (q, expected) in [
      (12, [2, 2, -2, -2]),
      (30, [3, 3, -6, -6]),
      (40, [-2, -2, -12, -12]),
      (100, [-8, -8, -20, -20]),
      (255, [-8, -8, -20, -20]),
    ] {
      assert_eq!(offsets(q, ChromaSampling::Cs420, None), expected, "q {q}");
    }
    for (q, expected) in [
      (12, [-2, 8, -6, 4]),
      (40, [0, 24, -10, 14]),
      (100, [0, 24, -12, 12]),
      (240, [0, 15, -12, 12]),
    ] {
      for sampling in [ChromaSampling::Cs422, ChromaSampling::Cs444] {
        assert_eq!(offsets(q, sampling, None), expected, "q {q}");
      }
    }
  }

  #[test]
  fn wide_colour_and_brightness_make_chroma_finer() {
    let color = |color_primaries, transfer_characteristics| {
      Some(ColorDescription {
        color_primaries,
        transfer_characteristics,
        matrix_coefficients: MatrixCoefficients::BT709,
      })
    };
    use ColorPrimaries::{BT2020, BT709, SMPTE432};
    use TransferCharacteristics::{SMPTE2084, SRGB};
    for (primaries, transfer, finer) in [
      (BT709, SRGB, 0),
      (SMPTE432, SRGB, 4),
      (BT709, SMPTE2084, 4),
      (BT2020, SRGB, 8),
      (BT2020, SMPTE2084, 12),
    ] {
      let plain = offsets(120, ChromaSampling::Cs444, None);
      let wide =
        offsets(120, ChromaSampling::Cs444, color(primaries, transfer));
      assert_eq!(wide, plain.map(|offset| offset - finer));
      let plain = offsets(48, ChromaSampling::Cs444, None);
      let wide =
        offsets(48, ChromaSampling::Cs444, color(primaries, transfer));
      assert_eq!(wide, plain);
    }
  }

  #[test]
  fn every_index_can_be_written() {
    for q in 1..=255 {
      for sampling in
        [ChromaSampling::Cs420, ChromaSampling::Cs422, ChromaSampling::Cs444]
      {
        for PlaneIndices { dc, ac } in chroma_indices(q, sampling, None) {
          assert!(dc >= 1 && ac >= 1);
          assert!(dc.abs_diff(q) <= 63 && ac.abs_diff(q) <= 63);
        }
      }
    }
  }
}
