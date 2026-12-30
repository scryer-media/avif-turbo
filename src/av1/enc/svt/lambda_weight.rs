// SPDX-License-Identifier: BSD-3-Clause-Clear
//
// Derived from SVT-AV1-HDR at 22f52ae62
// (https://github.com/juliobbv-p/svt-av1-hdr):
//
// - `Source/Lib/Codec/enc_mode_config.c`: the `lambda_weight` of `TUNE_IQ`.
//   The file has no copyright line of its own; the project's licence applies.
// - `Source/Lib/Codec/md_process.c`: how `av1_lambda_assign_md` applies it.
//   Copyright(c) 2019 Intel Corporation
//
// Changes made here:
// - Written in Rust, as a factor in floating point.

//! How much more rate counts in a still picture.

/// The factor of lambda at a quantizer index of the frame.
pub(crate) fn lambda_weight(base_q_idx: u8) -> f64 {
  let qp = ((i32::from(base_q_idx) + 2) >> 2).min(63);
  let more = (qp * 4).min((63 - qp) * 3).clamp(0, 72);
  f64::from(128 + more) / 128.
}

#[cfg(test)]
mod test {
  use super::lambda_weight;

  #[test]
  fn rate_counts_most_at_middle_quantizers() {
    for (index, weight) in
      [(1, 128), (20, 148), (72, 200), (156, 200), (200, 167), (255, 128)]
    {
      assert_eq!(lambda_weight(index) * 128., f64::from(weight), "{index}");
    }
  }
}
