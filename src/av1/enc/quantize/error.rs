// Copyright (c) 2026, The avif-turbo contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! The error quantization leaves in the coefficients.

use crate::av1::enc::cpu_features::CpuFeatureLevel;
use crate::av1::enc::util::{CastFromPrimitive, Coefficient};

const LANES: usize = 8;

/// The squared error of the coefficients. Each error counts less by as much
/// as the matrix makes its step coarser. Coefficients after the last whole
/// eight are left out.
///
/// libaom: av1_block_error_qm, with the reciprocal of the matrix of the
/// decoder for that of the encoder.
pub(crate) fn coeff_error<C: Coefficient>(
  coeffs: &[C], rcoeffs: Option<&[C]>, matrix: Option<&[u8]>,
  cpu: CpuFeatureLevel,
) -> f32 {
  // Every form adds the same lanes in the same order, so all give one result.
  cfg_if::cfg_if! {
    if #[cfg(nasm_x86_64)] {
      if cpu >= super::QUANTIZE_AC_LEVEL {
        return super::coeff_error_lanes(coeffs, rcoeffs, matrix, cpu)
          .iter()
          .sum();
      }
    } else {
      let _ = cpu;
    }
  }
  lanes(coeffs, rcoeffs, matrix).iter().sum()
}

/// The sums of the squared errors of every eighth coefficient.
fn lanes<C: Coefficient>(
  coeffs: &[C], rcoeffs: Option<&[C]>, matrix: Option<&[u8]>,
) -> [f32; LANES] {
  let mut sums = [0f32; LANES];
  let mut add = |errors: [f32; LANES]| {
    for (sum, e) in sums.iter_mut().zip(errors) {
      *sum += e * e;
    }
  };
  let c = coeffs.as_chunks::<LANES>().0;
  let zero = [C::cast_from(0); LANES];
  let r = rcoeffs.map(|r| &r.as_chunks::<LANES>().0[..c.len()]);
  let error = |i: usize| -> [f32; LANES] {
    let r = r.map_or(&zero, |r| &r[i]);
    std::array::from_fn(|k| {
      (i32::cast_from(c[i][k]) - i32::cast_from(r[k])) as f32
    })
  };
  if let Some(m) = matrix {
    for (i, m) in m.as_chunks::<LANES>().0[..c.len()].iter().enumerate() {
      let e = error(i);
      add(std::array::from_fn(|k| e[k] * 32. / f32::from(m[k])));
    }
  } else {
    for i in 0..c.len() {
      add(error(i));
    }
  }
  sums
}

#[cfg(test)]
mod tests {
  use super::*;

  fn compare<C: Coefficient>(range: i32) {
    let mut state = 1u32;
    let mut next = || {
      state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
      (state >> 8) as i32
    };
    for len in [16, 32, 64, 128, 256, 512, 1024] {
      let mut values = |range: i32| -> Vec<C> {
        (0..len).map(|_| C::cast_from(next() % (2 * range) - range)).collect()
      };
      let (coeffs, rcoeffs) = (values(range), values(range));
      let near: Vec<C> = (coeffs.iter().zip(values(4)))
        .map(|(&c, e)| C::cast_from(i32::cast_from(c) / 2 + i32::cast_from(e)))
        .collect();
      let matrix: Vec<u8> = (0..len).map(|i| (i % 224) as u8 + 32).collect();
      for r in [None, Some(&rcoeffs[..]), Some(&near[..])] {
        for m in [None, Some(&matrix[..])] {
          let cpu = CpuFeatureLevel::default();
          assert_eq!(
            coeff_error(&coeffs, r, m, cpu).to_bits(),
            lanes(&coeffs, r, m).iter().sum::<f32>().to_bits()
          );
          #[cfg(nasm_x86_64)]
          if cpu >= CpuFeatureLevel::SSE4_1 {
            assert_eq!(
              coeff_error(&coeffs, r, m, CpuFeatureLevel::SSE4_1).to_bits(),
              lanes(&coeffs, r, m).iter().sum::<f32>().to_bits()
            );
          }
        }
      }
    }
  }

  #[test]
  fn every_form_of_the_coefficient_error_gives_the_same_bits() {
    compare::<i16>(1 << 15);
    compare::<i32>(1 << 20);
  }
}
