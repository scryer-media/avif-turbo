// Copyright (c) 2019-2023, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

#[cfg(any(nasm_x86_64, asm_neon))]
mod size;
#[cfg(any(nasm_x86_64, asm_neon))]
pub use size::*;

#[cfg(test)]
mod test {
  use crate::av1::enc::cpu_features::*;
  use crate::av1::enc::transform::{
    forward_transform, get_valid_txfm_types, TxSize,
  };
  use crate::av1::enc::util::{slice_assume_init_mut, Coefficient};
  use rand::{Rng, SeedableRng};
  use rand_chacha::ChaChaRng;
  use std::mem::MaybeUninit;

  // Ensure that the simd results match the rust code
  #[test]
  fn test_forward_transform() {
    for &cpu in
      &CpuFeatureLevel::all()[1..=CpuFeatureLevel::default().as_index()]
    {
      test_forward_transform_simd::<i16>(cpu, 8);
      test_forward_transform_simd::<i32>(cpu, 10);
      test_forward_transform_simd::<i32>(cpu, 12);
    }
  }

  fn test_forward_transform_simd<T: Coefficient>(
    cpu: CpuFeatureLevel, bd: usize,
  ) {
    let mut rng = ChaChaRng::seed_from_u64(bd as u64);
    let max = (1i16 << bd) - 1;

    let tx_sizes = {
      use TxSize::*;
      [
        TX_4X4, TX_8X8, TX_16X16, TX_32X32, TX_64X64, TX_4X8, TX_8X4, TX_8X16,
        TX_16X8, TX_16X32, TX_32X16, TX_32X64, TX_64X32, TX_4X16, TX_16X4,
        TX_8X32, TX_32X8, TX_16X64, TX_64X16,
      ]
    };

    for &tx_size in &tx_sizes {
      let area = tx_size.area();

      let small = max / 8;
      let inputs: [Vec<i16>; 5] = [
        (0..area).map(|_| rng.random_range(-max..=max)).collect(),
        // The largest residuals, with random signs and all alike
        (0..area).map(|_| if rng.random() { max } else { -max }).collect(),
        vec![-max; area],
        // What 16-bit lanes hold at every size
        (0..area).map(|_| rng.random_range(-small..=small)).collect(),
        vec![small; area],
      ];

      for &tx_type in get_valid_txfm_types(tx_size) {
        for input in &inputs {
          let run = |cpu| {
            let mut output = vec![MaybeUninit::new(T::cast_from(0)); area];
            forward_transform(
              input,
              &mut output,
              tx_size.width(),
              tx_size,
              tx_type,
              bd,
              cpu,
            );
            // SAFETY: every element was initialized above.
            unsafe { slice_assume_init_mut(&mut output) }.to_vec()
          };
          assert_eq!(
            run(cpu),
            run(CpuFeatureLevel::RUST),
            "{cpu:?} {tx_size:?} {tx_type:?} {bd} bits"
          );
        }
      }
    }
  }
}
