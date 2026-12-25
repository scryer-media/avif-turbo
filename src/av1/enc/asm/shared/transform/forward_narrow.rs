// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! The forward transforms in 16-bit lanes.
//!
//! The butterflies are the ones of the 32-bit kernels, and so is the result:
//! this path is taken only for a block whose samples are small enough that no
//! intermediate value can leave 16 bits, and it leaves the block to the wider
//! kernels otherwise. [`peak_limit`] holds the bound for each transform; a test
//! derives it from the butterflies.

use crate::av1::enc::transform::forward_shared::TxfmType;

/// The largest magnitude of an input of the 1D transform `t` for which every
/// value it computes fits 16 bits.
#[inline]
pub const fn peak_limit(t: TxfmType) -> u16 {
  match t {
    TxfmType::DCT4 => 16382,
    TxfmType::DCT8 => 8191,
    TxfmType::DCT16 => 6390,
    TxfmType::DCT32 => 4094,
    TxfmType::DCT64 => 3192,
    TxfmType::ADST4 => 10922,
    TxfmType::ADST8 => 9080,
    TxfmType::ADST16 => 6397,
    TxfmType::Identity4
    | TxfmType::Identity8
    | TxfmType::Identity16
    | TxfmType::Identity32 => 0x7fff,
    // Lossless blocks scale their output up.
    TxfmType::WHT4 => 0,
  }
}

/// Splits the factor `mul >> shift` into a whole part and a rest in units of
/// `1 / 32768`, so that `(a * mul + round) >> shift` is `a` times the first
/// plus the rounded high product of `a` and the second, exactly.
#[inline(always)]
pub const fn split_factor(mul: i32, shift: i32) -> (i16, i16) {
  let scaled = mul << (15 - shift);
  ((scaled >> 15) as i16, (scaled & 0x7fff) as i16)
}

/// Writes `forward_transform_narrow` for a module that defines `I16X8`, a
/// vector of eight 16-bit lanes with [`TxOperations`], and, as functions with
/// the same attributes:
///
/// - `load8` and `load4`, the latter with zeros above;
/// - `store8` and `store4`, which also widen to 32 bits and then shift left;
/// - `transpose`, of eight rows;
/// - `shift_left` and `round_shift_right`;
/// - `max_magnitude`, of the unsigned lanes of the first and the magnitudes of
///   the second, and `max_lane`, of unsigned lanes.
macro_rules! impl_forward_narrow {
  ($m:meta) => {
    /// Transforms the block as the wider kernels do, or returns false, when a
    /// value may not fit 16 bits. `output` may hold anything then.
    ///
    /// # Safety
    ///
    /// The CPU has the features this was compiled with, and the block has a
    /// transform of this type.
    #[$m]
    pub(super) unsafe fn forward_transform_narrow<T: Coefficient>(
      input: &[i16], output: &mut [MaybeUninit<T>], stride: usize,
      tx_size: TxSize, tx_type: TxType, bd: usize,
    ) -> bool {
      let (width, height) = (tx_size.width(), tx_size.height());
      // Every load and store below stays within these.
      assert!(stride >= width && input.len() >= (height - 1) * stride + width);
      assert!(output.len() >= width * height);

      let cfg = Txfm2DFlipCfg::fwd(tx_type, tx_size, bd);
      let wide = matches!(T::Pixel::type_enum(), PixelType::U16);
      // The last shift is to the left for high bit depths.
      let scale_up = cfg.shift[2].max(0);
      if scale_up != 0 && !wide {
        return false;
      }
      let col_limit = peak_limit(cfg.txfm_type_col) >> cfg.shift[0];
      let row_limit = peak_limit(cfg.txfm_type_row);
      let transform_col = get_func(cfg.txfm_type_col);
      let transform_row = get_func(cfg.txfm_type_row);

      let mut buf =
        Aligned::new([MaybeUninit::<I16X8>::uninit(); 64 * 64 / 8]);
      let buf = &mut buf.data[..width * height.div_ceil(8)];

      let mut row_peak = I16X8::zero();
      for cg in (0..width).step_by(8) {
        // Rows a block of four does not have count as zeros.
        let mut col = [MaybeUninit::<I16X8>::uninit(); 64];
        let col = &mut col[..height.max(8)];
        let mut peak = I16X8::zero();
        for r in 0..height {
          // SAFETY: `r < height` and `cg + 8 <= width`, or the width is four,
          // so the samples are in `input` by the assertion above.
          let from = input.as_ptr().add(r * stride + cg);
          let row = if width == 4 { load4(from) } else { load8(from) };
          peak = max_magnitude(peak, row);
          let r = if cfg.ud_flip { height - 1 - r } else { r };
          col[r].write(shift_left(row, cfg.shift[0]));
        }
        if max_lane(peak) > col_limit {
          return false;
        }
        if height == 4 {
          for v in &mut col[4..] {
            v.write(I16X8::zero());
          }
        }
        // SAFETY: the loops above wrote every element.
        let col = slice_assume_init_mut(col);
        transform_col(&mut col[..height]);
        if cfg.shift[1] != 0 {
          for v in &mut col[..height] {
            *v = round_shift_right(*v, -cfg.shift[1]);
          }
        }
        for (block, out) in
          col.chunks_exact(8).zip(buf.chunks_exact_mut(width))
        {
          let block: &[I16X8; 8] = block.try_into().unwrap();
          for v in block {
            row_peak = max_magnitude(row_peak, *v);
          }
          let columns = transpose(block);
          for (out, v) in out[cg..].iter_mut().take(8).zip(columns) {
            out.write(v);
          }
        }
      }
      if max_lane(row_peak) > row_limit {
        return false;
      }

      // SAFETY: the loop above wrote every column of every eight rows.
      let buf = slice_assume_init_mut(buf);
      // Coefficients are stored by columns, in blocks of 32x32 at most.
      let out_stride = height.min(32);
      for (rg, row) in buf.chunks_exact_mut(width).enumerate() {
        if cfg.lr_flip {
          row.reverse();
        }
        transform_row(row);
        if cfg.shift[2] < 0 {
          for v in row.iter_mut() {
            *v = round_shift_right(*v, -cfg.shift[2]);
          }
        }
        let rg = rg * 8;
        let start = (rg & 31) + (rg >> 5) * out_stride * width.min(32);
        for (c, &v) in row.iter().enumerate() {
          let at = start + (c >> 5) * 32 * height + (c & 31) * out_stride;
          // SAFETY: `at` is where the column's rows from `rg` on go in the
          // `width * height` coefficients that `output` has room for, and as
          // many follow as are stored.
          debug_assert!(at + height.min(8) <= width * height);
          let to = output.as_mut_ptr().add(at);
          if height == 4 {
            store4(to, v, scale_up);
          } else {
            store8(to, v, scale_up);
          }
        }
      }
      true
    }
  };
}

pub(crate) use impl_forward_narrow;

#[cfg(test)]
mod test {
  use super::{peak_limit, split_factor};
  use crate::av1::enc::transform::forward_shared::*;
  use std::cell::Cell;

  /// What a value computed from up to 64 inputs is of them, and how far the
  /// rounding on the way may have moved it.
  #[derive(Clone, Copy)]
  struct Bound {
    of: [f64; 64],
    error: f64,
  }

  thread_local!(static LIMIT: Cell<f64> = const { Cell::new(0.) });

  impl Bound {
    /// Holds the inputs down until this value fits.
    fn fits(self) -> Self {
      let gain: f64 = self.of.iter().map(|v| v.abs()).sum();
      if gain > 0. {
        // One for the inexact sum above
        let limit = (32767. - 1. - self.error) / gain;
        LIMIT.with(|l| l.set(l.get().min(limit)));
      }
      self
    }

    fn scale(self, by: f64) -> Self {
      Self { of: self.of.map(|v| v * by), error: self.error * by.abs() }
    }

    fn rounded(self) -> Self {
      Self { error: self.error + 0.5, ..self }.fits()
    }
  }

  type TxfmFunc = fn(&mut [Bound]);

  impl_1d_tx!();

  impl TxOperations for Bound {
    fn zero() -> Self {
      Self { of: [0.; 64], error: 0. }
    }

    fn tx_mul<const SHIFT: i32>(self, mul: i32) -> Self {
      self.scale(f64::from(mul) / f64::from(1 << SHIFT)).rounded()
    }

    fn rshift1(self) -> Self {
      self.scale(0.5).rounded()
    }

    fn add(self, b: Self) -> Self {
      let of = std::array::from_fn(|i| self.of[i] + b.of[i]);
      Self { of, error: self.error + b.error }.fits()
    }

    fn sub(self, b: Self) -> Self {
      self.add(b.scale(-1.))
    }

    fn add_avg(self, b: Self) -> Self {
      self.add(b).scale(0.5).rounded()
    }

    fn sub_avg(self, b: Self) -> Self {
      self.sub(b).scale(0.5).rounded()
    }
  }

  #[test]
  fn narrow_forward_transform_limits_keep_values_in_16_bits() {
    use TxfmType::*;
    let limits =
      [DCT4, DCT8, DCT16, DCT32, DCT64, ADST4, ADST8, ADST16].map(|t| {
        let size = match t {
          DCT4 | ADST4 => 4,
          DCT8 | ADST8 => 8,
          DCT16 | ADST16 => 16,
          DCT32 => 32,
          _ => 64,
        };
        let mut inputs = vec![Bound::zero(); size];
        for (i, v) in inputs.iter_mut().enumerate() {
          v.of[i] = 1.;
        }
        LIMIT.with(|l| l.set(32767.));
        get_func(t)(&mut inputs);
        (t, LIMIT.with(|l| l.get()) as u16)
      });
    assert_eq!(limits, limits.map(|(t, _)| (t, peak_limit(t))));
  }

  #[test]
  fn narrow_forward_transform_factors_split_exactly() {
    for (mul, shift) in
      [(37837, 15), (11585, 13), (473, 9), (10703, 13), (803, 13), (26568, 8)]
    {
      let (whole, rest) = split_factor(mul, shift);
      for a in i16::MIN..=i16::MAX {
        let a = i64::from(a);
        assert_eq!(
          a * i64::from(whole) + ((a * i64::from(rest) + (1 << 14)) >> 15),
          (a * i64::from(mul) + (1 << shift >> 1)) >> shift
        );
      }
    }
  }
}
