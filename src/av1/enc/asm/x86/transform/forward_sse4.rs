// Copyright (c) 2019-2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! The forward transforms on SSE4.1, for processors without AVX2: the AVX2
//! code with each vector of eight 32-bit lanes held in two registers.

use crate::av1::enc::asm::shared::transform::forward::*;
use crate::av1::enc::transform::forward_shared::*;
use crate::av1::enc::transform::*;
use crate::av1::enc::util::*;
use std::arch::x86_64::*;

use debug_unreachable::debug_unreachable;
use std::mem::MaybeUninit;

#[derive(Copy, Clone)]
struct I32X8 {
  lo: __m128i,
  hi: __m128i,
}

impl I32X8 {
  #[inline(always)]
  const fn new(lo: __m128i, hi: __m128i) -> I32X8 {
    I32X8 { lo, hi }
  }
}

type TxfmFunc = unsafe fn(&mut [I32X8]);

impl_1d_tx!(target_feature(enable = "sse4.1"), unsafe);

impl TxOperations for I32X8 {
  #[target_feature(enable = "sse4.1")]
  #[inline]
  unsafe fn zero() -> Self {
    I32X8::new(_mm_setzero_si128(), _mm_setzero_si128())
  }

  #[target_feature(enable = "sse4.1")]
  #[inline]
  unsafe fn tx_mul<const SHIFT: i32>(self, mul: i32) -> Self {
    let mul = _mm_set1_epi32(mul);
    let round = _mm_set1_epi32(1 << SHIFT >> 1);
    let lo = _mm_add_epi32(_mm_mullo_epi32(self.lo, mul), round);
    let hi = _mm_add_epi32(_mm_mullo_epi32(self.hi, mul), round);
    I32X8::new(_mm_srai_epi32::<SHIFT>(lo), _mm_srai_epi32::<SHIFT>(hi))
  }

  #[target_feature(enable = "sse4.1")]
  #[inline]
  unsafe fn rshift1(self) -> Self {
    // Subtracting the sign mask adds one to the negative lanes.
    let zero = _mm_setzero_si128();
    let lo = _mm_sub_epi32(self.lo, _mm_cmpgt_epi32(zero, self.lo));
    let hi = _mm_sub_epi32(self.hi, _mm_cmpgt_epi32(zero, self.hi));
    I32X8::new(_mm_srai_epi32::<1>(lo), _mm_srai_epi32::<1>(hi))
  }

  #[target_feature(enable = "sse4.1")]
  #[inline]
  unsafe fn add(self, b: Self) -> Self {
    I32X8::new(_mm_add_epi32(self.lo, b.lo), _mm_add_epi32(self.hi, b.hi))
  }

  #[target_feature(enable = "sse4.1")]
  #[inline]
  unsafe fn sub(self, b: Self) -> Self {
    I32X8::new(_mm_sub_epi32(self.lo, b.lo), _mm_sub_epi32(self.hi, b.hi))
  }

  #[target_feature(enable = "sse4.1")]
  #[inline]
  unsafe fn add_avg(self, b: Self) -> Self {
    let sum = self.add(b);
    I32X8::new(_mm_srai_epi32::<1>(sum.lo), _mm_srai_epi32::<1>(sum.hi))
  }

  #[target_feature(enable = "sse4.1")]
  #[inline]
  unsafe fn sub_avg(self, b: Self) -> Self {
    let diff = self.sub(b);
    I32X8::new(_mm_srai_epi32::<1>(diff.lo), _mm_srai_epi32::<1>(diff.hi))
  }
}

/// The columns of a 4x4 block given by its rows.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn transpose(rows: [__m128i; 4]) -> [__m128i; 4] {
  let a = _mm_unpacklo_epi32(rows[0], rows[1]);
  let b = _mm_unpackhi_epi32(rows[0], rows[1]);
  let c = _mm_unpacklo_epi32(rows[2], rows[3]);
  let d = _mm_unpackhi_epi32(rows[2], rows[3]);
  [
    _mm_unpacklo_epi64(a, c),
    _mm_unpackhi_epi64(a, c),
    _mm_unpacklo_epi64(b, d),
    _mm_unpackhi_epi64(b, d),
  ]
}

#[target_feature(enable = "sse4.1")]
unsafe fn transpose_8x8_sse4(input: &[I32X8; 8], into: &mut [I32X8; 8]) {
  let [a, b, c, d, e, f, g, h] = *input;
  let top_left = transpose([a.lo, b.lo, c.lo, d.lo]);
  let top_right = transpose([a.hi, b.hi, c.hi, d.hi]);
  let bottom_left = transpose([e.lo, f.lo, g.lo, h.lo]);
  let bottom_right = transpose([e.hi, f.hi, g.hi, h.hi]);
  let (left, right) = into.split_at_mut(4);
  for (i, (l, r)) in left.iter_mut().zip(right).enumerate() {
    *l = I32X8::new(top_left[i], bottom_left[i]);
    *r = I32X8::new(top_right[i], bottom_right[i]);
  }
}

#[target_feature(enable = "sse4.1")]
unsafe fn transpose_8x4_sse4(input: &[I32X8; 8], into: &mut [I32X8; 4]) {
  let [a, b, c, d, e, f, g, h] = *input;
  let top = transpose([a.lo, b.lo, c.lo, d.lo]);
  let bottom = transpose([e.lo, f.lo, g.lo, h.lo]);
  for (i, v) in into.iter_mut().enumerate() {
    *v = I32X8::new(top[i], bottom[i]);
  }
}

// The high half of a vector stands for rows a 4 high block does not have.

#[target_feature(enable = "sse4.1")]
unsafe fn transpose_4x8_sse4(input: &[I32X8; 4], into: &mut [I32X8; 8]) {
  let [a, b, c, d] = *input;
  let zero = _mm_setzero_si128();
  let (left, right) = into.split_at_mut(4);
  for (v, lo) in left.iter_mut().zip(transpose([a.lo, b.lo, c.lo, d.lo])) {
    *v = I32X8::new(lo, zero);
  }
  for (v, lo) in right.iter_mut().zip(transpose([a.hi, b.hi, c.hi, d.hi])) {
    *v = I32X8::new(lo, zero);
  }
}

#[target_feature(enable = "sse4.1")]
unsafe fn transpose_4x4_sse4(input: &[I32X8; 4], into: &mut [I32X8; 4]) {
  let [a, b, c, d] = *input;
  let zero = _mm_setzero_si128();
  for (v, lo) in into.iter_mut().zip(transpose([a.lo, b.lo, c.lo, d.lo])) {
    *v = I32X8::new(lo, zero);
  }
}

#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn shift_left(a: I32X8, shift: u8) -> I32X8 {
  let shift = _mm_cvtsi32_si128(shift.into());
  I32X8::new(_mm_sll_epi32(a.lo, shift), _mm_sll_epi32(a.hi, shift))
}

#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn shift_right(a: I32X8, shift: u8) -> I32X8 {
  let round = _mm_set1_epi32(1 << shift >> 1);
  let shift = _mm_cvtsi32_si128(shift.into());
  I32X8::new(
    _mm_sra_epi32(_mm_add_epi32(a.lo, round), shift),
    _mm_sra_epi32(_mm_add_epi32(a.hi, round), shift),
  )
}

/// Eight lanes narrowed by truncation, as `CastFromPrimitive` does.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn narrow(lo: __m128i, hi: __m128i) -> __m128i {
  let low = _mm_set1_epi32(0xffff);
  _mm_packus_epi32(_mm_and_si128(lo, low), _mm_and_si128(hi, low))
}

#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn round_shift_array_sse4(arr: &mut [I32X8], bit: i8) {
  if arr.len() % 4 != 0 {
    debug_unreachable!();
  }

  if bit == 0 {
    return;
  }
  if bit > 0 {
    let shift = bit as u8;
    for s in arr.chunks_exact_mut(4) {
      for chunk in s {
        *chunk = shift_right(*chunk, shift);
      }
    }
  } else {
    let shift = (-bit) as u8;
    for s in arr.chunks_exact_mut(4) {
      for chunk in s {
        *chunk = shift_left(*chunk, shift);
      }
    }
  }
}

/// # Safety
///
/// The CPU has SSE4.1, `input` holds the rows of the block `stride` apart,
/// `output` its coefficients, and the block has a transform of this type.
#[allow(clippy::identity_op, clippy::erasing_op)]
#[target_feature(enable = "sse4.1")]
pub(super) unsafe fn forward_transform_sse4<T: Coefficient>(
  input: &[i16], output: &mut [MaybeUninit<T>], stride: usize,
  tx_size: TxSize, tx_type: TxType, bd: usize,
) {
  // Note when assigning txfm_size_col, we use the txfm_size from the
  // row configuration and vice versa. This is intentionally done to
  // accurately perform rectangular transforms. When the transform is
  // rectangular, the number of columns will be the same as the
  // txfm_size stored in the row cfg struct. It will make no difference
  // for square transforms.
  let txfm_size_col = tx_size.width();
  let txfm_size_row = tx_size.height();

  let col_class = SizeClass1D::from_length(txfm_size_col);
  let row_class = SizeClass1D::from_length(txfm_size_row);

  let mut tmp: Aligned<[I32X8; 64 * 64 / 8]> = Aligned::uninitialized();
  let buf = &mut tmp.data[..txfm_size_col * (txfm_size_row / 8).max(1)];
  let cfg = Txfm2DFlipCfg::fwd(tx_type, tx_size, bd);

  let txfm_func_col = get_func(cfg.txfm_type_col);
  let txfm_func_row = get_func(cfg.txfm_type_row);

  // Columns
  for cg in (0..txfm_size_col).step_by(8) {
    let shift = cfg.shift[0] as u8;
    #[target_feature(enable = "sse4.1")]
    #[inline]
    unsafe fn load_columns(in_slice: &[i16], shift: u8) -> I32X8 {
      // Load only the columns the row holds: a 4 wide transform reads 64
      // bits, so the last row never reads past the input.
      let row = if in_slice.len() >= 8 {
        _mm_loadu_si128(in_slice.as_ptr() as *const __m128i)
      } else {
        assert!(in_slice.len() >= 4);
        _mm_loadl_epi64(in_slice.as_ptr() as *const __m128i)
      };
      shift_left(
        I32X8::new(
          _mm_cvtepi16_epi32(row),
          _mm_cvtepi16_epi32(_mm_srli_si128::<8>(row)),
        ),
        shift,
      )
    }

    // Avoid zero initialization
    let tx_in = &mut [MaybeUninit::<I32X8>::uninit(); 64][..txfm_size_row];

    if cfg.ud_flip {
      // flip upside down
      for (in_slice, out_reg) in
        input[cg..].chunks(stride).zip(tx_in.iter_mut().rev())
      {
        *out_reg = MaybeUninit::new(load_columns(in_slice, shift));
      }
    } else {
      for (in_slice, out_reg) in
        input[cg..].chunks(stride).zip(tx_in.iter_mut())
      {
        *out_reg = MaybeUninit::new(load_columns(in_slice, shift));
      }
    }

    let col_coeffs = slice_assume_init_mut(tx_in);

    txfm_func_col(col_coeffs);
    round_shift_array_sse4(col_coeffs, -cfg.shift[1]);

    // Transpose the array. Select the appropriate method to do so.
    match (row_class, col_class) {
      (SizeClass1D::X8UP, SizeClass1D::X8UP) => {
        for rg in (0..txfm_size_row).step_by(8) {
          let buf = &mut buf[(rg / 8 * txfm_size_col) + cg..];
          let buf = cast_mut::<8, _>(buf);
          let input = &col_coeffs[rg..];
          let input = cast::<8, _>(input);
          transpose_8x8_sse4(input, buf);
        }
      }
      (SizeClass1D::X8UP, SizeClass1D::X4) => {
        for rg in (0..txfm_size_row).step_by(8) {
          let buf = &mut buf[(rg / 8 * txfm_size_col) + cg..];
          let buf = cast_mut::<4, _>(buf);
          let input = &col_coeffs[rg..];
          let input = cast::<8, _>(input);
          transpose_8x4_sse4(input, buf);
        }
      }
      (SizeClass1D::X4, SizeClass1D::X8UP) => {
        // Don't need to loop over rows
        let buf = &mut buf[cg..];
        let buf = cast_mut::<8, _>(buf);
        let input = cast::<4, _>(col_coeffs);
        transpose_4x8_sse4(input, buf);
      }
      (SizeClass1D::X4, SizeClass1D::X4) => {
        // Don't need to loop over rows
        let buf = cast_mut::<4, _>(buf);
        let input = cast::<4, _>(col_coeffs);
        transpose_4x4_sse4(input, buf);
      }
    }
  }

  // Rows
  for rg in (0..txfm_size_row).step_by(8) {
    let row_coeffs = &mut buf[rg / 8 * txfm_size_col..][..txfm_size_col];

    if cfg.lr_flip {
      row_coeffs.reverse();
    }

    txfm_func_row(row_coeffs);
    round_shift_array_sse4(row_coeffs, -cfg.shift[2]);

    // Write out the coefficients using the correct method for transforms of
    // this size.
    match row_class {
      SizeClass1D::X8UP => {
        // Store output in at most 32x32 chunks. See rust code for details.

        // Output is grouped into 32x32 chunks so a stride of at most 32 is
        // used for each chunk
        let output_stride = txfm_size_row.min(32);

        // Split the first 32 rows from the last 32 rows and offset by rg % 32
        let output = &mut output[(rg & 31)
          + (rg >= 32) as usize * output_stride * txfm_size_col.min(32)..];

        for cg in (0..txfm_size_col).step_by(32) {
          // Offset by zero or half of output
          let output = &mut output[txfm_size_row * cg..];

          for c in 0..txfm_size_col.min(32) {
            let out = &mut output[c * output_stride..][..8];
            let v = row_coeffs[c + cg];
            match T::Pixel::type_enum() {
              PixelType::U8 => {
                _mm_storeu_si128(
                  out.as_mut_ptr() as *mut __m128i,
                  narrow(v.lo, v.hi),
                );
              }
              PixelType::U16 => {
                let out = out.as_mut_ptr() as *mut __m128i;
                _mm_storeu_si128(out, v.lo);
                _mm_storeu_si128(out.add(1), v.hi);
              }
            }
          }
        }
      }
      SizeClass1D::X4 => {
        // Write out coefficients in normal order - it isn't possible to have
        // more than 32 rows.
        for c in 0..txfm_size_col {
          let out = &mut output[c * txfm_size_row + rg..][..4];
          let out = out.as_mut_ptr() as *mut __m128i;
          let v = row_coeffs[c].lo;
          match T::Pixel::type_enum() {
            PixelType::U8 => _mm_storel_epi64(out, narrow(v, v)),
            PixelType::U16 => _mm_storeu_si128(out, v),
          }
        }
      }
    }
  }
}
