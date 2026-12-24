// SPDX-License-Identifier: BSD-3-Clause
//
// Derived from the `ravif` crate, version 0.13.0
// (https://github.com/kornelski/cavif-rs), `src/av1encoder.rs`.
//
// Copyright (c) 2020, Kornel
//
// Changes made here:
// - The conversion of one 8-bit RGB pixel to YCbCr, which `still.rs` has too,
//   is done for 16 pixels at a time with NEON or with AVX2 and FMA, and for 8
//   with SSE4.1 or the 128-bit vectors of WebAssembly. Only the BT.601 matrix is here.
// - The pixels are RGBA8, and the planes are rows of bytes. Chroma is left out
//   when it is not asked for.
// - SSE4.1 and WebAssembly multiply and add in double precision, as they have no
//   operation that rounds once. The result is the same.

//! Vector forms of [`ycbcr`](super::still::ycbcr).
//!
//! They give what it gives for every colour, for which they round as it does:
//! once for a product and a sum, and halves away from zero.
//!
//! Each converts as many pixels as it can and returns how many. The planes are
//! as long as the pixels, or for chroma empty when only luma is asked for.

/// 0.5 less the least it can be, which added to a positive number before the
/// fraction is dropped rounds it as [`f32::round`] does. With 0.5 the number
/// next below 0.5 would become 1.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const HALF: f32 = 0.5_f32.next_down();

/// The matrix, as `ycbcr` applies it: the shares of red, green and blue in
/// luma, and the scales of blue and red less luma.
#[derive(Clone, Copy)]
struct Matrix {
    red: f32,
    green: f32,
    blue: f32,
    cb: f32,
    cr: f32,
}

const BT601: Matrix = Matrix {
    red: 0.2990,
    green: 0.5870,
    blue: 0.1140,
    cb: 0.5 / (1. - 0.1140),
    cr: 0.5 / (1. - 0.2990),
};

#[cfg(target_arch = "aarch64")]
pub(super) mod neon {
    use std::arch::aarch64::*;

    use super::{BT601, Matrix};

    /// Pixels converted at a time.
    const LANES: usize = 16;

    pub fn convert(pixels: &[[u8; 4]], luma: &mut [u8], cb: &mut [u8], cr: &mut [u8]) -> usize {
        let chroma = !cb.is_empty();
        let len = pixels.len();
        assert!(luma.len() == len && cb.len() == cr.len() && (!chroma || cb.len() == len));
        let whole = len / LANES * LANES;
        for at in (0..whole).step_by(LANES) {
            // SAFETY: The processor has NEON, as every one with this
            // architecture. `at + 16` is at most `len`, so the load reads 16
            // pixels that `pixels` has, and the stores write 16 bytes that
            // `luma`, and with `chroma` also `cb` and `cr`, have, as asserted.
            unsafe {
                let from = pixels.as_ptr().add(at).cast::<u8>();
                let uint8x16x4_t(r, g, b, _) = vld4q_u8(from);
                let [y, u, v] = sixteen(r, g, b, chroma);
                vst1q_u8(luma.as_mut_ptr().add(at), y);
                if chroma {
                    vst1q_u8(cb.as_mut_ptr().add(at), u);
                    vst1q_u8(cr.as_mut_ptr().add(at), v);
                }
            }
        }
        whole
    }

    /// Luma and, when asked for, chroma of 16 pixels.
    #[inline]
    #[target_feature(enable = "neon")]
    fn sixteen(r: uint8x16_t, g: uint8x16_t, b: uint8x16_t, chroma: bool) -> [uint8x16_t; 3] {
        let wide = |c| {
            let (low, high) = (vmovl_u8(vget_low_u8(c)), vmovl_high_u8(c));
            [
                vmovl_u16(vget_low_u16(low)),
                vmovl_high_u16(low),
                vmovl_u16(vget_low_u16(high)),
                vmovl_high_u16(high),
            ]
            .map(|c| vcvtq_f32_u32(c))
        };
        let (r, g, b) = (wide(r), wide(g), wide(b));
        let mut out = [[vdupq_n_u32(0); 4]; 3];
        for i in 0..4 {
            let Matrix {
                red,
                green,
                blue,
                cb,
                cr,
            } = BT601;
            let y = vfmaq_n_f32(vmulq_n_f32(g[i], green), r[i], red);
            let y = vfmaq_n_f32(y, b[i], blue);
            out[0][i] = vcvtaq_u32_f32(y);
            if chroma {
                let middle = vdupq_n_f32(128.);
                out[1][i] = vcvtaq_u32_f32(vfmaq_n_f32(middle, vsubq_f32(b[i], y), cb));
                out[2][i] = vcvtaq_u32_f32(vfmaq_n_f32(middle, vsubq_f32(r[i], y), cr));
            }
        }
        out.map(|[a, b, c, d]| {
            let low = vcombine_u16(vmovn_u32(a), vmovn_u32(b));
            let high = vcombine_u16(vmovn_u32(c), vmovn_u32(d));
            // 256 becomes 255, as in the cast of `ycbcr`.
            vcombine_u8(vqmovn_u16(low), vqmovn_u16(high))
        })
    }
}

#[cfg(target_arch = "x86_64")]
pub(super) mod x86 {
    use std::arch::x86_64::*;

    use super::{BT601, HALF};

    /// Where the bytes of four pixels go: red, green and blue, each with four
    /// bytes of its own.
    const PLANAR: [i8; 16] = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, -1, -1, -1, -1];

    /// # Safety
    ///
    /// 16 bytes can be read at `from`.
    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn load(from: *const u8) -> __m128i {
        // SAFETY: The caller answers for the bytes; no alignment is needed.
        unsafe { _mm_loadu_si128(from.cast()) }
    }

    fn check(len: usize, luma: &[u8], cb: &[u8], cr: &[u8]) -> bool {
        let chroma = !cb.is_empty();
        assert!(luma.len() == len && cb.len() == cr.len() && (!chroma || cb.len() == len));
        chroma
    }

    #[target_feature(enable = "avx2,fma")]
    pub fn convert_avx2(
        pixels: &[[u8; 4]],
        luma: &mut [u8],
        cb: &mut [u8],
        cr: &mut [u8],
    ) -> usize {
        let chroma = check(pixels.len(), luma, cb, cr);
        let whole = pixels.len() / 16 * 16;
        // SAFETY: It is 16 bytes.
        let order = unsafe { load(PLANAR.as_ptr().cast()) };
        let set = |value| _mm256_set1_ps(value);
        let (half, middle) = (set(HALF), set(128.));
        for at in (0..whole).step_by(16) {
            let mut out = [[_mm256_setzero_si256(); 2]; 3];
            #[expect(
                clippy::needless_range_loop,
                reason = "`part` also places the load, and is the inner index of `out`"
            )]
            for part in 0..2 {
                // SAFETY: Each load is of four of the pixels from `at` on, of
                // which `pixels` has as many as are converted.
                let [low, high] = [0, 4].map(|four| unsafe {
                    let from = pixels.as_ptr().add(at + part * 8 + four);
                    _mm_shuffle_epi8(load(from.cast()), order)
                });
                let wide = |c: __m128i| _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c));
                let red_green = _mm_unpacklo_epi32(low, high);
                let r = wide(red_green);
                let g = wide(_mm_srli_si128::<8>(red_green));
                let b = wide(_mm_unpackhi_epi32(low, high));
                let y = _mm256_mul_ps(set(BT601.green), g);
                let y = _mm256_fmadd_ps(set(BT601.red), r, y);
                let y = _mm256_fmadd_ps(set(BT601.blue), b, y);
                let round = |c| _mm256_cvttps_epi32(_mm256_add_ps(c, half));
                out[0][part] = round(y);
                if chroma {
                    let (u, v) = (_mm256_sub_ps(b, y), _mm256_sub_ps(r, y));
                    out[1][part] = round(_mm256_fmadd_ps(u, set(BT601.cb), middle));
                    out[2][part] = round(_mm256_fmadd_ps(v, set(BT601.cr), middle));
                }
            }
            let out = out.map(|[low, high]| {
                let words = _mm256_packs_epi32(low, high);
                let words = _mm256_permute4x64_epi64::<0b11_01_10_00>(words);
                // 256 becomes 255, as in the cast of `ycbcr`.
                _mm_packus_epi16(
                    _mm256_castsi256_si128(words),
                    _mm256_extracti128_si256::<1>(words),
                )
            });
            // SAFETY: `at + 16` is at most the length of `luma`, and with
            // `chroma` of `cb` and `cr`, as checked.
            unsafe {
                _mm_storeu_si128(luma.as_mut_ptr().add(at).cast(), out[0]);
                if chroma {
                    _mm_storeu_si128(cb.as_mut_ptr().add(at).cast(), out[1]);
                    _mm_storeu_si128(cr.as_mut_ptr().add(at).cast(), out[2]);
                }
            }
        }
        whole
    }

    /// `a * b + c`, rounded to single precision after it is exact or rounded to
    /// double. For the numbers here that is what rounding once gives, which the
    /// test over all colours shows.
    #[inline]
    #[target_feature(enable = "sse4.1")]
    fn mul_add(a: __m128, b: f32, c: __m128) -> __m128 {
        let b = _mm_set1_pd(b.into());
        let two = |a, c| _mm_cvtpd_ps(_mm_add_pd(_mm_mul_pd(_mm_cvtps_pd(a), b), _mm_cvtps_pd(c)));
        let high = |a| _mm_movehl_ps(a, a);
        _mm_movelh_ps(two(a, c), two(high(a), high(c)))
    }

    #[target_feature(enable = "sse4.1")]
    pub fn convert_sse41(
        pixels: &[[u8; 4]],
        luma: &mut [u8],
        cb: &mut [u8],
        cr: &mut [u8],
    ) -> usize {
        let chroma = check(pixels.len(), luma, cb, cr);
        let whole = pixels.len() / 8 * 8;
        // SAFETY: It is 16 bytes.
        let order = unsafe { load(PLANAR.as_ptr().cast()) };
        let (half, middle) = (_mm_set1_ps(HALF), _mm_set1_ps(128.));
        for at in (0..whole).step_by(8) {
            let mut out = [[_mm_setzero_si128(); 2]; 3];
            #[expect(
                clippy::needless_range_loop,
                reason = "`part` also places the load, and is the inner index of `out`"
            )]
            for part in 0..2 {
                // SAFETY: Each load is of four of the pixels from `at` on, of
                // which `pixels` has as many as are converted.
                let four = unsafe {
                    let from = pixels.as_ptr().add(at + part * 4);
                    _mm_shuffle_epi8(load(from.cast()), order)
                };
                let wide = |c: __m128i| _mm_cvtepi32_ps(_mm_cvtepu8_epi32(c));
                let r = wide(four);
                let g = wide(_mm_srli_si128::<4>(four));
                let b = wide(_mm_srli_si128::<8>(four));
                let y = _mm_mul_ps(_mm_set1_ps(BT601.green), g);
                let y = mul_add(b, BT601.blue, mul_add(r, BT601.red, y));
                let round = |c| _mm_cvttps_epi32(_mm_add_ps(c, half));
                out[0][part] = round(y);
                if chroma {
                    out[1][part] = round(mul_add(_mm_sub_ps(b, y), BT601.cb, middle));
                    out[2][part] = round(mul_add(_mm_sub_ps(r, y), BT601.cr, middle));
                }
            }
            // 256 becomes 255, as in the cast of `ycbcr`.
            let out = out.map(|[low, high]| {
                let words = _mm_packs_epi32(low, high);
                _mm_packus_epi16(words, words)
            });
            // SAFETY: `at + 8` is at most the length of `luma`, and with
            // `chroma` of `cb` and `cr`, as checked.
            unsafe {
                _mm_storel_epi64(luma.as_mut_ptr().add(at).cast(), out[0]);
                if chroma {
                    _mm_storel_epi64(cb.as_mut_ptr().add(at).cast(), out[1]);
                    _mm_storel_epi64(cr.as_mut_ptr().add(at).cast(), out[2]);
                }
            }
        }
        whole
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(super) mod simd128 {
    use std::arch::wasm32::*;

    use super::{BT601, HALF};

    /// Pixels converted at a time.
    const LANES: usize = 8;

    /// `a * b + c`, rounded to single precision after it is exact or rounded to
    /// double. For the numbers here that is what rounding once gives, which the
    /// test over all colours shows.
    #[inline(always)]
    fn mul_add(a: v128, b: f32, c: v128) -> v128 {
        let b = f64x2_splat(b.into());
        let two = |a, c| {
            let product = f64x2_mul(f64x2_promote_low_f32x4(a), b);
            f32x4_demote_f64x2_zero(f64x2_add(product, f64x2_promote_low_f32x4(c)))
        };
        let high = |v| i64x2_shuffle::<1, 1>(v, v);
        i64x2_shuffle::<0, 2>(two(a, c), two(high(a), high(c)))
    }

    pub fn convert(pixels: &[[u8; 4]], luma: &mut [u8], cb: &mut [u8], cr: &mut [u8]) -> usize {
        let chroma = !cb.is_empty();
        let len = pixels.len();
        assert!(luma.len() == len && cb.len() == cr.len() && (!chroma || cb.len() == len));
        let whole = len / LANES * LANES;
        let (half, middle) = (f32x4_splat(HALF), f32x4_splat(128.));
        let round = |c| i32x4_trunc_sat_f32x4(f32x4_add(c, half));
        for at in (0..whole).step_by(LANES) {
            let four = |from: usize| {
                let from = &pixels[from..from + 4];
                // SAFETY: Four pixels are the 16 bytes that are read.
                let v = unsafe { v128_load(from.as_ptr().cast()) };
                let byte = i32x4_splat(0xff);
                let [r, g, b] = [v, u32x4_shr(v, 8), u32x4_shr(v, 16)]
                    .map(|c| f32x4_convert_i32x4(v128_and(c, byte)));
                let y = f32x4_mul(f32x4_splat(BT601.green), g);
                let y = mul_add(b, BT601.blue, mul_add(r, BT601.red, y));
                let (u, v) = if chroma {
                    (
                        round(mul_add(f32x4_sub(b, y), BT601.cb, middle)),
                        round(mul_add(f32x4_sub(r, y), BT601.cr, middle)),
                    )
                } else {
                    (middle, middle)
                };
                [round(y), u, v]
            };
            let (low, high) = (four(at), four(at + 4));
            let store = |plane: &mut [u8], i: usize| {
                let words = i16x8_narrow_i32x4(low[i], high[i]);
                // 256 becomes 255, as in the cast of `ycbcr`.
                let bytes = u8x16_narrow_i16x8(words, words);
                let to = &mut plane[at..at + LANES];
                // SAFETY: The slice has the eight bytes that are written.
                unsafe { v128_store64_lane::<0>(bytes, to.as_mut_ptr().cast()) };
            };
            store(luma, 0);
            if chroma {
                store(cb, 1);
                store(cr, 2);
            }
        }
        whole
    }
}
