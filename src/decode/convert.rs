//! YUV planes to RGBA of 8 or 16 bits, one row at a time.

use std::marker::PhantomData;

use zerocopy::AsBytes;

use crate::av1::dec::{Picture as Planar, PixelLayout, PlanarImageComponent, Rows};

use super::CodedRows;
use crate::{
    error::{Av1Error, DecodeError, Unsupported},
    plane::{Channel, Layout, Samples},
};

/// How a picture's three planes make red, green and blue, by the
/// `MatrixCoefficients` of ITU-T H.273.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Matrix {
    /// The planes hold green, blue and red.
    Identity,
    /// The planes hold luma, green difference and orange difference.
    YCgCo,
    /// Luma as a weighted sum, and scaled blue and red differences from it.
    Weights { red: f64, blue: f64 },
}

impl Matrix {
    /// The BT.601 weights, which an unspecified matrix is read as: MIAF
    /// makes them the default.
    pub const BT601: Self = Self::Weights {
        red: 0.299,
        blue: 0.114,
    };

    /// Refuses a matrix that no sum over one pixel's samples undoes, one
    /// whose weights the file does not name, and one that is reserved.
    pub fn from_code(code: u16) -> Result<Self, Unsupported> {
        let weights = |red, blue| Ok(Self::Weights { red, blue });
        match code {
            0 => Ok(Self::Identity),
            1 => weights(0.2126, 0.0722),
            2 | 5 | 6 => Ok(Self::BT601),
            4 => weights(0.30, 0.11),
            7 => weights(0.212, 0.087),
            8 => Ok(Self::YCgCo),
            9 => weights(0.2627, 0.0593),
            _ => Err(Unsupported::Matrix(code)),
        }
    }
}

/// A sample of the converted picture.
pub(super) trait Output: Copy + Default + Send + Sync {
    /// The largest value, which is opaque.
    const LARGEST: u32;

    /// The bits of the values [`Self::pack`] takes, for a file of `depth`
    /// bits.
    fn bits(depth: u32) -> u32;

    /// A value of [`Self::bits`] bits, held to its range.
    fn pack(value: i32, bits: u32) -> Self;

    fn from_max(value: u32) -> Self;

    fn to_u32(self) -> u32;

    /// [`Planes::convert_row`].
    fn convert_row(planes: &Planes<'_>, conversion: &Conversion<Self>, y: usize, row: &mut [Self]) {
        planes.convert_row(conversion, y, row);
    }
}

impl Output for u8 {
    const LARGEST: u32 = 255;

    #[inline(always)]
    fn bits(_: u32) -> u32 {
        8
    }

    #[inline(always)]
    fn pack(value: i32, _: u32) -> Self {
        value.clamp(0, 255) as u8
    }

    #[inline(always)]
    fn from_max(value: u32) -> Self {
        value.min(Self::LARGEST) as u8
    }

    #[inline(always)]
    fn to_u32(self) -> u32 {
        self.into()
    }
}

impl Output for u16 {
    const LARGEST: u32 = 65_535;

    /// The file's own depth, so that nothing is rounded away before the
    /// value is widened.
    #[inline(always)]
    fn bits(depth: u32) -> u32 {
        depth
    }

    /// Widens by repeating the high bits below the low ones.
    #[inline(always)]
    fn pack(value: i32, bits: u32) -> Self {
        let value = value.clamp(0, (1 << bits) - 1) as u32;
        (value << (16 - bits) | value >> (2 * bits - 16)) as u16
    }

    #[inline(always)]
    fn from_max(value: u32) -> Self {
        value.min(Self::LARGEST) as u16
    }

    #[inline(always)]
    fn to_u32(self) -> u32 {
        self.into()
    }
}

/// A sample as the decoder stores it: a byte, or for more than 8 bits two in
/// native order.
pub(super) trait Sample: Copy {
    #[cfg_attr(
        not(any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )),
        expect(dead_code, reason = "only the vector kernels need it")
    )]
    const WIDE: bool;

    fn value(self) -> i32;

    #[cfg(target_arch = "x86_64")]
    fn bytes(row: &[Self]) -> &[u8];
}

impl Sample for u8 {
    const WIDE: bool = false;

    #[inline(always)]
    fn value(self) -> i32 {
        self.into()
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn bytes(row: &[Self]) -> &[u8] {
        row
    }
}

impl Sample for [u8; 2] {
    const WIDE: bool = true;

    #[inline(always)]
    fn value(self) -> i32 {
        u16::from_ne_bytes(self).into()
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn bytes(row: &[Self]) -> &[u8] {
        row.as_flattened()
    }
}

/// The code for rows with a matrix of luma weights. All kinds take the same
/// fixed-point steps as [`Conversion::rgb_matrix`] and so give the same
/// samples.
#[derive(Clone, Copy, Debug)]
enum Kernel {
    /// One pixel after the other.
    Portable,
    /// Sixteen pixels at a time.
    #[cfg(target_arch = "aarch64")]
    Neon,
    /// Four pixels at a time. Only for a processor that has SSE4.1.
    #[cfg(target_arch = "x86_64")]
    Sse41,
    /// Eight pixels at a time. Only for a processor that has AVX2.
    #[cfg(target_arch = "x86_64")]
    Avx2,
    /// Sixteen pixels at a time.
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    Simd128,
}

impl Kernel {
    /// The kernels this processor can run, the fastest first. A kernel that
    /// not every processor of its architecture can run comes from here only.
    fn on_this_host() -> impl Iterator<Item = Self> {
        #[cfg(target_arch = "aarch64")]
        let special = [Some(Self::Neon)];
        #[cfg(target_arch = "x86_64")]
        let special = [
            std::arch::is_x86_feature_detected!("avx2").then_some(Self::Avx2),
            std::arch::is_x86_feature_detected!("sse4.1").then_some(Self::Sse41),
        ];
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let special = [Some(Self::Simd128)];
        #[cfg(not(any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        let special: [Option<Self>; 1] = [None];
        // Miri does not run all of the instructions used.
        special
            .into_iter()
            .flatten()
            .filter(|_| !cfg!(any(avif_turbo_portable, miri)))
            .chain([Self::Portable])
    }

    fn best() -> Self {
        Self::on_this_host().next().unwrap_or(Self::Portable)
    }
}

/// Fixed-point YUV to RGB for one picture: 16 fractional bits, with the
/// range offsets and the scale to the output's bits folded in.
pub(super) struct Conversion<T> {
    matrix: Matrix,
    luma_offset: i32,
    chroma_offset: i32,
    luma_scale: i32,
    cr_to_r: i32,
    cb_to_g: i32,
    cr_to_g: i32,
    cb_to_b: i32,
    /// The bits of a converted value before it is packed.
    bits: u32,
    /// What converts most of a row.
    kernel: Kernel,
    output: PhantomData<T>,
}

const FRACTION_BITS: u32 = 16;
const ONE: f64 = (1u32 << FRACTION_BITS) as f64;

impl<T: Output> Conversion<T> {
    /// The conversion for a bit depth, range and matrix.
    pub fn of(depth: u8, full: bool, matrix: Matrix) -> Self {
        let depth = u32::from(depth);
        let max = f64::from((1u32 << depth) - 1);
        let shift = depth - 8;
        // Sample ranges: full spans 0..=max; limited puts black at 16 and
        // white at 235 (chroma 16..=240), scaled to the bit depth.
        let (luma_offset, luma_span, chroma_span) = if full {
            (0.0, max, max)
        } else {
            (
                f64::from(16u32 << shift),
                f64::from(219u32 << shift),
                f64::from(224u32 << shift),
            )
        };
        let chroma_offset = f64::from(128u32 << shift);
        let bits = T::bits(depth);
        let white = f64::from((1u32 << bits) - 1);
        let fixed = |value: f64| (value * ONE).round() as i32;
        // Identity and YCgCo use sums of whole samples: every plane has the
        // scale of luma, and the difference planes no factors of their own.
        let (red, blue) = match matrix {
            Matrix::Weights { red, blue } => (red, blue),
            Matrix::Identity | Matrix::YCgCo => (0.0, 0.0),
        };
        let green = 1.0 - red - blue;
        let chroma = white * 2.0 / chroma_span;
        Self {
            matrix,
            luma_offset: luma_offset as i32,
            chroma_offset: chroma_offset as i32,
            luma_scale: fixed(white / luma_span),
            cr_to_r: fixed(chroma * (1.0 - red)),
            cb_to_g: fixed(chroma * blue * (1.0 - blue) / green),
            cr_to_g: fixed(chroma * red * (1.0 - red) / green),
            cb_to_b: fixed(chroma * (1.0 - blue)),
            bits,
            kernel: Kernel::best(),
            output: PhantomData,
        }
    }

    /// One pixel, which the conversions of whole rows are held to.
    #[cfg(test)]
    fn rgb(&self, y: i32, cb: i32, cr: i32) -> [T; 3] {
        match self.matrix {
            Matrix::Identity => self.rgb_identity(y, cb, cr),
            Matrix::YCgCo => self.rgb_ycgco(y, cb, cr),
            Matrix::Weights { .. } => self.rgb_matrix(y, cb, cr),
        }
    }

    /// Green, blue and red as three planes, each with the luma range.
    #[inline(always)]
    fn rgb_identity(&self, green: i32, blue: i32, red: i32) -> [T; 3] {
        [red, green, blue].map(|value| self.grey(value))
    }

    /// Luma is half of green and a quarter of red and of blue. The first
    /// difference is half of green less the same quarters, the second half
    /// of red less half of blue.
    #[inline(always)]
    fn rgb_ycgco(&self, y: i32, cg: i32, co: i32) -> [T; 3] {
        let cg = cg - self.chroma_offset;
        let co = co - self.chroma_offset;
        [y - cg + co, y + cg, y - cg - co].map(|value| self.grey(value))
    }

    /// A sample with the luma range. A monochrome picture is this whatever
    /// its matrix.
    #[inline(always)]
    fn grey(&self, y: i32) -> T {
        self.round((y - self.luma_offset) * self.luma_scale)
    }

    /// A fixed-point value to the output.
    #[inline(always)]
    fn round(&self, value: i32) -> T {
        const ROUND: i32 = 1 << (FRACTION_BITS - 1);
        T::pack((value + ROUND) >> FRACTION_BITS, self.bits)
    }

    /// [`Self::rgb`] for a matrix of luma weights.
    #[inline(always)]
    fn rgb_matrix(&self, y: i32, cb: i32, cr: i32) -> [T; 3] {
        let luma = (y - self.luma_offset) * self.luma_scale;
        let cb = cb - self.chroma_offset;
        let cr = cr - self.chroma_offset;
        [
            self.round(luma + self.cr_to_r * cr),
            self.round(luma - self.cb_to_g * cb - self.cr_to_g * cr),
            self.round(luma + self.cb_to_b * cb),
        ]
    }
}

#[cfg(test)]
impl Conversion<u8> {
    /// [`Self::of`] for a matrix code that is known to be supported.
    fn new(depth: u8, full: bool, code: u16) -> Self {
        Self::of(depth, full, Matrix::from_code(code).unwrap())
    }
}

impl<T: Output> Conversion<T> {
    /// A row through the matrix, opaque, with chroma for each pixel. The
    /// kernel does whole blocks of pixels, and the rest go one by one.
    fn matrix_row<S: Sample>(&self, luma: &[S], cb: &[S], cr: &[S], pixels: &mut [[T; 4]]) {
        self.matrix_row_of::<S, false>(luma, cb, cr, pixels);
    }

    /// The same with a chroma sample for every two pixels.
    fn matrix_row_halved<S: Sample>(&self, luma: &[S], cb: &[S], cr: &[S], pixels: &mut [[T; 4]]) {
        self.matrix_row_of::<S, true>(luma, cb, cr, pixels);
    }

    #[inline(always)]
    fn matrix_row_of<S: Sample, const HALVED: bool>(
        &self,
        luma: &[S],
        cb: &[S],
        cr: &[S],
        pixels: &mut [[T; 4]],
    ) {
        let shift = usize::from(HALVED);
        let len = pixels.len();
        let chroma_len = len.div_ceil(1 << shift);
        let (luma, cb, cr) = (&luma[..len], &cb[..chroma_len], &cr[..chroma_len]);
        let done = match self.kernel {
            Kernel::Portable => 0,
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => self.matrix_row_neon::<S, HALVED>(luma, cb, cr, pixels),
            // SAFETY: the function is safe but for needing a processor with
            // SSE4.1. `Kernel::on_this_host`, the only place this kernel
            // comes from, gives it after finding that there is SSE4.1.
            #[cfg(target_arch = "x86_64")]
            Kernel::Sse41 => unsafe { self.matrix_row_sse41::<S, HALVED>(luma, cb, cr, pixels) },
            // SAFETY: as above, with AVX2.
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => unsafe { self.matrix_row_avx2::<S, HALVED>(luma, cb, cr, pixels) },
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            Kernel::Simd128 => self.matrix_row_simd128::<S, HALVED>(luma, cb, cr, pixels),
        };
        each_pixel(
            &luma[done..],
            [&cb[done >> shift..], &cr[done >> shift..]],
            HALVED,
            &mut pixels[done..],
            |y: S, cb: S, cr: S| self.rgb_matrix(y.value(), cb.value(), cr.value()),
        );
    }

    /// The whole sixteen-pixel blocks of a row; returns how many pixels it
    /// wrote. `luma` has a sample for each of `pixels`, and so do `cb` and
    /// `cr`, or with `HALVED` one for every two.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn matrix_row_neon<S: Sample, const HALVED: bool>(
        &self,
        luma: &[S],
        cb: &[S],
        cr: &[S],
        pixels: &mut [[T; 4]],
    ) -> usize {
        use std::arch::aarch64::*;
        const ROUND: i32 = 1 << (FRACTION_BITS - 1);
        let blocks = pixels.len() / 16;
        let chroma_len = if HALVED { blocks * 8 } else { blocks * 16 };
        assert!(luma.len() >= blocks * 16);
        assert!(cb.len() >= chroma_len && cr.len() >= chroma_len);
        // SAFETY: NEON is part of the ARM64 baseline. `at + 16` is at most
        // `blocks * 16`. Each block reads 16 samples of `luma` at `at` and
        // writes 16 pixels to `pixels` at `at`, whose lengths are at least
        // `blocks * 16`. Of `cb` and `cr` it reads 16 samples at `at`, or
        // with `HALVED` 8 samples at `at / 2`, which ends at `blocks * 8` at
        // most; the lengths of both were checked against that. A sample is
        // two bytes if `S::WIDE` and else one, and that is what the loads
        // take it for, which need no alignment. A pixel is four bytes or
        // four `u16`s: `T` is no other type, and its size tells which.
        unsafe {
            let luma_offset = vdupq_n_s16(self.luma_offset as i16);
            let chroma_offset = vdupq_n_s16(self.chroma_offset as i16);
            let luma_scale = vdupq_n_s32(self.luma_scale);
            let cr_to_r = vdupq_n_s32(self.cr_to_r);
            let cb_to_g = vdupq_n_s32(self.cb_to_g);
            let cr_to_g = vdupq_n_s32(self.cr_to_g);
            let cb_to_b = vdupq_n_s32(self.cb_to_b);
            let round = vdupq_n_s32(ROUND);
            let most = vdupq_n_u16(((1_u32 << self.bits) - 1) as u16);
            // As in the `pack` of `u16`; a negative shift is to the right.
            let up = vdupq_n_s16(16 - self.bits as i16);
            let down = vdupq_n_s16(16 - 2 * self.bits as i16);
            // Sixteen samples as two halves of 16 bits each.
            let whole = |plane: &[S], at: usize| {
                let from = plane.as_ptr().add(at);
                if S::WIDE {
                    let from = from.cast::<u16>();
                    [vld1q_u16(from), vld1q_u16(from.add(8))]
                } else {
                    let bytes = vld1q_u8(from.cast::<u8>());
                    [vmovl_u8(vget_low_u8(bytes)), vmovl_high_u8(bytes)]
                }
            };
            // The chroma of sixteen pixels.
            let chroma = |plane: &[S], at: usize| {
                if HALVED {
                    let from = plane.as_ptr().add(at / 2);
                    let half = if S::WIDE {
                        vld1q_u16(from.cast::<u16>())
                    } else {
                        vmovl_u8(vld1_u8(from.cast::<u8>()))
                    };
                    [vzip1q_u16(half, half), vzip2q_u16(half, half)]
                } else {
                    whole(plane, at)
                }
            };
            // Less the offset, as four i32x4.
            let widen = |[low, high]: [uint16x8_t; 2], offset: int16x8_t| {
                let low = vsubq_s16(vreinterpretq_s16_u16(low), offset);
                let high = vsubq_s16(vreinterpretq_s16_u16(high), offset);
                [
                    vmovl_s16(vget_low_s16(low)),
                    vmovl_high_s16(low),
                    vmovl_s16(vget_low_s16(high)),
                    vmovl_high_s16(high),
                ]
            };
            // (value + ROUND) >> FRACTION_BITS, held to 0..=65535.
            let pack = |v: [int32x4_t; 4]| {
                let shifted = v.map(|value| vshrq_n_s32::<16>(vaddq_s32(value, round)));
                [
                    vqmovun_high_s32(vqmovun_s32(shifted[0]), shifted[1]),
                    vqmovun_high_s32(vqmovun_s32(shifted[2]), shifted[3]),
                ]
            };
            for block in 0..blocks {
                let at = block * 16;
                let l = widen(whole(luma, at), luma_offset);
                let b = widen(chroma(cb, at), chroma_offset);
                let r = widen(chroma(cr, at), chroma_offset);
                let l = l.map(|value| vmulq_s32(value, luma_scale));
                let red = pack(std::array::from_fn(|i| vmlaq_s32(l[i], r[i], cr_to_r)));
                let green = pack(std::array::from_fn(|i| {
                    vmlsq_s32(vmlsq_s32(l[i], b[i], cb_to_g), r[i], cr_to_g)
                }));
                let blue = pack(std::array::from_fn(|i| vmlaq_s32(l[i], b[i], cb_to_b)));
                let out = pixels.as_mut_ptr().add(at);
                if size_of::<T>() == 1 {
                    let [red, green, blue] = [red, green, blue]
                        .map(|[low, high]| vqmovn_high_u16(vqmovn_u16(low), high));
                    let rgba = uint8x16x4_t(red, green, blue, vdupq_n_u8(255));
                    vst4q_u8(out.cast::<u8>(), rgba);
                } else {
                    for half in 0..2 {
                        let [red, green, blue] = [red, green, blue].map(|channel| {
                            let value = vminq_u16(channel[half], most);
                            vorrq_u16(vshlq_u16(value, up), vshlq_u16(value, down))
                        });
                        let rgba = uint16x8x4_t(red, green, blue, vdupq_n_u16(u16::MAX));
                        vst4q_u16(out.add(half * 8).cast::<u16>(), rgba);
                    }
                }
            }
        }
        blocks * 16
    }

    /// The whole sixteen-pixel blocks of a row; returns how many pixels it
    /// wrote. `luma` has a sample for each of `pixels`, and so do `cb` and
    /// `cr`, or with `HALVED` one for every two.
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[inline(always)]
    fn matrix_row_simd128<S: Sample, const HALVED: bool>(
        &self,
        luma: &[S],
        cb: &[S],
        cr: &[S],
        pixels: &mut [[T; 4]],
    ) -> usize {
        use std::arch::wasm32::*;
        const ROUND: i32 = 1 << (FRACTION_BITS - 1);
        let blocks = pixels.len() / 16;
        let chroma_len = if HALVED { blocks * 8 } else { blocks * 16 };
        assert!(luma.len() >= blocks * 16);
        assert!(cb.len() >= chroma_len && cr.len() >= chroma_len);
        let most = u16x8_splat(((1_u32 << self.bits) - 1) as u16);
        // As in the `pack` of `u16`.
        let (up, down) = (16 - self.bits, (2 * self.bits).saturating_sub(16));
        let scale = [
            self.luma_scale,
            self.cr_to_r,
            self.cb_to_g,
            self.cr_to_g,
            self.cb_to_b,
        ];
        let [luma_scale, cr_to_r, cb_to_g, cr_to_g, cb_to_b] = scale.map(|by| i32x4_splat(by));
        let luma_offset = i16x8_splat(self.luma_offset as i16);
        let chroma_offset = i16x8_splat(self.chroma_offset as i16);
        // Less the offset, as four i32x4.
        let widen = |halves: [v128; 2], offset: v128| {
            let [low, high] = halves.map(|half| i16x8_sub(half, offset));
            [
                i32x4_extend_low_i16x8(low),
                i32x4_extend_high_i16x8(low),
                i32x4_extend_low_i16x8(high),
                i32x4_extend_high_i16x8(high),
            ]
        };
        // (value + ROUND) >> FRACTION_BITS, held to 0..=65535.
        let pack = |v: [v128; 4]| {
            let round = i32x4_splat(ROUND);
            let v = v.map(|value| i32x4_shr(i32x4_add(value, round), FRACTION_BITS));
            [
                u16x8_narrow_i32x4(v[0], v[1]),
                u16x8_narrow_i32x4(v[2], v[3]),
            ]
        };
        for block in 0..blocks {
            let at = block * 16;
            // SAFETY: `at + 16` is at most `blocks * 16`. The loads take 16
            // samples of `luma` at `at`, whose length was checked against
            // that. Of `cb` and `cr` they take 16 samples at `at`, or with
            // `HALVED` 8 samples at `at / 2`, which end at `chroma_len` at
            // most, and that was checked too. A sample is two bytes if
            // `S::WIDE` and else one, and that is what the loads take it
            // for, which need no alignment.
            let [l, b, r] = unsafe {
                // Sixteen samples as two halves of 16 bits each.
                let whole = |plane: &[S], at: usize| {
                    let from = plane.as_ptr().add(at).cast::<v128>();
                    if S::WIDE {
                        [v128_load(from), v128_load(from.add(1))]
                    } else {
                        let bytes = v128_load(from);
                        [
                            u16x8_extend_low_u8x16(bytes),
                            u16x8_extend_high_u8x16(bytes),
                        ]
                    }
                };
                // The chroma of sixteen pixels.
                let chroma = |plane: &[S], at: usize| {
                    if HALVED {
                        let from = plane.as_ptr().add(at / 2);
                        let half = if S::WIDE {
                            v128_load(from.cast())
                        } else {
                            u16x8_load_extend_u8x8(from.cast())
                        };
                        [
                            i16x8_shuffle::<0, 0, 1, 1, 2, 2, 3, 3>(half, half),
                            i16x8_shuffle::<4, 4, 5, 5, 6, 6, 7, 7>(half, half),
                        ]
                    } else {
                        whole(plane, at)
                    }
                };
                [whole(luma, at), chroma(cb, at), chroma(cr, at)]
            };
            let l = widen(l, luma_offset).map(|value| i32x4_mul(value, luma_scale));
            let b = widen(b, chroma_offset);
            let r = widen(r, chroma_offset);
            let red = pack(std::array::from_fn(|i| {
                i32x4_add(l[i], i32x4_mul(r[i], cr_to_r))
            }));
            let green = pack(std::array::from_fn(|i| {
                let blue = i32x4_mul(b[i], cb_to_g);
                i32x4_sub(i32x4_sub(l[i], blue), i32x4_mul(r[i], cr_to_g))
            }));
            let blue = pack(std::array::from_fn(|i| {
                i32x4_add(l[i], i32x4_mul(b[i], cb_to_b))
            }));
            let pixels = &mut pixels[at..][..16];
            if size_of::<T>() == 1 {
                let bytes = [red, green, blue].map(|[low, high]| {
                    // Narrowing takes what it is given to have a sign.
                    let [low, high] = [low, high].map(|v| u16x8_min(v, most));
                    u8x16_narrow_i16x8(low, high)
                });
                let [red, green, blue] = bytes;
                let opaque = u8x16_splat(u8::MAX);
                let red_green = [
                    i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(
                        red, green,
                    ),
                    i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                        red, green,
                    ),
                ];
                let blue_alpha = [
                    i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(
                        blue, opaque,
                    ),
                    i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                        blue, opaque,
                    ),
                ];
                let rgba = [0, 1].map(|half| {
                    let (rg, ba) = (red_green[half], blue_alpha[half]);
                    [
                        i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(rg, ba),
                        i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(rg, ba),
                    ]
                });
                // SAFETY: These are 16 pixels of four bytes: `T` is `u8` or
                // `u16`, and its size tells which. Every pattern of bits is a
                // value of either, and no alignment is needed.
                unsafe {
                    pixels
                        .as_mut_ptr()
                        .cast::<[[v128; 2]; 2]>()
                        .write_unaligned(rgba)
                };
            } else {
                for (half, pixels) in pixels.chunks_exact_mut(8).enumerate() {
                    let [red, green, blue] = [red, green, blue].map(|channel| {
                        let value = u16x8_min(channel[half], most);
                        v128_or(i16x8_shl(value, up), u16x8_shr(value, down))
                    });
                    let opaque = u16x8_splat(u16::MAX);
                    let rgba = [
                        i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(red, green),
                        i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(red, green),
                        i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(blue, opaque),
                        i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(blue, opaque),
                    ];
                    let rgba = [(rgba[0], rgba[2]), (rgba[1], rgba[3])].map(|(rg, ba)| {
                        [
                            i32x4_shuffle::<0, 4, 1, 5>(rg, ba),
                            i32x4_shuffle::<2, 6, 3, 7>(rg, ba),
                        ]
                    });
                    // SAFETY: As above, with 8 pixels of four `u16`s.
                    unsafe {
                        pixels
                            .as_mut_ptr()
                            .cast::<[[v128; 2]; 2]>()
                            .write_unaligned(rgba)
                    };
                }
            }
        }
        blocks * 16
    }

    /// The whole four-pixel blocks of a row; returns how many pixels it
    /// wrote. The slices are as in [`Self::matrix_row_of`].
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse4.1")]
    fn matrix_row_sse41<S: Sample, const HALVED: bool>(
        &self,
        luma: &[S],
        cb: &[S],
        cr: &[S],
        pixels: &mut [[T; 4]],
    ) -> usize {
        use std::arch::x86_64::*;
        const ROUND: i32 = 1 << (FRACTION_BITS - 1);
        let luma_offset = _mm_set1_epi32(self.luma_offset);
        let chroma_offset = _mm_set1_epi32(self.chroma_offset);
        let luma_scale = _mm_set1_epi32(self.luma_scale);
        let cr_to_r = _mm_set1_epi32(self.cr_to_r);
        let cb_to_g = _mm_set1_epi32(self.cb_to_g);
        let cr_to_g = _mm_set1_epi32(self.cr_to_g);
        let cb_to_b = _mm_set1_epi32(self.cb_to_b);
        let round = _mm_set1_epi32(ROUND);
        let most = (1 << self.bits) - 1;
        let opaque = _mm_set1_epi32(most);
        let most = _mm_set1_epi16(most as i16);
        // As in the `pack` of `u16`.
        let up = _mm_cvtsi32_si128(16 - self.bits as i32);
        let down = _mm_cvtsi32_si128(2 * self.bits as i32 - 16);
        // From four of red, blue, green and alpha to four pixels.
        let order = _mm_setr_epi8(0, 8, 4, 12, 1, 9, 5, 13, 2, 10, 6, 14, 3, 11, 7, 15);
        let (luma, cb, cr) = (S::bytes(luma), S::bytes(cb), S::bytes(cr));
        // Four samples of a plane, and two of them twice each.
        let whole = |plane: &[u8], block: usize| {
            if S::WIDE {
                let four = plane.as_chunks::<8>().0[block];
                _mm_cvtepu16_epi32(_mm_cvtsi64_si128(i64::from_le_bytes(four)))
            } else {
                let four = plane.as_chunks::<4>().0[block];
                _mm_cvtepu8_epi32(_mm_cvtsi32_si128(i32::from_le_bytes(four)))
            }
        };
        let halved = |plane: &[u8], block: usize| {
            if S::WIDE {
                let two = plane.as_chunks::<4>().0[block];
                let half = _mm_cvtsi32_si128(i32::from_le_bytes(two));
                _mm_cvtepu16_epi32(_mm_unpacklo_epi16(half, half))
            } else {
                let two = plane.as_chunks::<2>().0[block];
                let half = _mm_cvtsi32_si128(u16::from_le_bytes(two).into());
                _mm_cvtepu8_epi32(_mm_unpacklo_epi8(half, half))
            }
        };
        // The chroma of a block, less its offset.
        let chroma = |plane: &[u8], block: usize| {
            let samples = if HALVED {
                halved(plane, block)
            } else {
                whole(plane, block)
            };
            _mm_sub_epi32(samples, chroma_offset)
        };
        let blocks = pixels.as_chunks_mut::<4>().0;
        let done = blocks.len() * 4;
        for (block, out) in blocks.iter_mut().enumerate() {
            let luma = _mm_sub_epi32(whole(luma, block), luma_offset);
            let luma = _mm_add_epi32(_mm_mullo_epi32(luma, luma_scale), round);
            let (cb, cr) = (chroma(cb, block), chroma(cr, block));
            let red = _mm_add_epi32(luma, _mm_mullo_epi32(cr, cr_to_r));
            let green = _mm_sub_epi32(luma, _mm_mullo_epi32(cb, cb_to_g));
            let green = _mm_sub_epi32(green, _mm_mullo_epi32(cr, cr_to_g));
            let blue = _mm_add_epi32(luma, _mm_mullo_epi32(cb, cb_to_b));
            let red = _mm_srai_epi32::<16>(red);
            let green = _mm_srai_epi32::<16>(green);
            let blue = _mm_srai_epi32::<16>(blue);
            let out = out.as_mut_ptr().cast::<__m128i>();
            if size_of::<T>() == 1 {
                // Four bytes of red, of blue, of green and of alpha. Both
                // steps hold a value that does not fit to the nearest one
                // that does, which clamps it to 0..=255.
                let planar =
                    _mm_packus_epi16(_mm_packs_epi32(red, blue), _mm_packs_epi32(green, opaque));
                let rgba = _mm_shuffle_epi8(planar, order);
                // SAFETY: `out` was a unique borrow of 4 pixels of 4 bytes,
                // the 16 bytes that are written, and the store needs no
                // alignment.
                unsafe { _mm_storeu_si128(out, rgba) };
            } else {
                // The step to 16 bits holds a value to 0..=65535.
                let widened = |low, high| {
                    let value = _mm_min_epu16(_mm_packus_epi32(low, high), most);
                    _mm_or_si128(_mm_sll_epi16(value, up), _mm_srl_epi16(value, down))
                };
                let (red_blue, green_alpha) = (widened(red, blue), widened(green, opaque));
                let red_green = _mm_unpacklo_epi16(red_blue, green_alpha);
                let blue_alpha = _mm_unpackhi_epi16(red_blue, green_alpha);
                // SAFETY: `T` is `u8` or `u16`, and here not the first, so
                // `out` was a unique borrow of 4 pixels of 8 bytes, the 32
                // bytes that are written. The stores need no alignment.
                unsafe {
                    _mm_storeu_si128(out, _mm_unpacklo_epi32(red_green, blue_alpha));
                    _mm_storeu_si128(out.add(1), _mm_unpackhi_epi32(red_green, blue_alpha));
                }
            }
        }
        done
    }

    /// The whole eight-pixel blocks of a row; returns how many pixels it
    /// wrote. The slices are as in [`Self::matrix_row_of`].
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn matrix_row_avx2<S: Sample, const HALVED: bool>(
        &self,
        luma: &[S],
        cb: &[S],
        cr: &[S],
        pixels: &mut [[T; 4]],
    ) -> usize {
        use std::arch::x86_64::*;
        const ROUND: i32 = 1 << (FRACTION_BITS - 1);
        let luma_offset = _mm256_set1_epi32(self.luma_offset);
        let chroma_offset = _mm256_set1_epi32(self.chroma_offset);
        let luma_scale = _mm256_set1_epi32(self.luma_scale);
        let cr_to_r = _mm256_set1_epi32(self.cr_to_r);
        let cb_to_g = _mm256_set1_epi32(self.cb_to_g);
        let cr_to_g = _mm256_set1_epi32(self.cr_to_g);
        let cb_to_b = _mm256_set1_epi32(self.cb_to_b);
        let round = _mm256_set1_epi32(ROUND);
        let most = (1 << self.bits) - 1;
        let opaque = _mm256_set1_epi32(most);
        let most = _mm256_set1_epi16(most as i16);
        // As in the `pack` of `u16`.
        let up = _mm_cvtsi32_si128(16 - self.bits as i32);
        let down = _mm_cvtsi32_si128(2 * self.bits as i32 - 16);
        // From four of red, blue, green and alpha to four pixels, in each half.
        let order = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            0, 8, 4, 12, 1, 9, 5, 13, 2, 10, 6, 14, 3, 11, 7, 15,
        ));
        let (luma, cb, cr) = (S::bytes(luma), S::bytes(cb), S::bytes(cr));
        // Eight samples of a plane, and four of them twice each.
        let whole = |plane: &[u8], block: usize| {
            if S::WIDE {
                let eight = &plane.as_chunks::<16>().0[block];
                // SAFETY: the 16 bytes that are read are those borrowed, and
                // the load needs no alignment.
                let eight = unsafe { _mm_loadu_si128(eight.as_ptr().cast::<__m128i>()) };
                _mm256_cvtepu16_epi32(eight)
            } else {
                let eight = plane.as_chunks::<8>().0[block];
                _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(i64::from_le_bytes(eight)))
            }
        };
        let halved = |plane: &[u8], block: usize| {
            if S::WIDE {
                let four = plane.as_chunks::<8>().0[block];
                let half = _mm_cvtsi64_si128(i64::from_le_bytes(four));
                _mm256_cvtepu16_epi32(_mm_unpacklo_epi16(half, half))
            } else {
                let four = plane.as_chunks::<4>().0[block];
                let half = _mm_cvtsi32_si128(i32::from_le_bytes(four));
                _mm256_cvtepu8_epi32(_mm_unpacklo_epi8(half, half))
            }
        };
        // The chroma of a block, less its offset.
        let chroma = |plane: &[u8], block: usize| {
            let samples = if HALVED {
                halved(plane, block)
            } else {
                whole(plane, block)
            };
            _mm256_sub_epi32(samples, chroma_offset)
        };
        let blocks = pixels.as_chunks_mut::<8>().0;
        let done = blocks.len() * 8;
        for (block, out) in blocks.iter_mut().enumerate() {
            let luma = _mm256_sub_epi32(whole(luma, block), luma_offset);
            let luma = _mm256_add_epi32(_mm256_mullo_epi32(luma, luma_scale), round);
            let (cb, cr) = (chroma(cb, block), chroma(cr, block));
            let red = _mm256_add_epi32(luma, _mm256_mullo_epi32(cr, cr_to_r));
            let green = _mm256_sub_epi32(luma, _mm256_mullo_epi32(cb, cb_to_g));
            let green = _mm256_sub_epi32(green, _mm256_mullo_epi32(cr, cr_to_g));
            let blue = _mm256_add_epi32(luma, _mm256_mullo_epi32(cb, cb_to_b));
            let red = _mm256_srai_epi32::<16>(red);
            let green = _mm256_srai_epi32::<16>(green);
            let blue = _mm256_srai_epi32::<16>(blue);
            let out = out.as_mut_ptr().cast::<__m256i>();
            // Up to the last step for 16 bits, all of this does the same in
            // each half of the vector, which holds four pixels.
            if size_of::<T>() == 1 {
                // Both steps hold a value that does not fit to the nearest
                // one that does, which clamps it to 0..=255.
                let planar = _mm256_packus_epi16(
                    _mm256_packs_epi32(red, blue),
                    _mm256_packs_epi32(green, opaque),
                );
                let rgba = _mm256_shuffle_epi8(planar, order);
                // SAFETY: `out` was a unique borrow of 8 pixels of 4 bytes,
                // the 32 bytes that are written, and the store needs no
                // alignment.
                unsafe { _mm256_storeu_si256(out, rgba) };
            } else {
                // The step to 16 bits holds a value to 0..=65535.
                let widened = |low, high| {
                    let value = _mm256_min_epu16(_mm256_packus_epi32(low, high), most);
                    _mm256_or_si256(_mm256_sll_epi16(value, up), _mm256_srl_epi16(value, down))
                };
                let (red_blue, green_alpha) = (widened(red, blue), widened(green, opaque));
                let red_green = _mm256_unpacklo_epi16(red_blue, green_alpha);
                let blue_alpha = _mm256_unpackhi_epi16(red_blue, green_alpha);
                // The first two pixels of each half, and the last two.
                let first = _mm256_unpacklo_epi32(red_green, blue_alpha);
                let last = _mm256_unpackhi_epi32(red_green, blue_alpha);
                // SAFETY: `T` is `u8` or `u16`, and here not the first, so
                // `out` was a unique borrow of 8 pixels of 8 bytes, the 64
                // bytes that are written. The stores need no alignment.
                unsafe {
                    _mm256_storeu_si256(out, _mm256_permute2x128_si256::<0x20>(first, last));
                    _mm256_storeu_si256(out.add(1), _mm256_permute2x128_si256::<0x31>(first, last));
                }
            }
        }
        done
    }

    /// An opaque row of any kind; no chroma makes it grey.
    fn row<S: Sample>(&self, luma: &[S], chroma: Option<([&[S]; 2], bool)>, pixels: &mut [[T; 4]]) {
        match (self.matrix, chroma, self.kernel) {
            (Matrix::Weights { .. }, Some(([cb, cr], false)), _) => {
                self.matrix_row(luma, cb, cr, pixels);
            }
            (Matrix::Weights { .. }, Some(([cb, cr], true)), _) => {
                self.matrix_row_halved(luma, cb, cr, pixels);
            }
            // SAFETY: the function is safe but for needing a processor with
            // AVX2, and this kernel is only there on one.
            #[cfg(target_arch = "x86_64")]
            (_, _, Kernel::Avx2) => unsafe { self.sums_avx2(luma, chroma, pixels) },
            // SAFETY: as above, with SSE4.1.
            #[cfg(target_arch = "x86_64")]
            (_, _, Kernel::Sse41) => unsafe { self.sums_sse41(luma, chroma, pixels) },
            _ => self.sums(luma, chroma, pixels),
        }
    }

    /// [`Self::sums`], compiled for AVX2.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn sums_avx2<S: Sample>(
        &self,
        luma: &[S],
        chroma: Option<([&[S]; 2], bool)>,
        pixels: &mut [[T; 4]],
    ) {
        self.sums(luma, chroma, pixels);
    }

    /// [`Self::sums`], compiled for SSE4.1.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse4.1")]
    fn sums_sse41<S: Sample>(
        &self,
        luma: &[S],
        chroma: Option<([&[S]; 2], bool)>,
        pixels: &mut [[T; 4]],
    ) {
        self.sums(luma, chroma, pixels);
    }

    /// An opaque row without a matrix of luma weights: grey, or of sums of
    /// whole samples. The kind is chosen once per row, so the loop bodies have
    /// no branch and the compiler can vectorise them.
    #[inline(always)]
    fn sums<S: Sample>(
        &self,
        luma: &[S],
        chroma: Option<([&[S]; 2], bool)>,
        pixels: &mut [[T; 4]],
    ) {
        let Some((chroma, halved)) = chroma else {
            let opaque = T::from_max(T::LARGEST);
            for (pixel, &y) in pixels.iter_mut().zip(luma) {
                let grey = self.grey(y.value());
                *pixel = [grey, grey, grey, opaque];
            }
            return;
        };
        if self.matrix == Matrix::YCgCo {
            each_pixel(luma, chroma, halved, pixels, |y: S, cb: S, cr: S| {
                self.rgb_ycgco(y.value(), cb.value(), cr.value())
            });
        } else {
            each_pixel(luma, chroma, halved, pixels, |y: S, cb: S, cr: S| {
                self.rgb_identity(y.value(), cb.value(), cr.value())
            });
        }
    }
}

/// An opaque row through `rgb`. Chroma has a sample for each pixel, or when it
/// is `halved` one for every two.
#[inline(always)]
fn each_pixel<T: Output, S: Copy>(
    luma: &[S],
    [cb, cr]: [&[S]; 2],
    halved: bool,
    pixels: &mut [[T; 4]],
    rgb: impl Fn(S, S, S) -> [T; 3],
) {
    let opaque = T::from_max(T::LARGEST);
    let convert = |pixel: &mut [T; 4], y, cb, cr| {
        let [red, green, blue] = rgb(y, cb, cr);
        *pixel = [red, green, blue, opaque];
    };
    if halved {
        let chroma = cb.iter().zip(cr);
        for ((pair, luma), (&cb, &cr)) in pixels.chunks_mut(2).zip(luma.chunks(2)).zip(chroma) {
            for (pixel, &y) in pair.iter_mut().zip(luma) {
                convert(pixel, y, cb, cr);
            }
        }
    } else {
        for (((pixel, &y), &cb), &cr) in pixels.iter_mut().zip(luma).zip(cb).zip(cr) {
            convert(pixel, y, cb, cr);
        }
    }
}

/// The planes of a picture or of some of its rows, borrowed from the decoder.
pub(super) struct Planes<'a> {
    luma: &'a [u8],
    cb: &'a [u8],
    cr: &'a [u8],
    luma_stride: usize,
    chroma_stride: usize,
    /// Horizontal and vertical chroma subsampling shifts; `None` for
    /// monochrome.
    chroma_shift: Option<(usize, usize)>,
    high_bit_depth: bool,
}

impl<'a> Planes<'a> {
    pub fn of(picture: &'a Planar) -> Result<Self, DecodeError> {
        Self::new(
            (picture.width() as usize, picture.height() as usize),
            picture.bit_depth(),
            picture.pixel_layout(),
            |component| (picture.plane(component), picture.stride(component)),
        )
    }

    /// Row 0 is the first of `rows`.
    pub fn of_rows(rows: &'a Rows<'_>) -> Result<Self, DecodeError> {
        Self::new(
            (rows.width() as usize, rows.rows().len()),
            rows.bit_depth(),
            rows.pixel_layout(),
            |component| (rows.plane(component), rows.stride(component)),
        )
    }

    /// Row 0 is the first of `rows`.
    pub fn of_coded(rows: &'a CodedRows<'_>) -> Result<Self, DecodeError> {
        let layout = match rows.layout() {
            Layout::I400 => PixelLayout::I400,
            Layout::I420 => PixelLayout::I420,
            Layout::I422 => PixelLayout::I422,
            Layout::I444 => PixelLayout::I444,
        };
        Self::new(
            (rows.width() as usize, rows.rows().len()),
            rows.bit_depth().into(),
            layout,
            |component| {
                let channel = match component {
                    PlanarImageComponent::Y if rows.is_alpha() => Channel::Alpha,
                    PlanarImageComponent::Y => Channel::Luma,
                    PlanarImageComponent::U => Channel::Cb,
                    PlanarImageComponent::V => Channel::Cr,
                };
                let Some(plane) = rows.plane(channel) else {
                    return (&[], 0);
                };
                let stride = plane.stride() as u32;
                match plane.samples() {
                    Samples::U8(samples) => (samples, stride),
                    Samples::U16(samples) => (samples.as_bytes(), stride * 2),
                }
            },
        )
    }

    fn new(
        (width, height): (usize, usize),
        bit_depth: usize,
        layout: PixelLayout,
        plane: impl Fn(PlanarImageComponent) -> (&'a [u8], u32),
    ) -> Result<Self, DecodeError> {
        let high_bit_depth = bit_depth > 8;
        let bytes_per_sample = if high_bit_depth { 2 } else { 1 };
        let chroma_shift = match layout {
            PixelLayout::I400 => None,
            PixelLayout::I420 => Some((1, 1)),
            PixelLayout::I422 => Some((1, 0)),
            PixelLayout::I444 => Some((0, 0)),
        };
        // A plane, checked to cover its samples on each of its rows.
        let checked = |component, width: usize, height: usize| {
            let (samples, stride) = plane(component);
            let (stride, row) = (stride as usize, width * bytes_per_sample);
            let len = match height {
                0 => 0,
                height => stride * (height - 1) + row,
            };
            samples
                .get(..len)
                .filter(|_| stride >= row)
                .map(|samples| (samples, stride))
                .ok_or(DecodeError::from(Av1Error::Planes))
        };
        let (luma, luma_stride) = checked(PlanarImageComponent::Y, width, height)?;
        let ((cb, chroma_stride), (cr, _)) = match chroma_shift {
            Some((shift_x, shift_y)) => {
                let (width, height) = (width.div_ceil(1 << shift_x), height.div_ceil(1 << shift_y));
                (
                    checked(PlanarImageComponent::U, width, height)?,
                    checked(PlanarImageComponent::V, width, height)?,
                )
            }
            None => ((&[][..], 0), (&[][..], 0)),
        };
        Ok(Self {
            luma,
            cb,
            cr,
            luma_stride,
            chroma_stride,
            chroma_shift,
            high_bit_depth,
        })
    }

    /// The bytes of the first `len` luma samples of row `y`.
    fn luma_row(&self, y: usize, len: usize) -> &'a [u8] {
        let size = usize::from(self.high_bit_depth) + 1;
        &self.luma[y * self.luma_stride..][..len * size]
    }

    /// The bytes of the chroma samples that go with those, and whether each
    /// goes with two pixels; `None` for monochrome.
    fn chroma_row(&self, y: usize, len: usize) -> Option<([&'a [u8]; 2], bool)> {
        let (shift_x, shift_y) = self.chroma_shift?;
        let size = usize::from(self.high_bit_depth) + 1;
        let start = (y >> shift_y) * self.chroma_stride;
        let len = len.div_ceil(1 << shift_x) * size;
        let rows = [self.cb, self.cr].map(|plane| &plane[start..][..len]);
        Some((rows, shift_x == 1))
    }

    /// The chroma subsampling, horizontal and vertical; `None` for
    /// monochrome.
    pub fn subsampling(&self) -> Option<(bool, bool)> {
        self.chroma_shift
            .map(|(horizontal, vertical)| (horizontal == 1, vertical == 1))
    }

    /// One output row, RGB only; alpha is set opaque here and replaced by
    /// the alpha plane when there is one. `row` may be narrower than the
    /// planes: a grid cuts its last column. Subsampled chroma is taken from
    /// the nearest sample.
    pub fn convert_row<T: Output>(&self, conversion: &Conversion<T>, y: usize, row: &mut [T]) {
        let pixels = row.as_chunks_mut::<4>().0;
        let luma = self.luma_row(y, pixels.len());
        let chroma = self.chroma_row(y, pixels.len());
        if self.high_bit_depth {
            let chroma =
                chroma.map(|(rows, halved)| (rows.map(|row| row.as_chunks::<2>().0), halved));
            conversion.row(luma.as_chunks::<2>().0, chroma, pixels);
        } else {
            conversion.row(luma, chroma, pixels);
        }
    }

    /// The luma of an alpha picture into every fourth sample of `row`.
    pub fn alpha_row<T: Output>(&self, scale: &AlphaScale, y: usize, row: &mut [T]) {
        let pixels = row.as_chunks_mut::<4>().0;
        let len = pixels.len();
        self.scaled_luma(scale, y, len, pixels.iter_mut().map(|pixel| &mut pixel[3]));
    }

    /// The same into every sample of `row`.
    pub fn alpha_samples<T: Output>(&self, scale: &AlphaScale, y: usize, row: &mut [T]) {
        self.scaled_luma(scale, y, row.len(), row.iter_mut());
    }

    /// The first `len` luma samples of row `y`, each into one of `out`.
    #[inline(always)]
    fn scaled_luma<'o, T: Output + 'o>(
        &self,
        scale: &AlphaScale,
        y: usize,
        len: usize,
        out: impl Iterator<Item = &'o mut T>,
    ) {
        let luma = self.luma_row(y, len);
        if self.high_bit_depth {
            for (out, &sample) in out.zip(luma.as_chunks::<2>().0) {
                *out = scale.scaled(sample.value());
            }
        } else if scale.offset == 0 {
            // Full range in 8 bits is the value itself, without a division.
            for (out, &sample) in out.zip(luma) {
                *out = T::pack(sample.into(), T::bits(8));
            }
        } else {
            for (out, &sample) in out.zip(luma) {
                *out = scale.scaled(sample.into());
            }
        }
    }
}

/// Alpha samples of one bit depth and range, to the output.
pub(super) struct AlphaScale {
    depth: u32,
    offset: u32,
    span: u32,
}

impl AlphaScale {
    pub fn new(depth: u8, full: bool) -> Self {
        let shift = u32::from(depth).saturating_sub(8);
        let (offset, span) = if full {
            (0, (1 << depth) - 1)
        } else {
            (16 << shift, 219 << shift)
        };
        Self {
            depth: depth.into(),
            offset,
            span,
        }
    }

    #[inline(always)]
    fn scaled<T: Output>(&self, sample: i32) -> T {
        let value = (sample as u32).saturating_sub(self.offset).min(self.span);
        let bits = T::bits(self.depth);
        let most = (1 << bits) - 1;
        // A division the compiler can vectorise, and exact when cut to a whole
        // number: the dividend has less than 24 bits, and a quotient of at
        // most 4,095 that is not whole is at least 1/4,095 off one, where
        // rounding moves it by 1/8,192 at most.
        let value = (value * most + self.span / 2) as f32 / self.span as f32;
        T::pack(value as i32, bits)
    }
}

/// Multiplies each RGBA pixel's colour by its alpha, in place.
pub(super) fn premultiply<T: Output>(out: &mut [T]) {
    #[inline(always)]
    fn pixel<T: Output>(pixel: &mut [T; 4]) {
        let alpha = pixel[3].to_u32();
        for channel in &mut pixel[..3] {
            let value = channel.to_u32() * alpha + T::LARGEST / 2;
            *channel = T::from_max(divided_by_largest::<T>(value));
        }
        // It is the same, but a store without gaps can be vectorised.
        pixel[3] = T::from_max(alpha);
    }
    let (blocks, rest) = out.as_chunks_mut::<4>().0.as_chunks_mut::<16>();
    for block in blocks {
        // Most of a picture is opaque, and stays as it is.
        let opaque = |all, pixel: &[T; 4]| all & (pixel[3].to_u32() == T::LARGEST);
        if !block.iter().fold(true, opaque) {
            block.iter_mut().for_each(pixel);
        }
    }
    rest.iter_mut().for_each(pixel);
}

/// `value / T::LARGEST` for up to the square of that and half of it more,
/// without the wide multiplication that keeps the compiler from vectorising.
///
/// `LARGEST` is `2^n - 1`. A value of `q * LARGEST + r` is `q * 2^n + r - q`,
/// so its bits above the lowest `n` are `q`, or `q - 1` if `r < q`. With the
/// value and 1 they add up to `q * 2^n` and what is less than `2^n` in both
/// cases. The sum stays below `2^32`.
#[inline(always)]
fn divided_by_largest<T: Output>(value: u32) -> u32 {
    let bits = T::LARGEST.count_ones();
    (value + 1 + (value >> bits)) >> bits
}

/// Divides each premultiplied RGBA pixel's colour by its alpha, in place.
pub(super) fn demultiply<T: Output>(out: &mut [T]) {
    for pixel in out.as_chunks_mut::<4>().0.iter_mut() {
        let alpha = pixel[3].to_u32();
        if alpha == T::LARGEST {
            continue;
        }
        for channel in &mut pixel[..3] {
            // Fully transparent colour has no value to recover: zero.
            let value = (channel.to_u32() * T::LARGEST + alpha / 2).checked_div(alpha);
            *channel = value.map_or(T::default(), T::from_max);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MATRIX_BT709: u16 = 1;
    const MATRIX_BT601: u16 = 6;
    const MATRIX_BT2020_NCL: u16 = 9;

    /// The conversion once with each kernel this processor can run.
    fn with_each_kernel<T: Output>(
        depth: u8,
        full: bool,
        code: u16,
    ) -> impl Iterator<Item = Conversion<T>> {
        Kernel::on_this_host().map(move |kernel| Conversion {
            kernel,
            ..Conversion::of(depth, full, Matrix::from_code(code).unwrap())
        })
    }

    /// Every 8-bit (Y, Cb, Cr) through each row kernel gives the bytes the
    /// per-pixel form gives, for each range and the common matrices, with
    /// rows that end part way through a sixteen-pixel block.
    #[test]
    fn the_matrix_row_matches_the_per_pixel_form_for_every_sample() {
        for full in [false, true] {
            let matrices = [MATRIX_BT601, MATRIX_BT709, MATRIX_BT2020_NCL];
            let conversions = |matrix| {
                with_each_kernel::<u8>(8, full, matrix).map(move |conversion| (matrix, conversion))
            };
            for (matrix, conversion) in matrices.into_iter().flat_map(conversions) {
                // One row per (Y, Cb) pair holds every Cr, plus a tail of
                // three that every vector loop leaves to the scalar one.
                let width = 259;
                let cr = (0..width).map(|v| (v % 256) as u8).collect::<Vec<_>>();
                let mut row = vec![[0_u8; 4]; width];
                for y in 0..=255_u8 {
                    for b in 0..=255_u8 {
                        let luma = vec![y; width];
                        let cb = vec![b; width];
                        conversion.matrix_row(&luma, &cb, &cr, &mut row);
                        for (x, pixel) in row.iter().enumerate() {
                            let [red, green, blue] =
                                conversion.rgb_matrix(i32::from(y), i32::from(b), i32::from(cr[x]));
                            assert_eq!(
                                *pixel,
                                [red, green, blue, 255],
                                "{:?}, full {full}, matrix {matrix}, Y {y} Cb {b} Cr {}",
                                conversion.kernel,
                                cr[x]
                            );
                        }
                    }
                }
            }
        }
    }

    /// The row kernels with halved chroma against the per-pixel form: every
    /// Cr, and every fifth luma and Cb with both ends.
    #[test]
    fn the_matrix_row_with_halved_chroma_matches_the_per_pixel_form() {
        let ranges = [false, true].into_iter();
        for (full, conversion) in ranges.flat_map(|full| {
            with_each_kernel::<u8>(8, full, MATRIX_BT601).map(move |conversion| (full, conversion))
        }) {
            let kernel = conversion.kernel;
            // An odd end past the last block of sixteen.
            let width = 515;
            let cr = (0..258).map(|v| (v % 256) as u8).collect::<Vec<_>>();
            let mut row = vec![[0_u8; 4]; width];
            for y in (0..=255_u8).step_by(5) {
                // The two pixels of a pair differ.
                let luma = (0..width)
                    .map(|x| y.wrapping_add((x % 7) as u8))
                    .collect::<Vec<_>>();
                for b in (0..=255_u8).step_by(5) {
                    conversion.matrix_row_halved(&luma, &[b; 258], &cr, &mut row);
                    for (x, pixel) in row.iter().enumerate() {
                        let [red, green, blue] = conversion.rgb_matrix(
                            i32::from(luma[x]),
                            i32::from(b),
                            i32::from(cr[x / 2]),
                        );
                        assert_eq!(
                            *pixel,
                            [red, green, blue, 255],
                            "{kernel:?} {full} {y} {b} {x}"
                        );
                    }
                }
            }
        }
    }

    /// Rows of every layout, depth, range and kind of matrix against the
    /// per-pixel form, on samples from a fixed seed.
    #[test]
    fn rows_of_every_kind_match_the_per_pixel_form() {
        const WIDTH: usize = 53;
        const HEIGHT: usize = 4;
        const STRIDE: usize = 128;
        let mut state = 0x9E37_79B9_u32;
        let mut noise = |depth: u8| {
            let samples = (0..STRIDE / 2 * HEIGHT).map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state >> 7) as u16 & ((1 << depth) - 1)
            });
            samples.collect::<Vec<_>>()
        };
        fn check<T: Output + PartialEq + std::fmt::Debug>(
            planes: &Planes<'_>,
            [luma, cb, cr]: &[Vec<u16>; 3],
            conversion: &Conversion<T>,
            (depth, full, code): (u8, bool, u16),
        ) {
            let scale = AlphaScale::new(depth, full);
            for y in 0..HEIGHT {
                let mut row = [T::default(); WIDTH * 4];
                T::convert_row(planes, conversion, y, &mut row);
                let mut alpha = row;
                planes.alpha_row(&scale, y, &mut alpha);
                let at = |x: usize, y: usize| y * STRIDE / 2 + x;
                for x in 0..WIDTH {
                    let l = i32::from(luma[at(x, y)]);
                    let [red, green, blue] = match planes.chroma_shift {
                        Some((shift_x, shift_y)) => {
                            let at = at(x >> shift_x, y >> shift_y);
                            conversion.rgb(l, cb[at].into(), cr[at].into())
                        }
                        None => [conversion.grey(l); 3],
                    };
                    let picture = (planes.chroma_shift, depth, full, code);
                    let case = (conversion.kernel, picture, x, y);
                    let opaque = T::from_max(T::LARGEST);
                    assert_eq!(row[x * 4..][..4], [red, green, blue, opaque], "{case:?}");
                    let expected = [red, green, blue, scale.scaled(l)];
                    assert_eq!(alpha[x * 4..][..4], expected, "{case:?}");
                }
            }
        }
        for depth in [8, 10, 12] {
            let samples = [noise(depth), noise(depth), noise(depth)];
            // 8-bit rows are as far apart as the others, and half as long.
            let bytes = samples.each_ref().map(|plane| {
                let mut bytes = vec![0_u8; STRIDE * HEIGHT];
                for (at, &sample) in plane.iter().enumerate() {
                    if depth == 8 {
                        bytes[at / (STRIDE / 2) * STRIDE + at % (STRIDE / 2)] = sample as u8;
                    } else {
                        bytes[at * 2..][..2].copy_from_slice(&sample.to_ne_bytes());
                    }
                }
                bytes
            });
            for chroma_shift in [None, Some((0, 0)), Some((1, 0)), Some((1, 1))] {
                let planes = Planes {
                    luma: &bytes[0],
                    cb: &bytes[1],
                    cr: &bytes[2],
                    luma_stride: STRIDE,
                    chroma_stride: STRIDE,
                    chroma_shift,
                    high_bit_depth: depth > 8,
                };
                for full in [false, true] {
                    for code in [0, 1, 8] {
                        for conversion in with_each_kernel::<u8>(depth, full, code) {
                            check(&planes, &samples, &conversion, (depth, full, code));
                        }
                        for conversion in with_each_kernel::<u16>(depth, full, code) {
                            check(&planes, &samples, &conversion, (depth, full, code));
                        }
                    }
                }
            }
        }
    }

    /// Colours worked out in exact arithmetic from the equations H.273
    /// defines each matrix and range with, away from rounding ties. Each
    /// entry is a matrix code, full range or not, a bit depth, and samples
    /// with the 8-bit red, green and blue they stand for.
    #[test]
    fn samples_give_the_colours_their_matrix_defines() {
        type Case = (u16, bool, u8, &'static [([i32; 3], [u8; 3])]);
        let cases: &[Case] = &[
            (
                0,
                true,
                8,
                &[
                    ([120, 100, 160], [160, 120, 100]),
                    ([180, 150, 90], [90, 180, 150]),
                    ([60, 140, 120], [120, 60, 140]),
                    ([235, 128, 128], [128, 235, 128]),
                ],
            ),
            (
                0,
                false,
                8,
                &[
                    ([120, 100, 160], [168, 121, 98]),
                    ([180, 150, 90], [86, 191, 156]),
                    ([60, 140, 120], [121, 51, 144]),
                    ([235, 128, 128], [130, 255, 130]),
                ],
            ),
            (
                0,
                true,
                10,
                &[
                    ([480, 401, 642], [160, 120, 100]),
                    ([726, 603, 364], [91, 181, 150]),
                    ([242, 563, 484], [121, 60, 140]),
                ],
            ),
            (
                0,
                false,
                10,
                &[
                    ([480, 401, 642], [168, 121, 98]),
                    ([721, 602, 363], [87, 191, 157]),
                    ([242, 563, 484], [122, 52, 145]),
                ],
            ),
            (
                0,
                true,
                12,
                &[
                    ([1920, 1601, 2562], [160, 120, 100]),
                    ([2881, 2402, 1443], [90, 179, 150]),
                    ([962, 2243, 1924], [120, 60, 140]),
                ],
            ),
            (
                0,
                false,
                12,
                &[
                    ([1920, 1601, 2562], [168, 121, 98]),
                    ([2881, 2402, 1443], [86, 191, 156]),
                    ([962, 2243, 1924], [121, 51, 145]),
                ],
            ),
            (
                8,
                true,
                8,
                &[
                    ([120, 100, 160], [180, 92, 116]),
                    ([180, 150, 90], [120, 202, 196]),
                    ([60, 140, 120], [40, 72, 56]),
                    ([235, 128, 128], [235, 235, 235]),
                ],
            ),
            (
                8,
                false,
                8,
                &[
                    ([121, 100, 160], [192, 90, 118]),
                    ([180, 150, 90], [121, 217, 210]),
                    ([60, 140, 120], [28, 65, 47]),
                    ([235, 128, 128], [255, 255, 255]),
                ],
            ),
            (
                8,
                true,
                10,
                &[
                    ([480, 401, 642], [180, 92, 115]),
                    ([721, 602, 363], [120, 202, 194]),
                    ([242, 563, 484], [41, 73, 55]),
                ],
            ),
            (
                8,
                false,
                10,
                &[
                    ([480, 401, 642], [191, 89, 116]),
                    ([721, 602, 363], [122, 217, 208]),
                    ([242, 563, 484], [29, 67, 45]),
                ],
            ),
            (
                8,
                true,
                12,
                &[
                    ([1920, 1601, 2562], [179, 92, 115]),
                    ([2881, 2402, 1443], [120, 201, 195]),
                    ([963, 2243, 1924], [40, 72, 56]),
                ],
            ),
            (
                8,
                false,
                12,
                &[
                    ([1920, 1601, 2562], [191, 89, 116]),
                    ([2881, 2402, 1443], [121, 217, 209]),
                    ([962, 2243, 1924], [28, 66, 46]),
                ],
            ),
            (
                1,
                true,
                8,
                &[
                    ([120, 100, 160], [170, 110, 68]),
                    ([180, 150, 90], [120, 194, 221]),
                    ([63, 141, 120], [50, 64, 87]),
                    ([235, 128, 128], [235, 235, 235]),
                ],
            ),
            (
                1,
                false,
                8,
                &[
                    ([120, 100, 160], [178, 110, 62]),
                    ([181, 150, 90], [124, 208, 239]),
                    ([60, 140, 120], [37, 53, 77]),
                    ([235, 128, 128], [255, 255, 255]),
                ],
            ),
            (
                1,
                true,
                10,
                &[
                    ([480, 401, 642], [171, 110, 68]),
                    ([721, 602, 363], [121, 193, 221]),
                    ([242, 563, 484], [49, 61, 84]),
                ],
            ),
            (
                1,
                false,
                10,
                &[
                    ([480, 401, 642], [179, 110, 62]),
                    ([721, 602, 363], [124, 206, 239]),
                    ([242, 563, 484], [39, 53, 79]),
                ],
            ),
            (
                1,
                true,
                12,
                &[
                    ([1920, 1601, 2562], [170, 110, 68]),
                    ([2881, 2402, 1443], [120, 193, 220]),
                    ([962, 2243, 1924], [48, 61, 82]),
                ],
            ),
            (
                1,
                false,
                12,
                &[
                    ([1920, 1601, 2562], [179, 110, 62]),
                    ([2881, 2402, 1443], [123, 206, 238]),
                    ([963, 2243, 1924], [38, 53, 77]),
                ],
            ),
            (
                4,
                true,
                8,
                &[
                    ([123, 101, 160], [168, 109, 75]),
                    ([180, 150, 90], [127, 200, 219]),
                    ([60, 140, 120], [49, 62, 81]),
                    ([235, 128, 128], [235, 235, 235]),
                ],
            ),
            (
                4,
                false,
                8,
                &[
                    ([120, 100, 160], [172, 106, 64]),
                    ([180, 150, 90], [130, 213, 236]),
                    ([61, 140, 120], [40, 54, 77]),
                    ([235, 128, 128], [255, 255, 255]),
                ],
            ),
            (
                4,
                true,
                10,
                &[
                    ([480, 401, 642], [165, 106, 70]),
                    ([721, 602, 363], [128, 199, 220]),
                    ([242, 563, 484], [51, 61, 83]),
                ],
            ),
            (
                4,
                false,
                10,
                &[
                    ([480, 401, 642], [173, 105, 65]),
                    ([721, 602, 363], [132, 213, 237]),
                    ([242, 563, 484], [41, 53, 78]),
                ],
            ),
            (
                4,
                true,
                12,
                &[
                    ([1920, 1601, 2562], [164, 106, 70]),
                    ([2881, 2402, 1443], [127, 199, 219]),
                    ([963, 2243, 1924], [49, 61, 82]),
                ],
            ),
            (
                4,
                false,
                12,
                &[
                    ([1921, 1601, 2562], [172, 106, 65]),
                    ([2881, 2402, 1443], [131, 213, 236]),
                    ([962, 2243, 1924], [39, 53, 76]),
                ],
            ),
            (
                5,
                true,
                8,
                &[
                    ([120, 100, 160], [165, 107, 70]),
                    ([180, 150, 90], [127, 200, 219]),
                    ([60, 140, 120], [49, 62, 81]),
                    ([235, 128, 128], [235, 235, 235]),
                ],
            ),
            (
                5,
                false,
                8,
                &[
                    ([120, 100, 160], [172, 106, 65]),
                    ([180, 150, 90], [130, 213, 235]),
                    ([60, 140, 120], [38, 53, 75]),
                    ([235, 128, 128], [255, 255, 255]),
                ],
            ),
            (
                5,
                true,
                10,
                &[
                    ([480, 401, 642], [165, 106, 71]),
                    ([721, 602, 363], [128, 199, 219]),
                    ([242, 563, 484], [51, 61, 83]),
                ],
            ),
            (
                5,
                false,
                10,
                &[
                    ([480, 401, 642], [173, 106, 65]),
                    ([721, 602, 363], [132, 213, 237]),
                    ([243, 563, 484], [41, 53, 78]),
                ],
            ),
            (
                5,
                true,
                12,
                &[
                    ([1920, 1601, 2562], [164, 106, 70]),
                    ([2881, 2402, 1443], [127, 199, 218]),
                    ([962, 2243, 1924], [49, 61, 81]),
                ],
            ),
            (
                5,
                false,
                12,
                &[
                    ([1920, 1601, 2562], [172, 106, 65]),
                    ([2881, 2402, 1443], [131, 213, 236]),
                    ([962, 2243, 1924], [39, 53, 76]),
                ],
            ),
            (
                6,
                true,
                8,
                &[
                    ([120, 100, 160], [165, 107, 70]),
                    ([180, 150, 90], [127, 200, 219]),
                    ([60, 140, 120], [49, 62, 81]),
                    ([235, 128, 128], [235, 235, 235]),
                ],
            ),
            (
                6,
                false,
                8,
                &[
                    ([120, 100, 160], [172, 106, 65]),
                    ([180, 150, 90], [130, 213, 235]),
                    ([60, 140, 120], [38, 53, 75]),
                    ([235, 128, 128], [255, 255, 255]),
                ],
            ),
            (
                6,
                true,
                10,
                &[
                    ([480, 401, 642], [165, 106, 71]),
                    ([721, 602, 363], [128, 199, 219]),
                    ([242, 563, 484], [51, 61, 83]),
                ],
            ),
            (
                6,
                false,
                10,
                &[
                    ([480, 401, 642], [173, 106, 65]),
                    ([721, 602, 363], [132, 213, 237]),
                    ([243, 563, 484], [41, 53, 78]),
                ],
            ),
            (
                6,
                true,
                12,
                &[
                    ([1920, 1601, 2562], [164, 106, 70]),
                    ([2881, 2402, 1443], [127, 199, 218]),
                    ([962, 2243, 1924], [49, 61, 81]),
                ],
            ),
            (
                6,
                false,
                12,
                &[
                    ([1920, 1601, 2562], [172, 106, 65]),
                    ([2881, 2402, 1443], [131, 213, 236]),
                    ([962, 2243, 1924], [39, 53, 76]),
                ],
            ),
            (
                7,
                true,
                8,
                &[
                    ([120, 100, 160], [170, 111, 69]),
                    ([180, 150, 90], [120, 193, 220]),
                    ([60, 140, 120], [47, 61, 82]),
                    ([235, 128, 128], [235, 235, 235]),
                ],
            ),
            (
                7,
                false,
                8,
                &[
                    ([121, 100, 160], [180, 112, 64]),
                    ([180, 150, 90], [123, 206, 237]),
                    ([60, 140, 120], [37, 52, 76]),
                    ([235, 128, 128], [255, 255, 255]),
                ],
            ),
            (
                7,
                true,
                10,
                &[
                    ([480, 401, 642], [171, 110, 69]),
                    ([721, 602, 363], [121, 192, 221]),
                    ([242, 563, 484], [49, 61, 84]),
                ],
            ),
            (
                7,
                false,
                10,
                &[
                    ([480, 401, 642], [179, 111, 63]),
                    ([721, 602, 363], [124, 206, 238]),
                    ([242, 563, 484], [39, 52, 78]),
                ],
            ),
            (
                7,
                true,
                12,
                &[
                    ([1920, 1601, 2562], [170, 111, 69]),
                    ([2881, 2402, 1443], [120, 192, 220]),
                    ([962, 2243, 1924], [48, 61, 82]),
                ],
            ),
            (
                7,
                false,
                12,
                &[
                    ([1920, 1601, 2562], [179, 111, 63]),
                    ([2881, 2402, 1443], [123, 206, 237]),
                    ([962, 2243, 1924], [37, 52, 77]),
                ],
            ),
            (
                9,
                true,
                8,
                &[
                    ([120, 100, 160], [167, 106, 67]),
                    ([180, 150, 90], [124, 198, 221]),
                    ([60, 140, 120], [48, 63, 83]),
                    ([235, 128, 128], [235, 235, 235]),
                ],
            ),
            (
                9,
                false,
                8,
                &[
                    ([120, 100, 160], [175, 106, 61]),
                    ([180, 150, 90], [127, 212, 238]),
                    ([60, 140, 120], [38, 54, 77]),
                    ([235, 128, 128], [255, 255, 255]),
                ],
            ),
            (
                9,
                true,
                10,
                &[
                    ([480, 401, 642], [167, 106, 68]),
                    ([721, 602, 363], [125, 197, 222]),
                    ([242, 563, 484], [50, 62, 84]),
                ],
            ),
            (
                9,
                false,
                10,
                &[
                    ([480, 401, 642], [176, 105, 62]),
                    ([721, 602, 363], [129, 211, 239]),
                    ([242, 563, 484], [40, 54, 79]),
                ],
            ),
            (
                9,
                true,
                12,
                &[
                    ([1920, 1601, 2562], [167, 106, 67]),
                    ([2881, 2402, 1443], [124, 197, 221]),
                    ([963, 2243, 1924], [49, 62, 83]),
                ],
            ),
            (
                9,
                false,
                12,
                &[
                    ([1920, 1601, 2562], [175, 105, 61]),
                    ([2883, 2402, 1443], [128, 212, 239]),
                    ([963, 2243, 1924], [38, 54, 78]),
                ],
            ),
        ];
        for &(matrix, full, depth, samples) in cases {
            let conversion = Conversion::new(depth, full, matrix);
            for &([y, cb, cr], rgb) in samples {
                assert_eq!(
                    conversion.rgb(y, cb, cr),
                    rgb,
                    "matrix {matrix}, full {full}, {depth}-bit: {y} {cb} {cr}"
                );
            }
        }
        // The files that name no matrix are read as BT.601.
        assert_eq!(Matrix::from_code(2), Matrix::from_code(6));
    }

    /// The same equations at the file's own depth: each result is rounded to
    /// that many bits and then widened to 16 by repeating its high bits.
    #[test]
    fn samples_give_16_bit_colours_of_the_depth_of_the_file() {
        type Case = (u16, bool, u8, &'static [([i32; 3], [u16; 3])]);
        let cases: &[Case] = &[
            (
                0,
                true,
                8,
                &[
                    ([120, 100, 160], [41120, 30840, 25700]),
                    ([180, 150, 90], [23130, 46260, 38550]),
                    ([235, 128, 128], [32896, 60395, 32896]),
                ],
            ),
            (
                0,
                true,
                10,
                &[
                    ([480, 400, 640], [41000, 30750, 25625]),
                    ([720, 600, 360], [23062, 46125, 38437]),
                    ([940, 512, 512], [32800, 60218, 32800]),
                ],
            ),
            (
                0,
                true,
                12,
                &[
                    ([1920, 1600, 2560], [40970, 30727, 25606]),
                    ([2880, 2400, 1440], [23045, 46091, 38409]),
                    ([3760, 2048, 2048], [32776, 60174, 32776]),
                ],
            ),
            (
                0,
                false,
                8,
                &[
                    ([120, 100, 160], [43176, 31097, 25186]),
                    ([180, 150, 90], [22102, 49087, 40092]),
                    ([235, 130, 130], [34181, 65535, 34181]),
                ],
            ),
            (
                0,
                false,
                10,
                &[
                    ([480, 400, 640], [43114, 31134, 25112]),
                    ([720, 600, 360], [22165, 49071, 40103]),
                    ([940, 512, 512], [33504, 65535, 33504]),
                ],
            ),
            (
                0,
                false,
                12,
                &[
                    ([1920, 1600, 2560], [43098, 31127, 25142]),
                    ([2881, 2400, 1440], [22149, 49099, 40105]),
                    ([3760, 2048, 2048], [33512, 65535, 33512]),
                ],
            ),
            (
                1,
                true,
                8,
                &[
                    ([120, 100, 160], [43690, 28270, 17476]),
                    ([180, 150, 90], [30840, 49858, 56797]),
                    ([235, 128, 128], [60395, 60395, 60395]),
                ],
            ),
            (
                1,
                true,
                10,
                &[
                    ([480, 402, 641], [43754, 28187, 17681]),
                    ([720, 600, 360], [30814, 49648, 56567]),
                    ([940, 512, 512], [60218, 60218, 60218]),
                ],
            ),
            (
                1,
                true,
                12,
                &[
                    ([1920, 1600, 2560], [43626, 28230, 17428]),
                    ([2880, 2400, 1441], [30791, 49580, 56541]),
                    ([3760, 2048, 2048], [60174, 60174, 60174]),
                ],
            ),
            (
                1,
                false,
                8,
                &[
                    ([121, 100, 160], [46260, 28527, 16191]),
                    ([182, 150, 90], [32125, 53713, 61680]),
                    ([235, 128, 128], [65535, 65535, 65535]),
                ],
            ),
            (
                1,
                false,
                10,
                &[
                    ([482, 400, 640], [45996, 28443, 16079]),
                    ([721, 600, 360], [31646, 53171, 61115]),
                    ([940, 512, 512], [65535, 65535, 65535]),
                ],
            ),
            (
                1,
                false,
                12,
                &[
                    ([1920, 1600, 2560], [45867, 28278, 15923]),
                    ([2881, 2400, 1440], [31591, 53100, 61038]),
                    ([3760, 2048, 2048], [65535, 65535, 65535]),
                ],
            ),
            (
                6,
                true,
                8,
                &[
                    ([120, 100, 160], [42405, 27499, 17990]),
                    ([180, 151, 90], [32639, 51143, 56797]),
                    ([235, 128, 128], [60395, 60395, 60395]),
                ],
            ),
            (
                6,
                true,
                10,
                &[
                    ([480, 401, 641], [42345, 27290, 18129]),
                    ([720, 600, 360], [32479, 51121, 56118]),
                    ([940, 512, 512], [60218, 60218, 60218]),
                ],
            ),
            (
                6,
                true,
                12,
                &[
                    ([1920, 1601, 2560], [42218, 27334, 18052]),
                    ([2880, 2400, 1441], [32471, 51084, 56077]),
                    ([3760, 2048, 2048], [60174, 60174, 60174]),
                ],
            ),
            (
                6,
                false,
                8,
                &[
                    ([120, 100, 160], [44204, 27242, 16705]),
                    ([180, 150, 90], [33410, 54741, 60395]),
                    ([235, 128, 128], [65535, 65535, 65535]),
                ],
            ),
            (
                6,
                false,
                10,
                &[
                    ([481, 400, 640], [44331, 27354, 16656]),
                    ([721, 600, 360], [33568, 54901, 60539]),
                    ([940, 512, 512], [65535, 65535, 65535]),
                ],
            ),
            (
                6,
                false,
                12,
                &[
                    ([1920, 1600, 2560], [44250, 27254, 16612]),
                    ([2880, 2400, 1440], [33496, 54797, 60478]),
                    ([3760, 2048, 2048], [65535, 65535, 65535]),
                ],
            ),
            (
                8,
                true,
                8,
                &[
                    ([120, 100, 160], [46260, 23644, 29812]),
                    ([180, 150, 90], [30840, 51914, 50372]),
                    ([235, 128, 128], [60395, 60395, 60395]),
                ],
            ),
            (
                8,
                true,
                10,
                &[
                    ([480, 400, 640], [46125, 23575, 29725]),
                    ([720, 600, 360], [30750, 51762, 50225]),
                    ([940, 512, 512], [60218, 60218, 60218]),
                ],
            ),
            (
                8,
                true,
                12,
                &[
                    ([1920, 1600, 2560], [46091, 23557, 29703]),
                    ([2880, 2400, 1440], [30727, 51724, 50188]),
                    ([3760, 2048, 2048], [60174, 60174, 60174]),
                ],
            ),
            (
                8,
                false,
                8,
                &[
                    ([121, 100, 160], [49344, 23130, 30326]),
                    ([181, 150, 90], [31354, 56026, 54227]),
                    ([235, 128, 128], [65535, 65535, 65535]),
                ],
            ),
            (
                8,
                false,
                10,
                &[
                    ([480, 400, 640], [49071, 22742, 29917]),
                    ([720, 600, 360], [31134, 55670, 53876]),
                    ([940, 512, 512], [65535, 65535, 65535]),
                ],
            ),
            (
                8,
                false,
                12,
                &[
                    ([1921, 1600, 2560], [49099, 22757, 29943]),
                    ([2880, 2400, 1440], [31127, 55661, 53869]),
                    ([3760, 2048, 2048], [65535, 65535, 65535]),
                ],
            ),
            (
                9,
                true,
                8,
                &[
                    ([120, 100, 160], [42919, 27242, 17219]),
                    ([180, 150, 90], [31868, 50886, 56797]),
                    ([235, 128, 128], [60395, 60395, 60395]),
                ],
            ),
            (
                9,
                true,
                10,
                &[
                    ([480, 400, 640], [42857, 27226, 17232]),
                    ([720, 602, 360], [31775, 50737, 56951]),
                    ([940, 512, 512], [60218, 60218, 60218]),
                ],
            ),
            (
                9,
                true,
                12,
                &[
                    ([1920, 1600, 2560], [42810, 27222, 17236]),
                    ([2880, 2400, 1441], [31767, 50716, 56685]),
                    ([3760, 2048, 2048], [60174, 60174, 60174]),
                ],
            ),
            (
                9,
                false,
                8,
                &[
                    ([121, 100, 160], [45232, 27499, 15934]),
                    ([181, 150, 90], [32896, 54741, 61423]),
                    ([235, 128, 128], [65535, 65535, 65535]),
                ],
            ),
            (
                9,
                false,
                10,
                &[
                    ([480, 400, 640], [44907, 27098, 15695]),
                    ([720, 600, 360], [32671, 54389, 61179]),
                    ([940, 512, 512], [65535, 65535, 65535]),
                ],
            ),
            (
                9,
                false,
                12,
                &[
                    ([1920, 1600, 2560], [44922, 27126, 15715]),
                    ([2880, 2400, 1440], [32679, 54365, 61182]),
                    ([3760, 2048, 2048], [65535, 65535, 65535]),
                ],
            ),
        ];
        for &(matrix, full, depth, samples) in cases {
            let matrix_of = Matrix::from_code(matrix).unwrap();
            let conversion = Conversion::<u16>::of(depth, full, matrix_of);
            for &([y, cb, cr], rgb) in samples {
                assert_eq!(
                    conversion.rgb(y, cb, cr),
                    rgb,
                    "matrix {matrix}, full {full}, {depth}-bit: {y} {cb} {cr}"
                );
            }
        }
    }

    #[test]
    fn alpha_widens_to_the_whole_16_bit_range() {
        // Depth, full range or not, and samples with the alpha they stand for.
        type AlphaCase = (u8, bool, &'static [(i32, u16)]);
        let cases: [AlphaCase; 6] = [
            (
                8,
                true,
                &[(0, 0), (1, 0x0101), (0xA5, 0xA5A5), (255, 65_535)],
            ),
            (
                8,
                false,
                &[(3, 0), (16, 0), (89, 0x5555), (235, 65_535), (255, 65_535)],
            ),
            (10, true, &[(0, 0), (0x2A5, 0xA96A), (1023, 65_535)]),
            (10, false, &[(64, 0), (356, 0x5555), (940, 65_535)]),
            (12, true, &[(0, 0), (0xA5C, 0xA5CA), (4095, 65_535)]),
            (12, false, &[(256, 0), (1424, 0x5555), (3760, 65_535)]),
        ];
        for (depth, full, samples) in cases {
            let scale = AlphaScale::new(depth, full);
            for &(sample, alpha) in samples {
                assert_eq!(
                    scale.scaled::<u16>(sample),
                    alpha,
                    "{depth} {full} {sample}"
                );
            }
        }
    }

    #[test]
    fn the_division_without_one_is_exact() {
        let most = u32::from(u8::MAX);
        for value in 0..=most * most + most / 2 {
            assert_eq!(divided_by_largest::<u8>(value), value / most);
        }
        // Around every multiple, where the quotient changes.
        let most = u32::from(u16::MAX);
        for quotient in 0..=most {
            let multiple = quotient * most;
            for value in [
                multiple.saturating_sub(1),
                multiple,
                multiple + 1,
                multiple + most / 2,
            ] {
                assert_eq!(divided_by_largest::<u16>(value), value / most);
            }
        }
    }

    /// Every sample against a division of whole numbers.
    #[test]
    fn alpha_is_rounded_as_a_whole_number() {
        for depth in [8, 10, 12] {
            for full in [false, true] {
                let scale = AlphaScale::new(depth, full);
                for sample in 0..1 << depth {
                    let value = (sample as u32).saturating_sub(scale.offset).min(scale.span);
                    let rounded = |most: u32| ((value * most + scale.span / 2) / scale.span) as i32;
                    let deep = u32::from(depth);
                    let bytes = u8::pack(rounded(255), 8);
                    let words = u16::pack(rounded((1 << deep) - 1), deep);
                    let given = (scale.scaled::<u8>(sample), scale.scaled::<u16>(sample));
                    assert_eq!(given, (bytes, words), "{depth} {full} {sample}");
                }
            }
        }
    }

    #[test]
    fn alpha_is_multiplied_in_and_out_of_16_bits() {
        let mut pixels: [u16; 12] = [
            65_535, 30_000, 1, 65_535, // opaque: left alone
            65_535, 30_000, 1, 32_768, // 32768, 15000.2, 0.5
            65_535, 30_000, 1, 0,
        ];
        premultiply(&mut pixels);
        let multiplied = [
            65_535, 30_000, 1, 65_535, 32_768, 15_000, 1, 32_768, 0, 0, 0, 0,
        ];
        assert_eq!(pixels, multiplied);
        demultiply(&mut pixels);
        let divided = [
            65_535, 30_000, 1, 65_535, 65_535, 30_000, 2, 32_768, 0, 0, 0, 0,
        ];
        assert_eq!(pixels, divided);
        // Colour above its alpha has no straight form: held to the largest.
        let mut over: [u16; 4] = [50_000, 100, 0, 200];
        demultiply(&mut over);
        assert_eq!(over, [65_535, 32_768, 0, 200]);
    }

    #[test]
    fn a_row_is_multiplied_like_each_of_its_pixels() {
        fn check<T: Output>() {
            // Three blocks of 16 pixels and some more: opaque, mixed, clear.
            let mut row = Vec::new();
            for x in 0..55_u32 {
                let alpha = match x / 16 {
                    0 => T::LARGEST,
                    1 if x % 3 == 0 => T::LARGEST,
                    2 => 0,
                    _ => x * 9_973 % (T::LARGEST + 1),
                };
                let colour = [1, 2, 3].map(|n| x * n * 7_919 % (T::LARGEST + 1));
                row.extend([colour[0], colour[1], colour[2], alpha].map(T::from_max));
            }
            let mut expected = row.clone();
            for pixel in expected.as_chunks_mut::<4>().0 {
                let alpha = u64::from(pixel[3].to_u32());
                let most = u64::from(T::LARGEST);
                for channel in &mut pixel[..3] {
                    let value = (u64::from(channel.to_u32()) * alpha + most / 2) / most;
                    *channel = T::from_max(value as u32);
                }
            }
            premultiply(&mut row);
            let same = |(a, b): (&T, &T)| a.to_u32() == b.to_u32();
            assert!(row.iter().zip(&expected).all(same));
        }
        check::<u8>();
        check::<u16>();
    }

    #[test]
    fn matrices_that_need_more_than_a_sum_are_refused() {
        for code in [3, 10, 11, 12, 13, 14, 15, 16, 17, 255, u16::MAX] {
            assert_eq!(Matrix::from_code(code), Err(Unsupported::Matrix(code)));
        }
    }
}
