//! YUV planes to RGBA8, one row at a time.

use rav1d::{Picture as Planar, PixelLayout, PlanarImageComponent};

use crate::error::{Av1Error, DecodeError, Unsupported};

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

/// Fixed-point YUV to RGB for one picture: 16 fractional bits, with the
/// range offsets and the scale to 8 bits folded in.
pub(super) struct Conversion {
    matrix: Matrix,
    luma_offset: i32,
    chroma_offset: i32,
    luma_scale: i32,
    cr_to_r: i32,
    cb_to_g: i32,
    cr_to_g: i32,
    cb_to_b: i32,
}

const FRACTION_BITS: u32 = 16;
const ONE: f64 = (1u32 << FRACTION_BITS) as f64;

impl Conversion {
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
        let to_8_bit = 255.0;
        let fixed = |value: f64| (value * ONE).round() as i32;
        // Identity and YCgCo use sums of whole samples: every plane has the
        // scale of luma, and the difference planes no factors of their own.
        let (red, blue) = match matrix {
            Matrix::Weights { red, blue } => (red, blue),
            Matrix::Identity | Matrix::YCgCo => (0.0, 0.0),
        };
        let green = 1.0 - red - blue;
        let chroma = to_8_bit * 2.0 / chroma_span;
        Self {
            matrix,
            luma_offset: luma_offset as i32,
            chroma_offset: chroma_offset as i32,
            luma_scale: fixed(to_8_bit / luma_span),
            cr_to_r: fixed(chroma * (1.0 - red)),
            cb_to_g: fixed(chroma * blue * (1.0 - blue) / green),
            cr_to_g: fixed(chroma * red * (1.0 - red) / green),
            cb_to_b: fixed(chroma * (1.0 - blue)),
        }
    }

    /// [`Self::of`] for a matrix code that is known to be supported.
    #[cfg(test)]
    fn new(depth: u8, full: bool, code: u16) -> Self {
        Self::of(depth, full, Matrix::from_code(code).unwrap())
    }

    #[inline(always)]
    fn rgb(&self, y: i32, cb: i32, cr: i32) -> [u8; 3] {
        match self.matrix {
            Matrix::Identity => self.rgb_identity(y, cb, cr),
            Matrix::YCgCo => self.rgb_ycgco(y, cb, cr),
            Matrix::Weights { .. } => self.rgb_matrix(y, cb, cr),
        }
    }

    /// Green, blue and red as three planes, each with the luma range.
    #[inline(always)]
    fn rgb_identity(&self, green: i32, blue: i32, red: i32) -> [u8; 3] {
        [red, green, blue].map(|value| self.grey(value))
    }

    /// Luma is half of green and a quarter of red and of blue. The first
    /// difference is half of green less the same quarters, the second half
    /// of red less half of blue.
    #[inline(always)]
    fn rgb_ycgco(&self, y: i32, cg: i32, co: i32) -> [u8; 3] {
        let cg = cg - self.chroma_offset;
        let co = co - self.chroma_offset;
        [y - cg + co, y + cg, y - cg - co].map(|value| self.grey(value))
    }

    /// A sample with the luma range, to 8 bits. A monochrome picture is this
    /// whatever its matrix.
    #[inline(always)]
    fn grey(&self, y: i32) -> u8 {
        const ROUND: i32 = 1 << (FRACTION_BITS - 1);
        (((y - self.luma_offset) * self.luma_scale + ROUND) >> FRACTION_BITS).clamp(0, 255) as u8
    }

    /// A 4:4:4 8-bit row through the matrix, opaque. NEON on ARM64, sixteen
    /// pixels at a time, with the same fixed-point steps as
    /// [`Self::rgb_matrix`] and so the same bytes; the rest one by one.
    fn matrix_row(&self, luma: &[u8], cb: &[u8], cr: &[u8], pixels: &mut [[u8; 4]]) {
        let len = pixels.len().min(luma.len()).min(cb.len()).min(cr.len());
        #[cfg(target_arch = "aarch64")]
        let done = self.matrix_row_neon(&luma[..len], &cb[..len], &cr[..len], &mut pixels[..len]);
        #[cfg(not(target_arch = "aarch64"))]
        let done = 0;
        for (((pixel, &l), &b), &r) in pixels[done..len]
            .iter_mut()
            .zip(&luma[done..len])
            .zip(&cb[done..len])
            .zip(&cr[done..len])
        {
            let [red, green, blue] = self.rgb_matrix(i32::from(l), i32::from(b), i32::from(r));
            *pixel = [red, green, blue, 255];
        }
    }

    /// The whole sixteen-pixel blocks of a row; returns how many pixels it
    /// wrote. Every slice is `pixels.len()` long.
    #[cfg(target_arch = "aarch64")]
    fn matrix_row_neon(&self, luma: &[u8], cb: &[u8], cr: &[u8], pixels: &mut [[u8; 4]]) -> usize {
        use std::arch::aarch64::*;
        const ROUND: i32 = 1 << (FRACTION_BITS - 1);
        let blocks = pixels.len() / 16;
        // SAFETY: NEON is part of the ARM64 baseline. Each block reads 16
        // bytes from each plane at `at` and writes 64 bytes to `pixels` at
        // `at`, and `at + 16 <= pixels.len()`, which every slice equals.
        unsafe {
            let luma_offset = vdupq_n_s16(self.luma_offset as i16);
            let chroma_offset = vdupq_n_s16(self.chroma_offset as i16);
            let luma_scale = vdupq_n_s32(self.luma_scale);
            let cr_to_r = vdupq_n_s32(self.cr_to_r);
            let cb_to_g = vdupq_n_s32(self.cb_to_g);
            let cr_to_g = vdupq_n_s32(self.cr_to_g);
            let cb_to_b = vdupq_n_s32(self.cb_to_b);
            let round = vdupq_n_s32(ROUND);
            let opaque = vdupq_n_u8(255);
            // Eight samples, offset, as two i32x4 halves.
            let widen = |half: uint8x8_t, offset: int16x8_t| {
                let centred = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(half)), offset);
                (vmovl_s16(vget_low_s16(centred)), vmovl_high_s16(centred))
            };
            // (value + ROUND) >> FRACTION_BITS, clamped to 0..=255, for
            // sixteen values held as four i32x4.
            let pack = |v: [int32x4_t; 4]| {
                let shifted = v.map(|value| vshrq_n_s32::<16>(vaddq_s32(value, round)));
                let low = vcombine_u16(vqmovun_s32(shifted[0]), vqmovun_s32(shifted[1]));
                let high = vcombine_u16(vqmovun_s32(shifted[2]), vqmovun_s32(shifted[3]));
                vcombine_u8(vqmovn_u16(low), vqmovn_u16(high))
            };
            for block in 0..blocks {
                let at = block * 16;
                let l = vld1q_u8(luma.as_ptr().add(at));
                let b = vld1q_u8(cb.as_ptr().add(at));
                let r = vld1q_u8(cr.as_ptr().add(at));
                let (l0, l1) = widen(vget_low_u8(l), luma_offset);
                let (l2, l3) = widen(vget_high_u8(l), luma_offset);
                let (b0, b1) = widen(vget_low_u8(b), chroma_offset);
                let (b2, b3) = widen(vget_high_u8(b), chroma_offset);
                let (r0, r1) = widen(vget_low_u8(r), chroma_offset);
                let (r2, r3) = widen(vget_high_u8(r), chroma_offset);
                let luma = [l0, l1, l2, l3].map(|value| vmulq_s32(value, luma_scale));
                let (cbs, crs) = ([b0, b1, b2, b3], [r0, r1, r2, r3]);
                let red = pack(std::array::from_fn(|i| vmlaq_s32(luma[i], crs[i], cr_to_r)));
                let green = pack(std::array::from_fn(|i| {
                    vmlsq_s32(vmlsq_s32(luma[i], cbs[i], cb_to_g), crs[i], cr_to_g)
                }));
                let blue = pack(std::array::from_fn(|i| vmlaq_s32(luma[i], cbs[i], cb_to_b)));
                vst4q_u8(
                    pixels.as_mut_ptr().add(at).cast::<u8>(),
                    uint8x16x4_t(red, green, blue, opaque),
                );
            }
        }
        blocks * 16
    }

    /// [`Self::rgb`] for a matrix of luma weights.
    #[inline(always)]
    fn rgb_matrix(&self, y: i32, cb: i32, cr: i32) -> [u8; 3] {
        const ROUND: i32 = 1 << (FRACTION_BITS - 1);
        let clamp = |value: i32| ((value + ROUND) >> FRACTION_BITS).clamp(0, 255) as u8;
        let luma = (y - self.luma_offset) * self.luma_scale;
        let cb = cb - self.chroma_offset;
        let cr = cr - self.chroma_offset;
        [
            clamp(luma + self.cr_to_r * cr),
            clamp(luma - self.cb_to_g * cb - self.cr_to_g * cr),
            clamp(luma + self.cb_to_b * cb),
        ]
    }
}

/// An opaque row of 8-bit 4:4:4 samples through `rgb`.
#[inline(always)]
fn each_pixel(
    luma: &[u8],
    cb: &[u8],
    cr: &[u8],
    pixels: &mut [[u8; 4]],
    rgb: impl Fn(i32, i32, i32) -> [u8; 3],
) {
    for (((pixel, &y), &cb), &cr) in pixels.iter_mut().zip(luma).zip(cb).zip(cr) {
        let [red, green, blue] = rgb(y.into(), cb.into(), cr.into());
        *pixel = [red, green, blue, 255];
    }
}

/// The picture's planes, borrowed from the decoder.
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
        let (width, height) = (picture.width() as usize, picture.height() as usize);
        let high_bit_depth = picture.bit_depth() > 8;
        let bytes_per_sample = if high_bit_depth { 2 } else { 1 };
        let chroma_shift = match picture.pixel_layout() {
            PixelLayout::I400 => None,
            PixelLayout::I420 => Some((1, 1)),
            PixelLayout::I422 => Some((1, 0)),
            PixelLayout::I444 => Some((0, 0)),
        };
        let luma = plane_slice(
            picture,
            PlanarImageComponent::Y,
            width * bytes_per_sample,
            height,
        )?;
        let luma_stride = picture.stride(PlanarImageComponent::Y) as usize;
        let (cb, cr, chroma_stride) = match chroma_shift {
            Some((shift_x, shift_y)) => {
                let chroma_width = width.div_ceil(1 << shift_x) * bytes_per_sample;
                let chroma_height = height.div_ceil(1 << shift_y);
                (
                    plane_slice(
                        picture,
                        PlanarImageComponent::U,
                        chroma_width,
                        chroma_height,
                    )?,
                    plane_slice(
                        picture,
                        PlanarImageComponent::V,
                        chroma_width,
                        chroma_height,
                    )?,
                    picture.stride(PlanarImageComponent::U) as usize,
                )
            }
            None => (&[][..], &[][..], 0),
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

    #[inline(always)]
    fn sample(&self, plane: &[u8], stride: usize, x: usize, y: usize) -> i32 {
        if self.high_bit_depth {
            let at = y * stride + x * 2;
            i32::from(u16::from_ne_bytes([plane[at], plane[at + 1]]))
        } else {
            i32::from(plane[y * stride + x])
        }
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
    /// the nearest sample. 8-bit 4:4:4, which this crate's encoder writes,
    /// takes the fast path.
    pub fn convert_row(&self, conversion: &Conversion, y: usize, row: &mut [u8]) {
        match self.chroma_shift {
            Some((0, 0)) if !self.high_bit_depth => {
                let pixels = row.as_chunks_mut::<4>().0;
                let luma = &self.luma[y * self.luma_stride..][..pixels.len()];
                let cb = &self.cb[y * self.chroma_stride..][..pixels.len()];
                let cr = &self.cr[y * self.chroma_stride..][..pixels.len()];
                // The matrix is chosen once per row, so the loop bodies have
                // no branch and the compiler vectorises them.
                match conversion.matrix {
                    Matrix::Weights { .. } => conversion.matrix_row(luma, cb, cr, pixels),
                    Matrix::Identity => {
                        each_pixel(luma, cb, cr, pixels, |y, cb, cr| {
                            conversion.rgb_identity(y, cb, cr)
                        });
                    }
                    Matrix::YCgCo => {
                        each_pixel(luma, cb, cr, pixels, |y, cb, cr| {
                            conversion.rgb_ycgco(y, cb, cr)
                        });
                    }
                }
            }
            Some((shift_x, shift_y)) => {
                let chroma_y = y >> shift_y;
                for (x, pixel) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let l = self.sample(self.luma, self.luma_stride, x, y);
                    let b = self.sample(self.cb, self.chroma_stride, x >> shift_x, chroma_y);
                    let r = self.sample(self.cr, self.chroma_stride, x >> shift_x, chroma_y);
                    let [red, green, blue] = conversion.rgb(l, b, r);
                    *pixel = [red, green, blue, 255];
                }
            }
            None => {
                for (x, pixel) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let l = self.sample(self.luma, self.luma_stride, x, y);
                    let grey = conversion.grey(l);
                    *pixel = [grey, grey, grey, 255];
                }
            }
        }
    }

    /// The luma of an alpha picture, scaled to 8 bits, into every fourth
    /// byte of `row`.
    pub fn alpha_row(&self, scale: &AlphaScale, y: usize, row: &mut [u8]) {
        let pixels = row.as_chunks_mut::<4>().0;
        for (x, pixel) in pixels.iter_mut().enumerate() {
            pixel[3] = scale.to_8_bit(self.sample(self.luma, self.luma_stride, x, y));
        }
    }
}

/// Alpha samples of one bit depth and range, to 8 bits.
pub(super) struct AlphaScale {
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
        Self { offset, span }
    }

    #[inline(always)]
    fn to_8_bit(&self, sample: i32) -> u8 {
        let value = (sample as u32).saturating_sub(self.offset).min(self.span);
        ((value * 255 + self.span / 2) / self.span) as u8
    }
}

/// The bytes of one plane as the decoder holds them, checked to cover
/// `row_bytes` on each of `rows` rows.
fn plane_slice(
    picture: &Planar,
    component: PlanarImageComponent,
    row_bytes: usize,
    rows: usize,
) -> Result<&[u8], DecodeError> {
    let stride = picture.stride(component) as usize;
    let len = match rows {
        0 => 0,
        rows => stride * (rows - 1) + row_bytes,
    };
    picture
        .plane(component)
        .get(..len)
        .filter(|_| stride >= row_bytes)
        .ok_or(Av1Error::Planes.into())
}

/// Multiplies each RGBA pixel's colour by its alpha, in place.
pub(super) fn premultiply(out: &mut [u8]) {
    for pixel in out.as_chunks_mut::<4>().0.iter_mut() {
        let alpha = u32::from(pixel[3]);
        if alpha == 255 {
            continue;
        }
        for channel in &mut pixel[..3] {
            *channel = ((u32::from(*channel) * alpha + 127) / 255) as u8;
        }
    }
}

/// Divides each premultiplied RGBA pixel's colour by its alpha, in place.
pub(super) fn demultiply(out: &mut [u8]) {
    for pixel in out.as_chunks_mut::<4>().0.iter_mut() {
        let alpha = u32::from(pixel[3]);
        if alpha == 255 {
            continue;
        }
        for channel in &mut pixel[..3] {
            // Fully transparent colour has no value to recover: zero.
            *channel = (u32::from(*channel) * 255 + alpha / 2)
                .checked_div(alpha)
                .map_or(0, |value| value.min(255)) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MATRIX_BT709: u16 = 1;
    const MATRIX_BT601: u16 = 6;
    const MATRIX_BT2020_NCL: u16 = 9;

    /// Every 8-bit (Y, Cb, Cr) through the row kernel gives the bytes the
    /// per-pixel form gives, for each range and the common matrices, with
    /// rows that end part way through a sixteen-pixel block.
    #[test]
    fn the_matrix_row_matches_the_per_pixel_form_for_every_sample() {
        for full in [false, true] {
            for matrix in [MATRIX_BT601, MATRIX_BT709, MATRIX_BT2020_NCL] {
                let conversion = Conversion::new(8, full, matrix);
                // One row per (Y, Cb) pair holds every Cr, plus a tail of
                // three that the vector loop leaves to the scalar one.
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
                                "full {full}, matrix {matrix}, Y {y} Cb {b} Cr {}",
                                cr[x]
                            );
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

    #[test]
    fn matrices_that_need_more_than_a_sum_are_refused() {
        for code in [3, 10, 11, 12, 13, 14, 15, 16, 17, 255, u16::MAX] {
            assert_eq!(Matrix::from_code(code), Err(Unsupported::Matrix(code)));
        }
    }
}
