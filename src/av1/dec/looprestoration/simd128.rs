//! Loop restoration with WebAssembly's fixed-width SIMD, eight samples at a time: the
//! Wiener filter for every bit depth, and the self-guided filter for 8 bits.
//!
//! Written from the portable functions of the parent module, for which they are
//! exact replacements.

use std::arch::wasm32::*;

use super::*;
use crate::av1::dec::bitdepth::BitDepth8;
use crate::av1::dec::wasm::{load, load_pixels, part, part_mut, store, store_pixels};

/// The rows of a stripe, and those above and below it that a filter reaches.
const PADDED_ROWS: usize = 64 + 3 + 3;

/// The widest unit.
const MAX_WIDTH: usize = 256 * 3 / 2;

/// `[a0, b0, a1, b1, ...]`, in two halves.
#[inline(always)]
fn zip(a: v128, b: v128) -> [v128; 2] {
    [
        i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(a, b),
        i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(a, b),
    ]
}

/// Pairs of numbers of 16 bits in each lane of 32.
#[inline(always)]
fn pair(a: i16, b: i16) -> v128 {
    i16x8(a, b, a, b, a, b, a, b)
}

/// `a[i] * x + b[i] * y`, with `x` and `y` as [`pair`] has them.
#[inline(always)]
fn weighted(a: v128, b: v128, by: v128) -> [v128; 2] {
    zip(a, b).map(|ab| i32x4_dot_i16x8(ab, by))
}

#[inline(always)]
fn add([a0, a1]: [v128; 2], [b0, b1]: [v128; 2]) -> [v128; 2] {
    [i32x4_add(a0, b0), i32x4_add(a1, b1)]
}

/// Calls `f` with the start of each eight samples and how many of them count.
#[inline(always)]
fn each_eight(w: usize, mut f: impl FnMut(usize, usize)) {
    for x in (0..w).step_by(8) {
        f(x, cmp::min(w - x, 8));
    }
}

/// Stores the first `n` of eight pixels.
#[inline(always)]
fn store_first<BD: BitDepth>(pixels: &mut [BD::Pixel], n: usize, values: v128) {
    if n == 8 {
        store_pixels::<BD, 8>(pixels, values);
    } else {
        let mut all = [0.as_::<BD::Pixel>(); 8];
        store_pixels::<BD, 8>(&mut all, values);
        pixels[..n].copy_from_slice(&all[..n]);
    }
}

fn wiener<BD: BitDepth>(
    p: Rav1dPictureDataComponentOffset,
    left: &[LeftPixelRow<BD::Pixel>],
    lpf: &DisjointMut<AlignedVec64<u8>>,
    lpf_off: isize,
    w: usize,
    h: usize,
    params: &LooprestorationParams,
    edges: LrEdgeFlags,
    bd: BD,
) {
    assert!(w <= MAX_WIDTH && h <= 64);
    let mut tmp = [0.as_(); PADDED_ROWS * REST_UNIT_STRIDE];
    padding::<BD>(&mut tmp, p, left, lpf, lpf_off, w, h, edges);
    let mut hor = [0u16; PADDED_ROWS * REST_UNIT_STRIDE];

    // The outer taps of a filter come in pairs of the same weight.
    let taps = params.filter.map(|filter| {
        assert!(filter[..3].iter().eq(filter[4..7].iter().rev()));
        *part::<_, 4>(&filter, 0)
    });
    let bits = u32::from(bd.bitdepth());
    let wider = 2 * u32::from(bits == 12);

    let shift = 3 + wider;
    let round = i32x4_splat((1 << (bits + 6)) + (1 << (shift - 1)));
    let most = u16x8_splat(((1u32 << (bits + 8 - shift)) - 1) as u16);
    let [f0, f1, f2, mut f3] = taps[0];
    if BD::BPC == BPC::BPC8 {
        f3 += 128;
    }
    let (outer, inner) = (pair(f0, f1), pair(f2, f3));
    for (tmp, hor) in tmp
        .chunks_exact(REST_UNIT_STRIDE)
        .zip(hor.chunks_exact_mut(REST_UNIT_STRIDE))
        .take(h + 6)
    {
        each_eight(w, |x, _| {
            // As far as the padding goes: `x` is at most `MAX_WIDTH - 8`.
            let tmp = &tmp[x..][..14];
            let at = |i: usize| load_pixels::<BD, 8>(&tmp[i..]);
            // Two samples of 12 bits fit.
            let both = |i: usize| i16x8_add(at(i), at(6 - i));
            let sum = add(
                weighted(both(0), both(1), outer),
                weighted(both(2), at(3), inner),
            );
            let [low, high] = sum.map(|sum| i32x4_shr(i32x4_add(sum, round), shift));
            let sum = u16x8_min(u16x8_narrow_i32x4(low, high), most);
            store(part_mut::<_, 8>(hor, x), sum);
        });
    }

    let shift = 11 - wider;
    let round = i32x4_splat((1 << (shift - 1)) - (1 << (bits + shift - 1)));
    let most = i16x8_splat(bd.into_c() as i16);
    let [f0, f1, f2, f3] = taps[1];
    let by = [pair(f0, f1), pair(f2, f3), pair(f2, f1), pair(f0, 0)];
    let stride = p.pixel_stride::<BD>();
    for y in 0..h {
        let hor = &hor[y * REST_UNIT_STRIDE..][..7 * REST_UNIT_STRIDE];
        let dst = &mut *(p + y as isize * stride).slice_mut::<BD>(w);
        each_eight(w, |x, n| {
            // These are less than `1 << 15`.
            let at = |i: usize| load(part::<_, 8>(hor, i * REST_UNIT_STRIDE + x));
            let sum = if BD::BPC == BPC::BPC8 {
                // And with 8 bits less than `1 << 13`, so that two of them fit.
                let both = |i: usize| i16x8_add(at(i), at(6 - i));
                add(
                    weighted(both(0), both(1), by[0]),
                    weighted(both(2), at(3), by[1]),
                )
            } else {
                add(
                    add(weighted(at(0), at(1), by[0]), weighted(at(2), at(3), by[1])),
                    add(
                        weighted(at(4), at(5), by[2]),
                        weighted(at(6), i16x8_splat(0), by[3]),
                    ),
                )
            };
            let [low, high] = sum.map(|sum| i32x4_shr(i32x4_add(sum, round), shift));
            // Held to 16 bits with a sign first, and then to those of a sample.
            let sum = i16x8_narrow_i32x4(low, high);
            let sum = i16x8_max(i16x8_min(sum, most), i16x8_splat(0));
            store_first::<BD>(&mut dst[x..], n, sum);
        });
    }
}

/// The lanes of a row of sums, which are as many as there are samples in a padded row and
/// as fill whole vectors.
const LANES: usize = REST_UNIT_STRIDE.next_multiple_of(8);

/// A row of sums, and what is read past its end.
type Row<T> = [T; ROW];
const ROW: usize = LANES + 16;

/// Sums of samples and of their squares, for each column.
struct Columns {
    sum: Row<i16>,
    squares: Row<i32>,
}

/// Eight samples of a padded row, which is 0 after its end.
#[inline(always)]
fn padded(row: &[u8], x: usize) -> v128 {
    if x + 8 <= REST_UNIT_STRIDE {
        load_pixels::<BitDepth8, 8>(&row[x..])
    } else {
        let mut last = [0; 8];
        let row = &row[x..];
        last[..row.len()].copy_from_slice(row);
        load_pixels::<BitDepth8, 8>(&last)
    }
}

impl Columns {
    fn new() -> Self {
        Self {
            sum: [0; ROW],
            squares: [0; ROW],
        }
    }

    /// Adds a row, and takes away the one that was added first, if it is still in.
    #[inline(always)]
    fn slide(&mut self, new: &[u8], old: Option<&[u8]>, columns: usize) {
        each_eight(columns, |x, _| {
            let new = padded(new, x);
            let old = match old {
                Some(old) => padded(old, x),
                None => i16x8_splat(0),
            };
            let sum = part_mut::<_, 8>(&mut self.sum, x);
            store(sum, i16x8_add(load(sum), i16x8_sub(new, old)));
            let squares = zip(new, old);
            let by = zip(new, i16x8_neg(old));
            for i in 0..2 {
                let to = part_mut::<_, 4>(&mut self.squares, x + 4 * i);
                store(to, i32x4_add(load(to), i32x4_dot_i16x8(squares[i], by[i])));
            }
        });
    }
}

/// What [`selfguided_filter`] has in `sum` and `sumsq` when it weighs them.
#[derive(Clone, Copy)]
struct Weights {
    a: Row<i16>,
    b: Row<i32>,
}

impl Weights {
    const NEW: Self = Self {
        a: [0; ROW],
        b: [0; ROW],
    };

    /// From the sums over boxes of `SIDE` columns. Fills what is from one
    /// before to one after the `w` samples, of which the first is at 1.
    #[inline(always)]
    fn fill<const SIDE: usize>(&mut self, columns: &Columns, w: usize, strength: u32) {
        let n = i32x4_splat((SIDE * SIDE) as i32);
        let one_by_x = i32x4_splat(if SIDE == 5 { 164 } else { 455 });
        let strength = u32x4_splat(strength);
        let round = u32x4_splat(1 << 19);
        let zero = i32x4_splat(0);
        each_eight(w + 2, |x, _| {
            // The box around column `x + 2` of the padded rows.
            let first = x + 2 - SIDE / 2;
            let sums = part::<_, 16>(&columns.sum, first);
            let squares = part::<_, 16>(&columns.squares, first);
            let mut sum = i16x8_splat(0);
            let mut square = [zero; 2];
            for i in 0..SIDE {
                sum = i16x8_add(sum, load(part::<_, 8>(sums, i)));
                square = add(
                    square,
                    [
                        load(part::<_, 4>(squares, i)),
                        load(part::<_, 4>(squares, i + 4)),
                    ],
                );
            }
            let sum_squared = [
                i32x4_extmul_low_i16x8(sum, sum),
                i32x4_extmul_high_i16x8(sum, sum),
            ];
            let mut index = [[0u32; 4]; 2];
            for i in 0..2 {
                let p = i32x4_sub(i32x4_mul(square[i], n), sum_squared[i]);
                let z = i32x4_add(i32x4_mul(i32x4_max(p, zero), strength), round);
                store(&mut index[i], u32x4_min(u32x4_shr(z, 20), u32x4_splat(255)));
            }
            let index: &[u32; 8] = index.as_flattened().try_into().unwrap();
            let a = index.map(|z| i16::from(dav1d_sgr_x_by_x[z as usize]));
            let a = load(&a);
            store(part_mut::<_, 8>(&mut self.a, x), a);
            let b = [
                i32x4_extmul_low_i16x8(a, sum),
                i32x4_extmul_high_i16x8(a, sum),
            ];
            for (i, b) in b.into_iter().enumerate() {
                let b = i32x4_add(i32x4_mul(b, one_by_x), i32x4_splat(1 << 11));
                store(part_mut::<_, 4>(&mut self.b, x + 4 * i), u32x4_shr(b, 12));
            }
        });
    }

    /// The weights left of, over and right of the eight samples from `x` on.
    #[inline(always)]
    fn around(&self, x: usize) -> [[v128; 3]; 3] {
        let a = part::<_, 10>(&self.a, x);
        let b = part::<_, 10>(&self.b, x);
        [
            [0, 1, 2].map(|i| load(part::<_, 8>(a, i))),
            [0, 1, 2].map(|i| load(part::<_, 4>(b, i))),
            [0, 1, 2].map(|i| load(part::<_, 4>(b, i + 4))),
        ]
    }
}

/// The sum of two vectors, and the shift of one to the left, in lanes of some width.
type Arithmetic<Add, Shl> = (Add, Shl);

/// 6 of the one in the middle and 5 of those next to it.
#[inline(always)]
fn six(
    [left, middle, right]: [v128; 3],
    (add, shl): Arithmetic<impl Fn(v128, v128) -> v128, impl Fn(v128, u32) -> v128>,
) -> v128 {
    let all = add(add(left, right), middle);
    add(add(shl(all, 2), all), middle)
}

/// 4 of those in a cross and 3 of those in the corners.
#[inline(always)]
fn eight(
    [above, middle, below]: [[v128; 3]; 3],
    (add, shl): Arithmetic<impl Fn(v128, v128) -> v128, impl Fn(v128, u32) -> v128>,
) -> v128 {
    let cross = add(add(middle[0], middle[1]), middle[2]);
    let cross = add(cross, add(above[1], below[1]));
    let corners = add(add(above[0], above[2]), add(below[0], below[2]));
    let all = add(cross, corners);
    add(add(shl(all, 1), all), cross)
}

/// [`selfguided_filter`] over boxes of `SIDE` by `SIDE` samples of 8 bits.
#[inline(never)]
fn selfguided<const SIDE: usize>(
    dst: &mut [i16; 64 * MAX_WIDTH],
    src: &[u8; PADDED_ROWS * REST_UNIT_STRIDE],
    w: usize,
    h: usize,
    strength: u32,
) {
    const { assert!(SIDE == 3 || SIDE == 5) };
    assert!(w <= MAX_WIDTH && h <= 64);
    let row = |y: usize| &src[y * REST_UNIT_STRIDE..][..REST_UNIT_STRIDE];
    let columns_wide = w + 6;
    let mut columns = Columns::new();
    let mut added = 0;
    // The weights of the box around row `y` of the padded rows.
    let mut fill = |weights: &mut Weights, y: usize| {
        while added <= y + SIDE / 2 {
            let old = added.checked_sub(SIDE).map(row);
            columns.slide(row(added), old, columns_wide);
            added += 1;
        }
        weights.fill::<SIDE>(&columns, w, strength);
    };

    let mut weights = [Weights::NEW; 3];
    // `b - a * src`, in the bits of a sample.
    let finish = |a: v128, b: [v128; 2], src: v128, shift: u32| {
        let round = i32x4_splat(1 << (shift - 1));
        let by = [
            i32x4_extmul_low_i16x8(a, src),
            i32x4_extmul_high_i16x8(a, src),
        ];
        let v = [0, 1].map(|i| i32x4_shr(i32x4_add(i32x4_sub(b[i], by[i]), round), shift));
        i16x8_narrow_i32x4(v[0], v[1])
    };
    let src_at = |y: usize, x: usize| padded(row(y + 3), x + 3);
    // Intrinsics are not `Fn` themselves.
    let in_16_bits = (|a, b| i16x8_add(a, b), |a, by| i16x8_shl(a, by));
    let in_32_bits = (|a, b| i32x4_add(a, b), |a, by| i32x4_shl(a, by));

    if SIDE == 5 {
        let row_of = |weights: &Weights, x: usize| {
            let [a, low, high] = weights.around(x);
            let narrow = six(a, in_16_bits);
            (narrow, [low, high].map(|b| six(b, in_32_bits)))
        };
        fill(&mut weights[0], 2);
        for (y, dst) in dst.chunks_exact_mut(MAX_WIDTH).take(h).enumerate() {
            let (above, below) = weights.split_at_mut(1);
            if y % 2 == 0 {
                fill(&mut below[0], y + 4);
                each_eight(w, |x, _| {
                    let (a, b) = row_of(&above[0], x);
                    let (a1, b1) = row_of(&below[0], x);
                    let v = finish(i16x8_add(a, a1), add(b, b1), src_at(y, x), 9);
                    store(part_mut::<_, 8>(dst, x), v);
                });
            } else {
                each_eight(w, |x, _| {
                    let (a, b) = row_of(&below[0], x);
                    store(part_mut::<_, 8>(dst, x), finish(a, b, src_at(y, x), 8));
                });
                weights.swap(0, 1);
            }
        }
    } else {
        fill(&mut weights[0], 2);
        fill(&mut weights[1], 3);
        for (y, dst) in dst.chunks_exact_mut(MAX_WIDTH).take(h).enumerate() {
            fill(&mut weights[2], y + 4);
            each_eight(w, |x, _| {
                let rows = [0, 1, 2].map(|i| weights[i].around(x));
                let a = eight(rows.map(|row| row[0]), in_16_bits);
                let b = [1, 2].map(|i| eight(rows.map(|row| row[i]), in_32_bits));
                store(part_mut::<_, 8>(dst, x), finish(a, b, src_at(y, x), 9));
            });
            weights.rotate_left(1);
        }
    }
}

/// The filter over boxes of 5 samples a side, with the one over boxes of 3 added
/// to it if `THREE`.
fn sgr<const THREE: bool>(
    p: Rav1dPictureDataComponentOffset,
    left: &[LeftPixelRow<u8>],
    lpf: &DisjointMut<AlignedVec64<u8>>,
    lpf_off: isize,
    w: usize,
    h: usize,
    params: &LooprestorationParams,
    edges: LrEdgeFlags,
) {
    let mut tmp = [0; PADDED_ROWS * REST_UNIT_STRIDE];
    padding::<BitDepth8>(&mut tmp, p, left, lpf, lpf_off, w, h, edges);
    let sgr = params.sgr();
    let mut five = [0; 64 * MAX_WIDTH];
    let mut three = [0; 64 * MAX_WIDTH];
    selfguided::<5>(&mut five, &tmp, w, h, sgr.s0);
    if THREE {
        selfguided::<3>(&mut three, &tmp, w, h, sgr.s1);
    }
    let by = pair(sgr.w0, if THREE { sgr.w1 } else { 0 });
    let round = i32x4_splat(1 << 10);
    let stride = p.pixel_stride::<BitDepth8>();
    let rows = five
        .chunks_exact(MAX_WIDTH)
        .zip(three.chunks_exact(MAX_WIDTH));
    for (y, (five, three)) in rows.take(h).enumerate() {
        let p = &mut *(p + y as isize * stride).slice_mut::<BitDepth8>(w);
        // The samples as they were, which `tmp` has.
        let src = &tmp[(y + 3) * REST_UNIT_STRIDE..][..REST_UNIT_STRIDE];
        each_eight(w, |x, n| {
            let v = weighted(
                load(part::<_, 8>(five, x)),
                load(part::<_, 8>(three, x)),
                by,
            );
            let [low, high] = v.map(|v| i32x4_shr(i32x4_add(v, round), 11));
            let v = i16x8_add_sat(i16x8_narrow_i32x4(low, high), padded(src, x + 3));
            // Storing 8 bits holds a value to them.
            store_first::<BitDepth8>(&mut p[x..], n, v);
        });
    }
}

/// # Safety
///
/// Must be called by [`loop_restoration_filter::Fn::call`].
unsafe extern "C" fn wiener_erased<BD: BitDepth>(
    _p_ptr: *mut DynPixel,
    _stride: isize,
    left: *const LeftPixelRow<DynPixel>,
    lpf_ptr: *const DynPixel,
    w: c_int,
    h: c_int,
    params: &LooprestorationParams,
    edges: LrEdgeFlags,
    bitdepth_max: c_int,
    p: FFISafeRav1dPictureDataComponentOffset,
    lpf: *const FFISafe<DisjointMut<AlignedVec64<u8>>>,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `loop_restoration_filter::Fn::call`.
    let p = unsafe { FFISafe::from_with_offset(p) };
    // SAFETY: Was passed as `FFISafe::new(_)` in `loop_restoration_filter::Fn::call`.
    let lpf = unsafe { FFISafe::get(lpf) };
    let lpf_off = reconstruct_lpf_offset::<BD>(lpf, lpf_ptr.cast());
    let (w, h) = (w as usize, h as usize);
    // SAFETY: Length sliced in `loop_restoration_filter::Fn::call`.
    let left = unsafe { slice::from_raw_parts(left.cast(), h) };
    let bd = BD::from_c(bitdepth_max);
    wiener::<BD>(p, left, lpf, lpf_off, w, h, params, edges, bd);
}

/// # Safety
///
/// Must be called by [`loop_restoration_filter::Fn::call`], for 8 bits.
unsafe extern "C" fn sgr_erased<const THREE: bool>(
    _p_ptr: *mut DynPixel,
    _stride: isize,
    left: *const LeftPixelRow<DynPixel>,
    lpf_ptr: *const DynPixel,
    w: c_int,
    h: c_int,
    params: &LooprestorationParams,
    edges: LrEdgeFlags,
    _bitdepth_max: c_int,
    p: FFISafeRav1dPictureDataComponentOffset,
    lpf: *const FFISafe<DisjointMut<AlignedVec64<u8>>>,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `loop_restoration_filter::Fn::call`.
    let p = unsafe { FFISafe::from_with_offset(p) };
    // SAFETY: Was passed as `FFISafe::new(_)` in `loop_restoration_filter::Fn::call`.
    let lpf = unsafe { FFISafe::get(lpf) };
    let lpf_off = reconstruct_lpf_offset::<BitDepth8>(lpf, lpf_ptr.cast());
    let (w, h) = (w as usize, h as usize);
    // SAFETY: Length sliced in `loop_restoration_filter::Fn::call`.
    let left = unsafe { slice::from_raw_parts(left.cast(), h) };
    sgr::<THREE>(p, left, lpf, lpf_off, w, h, params, edges);
}

impl Rav1dLoopRestorationDSPContext {
    #[inline(always)]
    pub(super) const fn init_wasm<BD: BitDepth>(mut self, flags: CpuFlags) -> Self {
        if !flags.contains(CpuFlags::SIMD128) {
            return self;
        }

        self.wiener = [
            loop_restoration_filter::Fn::new(wiener_erased::<BD>),
            loop_restoration_filter::Fn::new(wiener_erased::<BD>),
        ];
        if matches!(BD::BPC, BPC::BPC8) {
            // Boxes of 3 alone stay with the portable code, which the compiler
            // makes faster vectors of.
            self.sgr[0] = loop_restoration_filter::Fn::new(sgr_erased::<false>);
            self.sgr[2] = loop_restoration_filter::Fn::new(sgr_erased::<true>);
        }

        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::av1::dec::align::Align64;
    use crate::av1::dec::bitdepth::BitDepth16;
    use crate::av1::dec::picture::Rav1dPictureDataComponent;
    use crate::av1::dec::wasm::testing::Random;

    const STRIDE: usize = 448;
    const LEN: usize = STRIDE * 64;

    fn compare<BD: BitDepth>(bd: BD, pixel: impl Fn(u32) -> BD::Pixel) {
        let bits = bd.bitdepth();
        let portable = Rav1dLoopRestorationDSPContext::default::<BD>();
        let simd = Rav1dLoopRestorationDSPContext::new::<BD>(CpuFlags::SIMD128, bits);
        let max = bd.into_c() as u32;
        let mut random = Random::new();
        let vec = |random: &mut Random, len: usize| -> Vec<BD::Pixel> {
            let chunks = std::iter::repeat_with(|| random.samples::<_, 64>(max, &pixel));
            chunks.flatten().take(len).collect()
        };
        for round in 0..60 {
            let pixels = vec(&mut random, LEN);
            let left: Vec<LeftPixelRow<BD::Pixel>> =
                (0..64).map(|_| random.samples(max, &pixel)).collect();
            let rows = vec(&mut random, STRIDE * 8);
            let mut lpf = AlignedVec64::new();
            lpf.try_resize(size_of_val(&rows[..]), 0).unwrap();
            lpf.copy_from_slice(rows.as_bytes());
            let lpf = DisjointMut::new(lpf);
            let edges = LrEdgeFlags::from_bits_truncate(random.next(16) as u8);
            let w = match round % 4 {
                0 => MAX_WIDTH,
                1 => MAX_WIDTH - random.next(9) as usize,
                _ => 1 + random.next(MAX_WIDTH as u32) as usize,
            };
            let h = [64, 1 + random.next(64) as usize, 56][round % 3];

            let mut wiener = LooprestorationParams::default();
            for filter in &mut wiener.filter {
                let [a, b, c] = [(-5, 16), (-23, 32), (-17, 64)]
                    .map(|(least, n)| 2 * (least + random.next(n) as i16) / 2);
                let middle = 128 - 2 * (a + b + c);
                *filter = [a, b, c, middle, c, b, a, 0];
            }
            if BD::BPC == BPC::BPC8 {
                wiener.filter[0][3] -= 128;
            }
            let mut sgr = LooprestorationParams::default();
            *sgr.sgr_mut() = LooprestorationParamsSgr {
                s0: [140, 112, 93, 80, 70, 58, 47, 37][random.next(8) as usize],
                s1: [3236, 2158, 1618, 1438, 1295, 1177][random.next(6) as usize],
                w0: random.next(128) as i16 - 96,
                w1: random.next(128) as i16 - 32,
            };
            let filters = [
                (&portable.wiener[0], &simd.wiener[0], &wiener),
                (&portable.wiener[1], &simd.wiener[1], &wiener),
                (&portable.sgr[0], &simd.sgr[0], &sgr),
                (&portable.sgr[2], &simd.sgr[2], &sgr),
            ];
            for (n, (portable, simd, params)) in filters.into_iter().enumerate() {
                let run = |filter: &loop_restoration_filter::Fn| {
                    let mut copy = Align64([0u16.as_(); LEN]);
                    copy.0.copy_from_slice(&pixels);
                    let picture = Rav1dPictureDataComponent::wrap_buf::<BD>(&mut copy.0, STRIDE);
                    let dst = picture.with_offset::<BD>() + 8usize;
                    let (w, h) = (w as c_int, h as c_int);
                    filter.call::<BD>(dst, &left, &lpf, 8, w, h, params, edges, bd);
                    drop(picture);
                    copy.0.to_vec()
                };
                assert!(
                    run(simd) == run(portable),
                    "filter {n}, {w}x{h}, up to {max}"
                );
            }
        }
    }

    #[test]
    fn units_are_filtered_as_by_the_portable_code() {
        compare(BitDepth8::new(()), |px| px as u8);
        compare(BitDepth16::new(0x3ff), |px| px as u16);
        compare(BitDepth16::new(0xfff), |px| px as u16);
    }
}
