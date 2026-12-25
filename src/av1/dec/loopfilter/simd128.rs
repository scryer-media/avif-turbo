//! The loop filter with WebAssembly's fixed-width SIMD: the eight lines across the edge
//! of two units at a time, each sample in 16 bits.
//!
//! Written from the portable functions of the parent module, for which they are
//! exact replacements.

use std::arch::wasm32::*;

use super::*;
use crate::av1::dec::wasm::{load_pixels, store_pixels, transpose8x8};

/// Where the first sample after the edge is in [`Lines`].
const Q0: usize = 7;

/// The samples from the seventh before the edge on. A lane is a line across the edge.
type Lines = [v128; 2 * Q0];

/// How much there may be between samples for them to be filtered, for each line.
#[derive(Clone, Copy)]
struct Limits {
    e: v128,
    i: v128,
    h: v128,
}

#[inline(always)]
fn difference(a: v128, b: v128) -> v128 {
    i16x8_abs(i16x8_sub(a, b))
}

/// Filters the lines of `active` with the filter of width `WD`, and tells how many samples
/// on each side of the edge may have changed.
#[inline(always)]
fn filter<const WD: usize>(s: &mut Lines, limits: Limits, active: v128, bits: u32) -> usize {
    let one = i16x8_splat(1 << (bits - 8));
    let &mut [p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6] = s;
    let within = |limit: v128, pairs: &[[v128; 2]]| {
        let largest = pairs
            .iter()
            .map(|&[a, b]| difference(a, b))
            .reduce(|a, b| i16x8_max(a, b))
            .unwrap();
        i16x8_le(largest, limit)
    };

    let both = i16x8_add(
        i16x8_shl(difference(p0, q0), 1),
        i16x8_shr(difference(p1, q1), 1),
    );
    let mut mask = v128_and(active, i16x8_le(both, limits.e));
    mask = v128_and(mask, within(limits.i, &[[p1, p0], [q1, q0]]));
    if WD > 4 {
        mask = v128_and(mask, within(limits.i, &[[p2, p1], [q2, q1]]));
    }
    if WD > 6 {
        mask = v128_and(mask, within(limits.i, &[[p3, p2], [q3, q2]]));
    }
    if !v128_any_true(mask) {
        return 0;
    }

    let mut flat = i16x8_splat(0);
    if WD > 4 {
        flat = v128_and(mask, within(one, &[[p2, p0], [p1, p0], [q1, q0], [q2, q0]]));
    }
    if WD > 6 {
        flat = v128_and(flat, within(one, &[[p3, p0], [q3, q0]]));
    }
    let mut changed = 0;

    let narrow = v128_andnot(mask, flat);
    if v128_any_true(narrow) {
        let hev = v128_or(
            i16x8_gt(difference(p1, p0), limits.h),
            i16x8_gt(difference(q1, q0), limits.h),
        );
        let (low, high) = (
            i16x8_splat(-128 << (bits - 8)),
            i16x8_splat((128 << (bits - 8)) - 1),
        );
        let clip = |v| i16x8_max(i16x8_min(v, high), low);
        let most = i16x8_splat(((1 << bits) - 1) as i16);
        let clip_pixel = |v| i16x8_max(i16x8_min(v, most), i16x8_splat(0));

        let f = v128_and(clip(i16x8_sub(p1, q1)), hev);
        let step = i16x8_mul(i16x8_sub(q0, p0), i16x8_splat(3));
        let f = clip(i16x8_add(step, f));
        let f1 = i16x8_shr(i16x8_min(i16x8_add(f, i16x8_splat(4)), high), 3);
        let f2 = i16x8_shr(i16x8_min(i16x8_add(f, i16x8_splat(3)), high), 3);
        let f = i16x8_shr(i16x8_add(f1, i16x8_splat(1)), 1);
        let outer = v128_andnot(narrow, hev);

        let mut set = |at: usize, value: v128, mask: v128| {
            s[at] = v128_bitselect(clip_pixel(value), s[at], mask);
        };
        set(Q0 - 2, i16x8_add(p1, f), outer);
        set(Q0 - 1, i16x8_add(p0, f2), narrow);
        set(Q0, i16x8_sub(q0, f1), narrow);
        set(Q0 + 1, i16x8_sub(q1, f), outer);
        changed = 2;
    }
    if WD == 4 || !v128_any_true(flat) {
        return changed;
    }

    // The sum of the samples under a filter that moves by one sample at a time: each step
    // adds two samples and takes two away. It is at most 16 times a sample of 12 bits,
    // and with what rounds it still less than `1 << 16`.
    macro_rules! slide {
        ($sum:expr, $shift:literal, $mask:expr, $first:literal,
         [$([$add0:ident + $add1:ident - $sub0:ident - $sub1:ident]),*]) => {{
            let mut sum = i16x8_add($sum, i16x8_splat(1 << ($shift - 1)));
            let mut at = $first;
            s[at] = v128_bitselect(u16x8_shr(sum, $shift), s[at], $mask);
            $(
                sum = i16x8_add(sum, i16x8_sub($add0, $sub0));
                sum = i16x8_add(sum, i16x8_sub($add1, $sub1));
                at += 1;
                s[at] = v128_bitselect(u16x8_shr(sum, $shift), s[at], $mask);
            )*
        }};
    }
    let add = |all: &[v128]| all.iter().copied().reduce(|a, b| i16x8_add(a, b)).unwrap();

    if WD == 6 {
        slide!(
            add(&[p2, p2, p2, p1, p1, p0, p0, q0]),
            3,
            flat,
            5,
            [
                [q0 + q1 - p2 - p2],
                [q1 + q2 - p2 - p1],
                [q2 + q2 - p1 - p0]
            ]
        );
        return 2;
    }

    let mut wide = i16x8_splat(0);
    if WD == 16 {
        let far = [[p6, p0], [p5, p0], [p4, p0], [q4, q0], [q5, q0], [q6, q0]];
        wide = v128_and(flat, within(one, &far));
    }
    let middle = v128_andnot(flat, wide);
    if v128_any_true(middle) {
        slide!(
            add(&[p3, p3, p3, p2, p2, p1, p0, q0]),
            3,
            middle,
            4,
            [
                [p1 + q1 - p3 - p2],
                [p0 + q2 - p3 - p1],
                [q0 + q3 - p3 - p0],
                [q1 + q3 - p2 - q0],
                [q2 + q3 - p1 - q1]
            ]
        );
        changed = 3;
    }
    if WD == 16 && v128_any_true(wide) {
        let p6x7 = i16x8_mul(p6, i16x8_splat(7));
        slide!(
            add(&[p6x7, p5, p5, p4, p4, p3, p2, p1, p0, q0]),
            4,
            wide,
            1,
            [
                [p3 + q1 - p6 - p6],
                [p2 + q2 - p6 - p5],
                [p1 + q3 - p6 - p4],
                [p0 + q4 - p6 - p3],
                [q0 + q5 - p6 - p2],
                [q1 + q6 - p6 - p1],
                [q2 + q6 - p5 - p0],
                [q3 + q6 - p4 - q0],
                [q4 + q6 - p3 - q1],
                [q5 + q6 - p2 - q2],
                [q6 + q6 - p1 - q3]
            ]
        );
        changed = 6;
    }
    changed
}

/// Filters `N` lines across a horizontal edge.
#[inline(always)]
fn filter_v<BD: BitDepth, const WD: usize, const N: usize>(
    dst: Rav1dPictureDataComponentOffset,
    limits: Limits,
    active: v128,
    bits: u32,
) {
    let stride = dst.pixel_stride::<BD>();
    let row = |at: usize| dst + (at as isize - Q0 as isize) * stride;
    let reach = reach(WD);
    let mut s = [i16x8_splat(0); 2 * Q0];
    for at in Q0 - reach..Q0 + reach {
        s[at] = load_pixels::<BD, N>(&row(at).slice::<BD>(N));
    }
    let changed = filter::<WD>(&mut s, limits, active, bits);
    for at in Q0 - changed..Q0 + changed {
        store_pixels::<BD, N>(&mut row(at).slice_mut::<BD>(N), s[at]);
    }
}

/// Filters `N` lines across a vertical edge.
#[inline(always)]
fn filter_h<BD: BitDepth, const WD: usize, const N: usize>(
    dst: Rav1dPictureDataComponentOffset,
    limits: Limits,
    active: v128,
    bits: u32,
) {
    let stride = dst.pixel_stride::<BD>();
    let row = |y: usize| dst + y as isize * stride;
    let zero = i16x8_splat(0);
    let mut s = [zero; 2 * Q0];
    let mut rows = [zero; 8];
    if WD == 16 {
        let mut right = [zero; 8];
        for y in 0..N {
            // Two loads that have the samples next to the edge in common.
            let line = (row(y) - Q0).slice::<BD>(2 * Q0);
            rows[y] = load_pixels::<BD, 8>(&line);
            right[y] = load_pixels::<BD, 8>(&line[2 * Q0 - 8..]);
        }
        s[..8].copy_from_slice(&transpose8x8(rows));
        s[2 * Q0 - 8..].copy_from_slice(&transpose8x8(right));
    } else {
        let reach = reach(WD);
        for y in 0..N {
            let line = (row(y) - reach).slice::<BD>(2 * reach);
            rows[y] = match WD {
                8 => load_pixels::<BD, 8>(&line),
                6 => load_pixels::<BD, 6>(&line),
                _ => load_pixels::<BD, 4>(&line),
            };
        }
        let columns = transpose8x8(rows);
        s[Q0 - reach..Q0 + reach].copy_from_slice(&columns[..2 * reach]);
    }
    let changed = filter::<WD>(&mut s, limits, active, bits);
    let columns = |from: usize| transpose8x8(std::array::from_fn(|i| s[from + i]));
    match changed {
        0 => {}
        2 => {
            let rows = columns(Q0 - 2);
            for y in 0..N {
                store_pixels::<BD, 4>(&mut (row(y) - 2_usize).slice_mut::<BD>(4), rows[y]);
            }
        }
        3 => {
            let rows = columns(Q0 - 3);
            for y in 0..N {
                store_pixels::<BD, 6>(&mut (row(y) - 3_usize).slice_mut::<BD>(6), rows[y]);
            }
        }
        _ => {
            let (left, right) = (columns(Q0 - 6), columns(Q0 - 2));
            for y in 0..N {
                let line = &mut *(row(y) - 6_usize).slice_mut::<BD>(12);
                store_pixels::<BD, 8>(line, left[y]);
                store_pixels::<BD, 8>(&mut line[4..], right[y]);
            }
        }
    }
}

/// How many samples on each side of the edge the filter of width `wd` reads.
const fn reach(wd: usize) -> usize {
    match wd {
        16 => 7,
        _ => wd / 2,
    }
}

#[derive(Clone, Copy, PartialEq)]
struct Unit {
    wd: usize,
    level: u8,
}

/// Filters a unit of four lines, or two next to each other of the same width.
#[inline(never)]
fn filter_units<BD: BitDepth, const HV: usize>(
    dst: Rav1dPictureDataComponentOffset,
    units: [Option<Unit>; 2],
    lut: &Av1FilterLUT,
    bd: BD,
) {
    let [Some(first), second] = units else {
        return;
    };
    let bits = u32::from(bd.bitdepth());
    let levels = [first, second.unwrap_or(first)].map(|unit| unit.level);
    let of_both = |limit: &dyn Fn(u8) -> u8| {
        let [a, b] = levels.map(|level| i16x8_splat(i16::from(limit(level)) << (bits - 8)));
        i64x2_shuffle::<0, 2>(a, b)
    };
    let limits = Limits {
        e: of_both(&|level| lut.e[usize::from(level)]),
        i: of_both(&|level| lut.i[usize::from(level)]),
        h: of_both(&|level| level >> 4),
    };
    macro_rules! run {
        ($n:literal, $active:expr) => {
            match (HV::from_repr(HV).unwrap(), first.wd) {
                (HV::H, 4) => filter_h::<BD, 4, $n>(dst, limits, $active, bits),
                (HV::H, 6) => filter_h::<BD, 6, $n>(dst, limits, $active, bits),
                (HV::H, 8) => filter_h::<BD, 8, $n>(dst, limits, $active, bits),
                (HV::H, _) => filter_h::<BD, 16, $n>(dst, limits, $active, bits),
                (HV::V, 4) => filter_v::<BD, 4, $n>(dst, limits, $active, bits),
                (HV::V, 6) => filter_v::<BD, 6, $n>(dst, limits, $active, bits),
                (HV::V, 8) => filter_v::<BD, 8, $n>(dst, limits, $active, bits),
                (HV::V, _) => filter_v::<BD, 16, $n>(dst, limits, $active, bits),
            }
        };
    }
    if second.is_some() {
        run!(8, i64x2(-1, -1));
    } else {
        run!(4, i64x2(-1, 0));
    }
}

/// [`loop_filter_sb128_rust`].
fn loop_filter_sb128<BD: BitDepth, const HV: usize, const YUV: usize>(
    dst: Rav1dPictureDataComponentOffset,
    vmask: &[u32; 3],
    lvl: WithOffset<&DisjointMut<AlignedVec2<u8>>>,
    b4_stride: usize,
    lut: &Align16<Av1FilterLUT>,
    bd: BD,
) {
    let stride = dst.pixel_stride::<BD>();
    let (stridea, b4_stridea, b4_strideb) = match HV::from_repr(HV).unwrap() {
        HV::H => (stride, b4_stride, 1),
        HV::V => (1, 1, b4_stride),
    };
    let luma = matches!(YUV::from_repr(YUV).unwrap(), YUV::Y);
    let any = vmask[0] | vmask[1] | if luma { vmask[2] } else { 0 };
    let unit = |n: usize| {
        let in_mask = |mask: u32| mask.checked_shr(n as u32).unwrap_or(0) & 1 != 0;
        if !in_mask(any) {
            return None;
        }
        let lvl = lvl + 4 * n * b4_stridea;
        let level = match *lvl.data.index(lvl.offset) {
            0 => *lvl.data.index((lvl - 4 * b4_strideb).offset),
            level => level,
        };
        let wd = match (luma, in_mask(vmask[1])) {
            (true, _) if in_mask(vmask[2]) => 16,
            (true, true) => 8,
            (false, true) => 6,
            (_, false) => 4,
        };
        (level != 0).then_some(Unit { wd, level })
    };

    let end = (u32::BITS - any.leading_zeros()) as usize;
    let mut n = 0;
    while n < end {
        let Some(first) = unit(n) else {
            n += 1;
            continue;
        };
        let second = unit(n + 1).filter(|second| second.wd == first.wd);
        let dst = dst + (4 * n) as isize * stridea;
        filter_units::<BD, { HV }>(dst, [Some(first), second], &lut.0, bd);
        n += 1 + usize::from(second.is_some());
    }
}

/// # Safety
///
/// Must be called by [`loopfilter_sb::Fn::call`].
unsafe extern "C" fn loop_filter_sb128_erased<BD: BitDepth, const HV: usize, const YUV: usize>(
    _dst_ptr: *mut DynPixel,
    _stride: isize,
    vmask: &[u32; 3],
    _lvl_ptr: *const [u8; 4],
    b4_stride: isize,
    lut: &Align16<Av1FilterLUT>,
    _w: c_int,
    bitdepth_max: c_int,
    dst: FFISafeRav1dPictureDataComponentOffset,
    lvl: WithOffset<*const FFISafe<DisjointMut<AlignedVec2<u8>>>>,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `loopfilter_sb::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `loopfilter_sb::Fn::call`.
    let lvl = unsafe { FFISafe::from_with_offset(lvl) };
    let bd = BD::from_c(bitdepth_max);
    loop_filter_sb128::<BD, { HV }, { YUV }>(dst, vmask, lvl, b4_stride as usize, lut, bd);
}

impl Rav1dLoopFilterDSPContext {
    #[inline(always)]
    pub(super) const fn init_wasm<BD: BitDepth>(mut self, flags: CpuFlags) -> Self {
        use HV::*;
        use YUV::*;
        if !flags.contains(CpuFlags::SIMD128) {
            return self;
        }

        let sb = &mut self.loop_filter_sb;
        sb.y.h = loopfilter_sb::Fn::new(loop_filter_sb128_erased::<BD, { H as _ }, { Y as _ }>);
        sb.y.v = loopfilter_sb::Fn::new(loop_filter_sb128_erased::<BD, { V as _ }, { Y as _ }>);
        sb.uv.h = loopfilter_sb::Fn::new(loop_filter_sb128_erased::<BD, { H as _ }, { UV as _ }>);
        sb.uv.v = loopfilter_sb::Fn::new(loop_filter_sb128_erased::<BD, { V as _ }, { UV as _ }>);

        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::av1::dec::align::Align64;
    use crate::av1::dec::bitdepth::{BitDepth16, BitDepth8};
    use crate::av1::dec::lf_mask::rav1d_calc_eih;
    use crate::av1::dec::picture::Rav1dPictureDataComponent;
    use crate::av1::dec::wasm::testing::Random;

    const STRIDE: usize = 192;
    const SIDE: usize = 144;

    fn compare<BD: BitDepth, const HV: usize, const YUV: usize>(
        bd: BD,
        pixel: impl Fn(u32) -> BD::Pixel,
    ) {
        let max = bd.into_c() as u32;
        let mut random = Random::new();
        let mut changed = 0;
        for _ in 0..400 {
            // An edge with a step of any height, between samples that are nearly the same.
            let (step, noise) = (random.next(max / 8 + 1), random.next(6));
            let base = random.next(max + 1);
            let pixels: Vec<BD::Pixel> = (0..STRIDE * SIDE)
                .map(|at| {
                    let (x, y) = (at % STRIDE, at / STRIDE);
                    let across = if HV == self::HV::H as usize { x } else { y };
                    let after = if across >= 8 { step } else { 0 };
                    let shift = max.ilog2() - 7;
                    pixel((base + after + (random.next(noise + 1) << shift)).min(max))
                })
                .collect();
            let mut lut = Align16(Av1FilterLUT::default());
            rav1d_calc_eih(&mut lut.0, random.next(8) as u8);
            let mut levels = AlignedVec2::new();
            levels.try_resize(4 * 40 * 40, 0).unwrap();
            for level in levels.iter_mut() {
                *level = [0, 1, 1, 1][random.next(4) as usize] * random.next(64) as u8;
            }
            let levels = DisjointMut::new(levels);
            let mut mask = [0; 3];
            for n in 0..32 {
                // Mostly runs of the same width.
                let which = if random.next(3) == 0 {
                    random.next(4)
                } else {
                    n / 8
                };
                if let Some(mask) = mask.get_mut(which as usize) {
                    *mask |= 1 << n;
                }
            }
            let run = |simd: bool| {
                let mut copy = Align64([0u16.as_(); STRIDE * SIDE]);
                copy.0.copy_from_slice(&pixels);
                let picture = Rav1dPictureDataComponent::wrap_buf::<BD>(&mut copy.0, STRIDE);
                let at = if HV == self::HV::H as usize {
                    8
                } else {
                    8 * STRIDE
                };
                let dst = picture.with_offset::<BD>() + at;
                let lvl = WithOffset {
                    data: &levels,
                    offset: 4 * 41,
                };
                if simd {
                    loop_filter_sb128::<BD, { HV }, { YUV }>(dst, &mask, lvl, 40, &lut, bd);
                } else {
                    loop_filter_sb128_rust::<BD, { HV }, { YUV }>(dst, &mask, lvl, 40, &lut, 0, bd);
                }
                drop(picture);
                copy.0.to_vec()
            };
            let expected = run(false);
            assert!(run(true) == expected, "{mask:x?}, up to {max}");
            changed += usize::from(expected != pixels);
        }
        assert!(changed > 100);
    }

    fn compare_all<BD: BitDepth>(bd: BD, pixel: impl Fn(u32) -> BD::Pixel + Copy) {
        const H: usize = HV::H as usize;
        const V: usize = HV::V as usize;
        const Y: usize = YUV::Y as usize;
        const UV: usize = YUV::UV as usize;
        compare::<BD, H, Y>(bd, pixel);
        compare::<BD, V, Y>(bd, pixel);
        compare::<BD, H, UV>(bd, pixel);
        compare::<BD, V, UV>(bd, pixel);
    }

    #[test]
    fn edges_are_filtered_as_by_the_portable_code() {
        compare_all(BitDepth8::new(()), |px| px as u8);
        compare_all(BitDepth16::new(0x3ff), |px| px as u16);
        compare_all(BitDepth16::new(0xfff), |px| px as u16);
    }
}
