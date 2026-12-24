//! CDEF with WebAssembly's fixed-width SIMD: eight samples at a time, each in 16 bits.
//!
//! Written from the portable functions of the parent module, for which they are
//! exact replacements.

use std::arch::wasm32::*;

use zerocopy::AsBytes;

use super::*;
use crate::av1::dec::bitdepth::BPC;
use crate::av1::dec::wasm::{
    load4, load8, load_pixels, part, part_mut, store, store8, store_pixels,
};

const TMP_LEN: usize = TMP_STRIDE * TMP_STRIDE;

/// The farthest that a tap is from its sample, in samples of the padded block.
const REACH: usize = 2 * TMP_STRIDE + 2;

const _: () = {
    let mut dir = 0;
    while dir < DIRECTIONS {
        let mut k = 0;
        while k < 2 {
            assert!(DAV1D_CDEF_DIRECTIONS[dir][k].unsigned_abs() as usize <= REACH);
            k += 1;
        }
        dir += 1;
    }
};
/// Those of [`DAV1D_CDEF_DIRECTIONS`].
const DIRECTIONS: usize = 12;

/// Eight samples of a padded block: those from `at` on, or with `W` of 4 four of them
/// and four of the row below.
///
/// # Safety
///
/// `at + 8` is at most `TMP_LEN`, or with `W` of 4 `at + TMP_STRIDE + 4` is.
#[inline(always)]
unsafe fn eight<const W: usize>(tmp: &[i16; TMP_LEN], at: usize) -> v128 {
    debug_assert!(at + if W == 8 { 8 } else { TMP_STRIDE + 4 } <= TMP_LEN);
    // SAFETY: The caller answers for what is read being in `tmp`. The loads need
    // no alignment.
    unsafe {
        let from = tmp.as_ptr().add(at);
        if W == 8 {
            v128_load(from.cast())
        } else {
            let first = v128_load64_zero(from.cast());
            v128_load64_lane::<1>(first, from.add(TMP_STRIDE).cast())
        }
    }
}

/// [`constrain`]. A sample that is not there is `i16::MIN`, whose difference is so
/// large, taken as unsigned, that nothing is left of `threshold`.
#[inline(always)]
fn constrain_lanes(diff: v128, threshold: v128, shift: u32) -> v128 {
    let magnitude = i16x8_abs(diff);
    let left = u16x8_sub_sat(threshold, u16x8_shr(magnitude, shift));
    let magnitude = u16x8_min(magnitude, left);
    let sign = i16x8_shr(diff, 15);
    i16x8_sub(v128_xor(magnitude, sign), sign)
}

/// The strengths of a block, of which 0 leaves out its taps.
#[derive(Clone, Copy)]
struct Strengths {
    pri: c_int,
    sec: c_int,
    pri_tap: i16,
    pri_shift: u32,
    sec_shift: u32,
}

/// Filters the eight samples from `at` on, as [`eight`] takes them.
///
/// # Safety
///
/// `at` is at least [`REACH`], and [`eight`] may be called with `at + REACH`.
#[inline(always)]
unsafe fn filter<const W: usize, const PRI: bool, const SEC: bool>(
    tmp: &[i16; TMP_LEN],
    at: usize,
    dir: usize,
    strengths: Strengths,
) -> v128 {
    // SAFETY: No tap is farther than `REACH`, which was checked when compiling, so
    // these are between `at - REACH`, which is not below 0, and `at + REACH`.
    let tap = |offset: i8| unsafe { eight::<W>(tmp, at.wrapping_add_signed(offset.into())) };
    let px = tap(0);
    let mut sum = i16x8_splat(0);
    let mut min = px;
    let mut max = px;
    let mut add = |offset: i8, weight: i16, threshold: v128, shift: u32| {
        let taps = [tap(offset), tap(-offset)];
        let [a, b] = taps.map(|p| constrain_lanes(i16x8_sub(p, px), threshold, shift));
        sum = i16x8_add(sum, i16x8_mul(i16x8_add(a, b), i16x8_splat(weight)));
        if PRI && SEC {
            for p in taps {
                min = u16x8_min(min, p);
                max = i16x8_max(max, p);
            }
        }
    };
    if PRI {
        let threshold = i16x8_splat(strengths.pri as i16);
        let [near, far] = DAV1D_CDEF_DIRECTIONS[dir + 2];
        let tap = strengths.pri_tap;
        add(near, tap, threshold, strengths.pri_shift);
        // 4 becomes 2 and 3 stays.
        add(far, tap & 3 | 2, threshold, strengths.pri_shift);
    }
    if SEC {
        let threshold = i16x8_splat(strengths.sec as i16);
        for dir in [dir + 4, dir] {
            let [near, far] = DAV1D_CDEF_DIRECTIONS[dir];
            add(near, 2, threshold, strengths.sec_shift);
            add(far, 1, threshold, strengths.sec_shift);
        }
    }
    let sum = i16x8_add(i16x8_add(sum, i16x8_shr(sum, 15)), i16x8_splat(8));
    let filtered = i16x8_add(px, i16x8_shr(sum, 4));
    if PRI && SEC {
        i16x8_max(i16x8_min(filtered, max), min)
    } else {
        filtered
    }
}

/// `src` in 16 bits.
#[inline(always)]
fn widen<BD: BitDepth>(dst: &mut [i16], src: &[BD::Pixel]) {
    let dst = &mut dst[..src.len()];
    if BD::BPC == BPC::BPC16 {
        dst.as_bytes_mut().copy_from_slice(src.as_bytes());
        return;
    }
    let src = src.as_bytes();
    let mut x = 0;
    if src.len() >= 8 {
        store(
            part_mut::<_, 8>(dst, 0),
            u16x8_extend_low_u8x16(load8(part::<_, 8>(src, 0))),
        );
        x = 8;
    } else if src.len() >= 4 {
        store8(
            part_mut::<_, 4>(dst, 0),
            u16x8_extend_low_u8x16(load4(part::<_, 4>(src, 0))),
        );
        x = 4;
    }
    for (dst, src) in dst[x..].iter_mut().zip(&src[x..]) {
        *dst = i16::from(*src);
    }
}

fn filter_rows<BD: BitDepth, const W: usize, const PRI: bool, const SEC: bool>(
    dst: Rav1dPictureDataComponentOffset,
    tmp: &[i16; TMP_LEN],
    h: usize,
    dir: usize,
    strengths: Strengths,
) {
    assert!((W == 8 || W == 4) && h <= 8 && h.is_multiple_of(4));
    let stride = dst.pixel_stride::<BD>();
    let rows_at_once = 8 / W;
    for y in (0..h).step_by(rows_at_once) {
        let at = (y + 2) * TMP_STRIDE + 2;
        const {
            // The last samples that are read, which are at `h` of 8.
            assert!((7 + 2) * TMP_STRIDE + 2 + REACH + 8 <= TMP_LEN);
            assert!((6 + 2) * TMP_STRIDE + 2 + REACH + TMP_STRIDE + 4 <= TMP_LEN);
            assert!(2 * TMP_STRIDE + 2 >= REACH);
        }
        // SAFETY: `y` is at most 7, or with `W` of 4 at most 6, and with those the
        // lengths were just checked.
        let filtered = unsafe { filter::<W, PRI, SEC>(tmp, at, dir, strengths) };
        let dst = dst + y as isize * stride;
        store_pixels::<BD, W>(&mut dst.slice_mut::<BD>(W), filtered);
        if W == 4 {
            let filtered = i64x2_shuffle::<1, 1>(filtered, filtered);
            store_pixels::<BD, W>(&mut (dst + stride).slice_mut::<BD>(W), filtered);
        }
    }
}

/// [`cdef_filter_block_rust`].
fn filter_block<BD: BitDepth, const W: usize>(
    dst: Rav1dPictureDataComponentOffset,
    left: &[LeftPixelRow2px<BD::Pixel>; 8],
    top: CdefTop,
    bottom: CdefBottom,
    pri_strength: c_int,
    sec_strength: c_int,
    dir: c_int,
    damping: c_int,
    h: usize,
    edges: CdefEdgeFlags,
    bd: BD,
) {
    let mut tmp = [0; TMP_LEN];
    padding::<BD>(&mut tmp, dst, left, top, bottom, W, h, edges, widen::<BD>);
    let shift = |strength: c_int| match strength {
        0 => 0,
        _ => cmp::max(0, damping - strength.ilog2() as c_int) as u32,
    };
    let strengths = Strengths {
        pri: pri_strength,
        sec: sec_strength,
        pri_tap: 4 - (pri_strength >> bd.bitdepth() - 8 & 1) as i16,
        pri_shift: shift(pri_strength),
        sec_shift: shift(sec_strength),
    };
    let dir = dir as usize;
    match (pri_strength != 0, sec_strength != 0) {
        (true, true) => filter_rows::<BD, W, true, true>(dst, &tmp, h, dir, strengths),
        (true, false) => filter_rows::<BD, W, true, false>(dst, &tmp, h, dir, strengths),
        (false, _) => filter_rows::<BD, W, false, true>(dst, &tmp, h, dir, strengths),
    }
}

/// # Safety
///
/// Must be called by [`cdef::Fn::call`].
unsafe extern "C" fn cdef_filter_block_erased<BD: BitDepth, const W: usize, const H: usize>(
    _dst_ptr: *mut DynPixel,
    _stride: isize,
    left: *const [LeftPixelRow2px<DynPixel>; 8],
    _top_ptr: *const DynPixel,
    _bottom_ptr: *const DynPixel,
    pri_strength: c_int,
    sec_strength: c_int,
    dir: c_int,
    damping: c_int,
    edges: CdefEdgeFlags,
    bitdepth_max: c_int,
    dst: FFISafeRav1dPictureDataComponentOffset,
    top: WithOffset<*const FFISafe<DisjointMut<AlignedVec64<u8>>>>,
    bottom: WithOffset<*const FFISafe<PicOrBuf<AlignedVec64<u8>>>>,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `cdef::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    // SAFETY: Reverse of cast in `cdef::Fn::call`.
    let left = unsafe { &*left.cast() };
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `cdef::Fn::call`.
    let top = unsafe { FFISafe::from_with_offset(top) };
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `cdef::Fn::call`.
    let bottom = unsafe { FFISafe::from_with_offset(bottom) };
    let bottom = bottom.map(|data| *data);
    let bd = BD::from_c(bitdepth_max);
    filter_block::<BD, W>(
        dst,
        left,
        top,
        bottom,
        pri_strength,
        sec_strength,
        dir,
        damping,
        H,
        edges,
        bd,
    );
}

/// The first vector moved up by so many lanes, and what that moves out of it.
macro_rules! moved {
    ($row:expr, $n:expr) => {
        moved!($row, $n, 0, 1, 2, 3, 4, 5, 6, 7)
    };
    ($row:expr, $n:expr, $($i:literal),*) => {{
        let zero = i16x8_splat(0);
        [
            i16x8_shuffle::<$({ 8 + $i - $n }),*>(zero, $row),
            i16x8_shuffle::<$({ 8 + $i - $n }),*>($row, zero),
        ]
    }};
}

/// The sums of the squares of the lanes of `sums`, of up to 16 lines, each by its
/// `weights`.
#[inline(always)]
fn cost(sums: v128, others: v128, weights: [v128; 2]) -> u32 {
    let low = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(sums, others);
    let high = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(sums, others);
    let low = i32x4_mul(i32x4_dot_i16x8(low, low), weights[0]);
    let high = i32x4_mul(i32x4_dot_i16x8(high, high), weights[1]);
    total(i32x4_add(low, high))
}

#[inline(always)]
fn total(v: v128) -> u32 {
    let v = i32x4_add(v, i32x4_shuffle::<2, 3, 0, 1>(v, v));
    let v = i32x4_add(v, i32x4_shuffle::<1, 0, 3, 2>(v, v));
    u32x4_extract_lane::<0>(v)
}

/// [`cdef_find_dir_rust`] for the samples less the middle of their range, in 8 bits.
fn find_dir(rows: &[v128; 8], variance: &mut c_uint) -> c_int {
    let zero = i16x8_splat(0);
    let add = |to: &mut [v128; 2], [low, high]: [v128; 2]| {
        *to = [i16x8_add(to[0], low), i16x8_add(to[1], high)];
    };
    // Lines at 45 degrees, of which there are 15, and those between them and the
    // edges, of which there are 11.
    let (mut diag, mut alt) = ([[zero; 2]; 2], [[zero; 2]; 4]);
    let mut columns = zero;
    let mut rows_of = [zero; 8];
    macro_rules! row {
        ($($y:literal),*) => {$({
            let row = rows[$y];
            let reversed = i16x8_shuffle::<7, 6, 5, 4, 3, 2, 1, 0>(row, row);
            // Four sums of two neighbours, and then zeros.
            let pairs = i32x4_extadd_pairwise_i16x8(row);
            let pairs = i16x8_narrow_i32x4(pairs, zero);
            let reversed_pairs = i16x8_shuffle::<3, 2, 1, 0, 4, 4, 4, 4>(pairs, pairs);
            columns = i16x8_add(columns, row);
            rows_of[$y] = pairs;
            add(&mut diag[0], moved!(row, $y));
            add(&mut diag[1], moved!(reversed, $y));
            add(&mut alt[0], moved!(pairs, $y));
            add(&mut alt[1], moved!(reversed_pairs, $y));
            add(&mut alt[2], moved!(row, 3 - $y / 2));
            add(&mut alt[3], moved!(row, $y / 2));
        })*};
    }
    row!(0, 1, 2, 3, 4, 5, 6, 7);

    let mut cost_of = [0; 8];
    let by_105 = i32x4_splat(105);
    let sum4 = |rows: &[v128]| {
        let [a, b, c, d] = [0, 1, 2, 3].map(|i| rows[i]);
        let ab = i32x4_shuffle::<0, 4, 1, 5>(a, b);
        let cd = i32x4_shuffle::<0, 4, 1, 5>(c, d);
        let one = i16x8_splat(1);
        // The two halves of each of the four rows.
        let halves = [i64x2_shuffle::<0, 2>(ab, cd), i64x2_shuffle::<1, 3>(ab, cd)];
        let [low, high] = halves.map(|half| i32x4_dot_i16x8(half, one));
        i32x4_add(low, high)
    };
    let [low, high] = [sum4(&rows_of[..4]), sum4(&rows_of[4..])];
    let squares = i32x4_add(i32x4_mul(low, low), i32x4_mul(high, high));
    cost_of[2] = total(squares).wrapping_mul(105);
    cost_of[6] = cost(columns, zero, [by_105; 2]);

    // The longer the line, the less a square counts. Lines of the same length are
    // as far from one end as from the other.
    let weights = [i32x4(840, 420, 280, 210), i32x4(168, 140, 120, 105)];
    for (n, [low, high]) in diag.into_iter().enumerate() {
        // 14 to 8, and nothing next to 7, which has a length of its own.
        let others = i16x8_shuffle::<6, 5, 4, 3, 2, 1, 0, 7>(high, high);
        cost_of[4 * n] = cost(low, others, weights);
    }
    let weights = [i32x4(420, 210, 140, 105), i32x4_splat(105)];
    for (n, [low, high]) in alt.into_iter().enumerate() {
        // 0 to 7, and 10 to 8 next to 0 to 2.
        let others = i16x8_shuffle::<2, 1, 0, 7, 7, 7, 7, 7>(high, high);
        cost_of[2 * n + 1] = cost(low, others, weights);
    }

    let mut best = 0;
    for (n, &cost) in cost_of.iter().enumerate() {
        if cost > cost_of[best] {
            best = n;
        }
    }
    *variance = (cost_of[best] - cost_of[best ^ 4]) >> 10;
    best as c_int
}

/// # Safety
///
/// Must be called by [`cdef_dir::Fn::call`].
unsafe extern "C" fn cdef_find_dir_erased<BD: BitDepth>(
    _img_ptr: *const DynPixel,
    _stride: isize,
    variance: &mut c_uint,
    bitdepth_max: c_int,
    img: FFISafeRav1dPictureDataComponentOffset,
) -> c_int {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `cdef_dir::Fn::call`.
    let img = unsafe { FFISafe::from_with_offset(img) };
    let shift = u32::from(BD::from_c(bitdepth_max).bitdepth() - 8);
    let stride = img.pixel_stride::<BD>();
    let mut rows = [i16x8_splat(0); 8];
    for (y, row) in rows.iter_mut().enumerate() {
        let img = load_pixels::<BD, 8>(&(img + y as isize * stride).slice::<BD>(8));
        let wide = u16x8_shr(img, shift);
        *row = i16x8_sub(wide, i16x8_splat(128));
    }
    find_dir(&rows, variance)
}

impl Rav1dCdefDSPContext {
    #[inline(always)]
    pub(super) const fn init_wasm<BD: BitDepth>(mut self, flags: CpuFlags) -> Self {
        if !flags.contains(CpuFlags::SIMD128) {
            return self;
        }

        self.dir = cdef_dir::Fn::new(cdef_find_dir_erased::<BD>);
        self.fb[0] = cdef::Fn::new(cdef_filter_block_erased::<BD, 8, 8>);
        self.fb[1] = cdef::Fn::new(cdef_filter_block_erased::<BD, 4, 8>);
        self.fb[2] = cdef::Fn::new(cdef_filter_block_erased::<BD, 4, 4>);

        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::av1::dec::align::Align64;
    use crate::av1::dec::bitdepth::{BitDepth16, BitDepth8};
    use crate::av1::dec::picture::Rav1dPictureDataComponent;
    use crate::av1::dec::wasm::testing::Random;

    const STRIDE: usize = 64;
    const LEN: usize = STRIDE * 16;

    fn compare_blocks<BD: BitDepth>(bd: BD, pixel: impl Fn(u32) -> BD::Pixel) {
        let max = bd.into_c() as u32;
        let shift = bd.bitdepth() - 8;
        let mut random = Random::new();
        for round in 0..3000 {
            let picture = Align64(random.samples::<_, LEN>(max, &pixel));
            let left = [(); 8].map(|()| random.samples(max, &pixel));
            let rows = random.samples::<_, LEN>(max, &pixel);
            let mut lines = AlignedVec64::new();
            lines.try_resize(LEN * size_of::<BD::Pixel>(), 0).unwrap();
            lines.copy_from_slice(rows.as_bytes());
            let lines = DisjointMut::new(lines);
            let bottom_lines = PicOrBuf::Buf(crate::av1::dec::strided::WithStride {
                buf: &lines,
                stride: (STRIDE * size_of::<BD::Pixel>()) as isize,
            });

            let edges = CdefEdgeFlags::from_bits_truncate(random.next(16) as _);
            let pri = (random.next(16) as c_int) << shift;
            let sec = [0, 1, 2, 4][random.next(4) as usize] << shift;
            if pri == 0 && sec == 0 {
                continue;
            }
            let dir = random.next(8) as c_int;
            let damping = c_int::from(shift) + 2 + random.next(5) as c_int;
            let run = |simd: bool| {
                let mut picture = Align64(picture.0);
                let component = Rav1dPictureDataComponent::wrap_buf::<BD>(&mut picture.0, STRIDE);
                let dst = component.with_offset::<BD>() + (2 * STRIDE + 8);
                let top = WithOffset {
                    data: &lines,
                    offset: 8,
                };
                let bottom = WithOffset {
                    data: bottom_lines,
                    offset: 4 * STRIDE + 8,
                };
                let (w, h) = [(8, 8), (4, 8), (4, 4)][round % 3];
                if !simd {
                    cdef_filter_block_rust(
                        dst, &left, top, bottom, pri, sec, dir, damping, w, h, edges, bd,
                    );
                } else if w == 8 {
                    filter_block::<BD, 8>(
                        dst, &left, top, bottom, pri, sec, dir, damping, h, edges, bd,
                    );
                } else {
                    filter_block::<BD, 4>(
                        dst, &left, top, bottom, pri, sec, dir, damping, h, edges, bd,
                    );
                }
                drop(component);
                picture.0
            };
            assert!(
                run(true) == run(false),
                "round {round}, {pri} {sec} {dir} {damping}, up to {max}"
            );
        }
    }

    #[test]
    fn blocks_are_filtered_as_by_the_portable_code() {
        compare_blocks(BitDepth8::new(()), |px| px as u8);
        compare_blocks(BitDepth16::new(0x3ff), |px| px as u16);
        compare_blocks(BitDepth16::new(0xfff), |px| px as u16);
    }

    fn compare_directions<BD: BitDepth>(bd: BD, pixel: impl Fn(u32) -> BD::Pixel) {
        let portable = Rav1dCdefDSPContext::default::<BD>().dir;
        let simd = cdef_dir::Fn::new(cdef_find_dir_erased::<BD>);
        let max = bd.into_c() as u32;
        let mut random = Random::new();
        let mut found = [0; 8];
        for _ in 0..3000 {
            // Lines at an angle, in noise.
            let mut picture = Align64(random.samples::<_, { 64 * 8 }>(max, &pixel));
            let [dx, dy] = [(); 2].map(|()| random.next(5));
            let noise = random.next(5);
            for (at, px) in picture.0.iter_mut().enumerate() {
                let (x, y) = ((at % 64) as u32, (at / 64) as u32);
                if random.next(5) >= noise {
                    *px = pixel(if (x * dx + y * dy) % 7 < 3 {
                        max
                    } else {
                        max / 5
                    });
                }
            }
            let picture = Rav1dPictureDataComponent::wrap_buf::<BD>(&mut picture.0, 64);
            let run = |dir: &cdef_dir::Fn| {
                let mut variance = 0;
                let dir = dir.call::<BD>(picture.with_offset::<BD>() + 8usize, &mut variance, bd);
                (dir, variance)
            };
            let expected = run(&portable);
            assert_eq!(run(&simd), expected);
            found[expected.0 as usize] += 1;
        }
        assert!(found.iter().all(|&n| n > 0), "{found:?}");
    }

    #[test]
    fn directions_are_those_of_the_portable_code() {
        compare_directions(BitDepth8::new(()), |px| px as u8);
        compare_directions(BitDepth16::new(0x3ff), |px| px as u16);
        compare_directions(BitDepth16::new(0xfff), |px| px as u16);
    }
}
