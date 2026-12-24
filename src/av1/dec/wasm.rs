//! What the kernels for WebAssembly's fixed-width SIMD share.
//!
//! They are compiled in when the target feature `simd128` is on: a module that uses
//! it does not load where it is missing, so there is nothing to find out at run time.

use std::arch::wasm32::*;

use zerocopy::AsBytes;

use crate::av1::dec::bitdepth::{BitDepth, BPC};

/// Plain numbers that fill `N` bytes.
///
/// # Safety
///
/// The type has a size of `N`, no padding, and every pattern of bits is a value of it.
pub unsafe trait Numbers<const N: usize>: Copy {}

macro_rules! numbers {
    ($($T:ty => $N:literal),* $(,)?) => {$(
        const _: () = assert!(size_of::<$T>() == $N);
        // SAFETY: Arrays of integers have no padding and no invalid values,
        // and the size was just checked.
        unsafe impl Numbers<$N> for $T {}
    )*};
}

numbers! {
    [u8; 4] => 4,
    [u8; 8] => 8,
    [u16; 4] => 8,
    [i16; 4] => 8,
    [u8; 16] => 16,
    [u16; 8] => 16,
    [i16; 8] => 16,
    [i32; 4] => 16,
    [u32; 4] => 16,
}

#[inline(always)]
pub fn load<T: Numbers<16>>(from: &T) -> v128 {
    // SAFETY: There are 16 bytes to read, and no alignment is needed.
    unsafe { v128_load((&raw const *from).cast()) }
}

#[inline(always)]
pub fn store<T: Numbers<16>>(to: &mut T, value: v128) {
    // SAFETY: There are 16 bytes to write, any of which are values of `T`,
    // and no alignment is needed.
    unsafe { v128_store((&raw mut *to).cast(), value) }
}

/// Loads the lower half. The upper one is 0.
#[inline(always)]
pub fn load8<T: Numbers<8>>(from: &T) -> v128 {
    // SAFETY: There are 8 bytes to read, and no alignment is needed.
    unsafe { v128_load64_zero((&raw const *from).cast()) }
}

/// Stores the lower half.
#[inline(always)]
pub fn store8<T: Numbers<8>>(to: &mut T, value: v128) {
    // SAFETY: There are 8 bytes to write, any of which are values of `T`,
    // and no alignment is needed.
    unsafe { v128_store64_lane::<0>(value, (&raw mut *to).cast()) }
}

/// Loads the lowest quarter. The others are 0.
#[inline(always)]
pub fn load4<T: Numbers<4>>(from: &T) -> v128 {
    // SAFETY: There are 4 bytes to read, and no alignment is needed.
    unsafe { v128_load32_zero((&raw const *from).cast()) }
}

/// Stores the lowest quarter.
#[inline(always)]
pub fn store4<T: Numbers<4>>(to: &mut T, value: v128) {
    // SAFETY: There are 4 bytes to write, any of which are values of `T`,
    // and no alignment is needed.
    unsafe { v128_store32_lane::<0>(value, (&raw mut *to).cast()) }
}

/// The `N` elements of `slice` from `at` on.
#[inline(always)]
pub fn part<T, const N: usize>(slice: &[T], at: usize) -> &[T; N] {
    slice[at..][..N].try_into().unwrap()
}

/// The `N` elements of `slice` from `at` on, to change.
#[inline(always)]
pub fn part_mut<T, const N: usize>(slice: &mut [T], at: usize) -> &mut [T; N] {
    (&mut slice[at..][..N]).try_into().unwrap()
}

/// Loads the first `N` pixels, in 16 bits each. The lanes after them are 0.
#[inline(always)]
pub fn load_pixels<BD: BitDepth, const N: usize>(pixels: &[BD::Pixel]) -> v128 {
    const { assert!(N <= 8) };
    let bytes = pixels[..N].as_bytes();
    match (BD::BPC, N) {
        (BPC::BPC8, 8) => u16x8_extend_low_u8x16(load8(part::<_, 8>(bytes, 0))),
        (BPC::BPC8, 4) => u16x8_extend_low_u8x16(load4(part::<_, 4>(bytes, 0))),
        (BPC::BPC8, _) => {
            let mut all = [0; 8];
            all[..N].copy_from_slice(bytes);
            u16x8_extend_low_u8x16(load8(&all))
        }
        (BPC::BPC16, 8) => load(part::<_, 16>(bytes, 0)),
        (BPC::BPC16, 4) => load8(part::<_, 8>(bytes, 0)),
        (BPC::BPC16, _) => {
            let mut all = [0; 16];
            all[..2 * N].copy_from_slice(bytes);
            load(&all)
        }
    }
}

/// Stores the first `N` of eight pixels, which have 16 bits each and are in their range.
#[inline(always)]
pub fn store_pixels<BD: BitDepth, const N: usize>(pixels: &mut [BD::Pixel], values: v128) {
    const { assert!(N <= 8) };
    let bytes = pixels[..N].as_bytes_mut();
    match (BD::BPC, N) {
        (BPC::BPC8, _) => {
            let values = u8x16_narrow_i16x8(values, values);
            match N {
                8 => store8(part_mut::<_, 8>(bytes, 0), values),
                4 => store4(part_mut::<_, 4>(bytes, 0), values),
                _ => {
                    let mut all = [0; 8];
                    store8(&mut all, values);
                    bytes.copy_from_slice(&all[..N]);
                }
            }
        }
        (BPC::BPC16, 8) => store(part_mut::<_, 16>(bytes, 0), values),
        (BPC::BPC16, 4) => store8(part_mut::<_, 8>(bytes, 0), values),
        (BPC::BPC16, _) => {
            let mut all = [0; 16];
            store(&mut all, values);
            bytes.copy_from_slice(&all[..2 * N]);
        }
    }
}

/// Rows of eight lanes of 16 bits to columns.
#[inline(always)]
pub fn transpose8x8(rows: [v128; 8]) -> [v128; 8] {
    let low = |a, b| i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(a, b);
    let high = |a, b| i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(a, b);
    // Each step puts row `i` next to row `i + 4`.
    let step = |v: [v128; 8]| {
        [
            low(v[0], v[4]),
            high(v[0], v[4]),
            low(v[1], v[5]),
            high(v[1], v[5]),
            low(v[2], v[6]),
            high(v[2], v[6]),
            low(v[3], v[7]),
            high(v[3], v[7]),
        ]
    };
    step(step(step(rows)))
}

#[cfg(test)]
pub mod testing {
    /// Numbers that are the same in every run.
    pub struct Random(u32);

    impl Random {
        pub fn new() -> Self {
            Self(1)
        }

        /// Less than `n`.
        pub fn next(&mut self, n: u32) -> u32 {
            self.0 = self.0.wrapping_mul(0x915f_77f5).wrapping_add(1);
            (u64::from(self.0) * u64::from(n) >> 32) as u32
        }

        /// Samples up to `max`: all over the range, or close to each other, or the least
        /// and the most there is.
        pub fn samples<T, const N: usize>(&mut self, max: u32, pixel: impl Fn(u32) -> T) -> [T; N] {
            let kind = self.next(4);
            let base = self.next(max + 1);
            let spread = [max + 1, max / 6 + 1, max / 60 + 1, 1][kind as usize];
            std::array::from_fn(|_| {
                pixel(match self.next(if kind == 3 { 2 } else { 100 }) {
                    0 => 0,
                    1 => max,
                    _ => (base + self.next(spread)).min(max),
                })
            })
        }
    }
}
