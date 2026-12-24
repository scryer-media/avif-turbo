// SPDX-License-Identifier: BSD-3-Clause
//
// Derived from the `ravif` crate, version 0.13.0
// (https://github.com/kornelski/cavif-rs), `src/av1encoder.rs`.
//
// Copyright (c) 2020, Kornel
//
// Changes made here:
// - Only 8-bit input, and only the BT.601 matrix.

//! Full-range BT.601, with the arithmetic of the `avif-turbo` crate's encoder
//! (`src/encode/still.rs`): another way to compute it rounds a few colours
//! differently, and libaom would be given other samples.

/// The luma and chroma of a pixel; alpha is ignored.
pub fn ycbcr(&[red, green, blue, _]: &[u8; 4]) -> [u8; 3] {
    let [kr, kg, kb] = [0.2990_f32, 0.5870, 0.1140];
    let [red, green, blue] = [red, green, blue].map(f32::from);
    let luma = kb.mul_add(blue, kr.mul_add(red, kg * green));
    let cb = blue.mul_add(1., -luma).mul_add(0.5 / (1. - kb), 128.);
    let cr = red.mul_add(1., -luma).mul_add(0.5 / (1. - kr), 128.);
    // The conversion saturates.
    [luma, cb, cr].map(|value| value.round() as u8)
}
