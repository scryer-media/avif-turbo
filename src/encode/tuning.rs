// SPDX-License-Identifier: BSD-3-Clause
//
// Derived from the `ravif` crate, version 0.13.0
// (https://github.com/kornelski/cavif-rs), `src/av1encoder.rs`.
//
// Copyright (c) 2020, Kornel
//
// Changes made here:
// - `quality_to_quantizer` is unchanged.
// - `SpeedTweaks` is folded into one function that sets the encoder's fields
//   directly and returns the smallest tile side beside them.
// - The two quality flags are named for the quality they stand for.
// - `area_tiles` is the area limit on the tile count, apart from the thread
//   count it was combined with.
// - The settings for reference frames, lookahead, scene detection and motion
//   search are gone from the encoder, and from here with them.
// - The transform search is pruned, and the rate of coefficients comes from
//   cost tables.
// - Loop restoration stops at speed 3, not 8.
// - Partitions are searched from the smallest block up to speed 3, and as
//   halves of a 16x16 at speed 2.
// - Speeds 8 to 10 decide blocks directly, down to 8x8, and run CDEF.
// - Speeds 4 to 7 screen the modes and blocks up to 32x32 of a picture.

//! Maps speed and quality to encoder settings.

use rav1e::prelude::*;

use super::{screening::screening, still::Format};

/// The quantizer for a quality from 1 to 100.
pub(super) fn quality_to_quantizer(quality: f32) -> u8 {
    let q = quality / 100.;
    let x = if q >= 0.82 {
        (1. - q) * 2.6
    } else if q > 0.25 {
        q.mul_add(-0.5, 1. - 0.125)
    } else {
        1. - q
    };
    (x * 255.).round() as u8
}

/// rav1e's preset for `speed`, adjusted for a single still picture, and the
/// smallest tile side that speed allows. Each threshold compares
/// quantizers, which fall as quality rises: a quantizer below quality 55's
/// is a quality above 55, and one above quality 80's a quality below 80.
pub(super) fn speed_settings(speed: u8, quantizer: u8) -> (SpeedSettings, usize) {
    let quality_above_55 = quantizer < quality_to_quantizer(55.);
    let quality_below_80 = quantizer > quality_to_quantizer(80.);
    let max_block = if quality_below_80 { 16 } else { 64 };
    let mut s = SpeedSettings::from_preset(speed);
    s.fast_deblock = speed >= 7 && !quality_below_80;
    s.transform.reduced_tx_set = speed >= 8;
    s.transform.tx_domain_rate = false;
    s.direct = super::direct::settings(speed);
    s.partition.encode_bottomup = speed <= 3;
    if speed == 2 {
        s.partition.non_square_partition_max_threshold = BlockSize::BLOCK_16X16;
    }
    s.transform.rdo_tx_decision = speed <= 3 && !quality_below_80;
    s.transform.prune_tx_search = speed <= 3;
    s.transform.coeff_rate_tables = speed <= 7;
    s.cdef = quality_above_55;
    s.lrf = quality_above_55 && speed <= 3;
    s.sgr_complexity = if speed <= 2 {
        SGRComplexityLevel::Full
    } else {
        SGRComplexityLevel::Reduced
    };
    s.prediction.fine_directional_intra = speed <= 6;
    s.prediction.prediction_modes = if speed <= 1 {
        PredictionModesSetting::ComplexAll
    } else {
        PredictionModesSetting::Simple
    };
    let (min, max) = match speed {
        0 => (4, 64.min(max_block)),
        1 if quality_above_55 => (4, 64.min(max_block)),
        2 if quality_above_55 => (4, 32.min(max_block)),
        1..=4 => (4, 16),
        _ => (8, 16),
    };
    let block = |side: u8| match side {
        4 => BlockSize::BLOCK_4X4,
        8 => BlockSize::BLOCK_8X8,
        16 => BlockSize::BLOCK_16X16,
        32 => BlockSize::BLOCK_32X32,
        _ => BlockSize::BLOCK_64X64,
    };
    s.screening = screening(speed, usize::MAX, Format::RGBA8);
    let (min, max) = if s.screening.is_some() {
        (8, 32)
    } else {
        (min, max)
    };
    s.partition.partition_range = PartitionRange::new(block(min), block(max));
    let min_tile = match speed {
        0 => 4096,
        1 => 2048,
        2 => 1024,
        3 => 512,
        4 => 256,
        _ => 128,
    } * if quality_below_80 { 2 } else { 1 };
    (s, min_tile)
}

/// The most tiles the speed and quality allow: the image area over the
/// smallest tile area [`speed_settings`] permits.
pub(super) fn area_tiles(width: u32, height: u32, speed: u8, quality: u8) -> usize {
    let quantizer = quality_to_quantizer(f32::from(quality));
    let (_, min_tile) = speed_settings(speed.min(10), quantizer);
    (width as usize * height as usize) / (min_tile * min_tile)
}
