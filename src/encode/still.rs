// SPDX-License-Identifier: BSD-3-Clause
//
// Derived from the `ravif` crate, version 0.13.0
// (https://github.com/kornelski/cavif-rs), `src/av1encoder.rs`.
//
// Copyright (c) 2020, Kornel
//
// Changes made here:
// - Only 8-bit input, and only YCbCr with the BT.601 matrix.
// - The planes are filled straight from RGBA8 rows, with the clean-up of
//   transparent colour applied row by row.
// - Setting up and filling an encoder is split from running it, so a caller
//   can free its pixels in between.
// - The tile count comes from the caller and no thread count is set.
// - Encoder settings that mean nothing to a still keep the encoder's
//   defaults.
// - The settings and statuses only a video encoder has are gone from the
//   encoder, and from here with them.
// - The encoder does not finish its decoded picture, which nothing reads.
// - Failures map to this crate's error type.

//! One AV1 still through the encoder.

use rav1e::prelude::*;

use super::{
    clean::Cleaner,
    tuning::{quality_to_quantizer, speed_settings},
};
use crate::error::EncodeError;

const BT601: [f32; 3] = [0.2990, 0.5870, 0.1140];

#[inline(always)]
fn ycbcr(r: u8, g: u8, b: u8) -> [u8; 3] {
    let [kr, kg, kb] = BT601;
    let (r, g, b) = (f32::from(r), f32::from(g), f32::from(b));
    let y = kb.mul_add(b, kr.mul_add(r, kg * g));
    let cb = b.mul_add(1., -y).mul_add(0.5 / (1. - kb), 128.);
    let cr = r.mul_add(1., -y).mul_add(0.5 / (1. - kr), 128.);
    [y.round() as u8, cb.round() as u8, cr.round() as u8]
}

/// An encoder and its one frame, filled and not yet sent.
pub(super) struct Prepared {
    ctx: Context<u8>,
    frame: Frame<u8>,
}

/// One AV1 still, set up and filled: 4:4:4 colour with its colour
/// description, or a 4:0:0 alpha plane without one.
pub(super) fn prepare_av1(
    width: usize,
    height: usize,
    speed: u8,
    quality: u8,
    tiles: usize,
    chroma_sampling: ChromaSampling,
    fill: &dyn Fn(&mut Frame<u8>),
) -> Result<Prepared, EncodeError> {
    let quantizer = quality_to_quantizer(f32::from(quality));
    let (speed_settings, _) = speed_settings(speed, quantizer);
    // No `with_threads`: rav1e would build its own pool. With none, its
    // parallel work runs on the caller's Rayon pool.
    let config = Config::new().with_encoder_config(EncoderConfig {
        width,
        height,
        time_base: Rational::new(1, 1),
        bit_depth: 8,
        chroma_sampling,
        pixel_range: PixelRange::Full,
        color_description: (!matches!(chroma_sampling, ChromaSampling::Cs400)).then_some(
            ColorDescription {
                transfer_characteristics: TransferCharacteristics::SRGB,
                color_primaries: ColorPrimaries::BT709,
                matrix_coefficients: MatrixCoefficients::BT601,
            },
        ),
        quantizer: quantizer.into(),
        tune: Tune::Psychovisual,
        tiles,
        speed_settings,
        reconstruction: false,
        ..EncoderConfig::with_speed_preset(speed)
    });
    let ctx: Context<u8> = config
        .new_context()
        .map_err(|_| EncodeError::Configuration)?;
    let mut frame = ctx.new_frame();
    fill(&mut frame);
    Ok(Prepared { ctx, frame })
}

/// The AV1 bitstream of a prepared still.
pub(super) fn finish_av1(prepared: Prepared) -> Result<Vec<u8>, EncodeError> {
    let Prepared { mut ctx, frame } = prepared;
    ctx.send_frame(frame).map_err(|_| EncodeError::Encoder)?;
    ctx.flush();
    let mut av1 = Vec::new();
    loop {
        match ctx.receive_packet() {
            Ok(mut packet) => av1.append(&mut packet.data),
            Err(EncoderStatus::LimitReached) => break,
            Err(_) => return Err(EncodeError::Encoder),
        }
    }
    Ok(av1)
}

/// Fills the YCbCr planes. With `clean`, the colour under transparent
/// pixels is first smoothed by [`Cleaner`].
pub(super) fn fill_color(
    frame: &mut Frame<u8>,
    rgba: &[u8],
    width: usize,
    height: usize,
    clean: bool,
) {
    let mut cleaner = clean.then(|| Cleaner::new(rgba, width, height)).flatten();
    let [y, u, v] = &mut frame.planes;
    let (mut y, mut u, mut v) = (
        y.mut_slice(Default::default()),
        u.mut_slice(Default::default()),
        v.mut_slice(Default::default()),
    );
    let rows = y
        .rows_iter_mut()
        .zip(u.rows_iter_mut())
        .zip(v.rows_iter_mut())
        .zip(rgba.chunks_exact(width * 4))
        .enumerate();
    for (row, (((y, u), v), source)) in rows {
        match cleaner.as_mut() {
            Some(cleaner) => {
                for (x, [r, g, b]) in cleaner.row(row).iter().enumerate() {
                    [y[x], u[x], v[x]] = ycbcr(*r, *g, *b);
                }
            }
            None => {
                for (x, px) in source.as_chunks::<4>().0.iter().enumerate() {
                    [y[x], u[x], v[x]] = ycbcr(px[0], px[1], px[2]);
                }
            }
        }
    }
}

/// Fills a monochrome frame's only plane with the alpha channel.
pub(super) fn fill_alpha(frame: &mut Frame<u8>, rgba: &[u8], width: usize, height: usize) {
    let mut plane = frame.planes[0].mut_slice(Default::default());
    for (y, source) in plane
        .rows_iter_mut()
        .zip(rgba.chunks_exact(width * 4))
        .take(height)
    {
        for (x, px) in source.as_chunks::<4>().0.iter().enumerate() {
            y[x] = px[3];
        }
    }
}
