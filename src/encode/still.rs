// SPDX-License-Identifier: BSD-3-Clause
//
// Derived from the `ravif` crate, version 0.13.0
// (https://github.com/kornelski/cavif-rs), `src/av1encoder.rs`.
//
// Copyright (c) 2020, Kornel
//
// Changes made here:
// - RGB input is 8-bit and goes through the BT.601 matrix. Other depths,
//   layouts and matrices come as planes, with their description.
// - The planes are filled straight from RGBA8 rows, with the clean-up of
//   transparent colour applied row by row.
// - Setting up and filling an encoder is split from running it, so a caller
//   can free its pixels in between.
// - The tile count comes from the caller and no thread count is set.
// - Encoder settings that mean nothing to a still keep the encoder's
//   defaults.
// - The settings and statuses only a video encoder has are gone from the
//   encoder, and from here with them.
// - The settings are adjusted to the size of the picture.
// - The encoder does not finish its decoded picture, which nothing reads.
// - An owned RGBA8 buffer is turned into planes in its own memory.
// - Quantizer matrices and the DC step of chroma are set by speed, and the
//   quantizer is made finer to suit them.
// - Failures map to this crate's error type.

//! One AV1 still through the encoder.

use rav1e::prelude::*;

use super::{
    clean::Cleaner,
    screening::{fitted_quantizer, weighted_quantizer},
    small::for_size,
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

/// An encoder that has its one frame.
pub(super) struct Prepared<T: Pixel>(Context<T>);

/// What a still is in the file.
#[derive(Clone, Copy)]
pub(super) enum StillRole {
    ColorPicture,
    /// An alpha plane, which carries no colour description.
    AlphaPlane,
}

/// What the samples of a still are.
#[derive(Clone, Copy)]
pub(super) struct Format {
    pub bit_depth: usize,
    pub chroma_sampling: ChromaSampling,
    pub pixel_range: PixelRange,
    pub primaries: ColorPrimaries,
    pub transfer: TransferCharacteristics,
    pub matrix: MatrixCoefficients,
    pub role: StillRole,
}

impl Format {
    /// What [`fill_color`] fills.
    pub const RGBA8: Self = Self {
        bit_depth: 8,
        chroma_sampling: ChromaSampling::Cs444,
        pixel_range: PixelRange::Full,
        primaries: ColorPrimaries::BT709,
        transfer: TransferCharacteristics::SRGB,
        matrix: MatrixCoefficients::BT601,
        role: StillRole::ColorPicture,
    };

    /// The alpha plane that goes with a colour picture of this format.
    pub fn alpha(self) -> Self {
        Self {
            chroma_sampling: ChromaSampling::Cs400,
            pixel_range: PixelRange::Full,
            role: StillRole::AlphaPlane,
            ..self
        }
    }
}

/// An encoder for one still.
pub(super) fn encoder<T: Pixel>(
    width: usize,
    height: usize,
    speed: u8,
    quality: u8,
    tiles: usize,
    format: Format,
) -> Result<Context<T>, EncodeError> {
    let quantizer = quality_to_quantizer(f32::from(quality));
    let (speed_settings, _) = speed_settings(speed, quantizer);
    // No `with_threads`: rav1e would build its own pool. With none, its
    // parallel work runs on the caller's Rayon pool.
    let weighted = weighted_quantizer(speed, format.role);
    let config = Config::new().with_encoder_config(EncoderConfig {
        width,
        height,
        time_base: Rational::new(1, 1),
        bit_depth: format.bit_depth,
        chroma_sampling: format.chroma_sampling,
        pixel_range: format.pixel_range,
        color_description: (!matches!(format.role, StillRole::AlphaPlane)).then_some(
            ColorDescription {
                transfer_characteristics: format.transfer,
                color_primaries: format.primaries,
                matrix_coefficients: format.matrix,
            },
        ),
        quantizer: fitted_quantizer(quantizer, speed, format.role).into(),
        tune: Tune::Psychovisual,
        tiles,
        speed_settings: for_size(speed_settings, speed, width, height, format),
        quant_matrices: weighted,
        shared_dc_quantizer: weighted,
        reconstruction: false,
        ..EncoderConfig::with_speed_preset(speed)
    });
    config.new_context().map_err(|_| EncodeError::Configuration)
}

/// Gives the encoder planes of its own, which `fill` fills.
pub(super) fn prepare_av1<T: Pixel>(
    mut ctx: Context<T>,
    fill: &dyn Fn(&mut Frame<T>),
) -> Result<Prepared<T>, EncodeError> {
    let mut frame = ctx.new_frame();
    fill(&mut frame);
    ctx.send_frame(frame).map_err(|_| EncodeError::Encoder)?;
    Ok(Prepared(ctx))
}

/// Gives the encoder planes that are already in place.
pub(super) fn prepare_interleaved(
    mut ctx: Context<u8>,
    frame: InterleavedFrame<u8>,
) -> Result<Prepared<u8>, EncodeError> {
    ctx.send_interleaved(frame)
        .map_err(|_| EncodeError::Encoder)?;
    Ok(Prepared(ctx))
}

/// Turns opaque RGBA8 pixels into planes in the same memory. A picture too
/// small for that comes back as it was.
pub(super) fn interleave(
    rgba: Vec<u8>,
    width: usize,
    height: usize,
) -> Result<InterleavedFrame<u8>, Vec<u8>> {
    InterleavedFrame::convert(rgba, width, height, width * 4, |source, [y, u, v]| {
        convert_row(source, y, u, v);
    })
}

/// The AV1 bitstream of a prepared still.
pub(super) fn finish_av1<T: Pixel>(prepared: Prepared<T>) -> Result<Vec<u8>, EncodeError> {
    let Prepared(mut ctx) = prepared;
    ctx.flush();
    // The one frame is one packet.
    let packet = ctx.receive_packet().map_err(|_| EncodeError::Encoder)?;
    Ok(packet.data)
}

fn convert_row(rgba: &[u8], y: &mut [u8], u: &mut [u8], v: &mut [u8]) {
    for (x, px) in rgba.as_chunks::<4>().0.iter().enumerate() {
        [y[x], u[x], v[x]] = ycbcr(px[0], px[1], px[2]);
    }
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
            None => convert_row(source, y, u, v),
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
