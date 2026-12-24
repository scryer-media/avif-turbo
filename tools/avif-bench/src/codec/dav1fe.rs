//! This repository's codec: rav1e and rav1d, called directly until the
//! `dav1fe` crate has its API. This file is all that then changes.
//!
//! What it does is only what a measurement needs: 4:4:4 full-range BT.601
//! colour, rav1e's own speed presets, and a quantizer that is linear in the
//! quality. Its files are not those the `dav1fe` crate will write, so figures
//! from before and after that change do not compare.

use std::fmt;

use rav1d::{Decoder, PixelLayout, PlanarImageComponent, Rav1dError};
use rav1e::prelude::*;

use super::Settings;

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    /// The pixels are not `width * height * 4` bytes, or there are none.
    Size,
    /// The encoder refused the settings.
    Config(InvalidConfig),
    /// The encoder failed.
    Encode(EncoderStatus),
    /// The decoder failed.
    Decode(Rav1dError),
    /// The stream shows no picture.
    NoPicture,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Size => f.write_str("the pixels do not fit the size"),
            Error::Config(error) => write!(f, "encoder settings: {error}"),
            Error::Encode(error) => write!(f, "encoder: {error}"),
            Error::Decode(error) => write!(f, "decoder: {error}"),
            Error::NoPicture => f.write_str("the AV1 data shows no picture"),
        }
    }
}

/// The AV1 data of an encoded image.
pub struct Encoded {
    pub color: Vec<u8>,
    pub alpha: Option<Vec<u8>>,
}

impl Encoded {
    pub fn len(&self) -> usize {
        self.color.len() + self.alpha.as_ref().map_or(0, Vec::len)
    }
}

/// Picture area for each tile. Tiles bound the encoder's working memory and
/// are what its threads share out; their number depends on the picture only.
const PIXELS_PER_TILE: usize = 300 * 300;

/// Encodes RGBA with 8 bits a channel. Alpha is encoded when a pixel is not
/// opaque.
pub fn encode(
    rgba: Vec<u8>,
    width: u32,
    height: u32,
    settings: &Settings,
) -> Result<Encoded, Error> {
    let (width, height) = (width as usize, height as usize);
    let (pixels, rest) = rgba.as_chunks::<4>();
    if pixels.is_empty() || !rest.is_empty() || pixels.len() != width * height {
        return Err(Error::Size);
    }
    let context = |sampling| context(width, height, sampling, settings);

    let color_context = context(ChromaSampling::Cs444)?;
    let mut color = color_context.new_frame();
    for (index, plane) in color.planes.iter_mut().enumerate() {
        fill(plane, pixels, width, |pixel| ycbcr(pixel)[index]);
    }
    let alpha = if pixels.iter().all(|pixel| pixel[3] == 255) {
        None
    } else {
        let context = context(ChromaSampling::Cs400)?;
        let mut alpha = context.new_frame();
        fill(&mut alpha.planes[0], pixels, width, |pixel| pixel[3]);
        Some((context, alpha))
    };
    // The encoder has its own copy of the picture now.
    drop(rgba);

    Ok(Encoded {
        color: finish(color_context, color)?,
        alpha: alpha
            .map(|(context, frame)| finish(context, frame))
            .transpose()?,
    })
}

fn context(
    width: usize,
    height: usize,
    chroma_sampling: ChromaSampling,
    settings: &Settings,
) -> Result<Context<u8>, Error> {
    let quantizer = (usize::from(100 - settings.quality.min(100)) * 255 + 50) / 100;
    let mut encoder = EncoderConfig::with_speed_preset(settings.speed);
    encoder.width = width;
    encoder.height = height;
    encoder.bit_depth = 8;
    encoder.chroma_sampling = chroma_sampling;
    encoder.pixel_range = PixelRange::Full;
    if chroma_sampling != ChromaSampling::Cs400 {
        encoder.color_description = Some(ColorDescription {
            color_primaries: ColorPrimaries::BT709,
            transfer_characteristics: TransferCharacteristics::SRGB,
            matrix_coefficients: MatrixCoefficients::BT601,
        });
    }
    encoder.still_picture = true;
    encoder.quantizer = quantizer;
    encoder.tiles = 1 << (width * height / PIXELS_PER_TILE).max(1).ilog2();
    Config::new()
        .with_encoder_config(encoder)
        .with_threads(settings.threads.into())
        .new_context()
        .map_err(Error::Config)
}

fn fill(plane: &mut Plane<u8>, pixels: &[[u8; 4]], width: usize, value: impl Fn(&[u8; 4]) -> u8) {
    let mut region = plane.mut_slice(Default::default());
    for (row, pixels) in region.rows_iter_mut().zip(pixels.chunks_exact(width)) {
        for (sample, pixel) in row.iter_mut().zip(pixels) {
            *sample = value(pixel);
        }
    }
}

/// Full-range BT.601.
fn ycbcr(&[red, green, blue, _]: &[u8; 4]) -> [u8; 3] {
    let [red, green, blue] = [red, green, blue].map(f32::from);
    let luma = 0.299 * red + 0.587 * green + 0.114 * blue;
    [
        luma,
        (blue - luma) / 1.772 + 128.0,
        (red - luma) / 1.402 + 128.0,
    ]
    // The conversion saturates.
    .map(|value| value.round() as u8)
}

fn finish(mut context: Context<u8>, frame: Frame<u8>) -> Result<Vec<u8>, Error> {
    context.send_frame(frame).map_err(Error::Encode)?;
    context.flush();
    let mut data = Vec::new();
    loop {
        match context.receive_packet() {
            Ok(mut packet) => data.append(&mut packet.data),
            Err(EncoderStatus::Encoded) => {}
            Err(EncoderStatus::LimitReached) => return Ok(data),
            Err(error) => return Err(Error::Encode(error)),
        }
    }
}

/// A decoded picture, in the memory it was decoded to.
pub struct Picture(rav1d::Picture);

/// Decodes the first picture an AV1 stream shows.
pub fn decode(obus: Vec<u8>, threads: u16) -> Result<Picture, Error> {
    let mut settings = rav1d::Settings::new();
    settings.set_n_threads(threads.into());
    settings.set_max_frame_delay(1);
    let mut decoder = Decoder::with_settings(&settings).map_err(Error::Decode)?;
    let mut sent = decoder.send_data(obus.into(), None, None, None);
    let mut idle = 0;
    loop {
        let pending = match sent {
            Ok(()) => false,
            Err(Rav1dError::TryAgain) => true,
            Err(error) => return Err(Error::Decode(error)),
        };
        match decoder.get_picture() {
            Ok(picture) => return Ok(Picture(picture)),
            Err(Rav1dError::TryAgain) if pending => sent = decoder.send_pending_data(),
            // The first request after the last byte may only tell the decoder
            // to drain; the one after that has everything there is.
            Err(Rav1dError::TryAgain) if idle == 0 => idle = 1,
            Err(Rav1dError::TryAgain) => return Err(Error::NoPicture),
            Err(error) => return Err(Error::Decode(error)),
        }
    }
}

impl Picture {
    pub fn width(&self) -> u32 {
        self.0.width()
    }

    pub fn height(&self) -> u32 {
        self.0.height()
    }

    pub fn layout(&self) -> dav1d_oracle::Layout {
        match self.0.pixel_layout() {
            PixelLayout::I400 => dav1d_oracle::Layout::I400,
            PixelLayout::I420 => dav1d_oracle::Layout::I420,
            PixelLayout::I422 => dav1d_oracle::Layout::I422,
            PixelLayout::I444 => dav1d_oracle::Layout::I444,
        }
    }

    /// Bits per sample; 0 when the decoder does not say.
    pub fn bit_depth(&self) -> i32 {
        self.0
            .bits_per_component()
            .map_or(0, |bits| i32::from(bits.0))
    }

    /// The first `bytes` bytes of a row, two for each sample deeper than 8
    /// bits. `None` when the plane does not have them.
    pub fn row(&self, plane: usize, y: usize, bytes: usize) -> Option<&[u8]> {
        let component = PlanarImageComponent::try_from(plane).ok()?;
        // In bytes, whatever its documentation says.
        let start = y.checked_mul(self.0.stride(component) as usize)?;
        self.0.plane(component).get(start..)?.get(..bytes)
    }
}
