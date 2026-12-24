//! libaom, given the samples the `avif-turbo` crate encodes. For an image that is
//! not opaque that is not quite so: the crate first smooths the colour under
//! transparent pixels.

use aom_oracle::{Color, Error, Layout, Options, Picture, Samples, Tools};

use super::{Av1, Settings, Tune, bt601::ycbcr};

/// Encodes RGBA with 8 bits a channel. Alpha is encoded, at the same level,
/// when a pixel is not opaque; what the colour is tuned for does not apply to
/// it.
pub fn encode(rgba: Vec<u8>, width: u32, height: u32, settings: &Settings) -> Result<Av1, Error> {
    let options = Options {
        // More threads than fit are more than libaom takes, which it says.
        threads: u8::try_from(settings.threads).unwrap_or(u8::MAX),
        cq_level: settings.cq_level,
        cpu_used: settings.cpu_used,
        tile_columns_log2: settings.tiles_log2[0],
        tile_rows_log2: settings.tiles_log2[1],
    };
    let tuned = Tools {
        tune: match settings.tune {
            Tune::Psnr => None,
            Tune::Ssim => Some(aom_oracle::Tune::Ssim),
            Tune::Iq => Some(aom_oracle::Tune::Iq),
            Tune::Ssimulacra2 => Some(aom_oracle::Tune::Ssimulacra2),
        },
        ..Tools::default()
    };
    let encode = |layout, planes: &[&[u8]], color, tools: &Tools<'_>| {
        let picture = Picture {
            width,
            height,
            layout,
            samples: Samples::Eight(planes),
            color,
        };
        aom_oracle::encode_with(&picture, &options, tools)
    };

    let (pixels, _) = rgba.as_chunks::<4>();
    let mut planes = [const { Vec::new() }; 3];
    for plane in &mut planes {
        plane.reserve_exact(pixels.len());
    }
    for pixel in pixels {
        for (plane, sample) in planes.iter_mut().zip(ycbcr(pixel)) {
            plane.push(sample);
        }
    }
    let alpha: Option<Vec<u8>> = pixels
        .iter()
        .any(|pixel| pixel[3] != 255)
        .then(|| pixels.iter().map(|pixel| pixel[3]).collect());
    drop(rgba);

    let color = Color {
        primaries: 1,
        transfer: 13,
        matrix: 6,
        full_range: true,
    };
    let planes_of = planes.each_ref().map(Vec::as_slice);
    let color = encode(Layout::I444, &planes_of, color, &tuned)?;
    drop(planes);
    let alpha = alpha
        .map(|alpha| {
            let plain = Tools::default();
            encode(Layout::I400, &[&alpha], Color::default(), &plain)
        })
        .transpose()?;
    Ok(Av1 { color, alpha })
}
