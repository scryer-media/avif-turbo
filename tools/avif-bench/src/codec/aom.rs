//! libaom, given the samples the `dav1fe` crate encodes. For an image that is
//! not opaque that is not quite so: the crate first smooths the colour under
//! transparent pixels.

use aom_oracle::{Color, Error, Layout, Options, Picture, Samples};

use super::{Av1, Settings, bt601::ycbcr};

/// Encodes RGBA with 8 bits a channel. Alpha is encoded, at the same level,
/// when a pixel is not opaque.
pub fn encode(rgba: Vec<u8>, width: u32, height: u32, settings: &Settings) -> Result<Av1, Error> {
    let options = Options {
        // More threads than fit are more than libaom takes, which it says.
        threads: u8::try_from(settings.threads).unwrap_or(u8::MAX),
        cq_level: settings.cq_level,
        cpu_used: settings.cpu_used,
        tile_columns_log2: settings.tiles_log2[0],
        tile_rows_log2: settings.tiles_log2[1],
    };
    let encode = |layout, planes: &[&[u8]], color| {
        let picture = Picture {
            width,
            height,
            layout,
            samples: Samples::Eight(planes),
            color,
        };
        aom_oracle::encode(&picture, &options)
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
    let color = encode(Layout::I444, &planes.each_ref().map(Vec::as_slice), color)?;
    drop(planes);
    let alpha = alpha
        .map(|alpha| encode(Layout::I400, &[&alpha], Color::default()))
        .transpose()?;
    Ok(Av1 { color, alpha })
}
