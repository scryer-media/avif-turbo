//! Full-range BT.601, the colour every encoder here is given, and the way back
//! that every encoder's output takes.

use super::{Encoded, Error};
use crate::source::Input;

/// The luma and chroma of a pixel; alpha is ignored.
pub fn ycbcr(&[red, green, blue, _]: &[u8; 4]) -> [u8; 3] {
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

/// The inverse of [`ycbcr`], for samples up to `max`.
fn rgb([luma, blue, red]: [u16; 3], max: f32) -> [u8; 3] {
    let middle = ((max + 1.0) / 2.0).floor();
    let luma = f32::from(luma);
    let [blue, red] = [blue, red].map(|value| f32::from(value) - middle);
    let green = (0.114 * 1.772 * blue + 0.299 * 1.402 * red) / 0.587;
    [luma + 1.402 * red, luma - green, luma + 1.772 * blue]
        .map(|value| (value * 255.0 / max).round() as u8)
}

fn max(picture: &dav1d_oracle::Picture) -> f32 {
    ((1_u32 << picture.bit_depth()) - 1) as f32
}

/// Decodes an encoded image with dav1d, whichever encoder wrote it, into 8-bit
/// RGBA.
pub fn decode(encoded: &Encoded) -> Result<Input, Error> {
    let decode = |obus: &[u8]| {
        dav1d_oracle::decode(obus, &dav1d_oracle::Options::default()).map_err(Error::Dav1d)
    };
    let plane = |picture: &dav1d_oracle::Picture, index| {
        let plane = picture.plane(index).ok_or(Error::NotAsEncoded)?;
        Ok(plane.samples())
    };

    let color = decode(&encoded.color)?;
    let description = color.color();
    if color.layout() != dav1d_oracle::Layout::I444
        || !description.full_range
        // Two numbers for the same matrix.
        || !matches!(description.matrix, 5 | 6)
    {
        return Err(Error::NotAsEncoded);
    }
    let [luma, blue, red] = [plane(&color, 0)?, plane(&color, 1)?, plane(&color, 2)?];
    let color_max = max(&color);
    let pixels = luma.into_iter().zip(blue).zip(red);
    let mut bytes: Vec<u8> = pixels
        .flat_map(|((luma, blue), red)| {
            let [red, green, blue] = rgb([luma, blue, red], color_max);
            [red, green, blue, 255]
        })
        .collect();

    if let Some(alpha) = &encoded.alpha {
        let alpha = decode(alpha)?;
        if (alpha.width(), alpha.height()) != (color.width(), color.height())
            || !alpha.color().full_range
        {
            return Err(Error::NotAsEncoded);
        }
        let alpha_max = max(&alpha);
        let (pixels, _) = bytes.as_chunks_mut::<4>();
        for (pixel, alpha) in pixels.iter_mut().zip(plane(&alpha, 0)?) {
            pixel[3] = (f32::from(alpha) * 255.0 / alpha_max).round() as u8;
        }
    }
    Ok(Input {
        // An AV1 frame has at most 65,536 pixels on a side.
        width: color.width() as u32,
        height: color.height() as u32,
        bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comes_back_to_the_same_colour() {
        let steps = [0_u8, 1, 60, 128, 200, 254, 255];
        for red in steps {
            for green in steps {
                for blue in steps {
                    let back = rgb(ycbcr(&[red, green, blue, 7]).map(u16::from), 255.0);
                    for (back, value) in back.into_iter().zip([red, green, blue]) {
                        assert!(back.abs_diff(value) <= 2, "{red} {green} {blue}");
                    }
                }
            }
        }
        assert_eq!(rgb([1023, 512, 512], 1023.0), [255; 3]);
        assert_eq!(rgb([0, 512, 512], 1023.0), [0; 3]);
    }
}
