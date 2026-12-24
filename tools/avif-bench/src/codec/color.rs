//! The way back from an encoder's output to RGBA, with dav1d.
//!
//! The arithmetic is that of the `avif-turbo` crate (`src/decode/convert.rs`), so
//! that what differs between two decoders is a difference in the samples.

use dav1d_oracle::{Layout, Options, Picture};

use super::{Av1, Error};

/// The fractional bits of a [`Conversion`].
const FRACTION_BITS: u32 = 16;

/// Full-range BT.601 to RGB in fixed point, scaled to 8 bits.
struct Conversion {
    middle: i32,
    luma: i32,
    red: i32,
    green: [i32; 2],
    blue: i32,
}

impl Conversion {
    fn new(bit_depth: i32) -> Self {
        let max = f64::from((1_u32 << bit_depth) - 1);
        let (red, green, blue) = (0.299, 1.0 - 0.299 - 0.114, 0.114);
        let fixed =
            |value: f64| (value * 255.0 / max * f64::from(1_u32 << FRACTION_BITS)).round() as i32;
        Self {
            middle: 1 << (bit_depth - 1),
            luma: fixed(1.0),
            red: fixed(2.0 * (1.0 - red)),
            green: [
                fixed(2.0 * blue * (1.0 - blue) / green),
                fixed(2.0 * red * (1.0 - red) / green),
            ],
            blue: fixed(2.0 * (1.0 - blue)),
        }
    }

    #[inline(always)]
    fn rgba(&self, [luma, blue, red]: [i32; 3]) -> [u8; 4] {
        let round = |value: i32| {
            ((value + (1 << (FRACTION_BITS - 1))) >> FRACTION_BITS).clamp(0, 255) as u8
        };
        let luma = luma * self.luma;
        let [blue, red] = [blue - self.middle, red - self.middle];
        [
            round(luma + self.red * red),
            round(luma - self.green[0] * blue - self.green[1] * red),
            round(luma + self.blue * blue),
            255,
        ]
    }
}

/// A row as numbers: one byte is an 8-bit sample, two are a deeper one.
#[inline(always)]
fn samples<const BYTES: usize>(row: &[u8]) -> impl Iterator<Item = i32> {
    let (samples, _) = row.as_chunks::<BYTES>();
    samples.iter().map(|sample| match sample[..] {
        [low, high] => i32::from(u16::from_ne_bytes([low, high])),
        _ => i32::from(sample[0]),
    })
}

fn row(picture: &Picture, plane: usize, y: usize) -> Result<&[u8], Error> {
    let plane = picture.plane(plane).ok_or(Error::NotConverted)?;
    plane.row(y).ok_or(Error::NotConverted)
}

fn decode_av1(obus: &[u8], threads: u16) -> Result<Picture, Error> {
    let options = Options {
        threads,
        ..Options::default()
    };
    dav1d_oracle::decode(obus, &options).map_err(Error::Dav1d)
}

/// An encoded image as RGBA with 8 bits a channel, and the picture it is from.
pub fn decode(encoded: &Av1, threads: u16) -> Result<(Picture, Vec<u8>), Error> {
    let color = decode_av1(&encoded.color, threads)?;
    let description = color.color();
    if color.layout() != Layout::I444
        || !description.full_range
        // Two numbers for the same matrix.
        || !matches!(description.matrix, 5 | 6)
    {
        return Err(Error::NotConverted);
    }
    let alpha = encoded
        .alpha
        .as_deref()
        .map(|alpha| decode_av1(alpha, threads))
        .transpose()?;
    if let Some(alpha) = &alpha
        && ((alpha.width(), alpha.height()) != (color.width(), color.height())
            || !alpha.color().full_range)
    {
        return Err(Error::NotConverted);
    }

    let conversion = Conversion::new(color.bit_depth());
    let mut bytes = vec![0; color.width() * color.height() * 4];
    for (y, out) in bytes.chunks_exact_mut(color.width() * 4).enumerate() {
        let (out, _) = out.as_chunks_mut::<4>();
        let planes = [row(&color, 0, y)?, row(&color, 1, y)?, row(&color, 2, y)?];
        if color.bit_depth() == 8 {
            color_row::<1>(&conversion, planes, out);
        } else {
            color_row::<2>(&conversion, planes, out);
        }
        if let Some(alpha) = &alpha {
            let max = (1 << alpha.bit_depth()) - 1;
            let row = row(alpha, 0, y)?;
            if alpha.bit_depth() == 8 {
                alpha_row::<1>(max, row, out);
            } else {
                alpha_row::<2>(max, row, out);
            }
        }
    }
    Ok((color, bytes))
}

fn color_row<const BYTES: usize>(conversion: &Conversion, planes: [&[u8]; 3], out: &mut [[u8; 4]]) {
    let [luma, blue, red] = planes.map(samples::<BYTES>);
    for (((pixel, luma), blue), red) in out.iter_mut().zip(luma).zip(blue).zip(red) {
        *pixel = conversion.rgba([luma, blue, red]);
    }
}

fn alpha_row<const BYTES: usize>(max: i32, row: &[u8], out: &mut [[u8; 4]]) {
    for (pixel, sample) in out.iter_mut().zip(samples::<BYTES>(row)) {
        pixel[3] = ((sample * 255 + max / 2) / max) as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::bt601::ycbcr;

    #[test]
    fn comes_back_to_the_same_colour() {
        let conversion = Conversion::new(8);
        let steps = [0_u8, 1, 60, 128, 200, 254, 255];
        for red in steps {
            for green in steps {
                for blue in steps {
                    let back = conversion.rgba(ycbcr(&[red, green, blue, 7]).map(i32::from));
                    for (back, value) in back.into_iter().zip([red, green, blue, 255]) {
                        assert!(back.abs_diff(value) <= 2, "{red} {green} {blue}");
                    }
                }
            }
        }
        let conversion = Conversion::new(10);
        assert_eq!(conversion.rgba([1023, 512, 512]), [255; 4]);
        assert_eq!(conversion.rgba([0, 512, 512]), [0, 0, 0, 255]);
    }

    #[test]
    fn reads_samples_of_both_sizes() {
        assert_eq!(samples::<1>(&[3, 255]).collect::<Vec<_>>(), [3, 255]);
        let deep = [3_u16, 1023].map(u16::to_ne_bytes).concat();
        assert_eq!(samples::<2>(&deep).collect::<Vec<_>>(), [3, 1023]);
    }
}
