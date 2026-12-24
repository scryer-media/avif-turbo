//! The decoded planes against dav1d's, sample for sample.

use dav1d_oracle::{Layout, Options};
use rav1d::{PixelLayout, PlanarImageComponent};
use rav1e::prelude::{ChromaSampling, MatrixCoefficients, PixelRange};

use super::*;
use crate::{
    EncodeOptions,
    container::{DIMG, GRID},
    encode_rgba8,
    testing::{Item, Still, TestFile, grid, ispe},
};

/// Decodes a file, then holds every still in it to what dav1d makes of the
/// same item. Returns the picture.
fn decode_like_dav1d(file: &[u8], case: &str) -> Picture {
    let picture = decode(file, 1 << 20).expect(case);
    let read = container::read(file).expect(case);
    same_stills(&read.color, &picture.color, &format!("{case}, colour"));
    assert_eq!(read.alpha.is_some(), picture.alpha.is_some(), "{case}");
    if let (Some(image), Some(layer)) = (&read.alpha, &picture.alpha) {
        same_stills(image, layer, &format!("{case}, alpha"));
    }
    picture
}

fn same_stills(image: &Image<'_>, layer: &Layer, case: &str) {
    assert_eq!(image.coded.len(), layer.stills.len(), "{case}");
    for (coded, still) in image.coded.iter().zip(&layer.stills) {
        let data = coded.data.joined().expect(case);
        let expected = dav1d_oracle::decode(&data, &Options::default()).expect(case);
        assert_eq!(
            (still.width() as usize, still.height() as usize),
            (expected.width(), expected.height()),
            "{case}"
        );
        assert_eq!(still.bit_depth() as i32, expected.bit_depth(), "{case}");
        let color = expected.color();
        assert_eq!(
            (color.matrix, color.full_range),
            (
                i32::from(layer.header.cicp.matrix),
                layer.header.cicp.full_range
            ),
            "{case}"
        );
        let layout = match still.pixel_layout() {
            PixelLayout::I400 => Layout::I400,
            PixelLayout::I420 => Layout::I420,
            PixelLayout::I422 => Layout::I422,
            PixelLayout::I444 => Layout::I444,
        };
        assert_eq!(layout, expected.layout(), "{case}");
        let components = [
            PlanarImageComponent::Y,
            PlanarImageComponent::U,
            PlanarImageComponent::V,
        ];
        for (index, component) in components.into_iter().enumerate().take(layout.planes()) {
            let plane = expected.plane(index).expect("the layout has this plane");
            let bytes = still.plane(component);
            let stride = still.stride(component) as usize;
            for y in 0..plane.height() {
                let row = plane.row(y).expect("the plane has this row");
                assert!(
                    bytes[y * stride..][..row.len()] == *row,
                    "{case}: plane {index}, row {y} differs"
                );
            }
        }
    }
}

/// Seeded noise over a gradient with hard edges, `depth` bits deep. Every
/// call with the same position gives the same sample.
fn texture(x: usize, y: usize, depth: usize) -> [u16; 3] {
    let noise = |salt: u32| {
        let mut v = (x as u32) << 16 ^ y as u32 ^ salt.wrapping_mul(0x9E37_79B9);
        v = (v ^ v >> 15).wrapping_mul(0x85EB_CA6B);
        v = (v ^ v >> 13).wrapping_mul(0xC2B2_AE35);
        ((v ^ v >> 16) & 31) as usize
    };
    let edge = if (x / 11 + y / 7).is_multiple_of(3) {
        90
    } else {
        0
    };
    let eight_bit = [
        20 + x + edge + noise(1),
        60 + y + noise(2),
        190 - x + noise(3),
    ];
    eight_bit
        .map(|v| (v.min(255) << (depth - 8)) as u16 | (noise(4) as u16 & ((1 << (depth - 8)) - 1)))
}

#[test]
fn stills_of_every_kind_decode_to_the_samples_dav1d_gives() {
    use ChromaSampling::*;
    use PixelRange::*;
    for (depth, range) in [(8, Limited), (10, Full), (10, Limited), (12, Full)] {
        for layout in [Cs444, Cs422, Cs420, Cs400] {
            // Lossless, where every filter is off, then settings that keep
            // the loop filters busy. Odd sizes cut the last chroma sample.
            for quantizer in [0, 60, 180] {
                let still = Still {
                    width: 75,
                    height: 67,
                    depth,
                    layout,
                    range,
                    matrix: MatrixCoefficients::BT601,
                };
                let av1 = still.encode_at(quantizer, |x, y| texture(x, y, depth));
                let file = TestFile::single(Item::av1(1, &av1, 75, 67)).build();
                let case = format!("{depth}-bit {layout:?} {range:?} quantizer {quantizer}");
                let picture = decode_like_dav1d(&file, &case);
                assert_eq!(usize::from(picture.bit_depth()), depth, "{case}");
            }
        }
    }
}

#[test]
fn encoded_files_decode_to_the_samples_dav1d_gives() {
    // The larger size is encoded in more than one tile.
    for (width, height, settings) in [
        (1, 1, &[(6, 85)][..]),
        (75, 67, &[(1, 90), (4, 85), (6, 85), (7, 80), (10, 40)]),
        (640, 420, &[(9, 60)]),
    ] {
        for translucent in [false, true] {
            let rgba: Vec<u8> = (0..width * height)
                .flat_map(|at| {
                    let (x, y) = (at % width, at / width);
                    let [r, g, b] = texture(x % 160, y, 8).map(|v| v as u8);
                    let alpha = if translucent { (x * 3 + y) as u8 } else { 255 };
                    [r, g, b, alpha]
                })
                .collect();
            for &(speed, quality) in settings {
                let options = EncodeOptions::new(speed, quality);
                let file = encode_rgba8(&rgba, width as u32, height as u32, &options).unwrap();
                let case = format!("{width}x{height} speed {speed} quality {quality}");
                let picture = decode_like_dav1d(&file, &case);
                assert_eq!(picture.has_alpha(), translucent, "{case}");
            }
        }
    }
}

#[test]
fn grid_tiles_decode_to_the_samples_dav1d_gives() {
    let tile = |id: u32| {
        let still = Still {
            width: 64,
            height: 64,
            depth: 10,
            layout: ChromaSampling::Cs420,
            range: PixelRange::Limited,
            matrix: MatrixCoefficients::BT709,
        };
        let av1 = still.encode_at(90, |x, y| texture(x + id as usize * 20, y, 10));
        Item::av1(id, &av1, 64, 64)
    };
    let file = TestFile {
        items: vec![
            Item::new(1, GRID, &grid(1, 2, 120, 64)).with(ispe(120, 64), false),
            tile(2),
            tile(3),
        ],
        references: Vec::new(),
    }
    .refer(DIMG, 1, &[2, 3])
    .build();
    let picture = decode_like_dav1d(&file, "grid");
    assert_eq!((picture.width(), picture.color.stills.len()), (120, 2));
}
