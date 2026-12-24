//! What is converted while it is decoded, against the picture that is decoded
//! first and converted after.

use rav1e::prelude::{ChromaSampling, MatrixCoefficients, PixelRange};

use super::*;
use crate::{
    EncodeOptions,
    container::{AUXL, CLAP, DIMG, GRID, IMIR, IROT, PREM},
    encode_rgba8,
    testing::{Item, Still as Coded, TestFile, alpha_type, boxed, grid, ispe},
};

fn same_as_the_picture(file: &[u8], case: &str) {
    let still = read(file, u64::MAX).expect(case);
    let picture = decode(file, u64::MAX).expect(case);
    assert_eq!(
        (still.width(), still.height(), still.rgba_len()),
        (picture.width(), picture.height(), picture.rgba_len()),
        "{case}"
    );
    assert_eq!(
        (still.bit_depth(), still.has_alpha(), still.is_monochrome()),
        (
            picture.bit_depth(),
            picture.has_alpha(),
            picture.is_monochrome()
        ),
        "{case}"
    );
    assert_eq!(
        still.is_alpha_premultiplied(),
        picture.is_alpha_premultiplied(),
        "{case}"
    );
    assert_eq!(still.cicp(), picture.cicp(), "{case}");
    assert_eq!(still.transforms(), picture.transforms(), "{case}");
    assert_eq!(still.icc_profile(), picture.icc_profile(), "{case}");
    assert_eq!(
        (still.exif(), still.xmp()),
        (picture.exif(), picture.xmp()),
        "{case}"
    );
    for alpha in [AlphaOutput::Straight, AlphaOutput::Premultiplied] {
        // Different before, so a pixel that neither writes shows.
        let (mut actual, mut expected) = (vec![1; still.rgba_len()], vec![2; still.rgba_len()]);
        still.write_rgba(&mut actual, alpha).expect(case);
        picture.write_rgba(&mut expected, alpha).expect(case);
        assert!(actual == expected, "{case}, {alpha:?}");
        let (mut actual, mut expected) = (vec![1; still.rgba_len()], vec![2; still.rgba_len()]);
        still.write_rgba16(&mut actual, alpha).expect(case);
        picture.write_rgba16(&mut expected, alpha).expect(case);
        assert!(actual == expected, "{case}, {alpha:?}, 16 bits");
    }
}

fn busy(x: usize, y: usize, depth: usize) -> [u16; 3] {
    let edge = if (x / 11 + y / 7).is_multiple_of(3) {
        70
    } else {
        0
    };
    [x + edge, y * 2 % 200 + edge / 2, 250 - x].map(|v| (v.min(255) << (depth - 8)) as u16)
}

fn coded(width: usize, height: usize, depth: usize, layout: ChromaSampling) -> Vec<u8> {
    let still = Coded {
        width,
        height,
        depth,
        layout,
        range: PixelRange::Full,
        matrix: MatrixCoefficients::BT601,
    };
    still.encode_at(90, |x, y| busy(x % 200, y, depth))
}

/// The properties that turn, flip and cut a picture. `offset` is that of the
/// middle of the 21x30 pixels that are cut out, as two fractions.
fn views(offset: [u32; 4]) -> Vec<(&'static str, Vec<Vec<u8>>)> {
    let [x, x_div, y, y_div] = offset;
    let clap = [21, 1, 30, 1, x, x_div, y, y_div]
        .map(u32::to_be_bytes)
        .concat();
    let cut = boxed(CLAP, &clap);
    let turn = |turns| boxed(IROT, &[turns]);
    vec![
        ("as coded", vec![]),
        ("a quarter turn", vec![turn(1)]),
        ("half a turn", vec![turn(2)]),
        ("three quarters", vec![turn(3)]),
        ("top to bottom", vec![boxed(IMIR, &[0])]),
        ("left to right", vec![boxed(IMIR, &[1])]),
        ("turned and flipped", vec![turn(1), boxed(IMIR, &[0])]),
        ("cut", vec![cut.clone()]),
        ("cut and turned", vec![cut, turn(3)]),
    ]
}

#[test]
fn every_layout_and_depth_is_the_same() {
    use ChromaSampling::*;
    for depth in [8, 10, 12] {
        for layout in [Cs444, Cs422, Cs420, Cs400] {
            // More than two superblock rows, with odd sides.
            for (width, height) in [(75, 151), (1, 1), (64, 129), (9, 64)] {
                let case = format!("{depth}-bit {layout:?} {width}x{height}");
                let av1 = coded(width, height, depth, layout);
                let item = Item::av1(1, &av1, width as u32, height as u32);
                same_as_the_picture(&TestFile::single(item).build(), &case);
            }
        }
    }
}

#[test]
fn every_view_with_and_without_alpha_is_the_same() {
    let color = coded(75, 151, 8, ChromaSampling::Cs420);
    let alpha = coded(75, 151, 10, ChromaSampling::Cs400);
    for (name, properties) in views([3, 1, 5, 2]) {
        for kind in 0..3 {
            let mut item = Item::av1(1, &color, 75, 151);
            for property in &properties {
                item = item.with(property.clone(), true);
            }
            let mut file = TestFile::single(item);
            if kind > 0 {
                let alpha = Item::av1(2, &alpha, 75, 151).with(alpha_type(), true);
                file.items.push(alpha);
                file = file.refer(AUXL, 2, &[1]);
            }
            if kind > 1 {
                file = file.refer(PREM, 1, &[2]);
            }
            same_as_the_picture(&file.build(), &format!("{name}, alpha {kind}"));
        }
    }
}

#[test]
fn grids_are_the_same() {
    let flat = Coded {
        width: 64,
        height: 128,
        depth: 8,
        layout: ChromaSampling::Cs444,
        range: PixelRange::Full,
        matrix: MatrixCoefficients::BT601,
    }
    .encode(|_, _| [90, 60, 170]);
    let tile = |id, depth, layout| Item::av1(id, &coded(64, 128, depth, layout), 64, 128);
    for (name, properties) in views([3, 2, 2, 1]) {
        let mut color = Item::new(1, GRID, &grid(2, 3, 150, 200)).with(ispe(150, 200), false);
        for property in properties {
            color = color.with(property, true);
        }
        let alpha = Item::new(4, GRID, &grid(2, 3, 150, 200))
            .with(ispe(150, 200), false)
            .with(alpha_type(), true);
        let items = vec![
            color,
            tile(2, 8, ChromaSampling::Cs444),
            Item::av1(3, &flat, 64, 128),
            alpha,
            tile(5, 10, ChromaSampling::Cs400),
        ];
        // Stills are shown in more than one cell, and not in order.
        let file = TestFile {
            items,
            references: Vec::new(),
        }
        .refer(DIMG, 1, &[3, 2, 3, 2, 2, 3])
        .refer(DIMG, 4, &[5; 6])
        .refer(AUXL, 4, &[1])
        .build();
        same_as_the_picture(&file, name);
    }
}

#[test]
fn files_of_the_encoder_are_the_same() {
    let rgba: Vec<u8> = (0..300 * 200)
        .flat_map(|at| {
            let (x, y) = (at % 300, at / 300);
            let [r, g, b] = busy(x % 200, y, 8).map(|v| v as u8);
            [r, g, b, (x + y) as u8]
        })
        .collect();
    let opaque: Vec<u8> = rgba
        .chunks(4)
        .flat_map(|px| [px[0], px[1], px[2], 255])
        .collect();
    for (name, pixels) in [("alpha", &rgba), ("opaque", &opaque)] {
        let options = EncodeOptions::new(9, 70).with_exif(b"II\x2A\0\x08\0\0\0\0\0\0\0\0\0");
        let file = encode_rgba8(pixels, 300, 200, &options).unwrap();
        same_as_the_picture(&file, name);
    }
}

/// Nothing is refused later, or for another reason, than when the picture is
/// decoded first.
#[test]
fn the_same_files_are_refused() {
    let av1 = coded(75, 151, 8, ChromaSampling::Cs420);
    let refused = |file: &[u8], max_pixels| {
        let expected = decode(file, max_pixels).expect_err("a bad file");
        let actual = match read(file, max_pixels) {
            Ok(still) => still.write_rgba(&mut vec![0; still.rgba_len()], AlphaOutput::Straight),
            Err(error) => Err(error),
        };
        assert_eq!(actual, Err(expected));
    };
    let file =
        |data: &[u8], width, height| TestFile::single(Item::av1(1, data, width, height)).build();
    refused(&file(&av1, 75, 151), 75 * 151 - 1);
    refused(&file(&av1, 75, 150), u64::MAX);
    refused(&file(&av1, 75, 152), u64::MAX);
    refused(&file(b"no AV1", 75, 151), u64::MAX);
    for cut in [1, 20, av1.len() / 2] {
        refused(&file(&av1[..av1.len() - cut], 75, 151), u64::MAX);
    }
    // The sequence header alone, behind the temporal delimiter if there is one.
    let mut end = 0;
    loop {
        let kind = av1[end] >> 3 & 15;
        end += 2 + usize::from(av1[end + 1]);
        if kind == 1 {
            break;
        }
    }
    refused(&file(&av1[..end], 75, 151), u64::MAX);
}

#[test]
fn a_buffer_of_the_wrong_length_is_refused() {
    let file = encode_rgba8(&[9; 16], 2, 2, &EncodeOptions::new(10, 50)).unwrap();
    let still = read(&file, 4).unwrap();
    for actual in [0, 15, 17] {
        let error = DecodeError::BufferLength {
            expected: 16,
            actual,
        };
        let result = still.write_rgba(&mut vec![0; actual], AlphaOutput::Straight);
        assert_eq!(result, Err(error));
    }
}

/// Streams that libaom wrote, with the coding tools it uses on stills.
#[test]
fn streams_of_another_encoder_are_the_same() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/streams");
    let mut count = 0;
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let av1 = std::fs::read(&path).unwrap();
        let header = SequenceHeader::find(&av1).unwrap();
        let item = Item::av1(1, &av1, header.width, header.height);
        let file = TestFile::single(item).build();
        same_as_the_picture(&file, &path.display().to_string());
        count += 1;
    }
    assert!(count > 60, "only {count} streams");
}
