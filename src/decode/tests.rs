use crate::av1::enc::prelude::{ChromaSampling, MatrixCoefficients, PixelRange};

use super::*;
use crate::{
    EncodeOptions, Rotation,
    container::{AUXL, AV1C, CDSC, CLAP, COLR, DIMG, EXIF, GRID, IMIR, IROT, MIME, PREM},
    encode_rgba8,
    plane::{Channel, Layout, Samples},
    testing::{Item, Still, TestFile, alpha_type, boxed, grid, ispe, nclx, pixi},
};

/// Smooth gradients in every channel with saturated corners, so a wrong
/// matrix, range or channel order shows as a large error.
fn colour_at(x: usize, y: usize, width: usize, height: usize) -> [u8; 3] {
    let red = (x * 255 / (width - 1)) as u8;
    let green = (y * 255 / (height - 1)) as u8;
    let blue = ((x + y) * 255 / (width + height - 2)) as u8;
    [red, 255 - green, blue]
}

fn gradient(width: usize, height: usize, alpha: impl Fn(usize, usize) -> u8) -> Vec<u8> {
    (0..width * height)
        .flat_map(|at| {
            let (x, y) = (at % width, at / width);
            let [red, green, blue] = colour_at(x, y, width, height);
            [red, green, blue, alpha(x, y)]
        })
        .collect()
}

/// `rgb` as Y'CbCr of a bit depth with the given luma weights and range.
fn to_ycbcr(rgb: [u8; 3], depth: usize, (kr, kb): (f64, f64), full: bool) -> [u16; 3] {
    let [r, g, b] = rgb.map(|v| f64::from(v) / 255.0);
    let y = kr * r + (1.0 - kr - kb) * g + kb * b;
    let cb = (b - y) / (2.0 * (1.0 - kb));
    let cr = (r - y) / (2.0 * (1.0 - kr));
    let max = f64::from((1u32 << depth) - 1);
    let step = f64::from(1u32 << (depth - 8));
    let (y, chroma_scale) = if full {
        (y * max, max)
    } else {
        ((16.0 + y * 219.0) * step, 224.0 * step)
    };
    let c = |v: f64| v * chroma_scale + 128.0 * step;
    [y, c(cb), c(cr)].map(|v| v.round().clamp(0.0, max) as u16)
}

/// Mean absolute difference per channel, in 8-bit levels.
fn mean_error(expected: &[u8], actual: &[u8]) -> [f64; 4] {
    assert_eq!(expected.len(), actual.len());
    let mut sums = [0u64; 4];
    let pairs = expected.as_chunks::<4>().0.iter();
    for (a, b) in pairs.zip(actual.as_chunks::<4>().0) {
        for channel in 0..4 {
            sums[channel] += u64::from(a[channel].abs_diff(b[channel]));
        }
    }
    sums.map(|sum| sum as f64 / (expected.len() / 4) as f64)
}

fn pixels(picture: &Picture, alpha: AlphaOutput) -> Vec<u8> {
    let mut out = vec![7; picture.rgba_len()];
    picture.write_rgba8(&mut out, alpha).expect("conversion");
    out
}

fn decode_straight(file: &[u8]) -> Vec<u8> {
    let picture = decode(file, u64::MAX).expect("the file decodes");
    pixels(&picture, AlphaOutput::Straight)
}

const BT601: (f64, f64) = (0.299, 0.114);
const BT709: (f64, f64) = (0.2126, 0.0722);
const BT2020: (f64, f64) = (0.2627, 0.0593);

#[test]
fn every_depth_and_layout_decodes_with_its_matrix_and_range() {
    use ChromaSampling::*;
    use MatrixCoefficients as Matrix;
    use PixelRange::*;
    let (width, height) = (96, 64);
    let source = gradient(width, height, |_, _| 255);
    let cases = [
        (8, Cs420, Limited, Matrix::BT709, BT709),
        (10, Cs444, Limited, Matrix::BT709, BT709),
        (10, Cs444, Full, Matrix::BT601, BT601),
        (10, Cs444, Full, Matrix::BT2020NCL, BT2020),
        (10, Cs420, Full, Matrix::BT601, BT601),
        (10, Cs422, Limited, Matrix::BT601, BT601),
        (12, Cs444, Full, Matrix::BT709, BT709),
        (12, Cs420, Limited, Matrix::BT2020NCL, BT2020),
    ];
    for (depth, layout, range, matrix, weights) in cases {
        let case = format!("{depth}-bit {layout:?} {range:?} {matrix:?}");
        let av1 = Still {
            width,
            height,
            depth,
            layout,
            range,
            matrix,
        }
        .encode(|x, y| {
            to_ycbcr(
                colour_at(x, y, width, height),
                depth,
                weights,
                range == Full,
            )
        });
        let item = Item::av1(1, &av1, 96, 64).with(pixi(&[depth as u8; 3]), false);
        let picture = decode(&TestFile::single(item).build(), u64::MAX).expect(&case);
        assert_eq!((picture.width(), picture.height()), (96, 64), "{case}");
        assert_eq!(usize::from(picture.bit_depth()), depth, "{case}");
        assert_eq!(picture.cicp().full_range, range == Full, "{case}");
        assert_eq!(picture.cicp().matrix, matrix as u16, "{case}");
        assert!(!picture.is_monochrome() && !picture.has_alpha(), "{case}");
        let error = mean_error(&source, &pixels(&picture, AlphaOutput::Straight));
        // Nearest-sample chroma moves a gradient by up to one step.
        let most = if layout == Cs444 { 2.0 } else { 3.0 };
        assert!(error[..3].iter().all(|e| *e < most), "{case}: {error:?}");
        assert_eq!(error[3], 0.0, "{case}");
    }
}

#[test]
fn the_identity_matrix_holds_green_blue_and_red() {
    let source = gradient(64, 64, |_, _| 255);
    let still = Still {
        width: 64,
        height: 64,
        depth: 10,
        layout: ChromaSampling::Cs444,
        range: PixelRange::Full,
        matrix: MatrixCoefficients::Identity,
    };
    let av1 = still.encode(|x, y| {
        let [red, green, blue] = colour_at(x, y, 64, 64);
        [green, blue, red].map(|v| (u32::from(v) * 1023 / 255) as u16)
    });
    let decoded = decode_straight(&TestFile::single(Item::av1(1, &av1, 64, 64)).build());
    let error = mean_error(&source, &decoded);
    assert!(error[..3].iter().all(|e| *e < 2.0), "{error:?}");
}

/// An 8-bit file of green, blue and red, each sample within a step or two.
#[test]
fn an_8_bit_identity_file_holds_each_sample() {
    let still = Still {
        width: 40,
        height: 24,
        depth: 8,
        layout: ChromaSampling::Cs444,
        range: PixelRange::Full,
        matrix: MatrixCoefficients::Identity,
    };
    let av1 = still.encode_at(1, |x, y| {
        let [red, green, blue] = colour_at(x, y, 40, 24);
        [green, blue, red].map(u16::from)
    });
    let decoded = decode_straight(&TestFile::single(Item::av1(1, &av1, 40, 24)).build());
    let source = gradient(40, 24, |_, _| 255);
    assert!(
        source
            .iter()
            .zip(&decoded)
            .all(|(a, b)| a.abs_diff(*b) <= 2)
    );
}

#[test]
fn ycgco_files_decode_at_every_depth_and_range() {
    let source = gradient(64, 64, |_, _| 255);
    for (depth, range) in [
        (8, PixelRange::Full),
        (8, PixelRange::Limited),
        (10, PixelRange::Limited),
        (12, PixelRange::Full),
    ] {
        let still = Still {
            width: 64,
            height: 64,
            depth,
            layout: ChromaSampling::Cs444,
            range,
            matrix: MatrixCoefficients::YCgCo,
        };
        let step = f64::from(1u32 << (depth - 8));
        let (black, span) = match range {
            PixelRange::Full => (0.0, f64::from((1u32 << depth) - 1)),
            PixelRange::Limited => (16.0 * step, 219.0 * step),
        };
        let av1 = still.encode(|x, y| {
            let [r, g, b] = colour_at(x, y, 64, 64).map(|v| f64::from(v) / 255.0 * span);
            let luma = g / 2.0 + (r + b) / 4.0;
            let green = g / 2.0 - (r + b) / 4.0;
            let orange = (r - b) / 2.0;
            let middle = 128.0 * step;
            [luma + black, green + middle, orange + middle].map(|v| v.round() as u16)
        });
        let file = TestFile::single(Item::av1(1, &av1, 64, 64)).build();
        let error = mean_error(&source, &decode_straight(&file));
        assert!(error[..3].iter().all(|e| *e < 2.0), "{depth}: {error:?}");
    }
}

#[test]
fn a_matrix_that_cannot_be_undone_is_refused() {
    for code in [10, 12, 13, 14] {
        let file = TestFile::single(flat(1, 90).with(nclx(code, true), false)).build();
        assert_eq!(
            decode(&file, u64::MAX).err(),
            Some(Unsupported::Matrix(code.into()).into())
        );
    }
}

fn grey(depth: usize, range: PixelRange) -> Still {
    Still {
        width: 64,
        height: 32,
        depth,
        layout: ChromaSampling::Cs400,
        range,
        matrix: MatrixCoefficients::Unspecified,
    }
}

#[test]
fn a_monochrome_picture_is_grey() {
    for (depth, range) in [
        (8, PixelRange::Full),
        (10, PixelRange::Limited),
        (12, PixelRange::Full),
    ] {
        let level = |x: usize| (x * 4) as u8;
        let av1 = grey(depth, range)
            .encode(|x, _| to_ycbcr([level(x); 3], depth, BT601, range == PixelRange::Full));
        // The matrix means nothing without chroma, even one that is refused
        // with it.
        for matrix in [6, 0, 14] {
            let full = range == PixelRange::Full;
            let item = Item::av1(1, &av1, 64, 32).with(nclx(matrix, full), false);
            let file = TestFile::single(item).build();
            let picture = decode(&file, u64::MAX).unwrap();
            assert!(picture.is_monochrome());
            for (at, px) in pixels(&picture, AlphaOutput::Straight)
                .as_chunks::<4>()
                .0
                .iter()
                .enumerate()
            {
                assert!(px[0] == px[1] && px[1] == px[2] && px[3] == 255);
                assert!(px[0].abs_diff(level(at % 64)) <= 4, "{depth} {range:?}");
            }
        }
    }
}

/// The container's colour description wins over the AV1 data's.
#[test]
fn the_colour_box_takes_precedence() {
    let still = Still {
        width: 64,
        height: 64,
        depth: 8,
        layout: ChromaSampling::Cs444,
        range: PixelRange::Full,
        matrix: MatrixCoefficients::BT601,
    };
    let av1 = still.encode(|x, y| to_ycbcr(colour_at(x, y, 64, 64), 8, BT709, false));
    let item = Item::av1(1, &av1, 64, 64);
    let source = gradient(64, 64, |_, _| 255);
    let named = item.clone().with(nclx(1, false), false);
    let right = decode_straight(&TestFile::single(named).build());
    let error = mean_error(&source, &right);
    assert!(error[..3].iter().all(|e| *e < 2.0), "{error:?}");
    let wrong = mean_error(&source, &decode_straight(&TestFile::single(item).build()));
    assert!(wrong[..3].iter().any(|e| *e > 5.0), "{wrong:?}");
}

#[test]
fn an_identity_matrix_needs_whole_chroma() {
    let still = Still {
        width: 64,
        height: 64,
        depth: 8,
        layout: ChromaSampling::Cs420,
        range: PixelRange::Full,
        matrix: MatrixCoefficients::BT601,
    };
    let av1 = still.encode(|_, _| [128; 3]);
    let item = Item::av1(1, &av1, 64, 64).with(nclx(0, true), false);
    assert_eq!(
        decode(&TestFile::single(item).build(), u64::MAX).err(),
        Some(Malformed::IdentityMatrix.into())
    );
}

/// A flat 64x64 colour still and its AVIF tile item.
fn flat(id: u32, luma: u16) -> Item {
    let still = Still {
        width: 64,
        height: 64,
        depth: 8,
        layout: ChromaSampling::Cs420,
        range: PixelRange::Full,
        matrix: MatrixCoefficients::BT601,
    };
    Item::av1(id, &still.encode(|_, _| [luma, 128, 128]), 64, 64)
}

#[test]
fn a_grid_is_put_together_and_cut_to_size() {
    let levels = [20u8, 90, 160, 230];
    let mut items = vec![Item::new(1, GRID, &grid(2, 2, 100, 70)).with(ispe(100, 70), false)];
    items.extend(
        (0u32..)
            .zip(levels)
            .map(|(at, level)| flat(at + 2, level.into())),
    );
    // One alpha tile, used for every cell.
    let alpha = Still {
        height: 64,
        ..grey(8, PixelRange::Full)
    }
    .encode(|x, _| [(x * 4) as u16; 3]);
    items.push(
        Item::new(6, GRID, &grid(2, 2, 100, 70))
            .with(ispe(100, 70), false)
            .with(alpha_type(), true),
    );
    items.push(Item::av1(7, &alpha, 64, 64));
    let references = Vec::new();
    let file = TestFile { items, references }
        .refer(DIMG, 1, &[2, 3, 4, 5])
        .refer(DIMG, 6, &[7, 7, 7, 7])
        .refer(AUXL, 6, &[1])
        .build();
    let picture = decode(&file, 128 * 128).unwrap();
    assert_eq!((picture.width(), picture.height()), (100, 70));
    let decoded = pixels(&picture, AlphaOutput::Straight);
    for (at, px) in decoded.as_chunks::<4>().0.iter().enumerate() {
        let (x, y) = (at % 100, at / 100);
        let level = levels[y / 64 * 2 + x / 64];
        assert!(px[..3].iter().all(|v| v.abs_diff(level) <= 2), "{x},{y}");
        assert!(px[3].abs_diff((x % 64 * 4) as u8) <= 6, "{x},{y}: {px:?}");
    }
    // The limit holds the tiles, not only the picture cut from them.
    assert_eq!(
        decode(&file, 128 * 128 - 1).err(),
        Some(DecodeError::TooLarge {
            width: 128,
            height: 128,
            limits: DecodeLimits::new(128 * 128 - 1),
        })
    );
}

#[test]
fn tiles_of_different_kinds_are_refused() {
    let other = grey(8, PixelRange::Full);
    let other = Still {
        height: 64,
        ..other
    }
    .encode(|_, _| [9; 3]);
    let file = TestFile {
        items: vec![
            Item::new(1, GRID, &grid(1, 2, 128, 64)).with(ispe(128, 64), false),
            flat(2, 40),
            Item::av1(3, &other, 64, 64),
        ],
        references: Vec::new(),
    }
    .refer(DIMG, 1, &[2, 3])
    .build();
    assert_eq!(
        decode(&file, u64::MAX).err(),
        Some(Malformed::GridTiles.into())
    );
}

/// A file from this crate's encoder with properties added to its colour
/// item, by way of the same AV1 data in a new container.
fn rewrapped(rgba: &[u8], width: u32, height: u32, properties: &[Vec<u8>]) -> TestFile {
    let file = encode_rgba8(rgba, width, height, &EncodeOptions::new(8, 95)).unwrap();
    let read = container::read(&file).unwrap();
    let data = |image: &Image<'_>| image.coded[0].data.copied().unwrap();
    let mut color = Item::av1(1, &data(&read.color), width, height);
    for property in properties {
        color = color.with(property.clone(), true);
    }
    let mut out = TestFile::single(color);
    if let Some(alpha) = &read.alpha {
        out.items
            .push(Item::av1(2, &data(alpha), width, height).with(alpha_type(), true));
        out = out.refer(AUXL, 2, &[1]);
    }
    out
}

#[test]
fn turned_pictures_come_out_as_shown() {
    let (width, height) = (24usize, 16usize);
    let source = gradient(width, height, |x, y| (x * 5 + y * 3) as u8 + 60);
    let plain = decode_straight(&rewrapped(&source, 24, 16, &[]).build());
    let at = |x: usize, y: usize| plain.as_chunks::<4>().0[y * width + x];
    let shown = |properties: &[Vec<u8>]| {
        let file = rewrapped(&source, 24, 16, properties).build();
        let picture = decode(&file, u64::MAX).unwrap();
        let out = pixels(&picture, AlphaOutput::Straight);
        let size = (picture.width() as usize, picture.height() as usize);
        (size, out.as_chunks::<4>().0.to_vec())
    };
    let ((w, h), left) = shown(&[boxed(IROT, &[1])]);
    assert_eq!((w, h), (16, 24));
    for (i, px) in left.iter().enumerate() {
        assert_eq!(*px, at(width - 1 - i / w, i % w));
    }
    let ((w, h), mirrored) = shown(&[boxed(IMIR, &[1])]);
    assert_eq!((w, h), (24, 16));
    for (i, px) in mirrored.iter().enumerate() {
        assert_eq!(*px, at(width - 1 - i % w, i / w));
    }
    // 10x6 from the middle of 24x16.
    let clap = [10u32, 1, 6, 1, 0, 1, 0, 1].map(u32::to_be_bytes).concat();
    let ((w, h), cropped) = shown(&[boxed(container::CLAP, &clap)]);
    assert_eq!((w, h), (10, 6));
    for (i, px) in cropped.iter().enumerate() {
        assert_eq!(*px, at(7 + i % w, 5 + i / w));
    }
}

#[test]
fn an_opaque_picture_is_the_same_in_both_alpha_forms() {
    let source = gradient(120, 180, |_, _| 255);
    let file = encode_rgba8(&source, 120, 180, &EncodeOptions::new(4, 85)).unwrap();
    let picture = decode(&file, u64::MAX).unwrap();
    assert_eq!((picture.width(), picture.height()), (120, 180));
    assert!(!picture.has_alpha());
    let straight = pixels(&picture, AlphaOutput::Straight);
    assert_eq!(straight, pixels(&picture, AlphaOutput::Premultiplied));
    let error = mean_error(&source, &straight);
    assert!(error[..3].iter().all(|e| *e < 2.5), "{error:?}");
    assert_eq!(error[3], 0.0);
}

#[test]
fn alpha_comes_back_straight_or_premultiplied() {
    let source = gradient(64, 96, |x, y| ((x * 4 + y) % 256) as u8);
    let file = encode_rgba8(&source, 64, 96, &EncodeOptions::new(4, 85)).unwrap();
    let picture = decode(&file, u64::MAX).unwrap();
    assert!(picture.has_alpha());
    let straight = pixels(&picture, AlphaOutput::Straight);
    let error = mean_error(&source, &straight);
    assert!(error[3] < 2.0, "alpha {error:?}");
    // Colour under nearly transparent pixels is free to drift; compare
    // where alpha is solid.
    let (wanted, got): (Vec<[u8; 4]>, Vec<[u8; 4]>) = source
        .as_chunks::<4>()
        .0
        .iter()
        .zip(straight.as_chunks::<4>().0)
        .filter(|(px, _)| px[3] > 200)
        .map(|(a, b)| (*a, *b))
        .unzip();
    let error = mean_error(&wanted.concat(), &got.concat());
    assert!(error[..3].iter().sum::<f64>() / 3.0 < 3.0, "{error:?}");

    let premultiplied = pixels(&picture, AlphaOutput::Premultiplied);
    let pairs = straight.as_chunks::<4>().0.iter();
    for (s, p) in pairs.zip(premultiplied.as_chunks::<4>().0) {
        assert_eq!(s[3], p[3]);
        for c in 0..3 {
            let expected = (u32::from(s[c]) * u32::from(s[3]) + 127) / 255;
            assert_eq!(u32::from(p[c]), expected);
        }
    }
}

/// A file that says its colour is premultiplied gives that colour as stored
/// when asked for it, and divides the alpha out otherwise.
#[test]
fn premultiplied_files_are_divided_out() {
    let source = gradient(32, 32, |x, _| 100 + x as u8);
    let stored = rewrapped(&source, 32, 32, &[]);
    let as_stored = decode_straight(&stored.build());
    let file = stored.refer(PREM, 1, &[2]).build();
    let picture = decode(&file, u64::MAX).unwrap();
    assert_eq!(pixels(&picture, AlphaOutput::Premultiplied), as_stored);
    let straight = pixels(&picture, AlphaOutput::Straight);
    let pairs = as_stored.as_chunks::<4>().0.iter();
    for (p, s) in pairs.zip(straight.as_chunks::<4>().0) {
        assert_eq!(p[3], s[3]);
        let alpha = u32::from(p[3]);
        for c in 0..3 {
            let expected = ((u32::from(p[c]) * 255 + alpha / 2) / alpha).min(255);
            assert_eq!(u32::from(s[c]), expected);
        }
    }
}

#[test]
fn a_picture_past_the_limit_is_refused_before_decoding() {
    let source = gradient(40, 60, |_, _| 255);
    let file = encode_rgba8(&source, 40, 60, &EncodeOptions::new(8, 85)).unwrap();
    let over = |width, height, max_pixels| {
        Some(DecodeError::TooLarge {
            width,
            height,
            limits: DecodeLimits::new(max_pixels),
        })
    };
    assert_eq!(decode(&file, 2399).err(), over(40, 60, 2399));
    assert_eq!(decode(&file, 0).err(), over(40, 60, 0));
    assert!(decode(&file, 2400).is_ok());
    // A container that declares less than the AV1 data holds.
    let read = container::read(&file).unwrap();
    let data = read.color.coded[0].data.copied().unwrap();
    let small = TestFile::single(Item::av1(1, &data, 40, 30)).build();
    assert_eq!(decode(&small, 2399).err(), over(40, 60, 2399));
    let wrong_size = Some(DecodeError::from(Malformed::ImageSize));
    assert_eq!(decode(&small, 2400).err(), wrong_size);
    let large = TestFile::single(Item::av1(1, &data, 40, 61)).build();
    assert_eq!(decode(&large, u64::MAX).err(), wrong_size);
    let deep = Item::av1(1, &data, 40, 60).with(pixi(&[10; 3]), false);
    assert_eq!(
        decode(&TestFile::single(deep).build(), u64::MAX).err(),
        Some(Malformed::BitDepth.into())
    );
}

#[test]
fn damaged_picture_data_is_refused() {
    let source = gradient(40, 60, |_, _| 255);
    let file = encode_rgba8(&source, 40, 60, &EncodeOptions::new(8, 85)).unwrap();
    assert!(decode(&file[..file.len() - 8], u64::MAX).is_err());
    let read = container::read(&file).unwrap();
    let data = read.color.coded[0].data.copied().unwrap();
    let of = |data: &[u8]| {
        decode(
            &TestFile::single(Item::av1(1, data, 40, 60)).build(),
            u64::MAX,
        )
        .err()
    };
    assert_eq!(
        of(&data[..data.len() - 8]),
        Some(Av1Error::Bitstream.into())
    );
    assert_eq!(of(b"no AV1"), Some(Av1Error::SequenceHeader.into()));
    // The sequence header alone: a valid stream without a picture.
    let header_len = data
        .windows(1)
        .scan(0usize, |at, _| {
            let len = 2 + usize::from(*data.get(*at + 1)?);
            let kind = data[*at] >> 3 & 15;
            *at += len;
            Some((kind, *at))
        })
        .find(|(kind, _)| *kind == 1)
        .map(|(_, end)| end)
        .unwrap();
    assert_eq!(of(&data[..header_len]), Some(Av1Error::NoPicture.into()));
    let marker = Item::new(1, container::AV01, &data)
        .with(ispe(40, 60), false)
        .with(boxed(AV1C, &[1, 0, 0, 0]), true);
    assert_eq!(
        decode(&TestFile::single(marker).build(), u64::MAX).err(),
        Some(Malformed::PropertyValue(AV1C).into())
    );
}

#[test]
fn a_wrong_output_buffer_is_refused() {
    let file = encode_rgba8(&[9; 16], 2, 2, &EncodeOptions::new(10, 50)).unwrap();
    let picture = decode(&file, 4).unwrap();
    assert_eq!(picture.rgba_len(), 16);
    for actual in [0, 15, 17] {
        assert_eq!(
            picture.write_rgba8(&mut vec![0; actual], AlphaOutput::Straight),
            Err(DecodeError::BufferLength {
                expected: 16,
                actual
            })
        );
    }
}

#[test]
fn metadata_comes_back_with_the_picture() {
    let tiff = b"II\x2A\0\x08\0\0\0\0\0\0\0\0\0";
    let options = EncodeOptions::new(10, 50).with_exif(tiff);
    let file = encode_rgba8(&[9; 16], 2, 2, &options).unwrap();
    let picture = decode(&file, 4).unwrap();
    assert_eq!(picture.exif(), Some(&tiff[..]));
    assert_eq!((picture.icc_profile(), picture.xmp()), (None, None));
    let cicp = picture.cicp();
    assert_eq!((cicp.primaries, cicp.transfer, cicp.matrix), (1, 13, 6));
    assert!(cicp.full_range);
}

/// A file that holds an empty ICC profile, Exif item or XMP item reads like
/// one that holds none, for [`Still`](super::Still) and [`Picture`].
#[test]
fn empty_metadata_reads_as_none() {
    let file = encode_rgba8(&[90; 40 * 30 * 4], 40, 30, &EncodeOptions::new(10, 50)).unwrap();
    let container = container::read(&file).unwrap();
    let data = container.color.coded[0].data.copied().unwrap();
    let item = |id, kind, content_type, extents: &[&[u8]]| {
        let mut item = Item::new(id, kind, b"");
        item.extents = extents.iter().map(|extent| extent.to_vec()).collect();
        item.content_type = content_type;
        item
    };
    let build = |icc: &[u8], exif: &[&[u8]], xmp: &[&[u8]]| {
        TestFile {
            items: vec![
                Item::av1(7, &data, 40, 30).with(boxed(COLR, &[b"prof", icc].concat()), false),
                item(8, EXIF, b"", exif),
                item(9, MIME, b"application/rdf+xml", xmp),
            ],
            references: Vec::new(),
        }
        .refer(CDSC, 8, &[7])
        .refer(CDSC, 9, &[7])
        .build()
    };
    let metadata = |file: &[u8]| {
        let still = read(file, 1200).unwrap();
        let owned = |bytes: Option<&[u8]>| bytes.map(<[u8]>::to_vec);
        let from_still = [still.icc_profile(), still.exif(), still.xmp()].map(owned);
        let picture = still.decode().unwrap();
        let from_picture = [picture.icc_profile(), picture.exif(), picture.xmp()].map(owned);
        assert_eq!(from_still, from_picture);
        from_still
    };
    let none = [None, None, None];
    assert_eq!(metadata(&build(b"", &[b"", b""], &[b"", b""])), none);
    // Exif that is no more than the offset to a TIFF header.
    assert_eq!(metadata(&build(b"", &[b"\0\0\0\0"], &[b"", b""])), none);
    // One extent with a length of 0 runs to the end of the file, for these
    // items as for a picture. It is empty when nothing follows.
    assert_eq!(metadata(&build(b"", &[b""], &[b""])), none);
    let rest = item(9, MIME, b"application/rdf+xml", &[b""]);
    let last = item(10, MIME, b"text/plain", &[b"the rest"]);
    let file = TestFile {
        items: vec![Item::av1(7, &data, 40, 30), rest, last],
        references: Vec::new(),
    }
    .refer(CDSC, 9, &[7])
    .build();
    assert_eq!(metadata(&file), [None, None, Some(b"the rest".to_vec())]);
    let some = build(b"i", &[b"\0\0\0\0", b"II\x2A\0"], &[b"", b"x"]);
    let expected = [&b"i"[..], b"II\x2A\0", b"x"].map(|bytes| Some(bytes.to_vec()));
    assert_eq!(metadata(&some), expected);
}

/// The decoder's assembly is built in: a portable build always finds a CPU
/// without any level, and on x86-64 and aarch64 every CPU has at least SSE2 or
/// NEON.
#[cfg(all(
    any(target_arch = "x86_64", target_arch = "aarch64"),
    not(any(avif_turbo_portable, miri))
))]
#[test]
fn the_decoder_dispatches_to_assembly() {
    assert!(
        crate::av1::dec::uses_assembly(),
        "the decoder was built without its assembly"
    );
}

fn pixels16(picture: &Picture, alpha: AlphaOutput) -> Vec<u16> {
    let mut out = vec![7; picture.rgba_len()];
    picture.write_rgba16(&mut out, alpha).expect("conversion");
    out
}

/// A plane's samples, row by row, as `u16`.
fn plane_samples(plane: &CodedPlane<'_>) -> Vec<u16> {
    let mut out = Vec::new();
    for y in 0..plane.height() {
        for part in plane.row(y) {
            match part {
                Samples::U8(samples) => out.extend(samples.iter().map(|&s| u16::from(s))),
                Samples::U16(samples) => out.extend_from_slice(samples),
            }
        }
        assert_eq!(out.len(), (y + 1) * plane.width());
    }
    assert_eq!(plane.row(plane.height()).count(), 0);
    out
}

#[test]
fn an_8_bit_file_gives_each_sample_twice_in_16_bits() {
    let source = gradient(50, 40, |_, _| 255);
    let opaque = encode_rgba8(&source, 50, 40, &EncodeOptions::new(8, 85)).unwrap();
    let source = gradient(50, 40, |x, y| (x * 5 + y) as u8);
    let translucent = encode_rgba8(&source, 50, 40, &EncodeOptions::new(8, 85)).unwrap();
    for file in [opaque, translucent] {
        let picture = decode(&file, u64::MAX).unwrap();
        let wide: Vec<u16> = pixels(&picture, AlphaOutput::Straight)
            .iter()
            .map(|&v| u16::from(v) * 257)
            .collect();
        assert_eq!(pixels16(&picture, AlphaOutput::Straight), wide);
    }
}

/// Green, blue and red planes, so each 16-bit sample is one plane's sample
/// widened, in its place after the crop and the turn.
#[test]
fn planes_are_as_stored_and_pixels_as_shown() {
    let (width, height) = (24, 16);
    for (depth, widen) in [
        (10, (|v| v << 6 | v >> 4) as fn(u16) -> u16),
        (12, |v| v << 4 | v >> 8),
    ] {
        let still = Still {
            width,
            height,
            depth,
            layout: ChromaSampling::Cs444,
            range: PixelRange::Full,
            matrix: MatrixCoefficients::Identity,
        };
        let av1 = still.encode(|x, y| {
            colour_at(x, y, width, height).map(|v| (u16::from(v) << (depth - 8)) | (x as u16 % 4))
        });
        // 10x6 from the middle of 24x16, then a quarter turn anticlockwise.
        let clap = [10u32, 1, 6, 1, 0, 1, 0, 1].map(u32::to_be_bytes).concat();
        let item = Item::av1(1, &av1, 24, 16)
            .with(boxed(CLAP, &clap), true)
            .with(boxed(IROT, &[1]), true);
        let picture = decode(&TestFile::single(item).build(), u64::MAX).unwrap();
        assert_eq!((picture.width(), picture.height()), (6, 10));
        let crop = Transform::Crop {
            left: 7,
            top: 5,
            width: 10,
            height: 6,
        };
        assert_eq!(
            picture.transforms(),
            [crop, Transform::Rotate(Rotation::Quarter)]
        );
        assert!(picture.alpha_plane().unwrap().is_none());

        let planes = picture.color_planes().unwrap();
        assert_eq!((planes.width(), planes.height()), (24, 16));
        assert_eq!(usize::from(planes.bit_depth()), depth);
        assert_eq!(planes.layout(), Layout::I444);
        assert!(planes.is_full_range());
        assert!(planes.plane(Channel::Alpha).is_none());
        let [green, blue, red] = [Channel::Luma, Channel::Cb, Channel::Cr]
            .map(|channel| plane_samples(planes.plane(channel).unwrap()));
        let shown = pixels16(&picture, AlphaOutput::Straight);
        for (at, px) in shown.as_chunks::<4>().0.iter().enumerate() {
            let (x, y) = (at % 6, at / 6);
            // The top row is the right edge of the cropped part.
            let from = (5 + x) * 24 + 7 + 9 - y;
            let expected = [red[from], green[from], blue[from]].map(widen);
            assert_eq!(
                *px,
                [expected[0], expected[1], expected[2], 65_535],
                "{x},{y}"
            );
        }
    }
}

#[test]
fn the_planes_of_a_grid_come_in_pieces() {
    let levels = [20u16, 90, 160, 230];
    let mut items = vec![Item::new(1, GRID, &grid(2, 2, 101, 70)).with(ispe(101, 70), false)];
    items.extend((2..).zip(levels).map(|(id, level)| flat(id, level)));
    // An alpha picture of another depth and range than the colour.
    let alpha = Still {
        width: 101,
        height: 70,
        ..grey(10, PixelRange::Limited)
    }
    .encode(|x, _| [64 + x as u16 * 8; 3]);
    items.push(Item::av1(6, &alpha, 101, 70).with(alpha_type(), true));
    let references = Vec::new();
    let file = TestFile { items, references }
        .refer(DIMG, 1, &[2, 3, 4, 5])
        .refer(AUXL, 6, &[1])
        .refer(PREM, 1, &[6])
        .build();
    let picture = decode(&file, u64::MAX).unwrap();
    assert!(picture.is_alpha_premultiplied());
    let planes = picture.color_planes().unwrap();
    assert_eq!(planes.layout(), Layout::I420);
    let sizes: Vec<_> = planes
        .planes()
        .iter()
        .map(|p| (p.width(), p.height()))
        .collect();
    assert_eq!(sizes, [(101, 70), (51, 35), (51, 35)]);
    let luma = planes.plane(Channel::Luma).unwrap();
    let cb = planes.plane(Channel::Cb).unwrap();
    let pieces = |plane: &CodedPlane<'_>| plane.row(0).map(Samples::len).collect::<Vec<_>>();
    assert_eq!((pieces(luma), pieces(cb)), (vec![64, 37], vec![32, 19]));
    for (at, sample) in plane_samples(luma).into_iter().enumerate() {
        let level = levels[at / 101 / 64 * 2 + at % 101 / 64];
        assert!(sample.abs_diff(level) <= 2, "{at}: {sample}");
    }
    assert!(plane_samples(cb).iter().all(|s| s.abs_diff(128) <= 2));

    let alpha = picture.alpha_plane().unwrap().unwrap();
    assert_eq!((alpha.width(), alpha.height()), (101, 70));
    assert_eq!((alpha.bit_depth(), alpha.is_full_range()), (10, false));
    assert!(alpha.plane(Channel::Luma).is_none());
    let samples = plane_samples(alpha.plane(Channel::Alpha).unwrap());
    for (at, sample) in samples.into_iter().enumerate() {
        assert!(sample.abs_diff(64 + (at % 101) as u16 * 8) <= 8, "{at}");
    }
}

/// Tiles 65 pixels wide have 33 chroma samples each, which overlap.
#[test]
fn chroma_that_does_not_join_is_refused_as_planes_only() {
    let tile = |id| {
        let still = Still {
            width: 65,
            height: 64,
            depth: 8,
            layout: ChromaSampling::Cs420,
            range: PixelRange::Full,
            matrix: MatrixCoefficients::BT601,
        };
        Item::av1(id, &still.encode(|_, _| [90, 128, 128]), 65, 64)
    };
    let file = TestFile {
        items: vec![
            Item::new(1, GRID, &grid(1, 2, 130, 64)).with(ispe(130, 64), false),
            tile(2),
            tile(3),
        ],
        references: Vec::new(),
    }
    .refer(DIMG, 1, &[2, 3])
    .build();
    let picture = decode(&file, u64::MAX).unwrap();
    assert_eq!(
        picture.color_planes().err(),
        Some(Malformed::GridChroma.into())
    );
    assert_eq!(pixels(&picture, AlphaOutput::Straight).len(), 130 * 64 * 4);
}

#[test]
fn a_wrong_16_bit_buffer_is_refused() {
    let file = encode_rgba8(&[9; 16], 2, 2, &EncodeOptions::new(10, 50)).unwrap();
    let picture = decode(&file, 4).unwrap();
    assert_eq!(
        picture.write_rgba16(&mut [0; 15], AlphaOutput::Straight),
        Err(DecodeError::BufferLength {
            expected: 16,
            actual: 15
        })
    );
}
