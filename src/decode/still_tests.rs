//! What is converted while it is decoded, against the picture that is decoded
//! first and converted after.

use crate::av1::enc::prelude::{ChromaSampling, MatrixCoefficients, PixelRange};

use super::*;
use crate::{
    Channel, EncodeOptions, Layout, Samples,
    container::{AUXL, CLAP, DIMG, GRID, IMIR, IROT, PREM},
    encode_rgba8,
    testing::{Item, Still as Coded, TestFile, alpha_type, boxed, grid, ispe, share_data},
};

/// The caller's own reason to stop.
#[derive(Debug, PartialEq)]
struct Stop(u32);

impl From<DecodeError> for Stop {
    fn from(error: DecodeError) -> Self {
        panic!("the decoder failed first: {error}")
    }
}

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
    let (actual, expected) = (rows_joined(&still, case), planes_joined(&picture));
    assert!(actual == expected, "{case}: other planes");
    for alpha in [AlphaOutput::Straight, AlphaOutput::Premultiplied] {
        // Different before, so a pixel that neither writes shows.
        let (mut actual, mut expected) = (vec![1; still.rgba_len()], vec![2; still.rgba_len()]);
        still.write_rgba8(&mut actual, alpha).expect(case);
        picture.write_rgba8(&mut expected, alpha).expect(case);
        assert!(actual == expected, "{case}, {alpha:?}");
        for threads in [1, 4] {
            let still = read(file, u64::MAX).expect(case).with_threads(threads);
            let expected = still.to_rgba8(alpha).expect(case);
            let actual = pixels_joined(&still, alpha, case);
            assert!(actual == expected, "{case}, {alpha:?}, rows, {threads}");
        }
        let (mut actual, mut expected) = (vec![1; still.rgba_len()], vec![2; still.rgba_len()]);
        still.write_rgba16(&mut actual, alpha).expect(case);
        picture.write_rgba16(&mut expected, alpha).expect(case);
        assert!(actual == expected, "{case}, {alpha:?}, 16 bits");
    }
}

/// The pixels that [`Still::decode_pixel_rows`] hands out, put together.
fn pixels_joined(still: &Still<'_>, alpha: AlphaOutput, case: &str) -> Vec<u8> {
    let mut joined = Vec::new();
    let mut next = 0;
    let result = still.decode_pixel_rows(alpha, |rows| {
        let size = (rows.width(), rows.height());
        assert_eq!(size, (still.width(), still.height()), "{case}");
        assert_eq!(rows.rows().start, next, "{case}");
        assert!(!rows.rows().is_empty(), "{case}");
        next = rows.rows().end;
        assert_eq!(rows.stride(), still.width() as usize * 4, "{case}");
        let len = rows.rows().len() * rows.stride();
        assert_eq!(rows.pixels().len(), len, "{case}");
        for (y, row) in rows.rows().zip(rows.pixels().chunks(rows.stride())) {
            assert_eq!(rows.row(y), Some(row), "{case}");
        }
        assert_eq!(rows.row(next), None, "{case}");
        let above = rows.rows().start.checked_sub(1);
        assert_eq!(above.and_then(|y| rows.row(y)), None, "{case}");
        joined.extend_from_slice(rows.pixels());
        Ok::<_, DecodeError>(())
    });
    assert_eq!(result, Ok(()), "{case}");
    assert_eq!(next, still.height(), "{case}");
    joined
}

/// The samples of a row, as wide as the widest there are.
fn widened(samples: Samples<'_>) -> Vec<u16> {
    match samples {
        Samples::U8(samples) => samples.iter().map(|&sample| sample.into()).collect(),
        Samples::U16(samples) => samples.to_vec(),
    }
}

/// The planes that [`Still::decode_rows`] hands out, put together. The first
/// says whether they are of the alpha.
type Joined = Vec<(bool, Channel, Vec<u16>)>;

fn rows_joined(still: &Still<'_>, case: &str) -> Result<Joined, DecodeError> {
    let mut joined = Joined::new();
    let mut next = 0;
    still.decode_rows(|rows| {
        let kind = rows.is_alpha();
        if !joined.iter().any(|&(alpha, ..)| alpha == kind) {
            assert_eq!(rows.rows().start, 0, "{case}");
            assert!(!kind || next == rows.height(), "{case}: alpha too early");
            joined.extend(rows.planes().iter().map(|p| (kind, p.channel(), vec![])));
            next = 0;
        }
        assert_eq!(rows.rows().start, next, "{case}");
        assert!(!rows.rows().is_empty(), "{case}");
        next = rows.rows().end;
        // No row of chroma is shared with the next ones.
        let whole = next.is_multiple_of(2) || next == rows.height();
        assert!(whole || rows.layout() != Layout::I420, "{case}");
        for plane in rows.planes() {
            let size = rows
                .layout()
                .plane_size(plane.channel(), rows.width(), rows.height());
            let (width, height) = size.expect(case);
            assert_eq!(plane.width(), width as usize, "{case}");
            assert!(plane.rows().end <= height as usize, "{case}");
            let samples = &mut joined
                .iter_mut()
                .find(|(alpha, channel, _)| (*alpha, *channel) == (kind, plane.channel()))
                .expect(case)
                .2;
            assert_eq!(samples.len(), plane.rows().start * plane.width(), "{case}");
            let eight = matches!(plane.samples(), Samples::U8(_));
            assert_eq!(eight, rows.bit_depth() == 8, "{case}");
            for (at, y) in plane.rows().enumerate() {
                let row = widened(plane.row(y).expect(case));
                let start = at * plane.stride();
                let direct = plane.samples().get(start..start + plane.width());
                assert_eq!(widened(direct.expect(case)), row, "{case}");
                samples.extend(row);
            }
            assert_eq!(plane.row(plane.rows().end), None, "{case}");
        }
        Ok::<_, DecodeError>(())
    })?;
    Ok(joined)
}

fn planes_joined(picture: &Picture) -> Result<Joined, DecodeError> {
    let mut joined = Joined::new();
    let color = (false, Some(picture.color_planes()?));
    for (kind, planes) in [color, (true, picture.alpha_plane()?)] {
        for plane in planes.iter().flat_map(|planes| planes.planes()) {
            let rows = (0..plane.height()).flat_map(|y| plane.row(y));
            joined.push((kind, plane.channel(), rows.flat_map(widened).collect()));
        }
    }
    Ok(joined)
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

/// The stills of a grid are converted at the same time, each to its places.
#[test]
fn grids_are_the_same_on_threads() {
    let tile = |id, depth, layout| Item::av1(id, &coded(64, 128, depth, layout), 64, 128);
    for (name, properties) in views([3, 2, 2, 1]) {
        let mut color = Item::new(1, GRID, &grid(2, 3, 150, 200)).with(ispe(150, 200), false);
        for property in properties {
            color = color.with(property, true);
        }
        let mut items = vec![color];
        items.extend((2..6).map(|id| tile(id, 8, ChromaSampling::Cs420)));
        let alpha = Item::new(6, GRID, &grid(2, 3, 150, 200))
            .with(ispe(150, 200), false)
            .with(alpha_type(), true);
        items.push(alpha);
        items.extend((7..10).map(|id| tile(id, 10, ChromaSampling::Cs400)));
        let file = TestFile {
            items,
            references: Vec::new(),
        }
        .refer(DIMG, 1, &[3, 2, 5, 2, 4, 3])
        .refer(DIMG, 6, &[7, 8, 9, 9, 8, 7])
        .refer(AUXL, 6, &[1])
        .build();
        let picture = decode(&file, u64::MAX).unwrap();
        for alpha in [AlphaOutput::Straight, AlphaOutput::Premultiplied] {
            let mut expected = vec![2; picture.rgba_len()];
            picture.write_rgba8(&mut expected, alpha).unwrap();
            for threads in [1, 2, 3, 4, 8] {
                let still = read(&file, u64::MAX).unwrap().with_threads(threads);
                let mut actual = vec![1; still.rgba_len()];
                still.write_rgba8(&mut actual, alpha).unwrap();
                assert!(actual == expected, "{name}, {alpha:?}, {threads} threads");
                let actual = pixels_joined(&still, alpha, name);
                assert!(
                    actual == expected,
                    "{name}, {alpha:?}, {threads} threads, rows"
                );
            }
        }
    }
}

/// Of several stills that are wrong the first one counts.
#[test]
fn the_same_grids_are_refused_on_threads() {
    let good = coded(64, 128, 8, ChromaSampling::Cs420);
    let small = coded(64, 64, 8, ChromaSampling::Cs420);
    let short = &good[..good.len() / 2];
    let cases: [([&[u8]; 4], DecodeError); 3] = [
        ([&good, short, &small, &good], Av1Error::Bitstream.into()),
        ([&good, &small, short, &good], Malformed::ImageSize.into()),
        ([&good, &good, &good, short], Av1Error::Bitstream.into()),
    ];
    for (at, (stills, expected)) in cases.into_iter().enumerate() {
        let mut items = vec![Item::new(1, GRID, &grid(2, 2, 128, 256)).with(ispe(128, 256), false)];
        items.extend(
            (2..)
                .zip(stills)
                .map(|(id, av1)| Item::av1(id, av1, 64, 128)),
        );
        let file = TestFile {
            items,
            references: Vec::new(),
        }
        .refer(DIMG, 1, &[2, 3, 4, 5])
        .build();
        for threads in [1, 2, 3, 4, 8] {
            let still = read(&file, u64::MAX).unwrap().with_threads(threads);
            for _ in 0..5 {
                let mut out = vec![0; still.rgba_len()];
                let result = still.write_rgba8(&mut out, AlphaOutput::Straight);
                assert_eq!(result, Err(expected), "case {at}, {threads} threads");
            }
        }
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
            Ok(still) => still.write_rgba8(&mut vec![0; still.rgba_len()], AlphaOutput::Straight),
            Err(error) => Err(error),
        };
        assert_eq!(actual, Err(expected));
        let actual = read(file, max_pixels).and_then(|still| still.decode_rows(|_| Ok(())));
        assert_eq!(actual, Err(expected));
        let actual = read(file, max_pixels)
            .and_then(|still| still.decode_pixel_rows(AlphaOutput::Straight, |_| Ok(())));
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

/// A grid of `rows` by `columns` tiles of 64x`height` with its picture cut
/// from it.
fn tiled(rows: u8, columns: u8, height: usize, layout: ChromaSampling, cut: (u16, u16)) -> Vec<u8> {
    let tile = |id, depth| {
        let av1 = coded(64, height, depth, layout);
        Item::av1(id, &av1, 64, height as u32)
    };
    let cells = usize::from(rows) * usize::from(columns);
    // Two stills in turn.
    let shown: Vec<u32> = (0..cells).map(|at| 2 + u32::from(at % 3 == 1)).collect();
    TestFile {
        items: vec![
            Item::new(1, GRID, &grid(rows, columns, cut.0, cut.1))
                .with(ispe(cut.0.into(), cut.1.into()), false),
            tile(2, 10),
            tile(3, 10),
        ],
        references: Vec::new(),
    }
    .refer(DIMG, 1, &shown)
    .build()
}

#[test]
fn rows_of_a_grid_join_like_its_planes() {
    use ChromaSampling::*;
    for layout in [Cs420, Cs444] {
        same_as_the_picture(&tiled(3, 1, 130, layout, (61, 301)), "one column");
        same_as_the_picture(&tiled(1, 3, 130, layout, (171, 129)), "one row");
        same_as_the_picture(&tiled(2, 3, 130, layout, (171, 221)), "both");
    }
    // An odd height only joins without another tile below, or whole chroma.
    same_as_the_picture(&tiled(1, 2, 75, Cs420, (120, 75)), "odd, one row");
    same_as_the_picture(&tiled(2, 2, 75, Cs422, (120, 149)), "odd, 4:2:2");
    for columns in [1, 2] {
        let file = tiled(2, columns, 75, Cs420, (u16::from(columns) * 60, 149));
        same_as_the_picture(&file, "chroma that does not join");
        let result = read(&file, u64::MAX)
            .unwrap()
            .decode_rows(|_| Ok::<_, DecodeError>(()));
        assert_eq!(result, Err(Malformed::GridChroma.into()));
    }
}

/// A last superblock row that is whole has no rows below it that were kept.
#[test]
fn whole_superblock_rows_are_the_same_on_threads() {
    for layout in [ChromaSampling::Cs420, ChromaSampling::Cs444] {
        for (depth, height) in [(8, 128), (8, 192), (10, 250), (10, 300), (10, 320)] {
            let av1 = coded(200, height, depth, layout);
            let file = TestFile::single(Item::av1(1, &av1, 200, height as u32)).build();
            let expected = planes_joined(&decode(&file, u64::MAX).unwrap());
            for threads in [1, 2, 4] {
                let case = format!("{layout:?}, {depth} bits, {height} rows, {threads} threads");
                let still = read(&file, u64::MAX).unwrap().with_threads(threads);
                assert!(rows_joined(&still, &case) == expected, "{case}");
            }
        }
    }
}

/// Tiles that are tall enough are decoded in turns, on one thread or several.
#[test]
fn tiles_in_turns_give_the_same_rows() {
    const HEIGHT: usize = 700;
    for layout in [ChromaSampling::Cs420, ChromaSampling::Cs444] {
        let tile = |id: u32| {
            let coded = Coded {
                width: 64,
                height: HEIGHT,
                depth: 10,
                layout,
                range: PixelRange::Full,
                matrix: MatrixCoefficients::BT601,
            };
            let shift = 40 * id as usize;
            // Some of them take longer than others.
            let scale = 1 + id as usize % 2 * 7;
            let av1 = coded.encode_at(90, |x, y| busy((x + shift) * scale % 200, y / scale, 10));
            Item::av1(id, &av1, 64, HEIGHT as u32)
        };
        // The second row has one still in it, and the first one twice.
        let shown = [2, 3, 2, 4, 5, 6, 3, 3, 3, 3, 3, 3];
        let file = TestFile {
            items: vec![
                Item::new(1, GRID, &grid(2, 6, 371, 1111)).with(ispe(371, 1111), false),
                tile(2),
                tile(3),
                tile(4),
                tile(5),
                tile(6),
            ],
            references: Vec::new(),
        }
        .refer(DIMG, 1, &shown)
        .build();
        let picture = decode(&file, u64::MAX).unwrap();
        let expected = planes_joined(&picture);
        for threads in [1, 2, 3, 4, 8] {
            let still = read(&file, u64::MAX).unwrap().with_threads(threads);
            for round in 0..5 {
                let case = format!("{layout:?}, {threads} threads, round {round}");
                assert!(rows_joined(&still, &case) == expected, "{case}");
            }
            for last in [1, 3, 11, 12, 18] {
                let mut calls = 0;
                let result = still.decode_rows(|_| {
                    calls += 1;
                    if calls == last { Err(Stop(9)) } else { Ok(()) }
                });
                assert_eq!(result, Err(Stop(9)));
                assert_eq!(calls, last);
            }
        }
    }
}

/// The caller's reason comes back, and it is not asked again.
#[test]
fn the_caller_can_stop_at_any_rows() {
    let rgba: Vec<u8> = (0..100 * 200 * 4).map(|at| (at / 7 % 251) as u8).collect();
    let single = encode_rgba8(&rgba, 100, 200, &EncodeOptions::new(9, 60)).unwrap();
    let side_by_side = tiled(2, 2, 130, ChromaSampling::Cs420, (120, 201));
    for file in [single, side_by_side] {
        let still = read(&file, u64::MAX).unwrap();
        let mut count = 0;
        still
            .decode_rows(|_| {
                count += 1;
                Ok::<_, DecodeError>(())
            })
            .unwrap();
        assert!(count > 3, "{count}");
        for last in 1..=count {
            let mut calls = 0;
            let result = still.decode_rows(|_| {
                calls += 1;
                if calls == last {
                    Err(Stop(40 + last))
                } else {
                    Ok(())
                }
            });
            assert_eq!(result, Err(Stop(40 + last)));
            assert_eq!(calls, last);
        }
    }
}

/// The same with rows of pixels, whether they come while the picture is
/// decoded or after.
#[test]
fn the_caller_can_stop_at_any_rows_of_pixels() {
    let color = coded(75, 151, 8, ChromaSampling::Cs420);
    let alpha = coded(75, 151, 10, ChromaSampling::Cs400);
    let single = |properties: &[Vec<u8>], translucent| {
        let mut item = Item::av1(1, &color, 75, 151);
        for property in properties {
            item = item.with(property.clone(), true);
        }
        let mut file = TestFile::single(item);
        if translucent {
            let alpha = Item::av1(2, &alpha, 75, 151).with(alpha_type(), true);
            file.items.push(alpha);
            file = file.refer(AUXL, 2, &[1]);
        }
        file.build()
    };
    let files = [
        single(&[], false),
        single(&[], true),
        single(&[boxed(IMIR, &[1])], true),
        single(&[boxed(IROT, &[1])], false),
        tiled(2, 2, 130, ChromaSampling::Cs420, (120, 201)),
    ];
    for (at, file) in files.iter().enumerate() {
        for threads in [1, 4] {
            let still = read(file, u64::MAX).unwrap().with_threads(threads);
            let mut count = 0;
            let result = still.decode_pixel_rows(AlphaOutput::Straight, |_| {
                count += 1;
                Ok::<_, DecodeError>(())
            });
            assert_eq!(result, Ok(()));
            assert!(count > 3, "file {at}: {count}");
            for last in 1..=count {
                let mut calls = 0;
                let result = still.decode_pixel_rows(AlphaOutput::Straight, |_| {
                    calls += 1;
                    if calls == last {
                        Err(Stop(40 + last))
                    } else {
                        Ok(())
                    }
                });
                assert_eq!(result, Err(Stop(40 + last)), "file {at}");
                assert_eq!(calls, last, "file {at}");
            }
        }
    }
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
        let result = still.write_rgba8(&mut vec![0; actual], AlphaOutput::Straight);
        assert_eq!(result, Err(error));
    }
}

/// Streams that libaom wrote, with the coding tools it uses on stills.
#[cfg(repository)]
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

/// Any number of threads gives the pixels that one does, and stops when asked.
#[cfg(repository)]
#[test]
fn threads_do_not_change_the_pixels() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/streams");
    let mut files = vec![(
        "grid".into(),
        tiled(2, 2, 130, ChromaSampling::Cs420, (120, 201)),
    )];
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let av1 = std::fs::read(&path).unwrap();
        let header = SequenceHeader::find(&av1).unwrap();
        let item = Item::av1(1, &av1, header.width, header.height);
        let file = TestFile::single(item).build();
        files.push((path.display().to_string(), file));
    }
    for (name, file) in files {
        let still = read(&file, u64::MAX).unwrap();
        let mut expected = vec![0; still.rgba_len()];
        still
            .write_rgba8(&mut expected, AlphaOutput::Straight)
            .unwrap();
        let rows = rows_joined(&still, &name).unwrap();
        let mut still = still;
        for threads in [0, 2, 3, u16::MAX] {
            still = still.with_threads(threads);
            let mut actual = vec![1; still.rgba_len()];
            still
                .write_rgba8(&mut actual, AlphaOutput::Straight)
                .unwrap();
            assert!(actual == expected, "{name}, {threads} threads");
            let joined = rows_joined(&still, &name).unwrap();
            assert!(joined == rows, "{name}, {threads} threads: other planes");
            let stopped = still.decode_rows(|_| Err(Stop(threads.into())));
            assert_eq!(stopped, Err(Stop(threads.into())));
        }
    }
}

/// Items with the same data are decoded once, and look like one item that is
/// in as many cells.
#[test]
fn a_grid_of_items_that_share_data_is_the_same() {
    let av1 = coded(64, 128, 8, ChromaSampling::Cs420);
    let build = |others: &[u8], cells: &[u32]| {
        let mut items = vec![Item::new(1, GRID, &grid(2, 2, 128, 256)).with(ispe(128, 256), false)];
        items.push(Item::av1(2, &av1, 64, 128));
        items.extend((3..6).map(|id| Item::av1(id, others, 64, 128)));
        TestFile {
            items,
            references: Vec::new(),
        }
        .refer(DIMG, 1, cells)
        .build()
    };
    let mut shared = build(b"x", &[2, 3, 4, 5]);
    for item in 3..6 {
        share_data(&mut shared, item, 2, 0);
    }
    assert_eq!(read(&shared, u64::MAX).unwrap().file.color.coded.len(), 1);
    same_as_the_picture(&shared, "shared data");
    let pixels = |file: &[u8]| decode(file, u64::MAX)?.to_rgba8(AlphaOutput::Straight);
    let expected = pixels(&build(b"x", &[2; 4])).unwrap();
    assert!(pixels(&shared).unwrap() == expected);
    assert!(pixels(&build(&av1, &[2, 3, 4, 5])).unwrap() == expected);
}

/// `av1` behind `len` bytes of padding, in two extents.
fn fragmented(id: u32, len: u32, av1: &[u8], (width, height): (u32, u32)) -> Item {
    let mut size = [0x80; 4];
    for (at, byte) in size.iter_mut().enumerate() {
        *byte = (len >> (7 * at)) as u8 & 0x7F | if at < 3 { 0x80 } else { 0 };
    }
    let mut data = [&[15 << 3 | 2][..], &size, &vec![0; len as usize], av1].concat();
    // The sequence header is cut too.
    let rest = data.split_off(data.len() - av1.len() + 5);
    Item {
        extents: vec![data, rest],
        ..Item::av1(id, &[], width, height)
    }
}

#[test]
fn data_in_pieces_is_held_to_the_limit_before_it_is_copied() {
    let av1 = coded(75, 151, 8, ChromaSampling::Cs420);
    let plain = TestFile::single(Item::av1(1, &av1, 75, 151)).build();
    let len = 8 << 20;
    let file = TestFile::single(fragmented(1, len, &av1, (75, 151))).build();
    let copy = u64::from(len) + 5 + av1.len() as u64;
    let limits = |most| DecodeLimits::default().with_max_memory(most);
    let refused = |most| DecodeError::TooMuchMemory {
        estimate: copy,
        limits: limits(most),
    };
    // The copy alone is too much, and nothing else was worked out.
    for most in [0, 1 << 20, copy - 1] {
        assert_eq!(read(&file, limits(most)).err(), Some(refused(most)));
    }
    let pixels = |file: &[u8], limits| read(file, limits)?.to_rgba8(AlphaOutput::Straight);
    let expected = pixels(&plain, limits(u64::MAX)).unwrap();
    assert!(pixels(&file, limits(u64::MAX)).unwrap() == expected);
    assert!(pixels(&file, limits(copy + (4 << 20))).unwrap() == expected);
}

/// Whether the stills of a row take turns is settled without their data.
#[test]
fn turns_are_taken_when_they_pay_and_copies_are_small() {
    let still = |height: u32| {
        let file = TestFile::single(Item::av1(1, b"no AV1", 512, height)).build();
        let format = Format::color(&header(), true);
        move |copied| {
            let file = crate::container::read(&file).unwrap();
            bands::may_take_turns(&file.color.coded[0], format, 8, copied).unwrap()
        }
    };
    let tall = still(1024);
    assert!(tall(0));
    assert!(tall(bands::MOST_COPIED));
    assert!(!tall(bands::MOST_COPIED + 1));
    assert!(!tall(usize::MAX));
    assert!(!still(64)(0));
}

fn header() -> SequenceHeader {
    SequenceHeader::find(&coded(16, 16, 8, ChromaSampling::Cs420)).unwrap()
}

/// Rows of stills in pieces, of which some take turns and some do not.
#[test]
fn grids_of_stills_in_pieces_are_the_same() {
    for (height, padding) in [(700, 9), (700, 9 << 20), (64, 9)] {
        let av1 = coded(64, height, 10, ChromaSampling::Cs444);
        let size = (64, height as u32);
        let tiles = [
            fragmented(2, padding, &av1, size),
            fragmented(3, padding, &av1, size),
        ];
        let whole = [2, 3].map(|id| Item::av1(id, &av1, size.0, size.1));
        let build = |tiles: [Item; 2]| {
            let picture = (120, size.1 as u16);
            let first = Item::new(1, GRID, &grid(1, 2, picture.0, picture.1))
                .with(ispe(picture.0.into(), picture.1.into()), false);
            let mut items = vec![first];
            items.extend(tiles);
            TestFile {
                items,
                references: Vec::new(),
            }
            .refer(DIMG, 1, &[2, 3])
            .build()
        };
        let (file, whole) = (build(tiles), build(whole));
        let case = format!("{height} rows, {padding} bytes of padding");
        let expected = rows_joined(&read(&whole, u64::MAX).unwrap(), &case).unwrap();
        for threads in [1, 4] {
            let still = read(&file, u64::MAX).unwrap().with_threads(threads);
            assert!(rows_joined(&still, &case).unwrap() == expected, "{case}");
        }
    }
}
