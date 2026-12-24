//! The decoded planes against dav1d's, sample for sample.

use crate::av1::dec::{PixelLayout, PlanarImageComponent};
use crate::av1::enc::prelude::{ChromaSampling, MatrixCoefficients, PixelRange};
use dav1d_oracle::{Layout, Options};

use super::*;
use crate::{
    EncodeOptions,
    av1::SequenceHeader,
    container::{DIMG, GRID},
    encode_rgba8,
    plane::Samples,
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
            // The finest quantizer, then two that keep the loop filters busy.
            // Odd sizes cut the last chroma sample.
            for quantizer in [1, 60, 180] {
                let still = Still {
                    width: 75,
                    height: 67,
                    depth,
                    layout,
                    range,
                    matrix: MatrixCoefficients::BT601,
                };
                let av1 = still.encode_at(quantizer, |x, y| texture(x, y, depth));
                let case = format!("{depth}-bit {layout:?} {range:?} quantizer {quantizer}");
                let file = written(&av1, 75, 67, &case);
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

/// One test for each stream in `tests/streams`, so that each one that differs
/// is named. `tests/CREDITS.md` says which tool a stream is there for.
macro_rules! streams {
    ($($test:ident $name:literal,)*) => {
        const STREAMS: &[&str] = &[$($name),*];

        mod streams {
            use super::*;

            $(
                #[test]
                fn $test() {
                    decode_stream($name);
                }
            )*
        }
    };
}

streams! {
    lossless_400_10 "lossless-400-10",
    lossless_420_8 "lossless-420-8",
    lossless_422_8 "lossless-422-8",
    lossless_444_10 "lossless-444-10",
    lossless_400_12 "lossless-400-12",
    lossless_420_12 "lossless-420-12",
    lossless_422_12 "lossless-422-12",
    lossless_444_12 "lossless-444-12",
    lossless_400_8 "lossless-400-8",
    lossless_420_10 "lossless-420-10",
    lossless_422_10 "lossless-422-10",
    lossless_rgb_8 "lossless-rgb-8",
    lossless_page_444_8 "lossless-page-444-8",
    palette_400_8 "palette-400-8",
    palette_420_10 "palette-420-10",
    palette_444_8 "palette-444-8",
    palette_400_12 "palette-400-12",
    palette_420_12 "palette-420-12",
    palette_444_12 "palette-444-12",
    block_copy_400_10 "block-copy-400-10",
    block_copy_420_8 "block-copy-420-8",
    block_copy_422_10 "block-copy-422-10",
    block_copy_444_8 "block-copy-444-8",
    block_copy_400_12 "block-copy-400-12",
    block_copy_420_12 "block-copy-420-12",
    block_copy_422_12 "block-copy-422-12",
    block_copy_444_12 "block-copy-444-12",
    block_copy_400_8 "block-copy-400-8",
    block_copy_444_10 "block-copy-444-10",
    block_copy_odd_420_8 "block-copy-odd-420-8",
    block_copy_odd_420_10 "block-copy-odd-420-10",
    block_copy_odd_420_12 "block-copy-odd-420-12",
    block_copy_odd_422_8 "block-copy-odd-422-8",
    block_copy_odd_422_10 "block-copy-odd-422-10",
    block_copy_odd_422_12 "block-copy-odd-422-12",
    filter_intra_420_8 "filter-intra-420-8",
    filter_intra_444_10 "filter-intra-444-10",
    chroma_from_luma_420_8 "chroma-from-luma-420-8",
    chroma_from_luma_422_8 "chroma-from-luma-422-8",
    chroma_from_luma_444_10 "chroma-from-luma-444-10",
    chroma_from_luma_420_12 "chroma-from-luma-420-12",
    chroma_from_luma_422_12 "chroma-from-luma-422-12",
    chroma_from_luma_444_12 "chroma-from-luma-444-12",
    superres_420_8 "superres-420-8",
    superres_444_10 "superres-444-10",
    superres_400_8 "superres-400-8",
    superres_422_8 "superres-422-8",
    superres_444_8 "superres-444-8",
    superres_422_10 "superres-422-10",
    superres_400_12 "superres-400-12",
    superres_420_12 "superres-420-12",
    superres_422_12 "superres-422-12",
    superres_444_12 "superres-444-12",
    restoration_420_8 "restoration-420-8",
    restoration_420_10 "restoration-420-10",
    restoration_444_8 "restoration-444-8",
    restoration_400_12 "restoration-400-12",
    restoration_420_12 "restoration-420-12",
    restoration_422_12 "restoration-422-12",
    restoration_444_12 "restoration-444-12",
    restoration_400_10 "restoration-400-10",
    restoration_64_400_8 "restoration-64-400-8",
    restoration_64_422_8 "restoration-64-422-8",
    restoration_64_444_8 "restoration-64-444-8",
    restoration_64_422_10 "restoration-64-422-10",
    restoration_64_444_10 "restoration-64-444-10",
    restoration_64_400_12 "restoration-64-400-12",
    restoration_64_420_12 "restoration-64-420-12",
    restoration_64_422_12 "restoration-64-422-12",
    restoration_5x5_400_8 "restoration-5x5-400-8",
    restoration_5x5_422_8 "restoration-5x5-422-8",
    restoration_5x5_444_8 "restoration-5x5-444-8",
    restoration_3x3_422_12 "restoration-3x3-422-12",
    cdef_420_8 "cdef-420-8",
    cdef_422_10 "cdef-422-10",
    cdef_422_8 "cdef-422-8",
    cdef_400_10 "cdef-400-10",
    cdef_400_12 "cdef-400-12",
    grain_400_10 "grain-400-10",
    grain_420_8 "grain-420-8",
    grain_420_10 "grain-420-10",
    grain_422_8 "grain-422-8",
    grain_444_8 "grain-444-8",
    grain_400_12 "grain-400-12",
    grain_420_12 "grain-420-12",
    grain_422_12 "grain-422-12",
    grain_444_12 "grain-444-12",
    grain_422_10 "grain-422-10",
    grain_444_10 "grain-444-10",
    grain_from_luma_422_8 "grain-from-luma-422-8",
    grain_from_luma_444_8 "grain-from-luma-444-8",
    grain_from_luma_422_10 "grain-from-luma-422-10",
    grain_from_luma_444_10 "grain-from-luma-444-10",
    grain_from_luma_420_12 "grain-from-luma-420-12",
    grain_from_luma_422_12 "grain-from-luma-422-12",
    grain_from_luma_444_12 "grain-from-luma-444-12",
    delta_q_420_8 "delta-q-420-8",
    delta_q_444_10 "delta-q-444-10",
    segments_420_8 "segments-420-8",
    segments_444_10 "segments-444-10",
    matrices_420_8 "matrices-420-8",
    matrices_444_10 "matrices-444-10",
    matrices_422_8 "matrices-422-8",
    matrices_444_8 "matrices-444-8",
    matrices_422_10 "matrices-422-10",
    matrices_420_12 "matrices-420-12",
    matrices_422_12 "matrices-422-12",
    superblock_128_420_10 "superblock-128-420-10",
    superblock_128_444_8 "superblock-128-444-8",
    tiles_420_8 "tiles-420-8",
    tiles_444_10 "tiles-444-10",
    fixed_probabilities_420_8 "fixed-probabilities-420-8",
    full_header_420_10 "full-header-420-10",
}

fn streams_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/streams")
}

/// A still as the crate's own writer puts it in a file, with the colour
/// description of its sequence header.
fn written(av1: &[u8], width: u32, height: u32, case: &str) -> Vec<u8> {
    let header = SequenceHeader::find(av1).expect(case);
    let file = container::write(
        &container::Still {
            width,
            height,
            color: header,
            alpha: None,
            cicp: Some(header.cicp),
            icc: None,
            exif: None,
            xmp: None,
        },
        av1.to_vec(),
    )
    .expect(case);
    let read = container::read(&file).expect(case);
    let channels = if header.monochrome { 1 } else { 3 };
    let depths = vec![header.bit_depth; channels];
    assert_eq!(read.color.coded[0].depths, depths, "{case}");
    assert_eq!(read.cicp, Some(header.cicp), "{case}");
    file
}

/// Decodes a stream as an AVIF file against dav1d. Returns the pixels.
fn decode_stream(name: &str) -> Vec<u8> {
    let av1 = std::fs::read(streams_dir().join(name).with_extension("obu")).expect(name);
    let expected = dav1d_oracle::decode(&av1, &Options::default()).expect(name);
    let (width, height) = (expected.width() as u32, expected.height() as u32);
    let file = written(&av1, width, height, name);
    let picture = decode_like_dav1d(&file, name);
    let planes = picture.color_planes().expect(name);
    assert_eq!(planes.planes().len(), expected.layout().planes(), "{name}");
    for (index, plane) in planes.planes().iter().enumerate() {
        let wanted = expected.plane(index).expect(name);
        assert_eq!(
            (plane.width(), plane.height()),
            (wanted.width(), wanted.height()),
            "{name}"
        );
        for y in 0..plane.height() {
            let row: Vec<u8> = plane
                .row(y)
                .flat_map(|part| match part {
                    Samples::U8(samples) => samples.to_vec(),
                    Samples::U16(samples) => samples.iter().flat_map(|s| s.to_ne_bytes()).collect(),
                })
                .collect();
            assert!(
                wanted.row(y) == Some(&row[..]),
                "{name}: plane {index}, row {y}"
            );
        }
    }
    let mut pixels = vec![0; picture.rgba_len()];
    picture
        .write_rgba8(&mut pixels, AlphaOutput::Straight)
        .expect(name);
    pixels
}

/// The stills that `tests/rows.rs` decodes on several threads.
#[test]
fn stills_of_all_sizes_decode_to_the_samples_dav1d_gives() {
    let file = streams_dir().with_file_name("sizes.obus");
    let file = std::fs::read(file).unwrap();
    let mut rest = &file[..];
    let mut count = 0;
    while let Some((len, more)) = rest.split_first_chunk() {
        let (av1, more) = more.split_at(u32::from_le_bytes(*len) as usize);
        let case = format!("still {count}");
        let expected = dav1d_oracle::decode(av1, &Options::default()).expect(&case);
        let (width, height) = (expected.width() as u32, expected.height() as u32);
        decode_like_dav1d(&written(av1, width, height, &case), &case);
        count += 1;
        rest = more;
    }
    assert_eq!(count, 256);
}

#[test]
fn every_stream_has_a_test() {
    let mut found: Vec<String> = std::fs::read_dir(streams_dir())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    let mut expected: Vec<String> = STREAMS.iter().map(|name| format!("{name}.obu")).collect();
    found.sort();
    expected.sort();
    assert_eq!(found, expected);
}

#[test]
fn a_lossless_rgb_stream_decodes_to_its_source() {
    // The picture `tools/aom-oracle/tests/streams.rs` encodes, as green, blue
    // and red.
    let source: Vec<u8> = (0..61 * 43u32)
        .flat_map(|at| {
            let (x, y) = (at % 61, at / 61);
            [(x * y / 3) as u8, (x * 5 + y) as u8, (x + y * 7) as u8, 255]
        })
        .collect();
    assert!(decode_stream("lossless-rgb-8") == source);
}
