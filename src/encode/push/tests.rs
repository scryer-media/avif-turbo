//! Pictures whose rows are pushed give the files of whole ones.

use super::*;
use crate::{AlphaOutput, DecodeLimits, encode_rgba8, encode_rgba8_rows, read};

#[derive(Clone, Copy, Debug)]
enum Alpha {
    Opaque,
    /// Partly transparent beside fully transparent, from this row on.
    From(u32),
    /// Partly transparent only, which leaves the colour as it is.
    Veil(u32),
    /// One pixel of the last row.
    Last,
}

fn card(width: u32, height: u32, alpha: Alpha) -> Vec<u8> {
    let mut state = 91_u32;
    let mut out = Vec::new();
    for y in 0..height {
        for x in 0..width {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = state >> 24;
            let a = match alpha {
                Alpha::From(row) if y >= row => match (x / 5 + y / 7) % 4 {
                    0 => 0,
                    1 => noise,
                    _ => 255,
                },
                Alpha::Veil(row) if y >= row => 100 + noise % 100,
                Alpha::Last if (x, y) == (width - 1, height - 1) => 0,
                _ => 255,
            };
            out.extend([x / 2 + noise / 9, y + noise / 7, x ^ y, a].map(|v| v as u8));
        }
    }
    out
}

fn push(
    mut encoder: RowEncoder<'_>,
    pixels: &[u8],
    row: usize,
    chunk: usize,
) -> Result<Vec<u8>, EncodeError> {
    for rows in pixels.chunks(row * chunk) {
        encoder.push_rows(rows)?;
    }
    encoder.finish()
}

/// Pushes `rgba` in chunks of each number of rows, and holds the files to
/// that of the whole picture. An opaque picture is also pushed without alpha.
fn check(
    rgba: &[u8],
    (width, height): (u32, u32),
    options: &EncodeOptions<'_>,
    chunks: &[usize],
    case: &str,
) {
    let case = format!("{width}x{height}, {case}, {options:?}");
    let whole = encode_rgba8(rgba, width, height, options).expect(&case);
    let row = width as usize;
    let pulled = encode_rgba8_rows(width, height, options, |rows, out| {
        out.copy_from_slice(&rgba[rows.start as usize * row * 4..rows.end as usize * row * 4]);
        Ok::<_, EncodeError>(())
    });
    assert!(pulled.expect(&case) == whole, "{case}, pulled");
    for &chunk in chunks {
        let encoder = RowEncoder::rgba8(width, height, options).expect(&case);
        let pushed = push(encoder, rgba, row * 4, chunk).expect(&case);
        assert!(pushed == whole, "{case}, by {chunk}");
    }
    if is_opaque(rgba) {
        let rgb: Vec<u8> = (rgba.as_chunks::<4>().0.iter())
            .flat_map(|&[r, g, b, _]| [r, g, b])
            .collect();
        for &chunk in chunks {
            let encoder = RowEncoder::rgb8(width, height, options).expect(&case);
            let pushed = push(encoder, &rgb, row * 3, chunk).expect(&case);
            assert!(pushed == whole, "{case}, by {chunk} without alpha");
        }
    }
}

#[test]
fn pushed_rows_give_the_file_of_the_whole_picture() {
    let sizes = [(1, 1), (1, 65), (67, 1), (5, 3), (63, 64), (75, 129)];
    let shapes = [
        Alpha::Opaque,
        Alpha::From(0),
        Alpha::From(1),
        Alpha::From(2),
        Alpha::From(63),
        Alpha::Veil(0),
        Alpha::Veil(64),
        Alpha::Last,
    ];
    for (width, height) in sizes {
        for (index, alpha) in shapes.into_iter().enumerate() {
            let rgba = card(width, height, alpha);
            for speed in 1..=10 {
                // Every speed on the opaque picture and on two others.
                if ![0, 1, 7].contains(&index) && speed != 10 {
                    continue;
                }
                let options = EncodeOptions::new(speed, 80);
                let chunks = [1, 7, height as usize];
                check(
                    &rgba,
                    (width, height),
                    &options,
                    &chunks,
                    &format!("{alpha:?}"),
                );
            }
        }
    }
}

/// Artwork as it is resized and encoded, on one thread and on several.
#[test]
fn pushed_artwork_gives_the_file_of_the_whole_picture() {
    let settings = [
        ((250, 375), 4, 85),
        ((70, 105), 4, 85),
        ((1280, 720), 7, 80),
        ((1000, 1500), 6, 85),
    ];
    for ((width, height), speed, quality) in settings {
        for alpha in [Alpha::Opaque, Alpha::From(height / 3)] {
            let rgba = card(width, height, alpha);
            for threads in [1, 3] {
                let options = EncodeOptions::new(speed, quality).with_threads(threads);
                let chunks: &[usize] = match threads {
                    1 => &[1, 13, height as usize],
                    _ => &[16],
                };
                check(
                    &rgba,
                    (width, height),
                    &options,
                    chunks,
                    &format!("{alpha:?}"),
                );
            }
        }
    }
}

/// The first row that is not opaque may be anywhere around the edge of a row of
/// tiles. In some of these pictures the quantizer shows whether the opaque rows
/// above are counted once.
#[test]
fn alpha_may_start_at_the_edge_of_a_row_of_tiles() {
    let options = EncodeOptions::new(10, 70);
    for ((width, height), edge) in [((701, 1003), 512), ((400, 641), 384)] {
        let around = (edge - 3..=edge + 1).map(Alpha::From);
        let others = [Alpha::Opaque, Alpha::Veil(edge), Alpha::Last];
        for alpha in around.chain(others) {
            let rgba = card(width, height, alpha);
            for threads in [1, 3] {
                let options = options.with_threads(threads);
                let case = format!("{alpha:?}");
                check(&rgba, (width, height), &options, &[37], &case);
            }
        }
    }
}

#[test]
fn an_encoder_may_move_to_another_thread() {
    if !crate::HAS_THREADS {
        return;
    }
    let (width, height) = (400, 641);
    let rgba = card(width, height, Alpha::From(300));
    let options = EncodeOptions::new(10, 70).with_threads(2);
    let whole = encode_rgba8(&rgba, width, height, &options).unwrap();
    let mut encoder = RowEncoder::rgba8(width, height, &options).unwrap();
    let (above, below) = rgba.split_at(width as usize * 4 * 200);
    encoder.push_rows(above).unwrap();
    std::thread::scope(|scope| {
        let work = scope.spawn(|| {
            encoder.push_rows(below).unwrap();
            encoder.finish().unwrap()
        });
        assert!(work.join().unwrap() == whole);
    });
}

#[test]
fn metadata_goes_into_the_file() {
    let rgba = card(20, 30, Alpha::From(4));
    let icc = [7; 200];
    let options = EncodeOptions::new(9, 80)
        .with_icc_profile(&icc)
        .with_exif(b"II*\0\x08\0\0\0\0\0\0\0\0\0")
        .with_xmp(b"<x:xmpmeta/>");
    check(&rgba, (20, 30), &options, &[4], "metadata");
    let encoder = RowEncoder::rgba8(20, 30, &options).unwrap();
    let file = push(encoder, &rgba, 80, 30).unwrap();
    let still = read(&file, DecodeLimits::default()).unwrap();
    assert_eq!(still.icc_profile(), Some(&icc[..]));
    assert!(still.exif().is_some());
    assert_eq!(still.xmp(), Some(&b"<x:xmpmeta/>"[..]));
    assert_eq!(still.to_rgba8(AlphaOutput::Straight).unwrap().len(), 2400);
}

#[test]
fn a_wrong_number_of_bytes_is_refused() {
    let options = EncodeOptions::new(10, 80);
    let length = |expected, actual| Err::<(), _>(EncodeError::RowLength { expected, actual });
    let count = |actual| EncodeError::RowCount {
        expected: 8,
        actual,
    };
    for pixel in [3, 4] {
        let start = || match pixel {
            3 => RowEncoder::rgb8(10, 8, &options).unwrap(),
            _ => RowEncoder::rgba8(10, 8, &options).unwrap(),
        };
        let row = pixel * 10;
        let pixels: Vec<u8> = vec![255; row * 9];
        assert_eq!(start().finish(), Err(count(0)));

        let mut encoder = start();
        encoder.push_rows(&[]).unwrap();
        let refused = encoder.push_rows(&pixels[..row - 1]);
        assert_eq!(refused, length(row, row - 1));
        let refused = encoder.push_rows(&pixels[..row * 2 + 1]);
        assert_eq!(refused, length(row, row * 2 + 1));
        // A length that is wrong both ways is named by its rows not being whole.
        assert_eq!(
            encoder.push_rows(&pixels[..row * 9 - 1]),
            length(row, row * 9 - 1)
        );
        encoder.push_rows(&pixels[..row * 3]).unwrap();
        let refused = encoder.push_rows(&pixels[..row * 6]);
        assert_eq!(refused, Err(count(9)));
        // What was refused left the encoder as it was.
        encoder.push_rows(&pixels[..row * 5]).unwrap();
        let refused = encoder.push_rows(&pixels[..row]);
        assert_eq!(refused, Err(count(9)));
        let whole = encode_rgba8(vec![255; 320], 10, 8, &options);
        assert_eq!(encoder.finish(), whole);

        let mut encoder = start();
        encoder.push_rows(&pixels[..row * 7]).unwrap();
        assert_eq!(encoder.finish(), Err(count(7)));
    }
}

#[test]
fn a_decode_error_gives_its_cause_as_its_source() {
    use std::error::Error;

    use crate::{DecodeError, Malformed};

    let error = DecodeError::from(Malformed::Grid);
    assert_eq!(error.to_string(), "malformed AVIF");
    let source = error.source().unwrap();
    assert_eq!(source.to_string(), Malformed::Grid.to_string());
    assert!(DecodeError::NotAvif.source().is_none());
    assert_eq!(crate::AlphaOutput::default(), crate::AlphaOutput::Straight);
}

#[test]
fn what_other_encodes_refuse_is_refused() {
    let good = EncodeOptions::new(6, 80);
    let refusals = |width, height, options: EncodeOptions<'_>| {
        [RowEncoder::rgba8, RowEncoder::rgb8]
            .map(|start| start(width, height, &options).err().unwrap())
    };
    for (width, height) in [(0, 5), (5, 0), (65_536, 1), (1, 65_536), (20_000, 20_000)] {
        let error = EncodeError::Dimensions { width, height };
        assert_eq!(refusals(width, height, good), [error; 2]);
        let rows = encode_rgba8_rows(width, height, &good, |_, _| Ok::<_, EncodeError>(()));
        assert_eq!(rows, Err(error));
    }
    let bad = EncodeOptions::new(0, 80);
    assert_eq!(refusals(5, 5, bad), [EncodeError::Speed(0); 2]);
    let bad = EncodeOptions::new(6, 101);
    assert_eq!(refusals(5, 5, bad), [EncodeError::Quality(101); 2]);
}
