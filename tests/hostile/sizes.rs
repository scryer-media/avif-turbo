//! Frames that are not of the size their file declares, though they have as
//! many pixels: they are refused at their header. The frames here have no tiles
//! after it, so a decoder that goes on finds the data damaged instead.

use avif_turbo::{
    CodedRows, DecodeError, DecodeLimits, DecodeOutput, EncodeOptions, Malformed, decode,
    encode_rgba8, read,
};

use crate::{
    THREADS, check_stream,
    files::{self, Image},
    headers::in_full,
};

const SIDE: u32 = 256;
const SQUARE: (u32, u32) = (SIDE, SIDE);
const AREA: u32 = SIDE * SIDE;
const REFUSED: DecodeError = DecodeError::Malformed(Malformed::ImageSize);

/// The AV1 data of a square still, with the reduced header.
fn square() -> Vec<u8> {
    let rgba: Vec<u8> = (0..AREA)
        .flat_map(|at| [at, at >> 8, at >> 4, 255].map(|v| v as u8))
        .collect();
    let file = encode_rgba8(&rgba, SIDE, SIDE, &EncodeOptions::new(9, 60)).unwrap();
    let at = file.windows(4).position(|kind| kind == b"mdat").unwrap();
    file[at + 4..].to_vec()
}

fn limits((width, height): (u32, u32)) -> DecodeLimits {
    DecodeLimits::default()
        .with_max_width(width)
        .with_max_height(height)
}

fn is_refused(image: &Image, case: &str) {
    let file = files::file(image, None, &[]);
    let limits = limits(image.size);
    assert_eq!(decode(&file, limits).err(), Some(REFUSED), "{case}");
    for threads in THREADS {
        let still = read(&file, limits).unwrap().with_threads(threads);
        let case = format!("{case}, {threads} threads");
        let rows = still.decode_rows(|_: &CodedRows<'_>| Ok::<_, DecodeError>(()));
        assert_eq!(rows, Err(REFUSED), "{case}");
        for output in [DecodeOutput::Planes, DecodeOutput::Rows] {
            let estimate = still.memory_estimate(output);
            assert_eq!(estimate, Err(REFUSED), "{case}");
        }
        assert_eq!(still.decode().err(), Some(REFUSED), "{case}");
    }
}

#[test]
fn a_size_of_the_frame_must_be_the_declared_one() {
    let av1 = square();
    for own in [(AREA, 1), (1, AREA), (SIDE * 2, SIDE / 2), (SIDE / 2, SIDE)] {
        let other = in_full(&av1, &[SQUARE], Some(own));
        is_refused(&Image::single(other.clone(), SQUARE), &format!("{own:?}"));
        let grid = Image {
            columns: 2,
            rows: 1,
            tile: SQUARE,
            size: (SIDE * 2, SIDE),
            tiles: vec![av1.clone(), other],
        };
        is_refused(&grid, &format!("{own:?} in a grid"));
    }
}

#[test]
fn a_later_sequence_header_must_have_the_declared_size() {
    let av1 = square();
    for (declared, later) in [
        ((1, AREA), (AREA, 1)),
        ((AREA, 1), (1, AREA)),
        (SQUARE, (SIDE * 2, SIDE / 2)),
    ] {
        let av1 = in_full(&av1, &[declared, later], None);
        let case = format!("{declared:?}, then {later:?}");
        is_refused(&Image::single(av1, declared), &case);
    }
}

/// The same headers with the right size: what is refused above is the size.
#[test]
fn full_headers_of_the_declared_size_decode() {
    let av1 = square();
    let pixels = |av1: Vec<u8>| {
        let file = files::file(&Image::single(av1, SQUARE), None, &[]);
        let picture = decode(&file, limits(SQUARE)).unwrap();
        picture.to_rgba8(Default::default()).unwrap()
    };
    let expected = pixels(av1.clone());
    for (sequences, own) in [
        (&[SQUARE][..], None),
        (&[SQUARE], Some(SQUARE)),
        (&[SQUARE, SQUARE], None),
        // The later one counts, and the frame's own size does.
        (&[SQUARE, (SIDE * 2, SIDE)], Some(SQUARE)),
    ] {
        let av1 = in_full(&av1, sequences, own);
        // dav1d reads them too.
        check_stream(&av1, true);
        assert!(pixels(av1) == expected, "{sequences:?}, {own:?}");
    }
}
