//! No file may make the decode calls panic, hang or touch memory they do not
//! own, and every picture they return converts to RGBA8 at the size it says.
//! Converting while decoding, by rows or whole, and decoding first give the
//! same pixels, and the rows of planes handed out while decoding are those of
//! the whole planes.

#![no_main]

use std::hint::black_box;

use avif_turbo::{
    AlphaOutput, CodedPlanes, CodedRows, DecodeError, Picture, Samples, Still, decode, read,
};
use libfuzzer_sys::fuzz_target;

/// The most pixels a picture may have: small, so that most of the time goes
/// to the container.
const MAX_PIXELS: u64 = 1 << 16;

fuzz_target!(|file: &[u8]| {
    let picture = decode(file, MAX_PIXELS);
    let still = match read(file, MAX_PIXELS) {
        Ok(still) => still,
        Err(error) => {
            assert_eq!(picture.err(), Some(error));
            return;
        }
    };
    let pixels = u64::from(still.width()) * u64::from(still.height());
    assert!((1..=MAX_PIXELS).contains(&pixels));
    assert_eq!(still.rgba_len() as u64, pixels * 4);
    let Ok(picture) = picture else {
        // The container is sound and the AV1 data is not.
        let mut rgba = vec![0; still.rgba_len()];
        still
            .write_rgba8(&mut rgba, AlphaOutput::Straight)
            .expect_err("decoding first failed");
        still
            .decode_rows(|_| Ok::<_, DecodeError>(()))
            .expect_err("decoding first failed");
        return;
    };
    same_pixels(&still, &picture);
    same_planes(&still, &picture);
    black_box((picture.exif(), picture.xmp(), picture.icc_profile()));
});

fn same_pixels(still: &Still<'_>, picture: &Picture) {
    assert_eq!(
        (still.width(), still.height(), still.rgba_len()),
        (picture.width(), picture.height(), picture.rgba_len())
    );
    // Different before, so a sample that neither writes shows.
    let (mut direct, mut rgba) = (vec![1; still.rgba_len()], vec![2; picture.rgba_len()]);
    for alpha in [AlphaOutput::Straight, AlphaOutput::Premultiplied] {
        picture
            .write_rgba8(&mut rgba, alpha)
            .expect("the buffer has the size the picture asks for");
        let opaque = rgba.chunks_exact(4).all(|pixel| pixel[3] == 255);
        assert!(opaque || picture.has_alpha());
        still
            .write_rgba8(&mut direct, alpha)
            .expect("the picture decodes");
        assert!(direct == rgba, "other pixels, {alpha:?}");
        let mut rows = Vec::with_capacity(rgba.len());
        still
            .decode_pixel_rows(alpha, |band| {
                rows.extend_from_slice(band.pixels());
                Ok::<_, DecodeError>(())
            })
            .expect("the picture decodes");
        assert!(rows == rgba, "other pixels by rows, {alpha:?}");
    }
}

fn same_planes(still: &Still<'_>, picture: &Picture) {
    let planes = picture
        .color_planes()
        .and_then(|color| Ok((color, picture.alpha_plane()?)));
    let (color, alpha) = match planes {
        Ok(planes) => planes,
        // Tiles whose chroma does not join.
        Err(error) => {
            assert_eq!(still.decode_rows(|_| Ok(())), Err(error));
            return;
        }
    };
    // The next row of the colour and of the alpha.
    let mut next = [0, 0];
    still
        .decode_rows(|rows| {
            let planes = match &alpha {
                Some(alpha) if rows.is_alpha() => alpha,
                _ => &color,
            };
            assert_eq!(rows.is_alpha(), next[0] == color.height());
            let next = &mut next[usize::from(rows.is_alpha())];
            assert_eq!(rows.rows().start, *next);
            *next = rows.rows().end;
            compare(rows, planes);
            Ok::<_, DecodeError>(())
        })
        .expect("the picture decodes");
    assert_eq!(next[0], color.height());
    assert_eq!(next[1], alpha.map_or(0, |alpha| alpha.height()));

    let stopped = still.decode_rows(|_| Err(Stop::Asked));
    assert_eq!(stopped, Err(Stop::Asked));
}

/// Why handing out rows ended.
#[derive(Debug, PartialEq)]
enum Stop {
    Asked,
    Failed(DecodeError),
}

impl From<DecodeError> for Stop {
    fn from(error: DecodeError) -> Self {
        Self::Failed(error)
    }
}

/// Every sample of `rows` is that of the whole planes.
fn compare(rows: &CodedRows<'_>, planes: &CodedPlanes<'_>) {
    assert_eq!(
        (rows.width(), rows.height(), rows.bit_depth()),
        (planes.width(), planes.height(), planes.bit_depth())
    );
    assert_eq!(
        (rows.layout(), rows.is_full_range(), rows.planes().len()),
        (
            planes.layout(),
            planes.is_full_range(),
            planes.planes().len()
        )
    );
    for (part, whole) in rows.planes().iter().zip(planes.planes()) {
        assert_eq!(
            (part.channel(), part.width()),
            (whole.channel(), whole.width())
        );
        if rows.rows().end == rows.height() {
            assert_eq!(part.rows().end, whole.height());
        }
        for y in part.rows() {
            let row = part.row(y).expect("a row that was handed out");
            // One piece for each tile that the row crosses.
            let whole: Vec<u16> = whole.row(y).flat_map(widened).collect();
            assert!(widened(row) == whole, "other samples in row {y}");
        }
    }
}

fn widened(samples: Samples<'_>) -> Vec<u16> {
    match samples {
        Samples::U8(samples) => samples.iter().map(|&sample| sample.into()).collect(),
        Samples::U16(samples) => samples.to_vec(),
    }
}
