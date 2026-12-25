//! The public calls against each other, and the exact bytes the encoder
//! writes for a few fixed pictures.

use avif_turbo::{AlphaOutput, EncodeOptions, decode, encode_rgba8};

/// Gradients with seeded noise, and the alpha `alpha` gives.
fn card(width: u32, height: u32, alpha: impl Fn(u32, u32) -> u8) -> Vec<u8> {
    let mut state = 0x9E37_79B9u32;
    let mut noise = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state & 15) as u8
    };
    let mut out = Vec::new();
    for y in 0..height {
        for x in 0..width {
            out.extend_from_slice(&[
                ((x * 230 / width) as u8) + noise(),
                ((y * 230 / height) as u8) + noise(),
                (((x + y) * 230 / (width + height)) as u8) + noise(),
                alpha(x, y),
            ]);
        }
    }
    out
}

fn round_trip(rgba: &[u8], width: u32, height: u32, options: &EncodeOptions<'_>) -> Vec<u8> {
    let file = encode_rgba8(rgba, width, height, options).expect("encode");
    let picture = decode(&file, u64::from(width) * u64::from(height)).expect("decode");
    assert_eq!((picture.width(), picture.height()), (width, height));
    assert_eq!(picture.bit_depth(), 8);
    let mut out = vec![0; picture.rgba_len()];
    picture
        .write_rgba8(&mut out, AlphaOutput::Straight)
        .expect("conversion");
    out
}

#[test]
fn pictures_come_back_close_to_their_source() {
    // Sizes around the edges of 8-pixel blocks and 64-pixel superblocks.
    for (width, height) in [(1, 1), (7, 65), (64, 64), (129, 33)] {
        let rgba = card(width, height, |_, _| 255);
        let decoded = round_trip(&rgba, width, height, &EncodeOptions::new(6, 95));
        let mut total = 0u64;
        for (a, b) in rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(decoded.as_chunks::<4>().0)
        {
            assert_eq!(b[3], 255, "an opaque picture stays exactly opaque");
            total += (0..3).map(|c| u64::from(a[c].abs_diff(b[c]))).sum::<u64>();
        }
        let mean = total as f64 / f64::from(width * height * 3);
        assert!(mean < 3.0, "{width}x{height}: off by {mean:.2} on average");
    }
}

#[test]
fn flat_alpha_comes_back_exactly() {
    for level in [0, 1, 128, 254] {
        let rgba = card(48, 40, |_, _| level);
        let decoded = round_trip(&rgba, 48, 40, &EncodeOptions::new(6, 100));
        assert!(decoded.as_chunks::<4>().0.iter().all(|px| px[3] == level));
    }
}

/// These two are small enough for Miri, which looks with them into the
/// `unsafe` code of the encoder and of the decoder.
#[test]
fn a_small_picture_comes_back() {
    let rgba = card(20, 12, |x, _| (x * 12) as u8);
    let decoded = round_trip(&rgba, 20, 12, &EncodeOptions::new(10, 80));
    let alpha = |rgba: &[u8]| -> Vec<u8> { rgba.iter().skip(3).step_by(4).copied().collect() };
    for (source, decoded) in alpha(&rgba).into_iter().zip(alpha(&decoded)) {
        assert!(source.abs_diff(decoded) < 32, "{source} became {decoded}");
    }
}

#[test]
fn a_small_picture_is_the_same_on_two_threads() {
    let rgba = card(12, 9, |_, y| 255 - y as u8);
    let [one, two] = [1, 2].map(|threads| {
        let options = EncodeOptions::new(10, 80).with_threads(threads);
        round_trip(&rgba, 12, 9, &options)
    });
    assert_eq!(one, two);
}

/// The encoder's bytes for fixed pictures, by BLAKE3 hash. A change to these
/// is a change to every file the crate writes: it must be intended.
#[test]
fn the_encoded_bytes_are_these() {
    let opaque = |_, _| 255;
    let veil = |x: u32, y: u32| ((x * 3 + y * 5) % 256) as u8;
    let tiff = b"II\x2A\0\x08\0\0\0\0\0\0\0\0\0";
    let cases = [
        // (width, height, options, translucent, bytes, hash)
        (
            1,
            1,
            EncodeOptions::new(10, 60),
            false,
            284,
            "b62164b4c3d9ef241db81ad2e26fa31e1d865ffb5a6d7e6b588b058e95d639ee",
        ),
        (
            120,
            90,
            EncodeOptions::new(1, 85),
            false,
            743,
            "aadc7b04ef36ff48f6d79fa6fe9b2c5f0eed62cf69c9b718a0a9b1e88f91a06b",
        ),
        (
            200,
            300,
            EncodeOptions::new(4, 85),
            false,
            2704,
            "2ac08707f74621bf1cd2893d094a2cc7ef506e9d0d572314de3985b8a828e8a8",
        ),
        (
            200,
            300,
            EncodeOptions::new(6, 85),
            true,
            6187,
            "832c40769b725fe985f36bd0267f912650e3cb7bbbf1965b2d2d54f94bce4bf3",
        ),
        (
            200,
            300,
            EncodeOptions::new(7, 80),
            false,
            1169,
            "3de1685fa4fdbc8ce6d04f86cadac85836fe3017c7e1cf3fca1972992fddae6b",
        ),
        (
            520,
            780,
            EncodeOptions::new(8, 80),
            false,
            6983,
            "0bfaffc7385cb19fef44257f6cebbe01de7ee45238faddd5d3d63f9c8b982057",
        ),
        (
            200,
            300,
            EncodeOptions::new(9, 40),
            true,
            5513,
            "1f460037d88300c1dcf5d700dc322a82bf7d6c2a35ca8de3d0126afa86ea6e22",
        ),
        (
            520,
            780,
            EncodeOptions::new(10, 60).with_exif(tiff),
            true,
            42209,
            "eead97e9fdab3cf21c4d99b100c98e95e3d92bb90c98954139197e092df5aa49",
        ),
    ];
    let mut wrong = Vec::new();
    for (width, height, options, translucent, len, hash) in cases {
        let rgba = if translucent {
            card(width, height, veil)
        } else {
            card(width, height, opaque)
        };
        let file = encode_rgba8(rgba, width, height, &options).expect("encode");
        let got = (file.len(), blake3::hash(&file).to_hex().to_string());
        if got != (len, hash.to_string()) {
            wrong.push(format!("{width}x{height} {options:?}: {got:?}"));
        }
    }
    assert!(wrong.is_empty(), "the bytes changed:\n{}", wrong.join("\n"));
}
