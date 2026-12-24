//! The public calls against each other, and the exact bytes the encoder
//! writes for a few fixed pictures.

use dav1fe::{AlphaOutput, EncodeOptions, decode, encode_rgba8};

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
        .write_rgba(&mut out, AlphaOutput::Straight)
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
            "199448b9eb259880cb3344fe26f8cc97d305d9e8f25e5c49fc4081d1a0a7c1d7",
        ),
        (
            120,
            90,
            EncodeOptions::new(1, 85),
            false,
            1623,
            "ca26b0f5f2f4e9d50aaabe9e0c680dc36fe96cb0b829a1e5ab7e097ad1057e80",
        ),
        (
            200,
            300,
            EncodeOptions::new(4, 85),
            false,
            3828,
            "f01c435d481724103bfc6fd2199ee34ce2a391c45ab4f687286cf039dacd94eb",
        ),
        (
            200,
            300,
            EncodeOptions::new(6, 85),
            true,
            6810,
            "8f82a794137633c25895cf7758f2963f582e6861ecaaaf12711517e644b1a567",
        ),
        (
            200,
            300,
            EncodeOptions::new(7, 80),
            false,
            1764,
            "63fdb5a604d44fbd7bcb39db8b3d50f19a7bf83356f750fcbdef5f81a7f6b36a",
        ),
        (
            520,
            780,
            EncodeOptions::new(8, 80),
            false,
            9036,
            "ae9ae994aed54578b1695d853ee905a6fa4c15962feb0bcfff41797b832061fa",
        ),
        (
            200,
            300,
            EncodeOptions::new(9, 40),
            true,
            5024,
            "96d080631caa43265ff4402bea2c80df0a4810c1c0668952cd1911c11b6f1871",
        ),
        (
            520,
            780,
            EncodeOptions::new(10, 60).with_exif(tiff),
            true,
            41265,
            "73d62ed1179da0feaedaa45da886c60a9522ab11bfe0f98d4fdad6443c474547",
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
