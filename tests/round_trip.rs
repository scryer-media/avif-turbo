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
            282,
            "b1836529356ec6f20e6fbb86ac7e20fd450ed09cc090c3ef803beeaa3428547a",
        ),
        (
            120,
            90,
            EncodeOptions::new(1, 85),
            false,
            1621,
            "96daab2eab1eb5ca54d9d0f06a77e423860d9ff61d65d660789d83a59e10e786",
        ),
        (
            200,
            300,
            EncodeOptions::new(4, 85),
            false,
            8498,
            "bfe7745fe595f48ff2577908a68f68ccdaf4d7ab585d835382c9c47ac1e05b96",
        ),
        (
            200,
            300,
            EncodeOptions::new(6, 85),
            true,
            10498,
            "f178c66dca37f250f40ceda5d1303c356a51560d5bc19fe195573792d48054c3",
        ),
        (
            200,
            300,
            EncodeOptions::new(7, 80),
            false,
            2568,
            "7f1cbcb46fb84c2047ca0ee7e5d6edf2bbec18238bd60778211bb22ed7730e77",
        ),
        (
            200,
            300,
            EncodeOptions::new(8, 80),
            false,
            2959,
            "f6ef0532f53f5aaa241d5a0dc4c8bbf42d732c65b68bb6d71cf024c23bc9d0db",
        ),
        (
            200,
            300,
            EncodeOptions::new(9, 40),
            true,
            4979,
            "7d28e8b8d2c79aa861b4717370e5617df6a0524df6dfca93b2bdcbf6f03914e6",
        ),
        (
            520,
            780,
            EncodeOptions::new(10, 60).with_exif(tiff),
            true,
            42225,
            "e8aa6a85f0b0372cd71ed7fc35ef1842f362e1ba631bda06daa3b0fafe38eca6",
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
