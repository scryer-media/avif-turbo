//! No file may make the decode call panic, hang or touch memory it does not
//! own, and every picture it returns converts to RGBA8 at the size it says.

#![no_main]

use std::hint::black_box;

use dav1fe::{AlphaOutput, decode};
use libfuzzer_sys::fuzz_target;

/// The most pixels a picture may have: small, so that most of the time goes
/// to the container.
const MAX_PIXELS: u64 = 1 << 16;

fuzz_target!(|file: &[u8]| {
    let Ok(picture) = decode(file, MAX_PIXELS) else {
        return;
    };
    let pixels = u64::from(picture.width()) * u64::from(picture.height());
    assert!((1..=MAX_PIXELS).contains(&pixels));
    assert_eq!(picture.rgba_len() as u64, pixels * 4);
    let mut rgba = vec![0; picture.rgba_len()];
    for alpha in [AlphaOutput::Straight, AlphaOutput::Premultiplied] {
        picture
            .write_rgba(&mut rgba, alpha)
            .expect("the buffer has the size the picture asks for");
        let opaque = rgba.chunks_exact(4).all(|pixel| pixel[3] == 255);
        assert!(opaque || picture.has_alpha());
    }
    black_box((picture.exif(), picture.xmp(), picture.icc_profile()));
});
