//! No AV1 stream may make the decoder panic, hang or touch memory it does not
//! own, and every sample of a picture it returns has to be readable.

#![no_main]

use std::hint::black_box;

use avif_turbo::dec::PixelLayout;
use avif_turbo_fuzz::{decode, row};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|obus: &[u8]| {
    let Ok(Some(picture)) = decode(obus) else {
        return;
    };
    let (width, height) = (picture.width() as usize, picture.height() as usize);
    let sample_bytes = if picture.bit_depth() > 8 { 2 } else { 1 };
    let (planes, across, down) = match picture.pixel_layout() {
        PixelLayout::I400 => (1, 0, 0),
        PixelLayout::I420 => (3, 1, 1),
        PixelLayout::I422 => (3, 1, 0),
        PixelLayout::I444 => (3, 0, 0),
    };
    for plane in 0..planes {
        let (across, down) = if plane == 0 { (0, 0) } else { (across, down) };
        let bytes = width.div_ceil(1 << across) * sample_bytes;
        for y in 0..height.div_ceil(1 << down) {
            let row = row(&picture, plane, y, bytes);
            black_box(row.iter().fold(0_u8, |sum, byte| sum ^ byte));
        }
    }
});
