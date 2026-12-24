//! For every stream dav1d gets a picture from, the decoder has to give the
//! same samples. What dav1d refuses is not compared: the decoder may accept
//! or refuse it.

#![no_main]

use avif_turbo::dec::PixelLayout;
use avif_turbo_fuzz::{MAX_PIXELS, decode, row};
use dav1d_oracle::{Layout, Options};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|obus: &[u8]| {
    let options = Options {
        frame_size_limit: MAX_PIXELS,
        ..Options::default()
    };
    let Ok(expected) = dav1d_oracle::decode(obus, &options) else {
        return;
    };
    let picture = decode(obus)
        .expect("dav1d decodes this stream")
        .expect("dav1d finds a picture in this stream");

    let layout = match picture.pixel_layout() {
        PixelLayout::I400 => Layout::I400,
        PixelLayout::I420 => Layout::I420,
        PixelLayout::I422 => Layout::I422,
        PixelLayout::I444 => Layout::I444,
    };
    let depth = picture.bits_per_component().map(|bits| i32::from(bits.0));
    assert_eq!(
        (picture.width() as usize, picture.height() as usize),
        (expected.width(), expected.height())
    );
    assert_eq!(layout, expected.layout());
    assert_eq!(depth, Some(expected.bit_depth()));

    for index in 0..layout.planes() {
        let plane = expected.plane(index).expect("the layout has this plane");
        for y in 0..plane.height() {
            let expected = plane.row(y).expect("the plane has this row");
            assert!(
                row(&picture, index, y, expected.len()) == expected,
                "plane {index}, row {y} differs"
            );
        }
    }
});
