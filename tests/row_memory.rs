//! The most memory an encode has in use at one time, by the way it gets its
//! picture. The rows are made as they are asked for, so that what is counted is
//! what the encoder holds, and the whole picture where it is given one.

use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::atomic::{AtomicUsize, Ordering::SeqCst},
};

use avif_turbo::{EncodeError, EncodeOptions, RowEncoder, encode_rgba8, encode_rgba8_rows};

/// The allocator, with a record of the bytes that are in use.
struct Counted;

static USED: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(0);

fn add(bytes: usize) {
    let used = USED.fetch_add(bytes, SeqCst) + bytes;
    MOST.fetch_max(used, SeqCst);
}

// SAFETY: every call goes on to the system's allocator as it is.
unsafe impl GlobalAlloc for Counted {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        add(layout.size());
        // SAFETY: the caller keeps the rules of this same call.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        add(layout.size());
        // SAFETY: as in `alloc`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, old: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // Both may be there while the contents move. One that gets smaller
        // stays where it is.
        if size > layout.size() {
            add(size);
            USED.fetch_sub(layout.size(), SeqCst);
        } else {
            USED.fetch_sub(layout.size() - size, SeqCst);
        }
        // SAFETY: as in `alloc`.
        unsafe { System.realloc(old, layout, size) }
    }

    unsafe fn dealloc(&self, old: *mut u8, layout: Layout) {
        USED.fetch_sub(layout.size(), SeqCst);
        // SAFETY: as in `alloc`.
        unsafe { System.dealloc(old, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counted = Counted;

/// The file, and the most bytes in use while it was made.
fn measure(encode: impl FnOnce() -> Result<Vec<u8>, EncodeError>) -> (Vec<u8>, usize) {
    let before = USED.load(SeqCst);
    MOST.store(before, SeqCst);
    let file = encode().unwrap();
    (file, MOST.load(SeqCst) - before)
}

/// Slopes, edges and some grain, as a photograph has.
fn write_row(width: usize, y: usize, pixel: usize, out: &mut [u8]) {
    for (x, px) in out.chunks_exact_mut(pixel).enumerate() {
        let noise = ((y * width + x) as u32).wrapping_mul(0x9E37_79B9) >> 29;
        let edge = ((x / 90) ^ (y / 70)) % 3 * 40;
        let level = (x / 11 + y / 9 + edge) as u32 + noise;
        let color = [level, level / 2 + 60, 200 - level / 3, 255];
        for (out, value) in px.iter_mut().zip(color) {
            *out = value as u8;
        }
    }
}

// One test, because the bytes are those of the whole process.
#[test]
fn a_row_encoder_holds_what_the_functions_that_ask_for_rows_hold() {
    for (width, height, speed, quality) in [(1280, 720, 7, 80), (1000, 1500, 6, 85)] {
        let options = EncodeOptions::new(speed, quality);
        let (w, h) = (width as usize, height as usize);
        let (whole, owned) = measure(|| {
            let mut rgba = vec![0; w * h * 4];
            for (y, row) in rgba.chunks_exact_mut(w * 4).enumerate() {
                write_row(w, y, 4, row);
            }
            encode_rgba8(rgba, width, height, &options)
        });
        let (file, pulled) = measure(|| {
            encode_rgba8_rows(width, height, &options, |rows, out| {
                for (y, row) in rows.zip(out.chunks_exact_mut(w * 4)) {
                    write_row(w, y as usize, 4, row);
                }
                Ok(())
            })
        });
        assert!(file == whole);
        for pixel in [3, 4] {
            let mut held = 0;
            let before = USED.load(SeqCst);
            let (file, pushed) = measure(|| {
                let mut encoder = match pixel {
                    3 => RowEncoder::rgb8(width, height, &options)?,
                    _ => RowEncoder::rgba8(width, height, &options)?,
                };
                let mut row = vec![0; w * pixel];
                for y in 0..h {
                    write_row(w, y, pixel, &mut row);
                    encoder.push_rows(&row)?;
                }
                held = USED.load(SeqCst) - before;
                encoder.finish()
            });
            assert!(file == whole);
            println!(
                "{width}x{height}, speed {speed}, {pixel} bytes a pixel, file of {}: \
                 pushed {pushed} ({held} before the end), pulled {pulled}, owned {owned}",
                file.len()
            );
            // A row of the caller, and of the encoder, is not a band of them.
            assert!(pushed <= pulled + 4 * w * pixel, "{width}x{height}");
        }
    }
}
