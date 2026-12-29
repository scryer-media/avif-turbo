//! [`Still::memory_estimate`] is held to the memory that decodes take, and
//! [`DecodeLimits::with_max_memory`] to the estimate.

#[allow(dead_code)]
#[path = "hostile/files.rs"]
mod files;
#[allow(dead_code)]
#[path = "hostile/random.rs"]
mod random;

use std::{
    alloc::{GlobalAlloc, System},
    fs,
    path::Path,
    sync::{
        Mutex, PoisonError,
        atomic::{AtomicUsize, Ordering::SeqCst},
    },
};

use avif_turbo::{
    AlphaOutput, Cicp, DecodeError, DecodeLimits, DecodeOutput, EncodeOptions, InputPlane, Layout,
    PlanarImage, Samples, Still, encode_planes, read,
};

use files::Image;
use random::Random;

/// What an estimate may have on top of twice what is taken: the tables of a
/// small picture have a size of their own.
const SLACK: u64 = 1 << 20;
const THREADS: [u16; 2] = [1, 4];
const OUTPUTS: [DecodeOutput; 7] = [
    DecodeOutput::WriteRgba8,
    DecodeOutput::WriteRgba16,
    DecodeOutput::ToRgba8,
    DecodeOutput::ToRgba16,
    DecodeOutput::Planes,
    DecodeOutput::Rows,
    DecodeOutput::PixelRows,
];

/// The allocator, with a record of the bytes that are in use.
struct Counted;

static USED: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(0);
/// The bytes are those of the whole process, so tests run one at a time.
static ALONE: Mutex<()> = Mutex::new(());

/// The bytes of `layout` that count. In a debug build the decoder lists the
/// borrows of its shared buffers, which no other build does. Those lists have
/// a power of two of entries of 88 or 112 bytes, or with pointers of 32 bits of
/// 48 or 64, and on macOS each has a mutex of 64.
fn counted(size: usize, align: usize) -> usize {
    const ENTRIES: [usize; 2] = if cfg!(target_pointer_width = "64") {
        [88, 112]
    } else {
        [48, 64]
    };
    let is_list = |entry: usize| size.is_multiple_of(entry) && (size / entry).is_power_of_two();
    if cfg!(debug_assertions) && align == 8 && (ENTRIES.into_iter().any(is_list) || size == 64) {
        return 0;
    }
    size
}

fn add(size: usize, align: usize) {
    let bytes = counted(size, align);
    let used = USED.fetch_add(bytes, SeqCst) + bytes;
    MOST.fetch_max(used, SeqCst);
}

fn take_away(size: usize, align: usize) {
    USED.fetch_sub(counted(size, align), SeqCst);
}

// SAFETY: every call goes on to the system's allocator as it is.
unsafe impl GlobalAlloc for Counted {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        add(layout.size(), layout.align());
        // SAFETY: the caller keeps the rules of this same call.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
        add(layout.size(), layout.align());
        // SAFETY: as in `alloc`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, old: *mut u8, layout: std::alloc::Layout, size: usize) -> *mut u8 {
        // Both may be there while the contents move.
        add(size, layout.align());
        take_away(layout.size(), layout.align());
        // SAFETY: as in `alloc`.
        unsafe { System.realloc(old, layout, size) }
    }

    unsafe fn dealloc(&self, old: *mut u8, layout: std::alloc::Layout) {
        take_away(layout.size(), layout.align());
        // SAFETY: as in `alloc`.
        unsafe { System.dealloc(old, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counted = Counted;

/// Decodes `still` to `output`.
fn decode(still: Still<'_>, output: DecodeOutput) -> Result<(), DecodeError> {
    let len = still.rgba_len();
    let straight = AlphaOutput::Straight;
    match output {
        DecodeOutput::WriteRgba8 => still.write_rgba8(&mut vec![0; len], straight),
        DecodeOutput::WriteRgba16 => still.write_rgba16(&mut vec![0; len], straight),
        DecodeOutput::ToRgba8 => still.to_rgba8(straight).map(drop),
        DecodeOutput::ToRgba16 => still.to_rgba16(straight).map(drop),
        DecodeOutput::Planes => still.decode().map(drop),
        DecodeOutput::Rows => still.decode_rows(|_| Ok(())),
        DecodeOutput::PixelRows => still.decode_pixel_rows(straight, |_| Ok(())),
        _ => unreachable!("no test for {output:?}"),
    }
}

/// The most bytes in use at one time while `still` is decoded, without the
/// buffer that the caller brings.
fn measure(still: Still<'_>, output: DecodeOutput) -> u64 {
    let buffer = match output {
        DecodeOutput::WriteRgba8 => still.rgba_len(),
        DecodeOutput::WriteRgba16 => still.rgba_len() * 2,
        _ => 0,
    };
    let before = USED.load(SeqCst);
    MOST.store(before, SeqCst);
    decode(still, output).unwrap();
    (MOST.load(SeqCst) - before - buffer) as u64
}

/// Decodes `file` in every way, and holds the estimates to what that takes.
fn check(name: &str, file: &[u8]) {
    for threads in THREADS {
        for output in OUTPUTS {
            let still = read(file, DecodeLimits::default()).unwrap();
            let still = still.with_threads(threads);
            let estimate = still.memory_estimate(output).unwrap();
            let taken = measure(still, output);
            println!("{name}, {threads} threads, {output:?}: {taken} of {estimate}");
            // How much several threads hold at once depends on how they meet,
            // so the estimate is only held to be near on one.
            let near = threads > 1 || estimate <= 2 * taken + SLACK;
            assert!(
                taken <= estimate && near,
                "{name}, {threads} threads, {output:?}: took {taken}, estimated {estimate}"
            );
        }
    }
}

fn stream(name: &str) -> (Vec<u8>, (u32, u32)) {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/streams");
    let av1 = fs::read(tests.join(name)).unwrap();
    let picture = avif_turbo::dec::decode_picture(&av1, &avif_turbo::dec::Settings::new()).unwrap();
    let size = (picture.width(), picture.height());
    (av1, size)
}

/// A picture with edges and noise, so that every filter finds work.
fn planar(layout: Layout, depth: u8, (width, height): (u32, u32), alpha: bool) -> Vec<u8> {
    let plane = |channel| -> Option<(Vec<u16>, usize)> {
        let (width, height) = layout.plane_size(channel, width, height)?;
        let samples = (0..width * height).map(|at| {
            let (x, y) = (at % width, at / width);
            let noise = at.wrapping_mul(0x9E37_79B9) >> 28;
            let value = (x / 3 + y / 5 + noise + (((x / 40) ^ (y / 40)) & 1) * 60) & 255;
            (value << (depth - 8)) as u16
        });
        Some((samples.collect(), width as usize))
    };
    let planes: Vec<_> = (layout.channels().iter())
        .map(|&channel| plane(channel).unwrap())
        .collect();
    let narrow: Vec<Vec<u8>> = (planes.iter())
        .map(|(samples, _)| samples.iter().map(|&sample| sample as u8).collect())
        .collect();
    let input: Vec<_> = (planes.iter().zip(&narrow))
        .map(|((samples, stride), narrow)| {
            let samples = match depth {
                8 => Samples::U8(narrow),
                _ => Samples::U16(samples),
            };
            InputPlane::new(samples, *stride)
        })
        .collect();
    let cicp = Cicp::BT2100_PQ;
    let mut image = PlanarImage::new(width, height, layout, depth, cicp, &input);
    if alpha {
        image = image.with_alpha(input[0]);
    }
    encode_planes(&image, &EncodeOptions::new(9, 70)).unwrap()
}

/// The AV1 data of a file that has one coded image.
fn av1_of(file: &[u8]) -> Vec<u8> {
    let at = file.windows(4).position(|kind| kind == b"mdat").unwrap();
    file[at + 4..].to_vec()
}

fn grid(columns: u8, rows: u8, tile: (u32, u32), tiles: Vec<Vec<u8>>) -> Image {
    let size = (
        tile.0 * u32::from(columns) - 4,
        tile.1 * u32::from(rows) - 6,
    );
    Image {
        columns,
        rows,
        tile,
        size,
        tiles,
    }
}

#[test]
fn estimates_hold_for_each_coding_tool() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let mut names: Vec<_> =
        fs::read_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/streams"))
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
    names.sort();
    for name in names {
        let (av1, size) = stream(&name);
        let file = files::file(&Image::single(av1, size), None, &[]);
        check(&name, &file);
    }
}

#[test]
fn estimates_hold_for_each_layout_and_depth() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    for layout in [Layout::I400, Layout::I420, Layout::I422, Layout::I444] {
        for depth in [8, 10, 12] {
            let file = planar(layout, depth, (640, 480), depth == 10);
            check(&format!("{layout:?} in {depth} bits"), &file);
        }
    }
    let file = planar(Layout::I444, 8, (2048, 1024), false);
    check("a large picture", &file);
}

#[test]
fn estimates_hold_for_grids() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    // Large enough for the colour to be decoded in turns, and not the alpha.
    let tile = (384, 512);
    let alpha = av1_of(&planar(Layout::I400, 8, tile, false));
    for (columns, rows) in [(1, 3), (3, 2)] {
        let grid = |av1: &Vec<u8>| {
            let count = usize::from(columns * rows);
            grid(columns, rows, tile, vec![av1.clone(); count])
        };
        let color = grid(&av1_of(&planar(Layout::I420, 8, tile, false)));
        let file = files::file(&color, None, &[]);
        check(&format!("{columns}x{rows} stills"), &file);

        let color = grid(&av1_of(&planar(Layout::I444, 10, tile, false)));
        let file = files::file(&color, Some(&grid(&alpha)), &files::views(color.size));
        check(&format!("{columns}x{rows} stills, alpha, turned"), &file);

        // Without the turn the rows stay in order.
        let mut views = files::views(color.size);
        views.remove(1);
        let file = files::file(&color, Some(&grid(&alpha)), &views);
        check(&format!("{columns}x{rows} stills, alpha, mirrored"), &file);
    }
    for name in [
        "tiles-444-10.obu",
        "superres-444-10.obu",
        "grain-444-10.obu",
        "block-copy-444-8.obu",
    ] {
        let (av1, tile) = stream(name);
        let image = grid(2, 2, tile, vec![av1; 4]);
        check(&format!("2x2 {name}"), &files::file(&image, None, &[]));
    }
}

/// Rows of pixels are there to not hold the picture.
#[test]
fn rows_of_pixels_take_less_than_the_picture() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let size = (1280, 720);
    let pixels = u64::from(size.0) * u64::from(size.1);
    for alpha in [false, true] {
        let file = planar(Layout::I420, 8, size, alpha);
        check(&format!("1280x720, alpha {alpha}"), &file);
        let still = read(&file, DecodeLimits::default()).unwrap();
        let taken = measure(still, DecodeOutput::PixelRows);
        let held = if alpha { pixels } else { 0 };
        assert!(taken < held + pixels, "alpha {alpha}: took {taken}");
    }
}

#[test]
fn a_decode_over_the_limit_is_refused() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let file = planar(Layout::I420, 8, (640, 480), true);
    let limits = |most| DecodeLimits::default().with_max_memory(most);
    let mut least = u64::MAX;
    for threads in THREADS {
        for output in OUTPUTS {
            let still = |limits| read(&file, limits).map(|still| still.with_threads(threads));
            let estimate = still(limits(u64::MAX)).unwrap();
            let estimate = estimate.memory_estimate(output).unwrap();
            least = least.min(estimate);
            assert_eq!(decode(still(limits(estimate)).unwrap(), output), Ok(()));
            // The least form of all is refused when the file is read.
            let over = still(limits(estimate - 1)).and_then(|still| decode(still, output));
            let refused = DecodeError::TooMuchMemory {
                estimate,
                limits: limits(estimate - 1),
            };
            assert_eq!(over, Err(refused));
        }
    }
    assert!(read(&file, limits(least)).is_ok());
    let refused = DecodeError::TooMuchMemory {
        estimate: least,
        limits: limits(least - 1),
    };
    assert_eq!(read(&file, limits(least - 1)).err(), Some(refused));
    assert_eq!(
        refused.to_string(),
        format!(
            "decoding the AVIF picture may take {least} bytes, over the limit of {}",
            least - 1
        )
    );
}

#[test]
fn a_refused_decode_takes_little_memory() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let file = planar(Layout::I444, 8, (2048, 1024), false);
    let limits = DecodeLimits::default().with_max_memory(4 << 20);
    let still = read(&file, limits).unwrap();
    let before = USED.load(SeqCst);
    MOST.store(before, SeqCst);
    let refused = still.to_rgba8(AlphaOutput::Straight);
    assert!(matches!(refused, Err(DecodeError::TooMuchMemory { .. })));
    let taken = MOST.load(SeqCst) - before;
    assert!(taken < 64 << 10, "took {taken}");
}

/// `file` with the data of each item in two extents.
fn fragmented(file: &[u8]) -> Vec<u8> {
    let find = |kind: &[u8; 4]| file.windows(4).position(|at| at == kind).unwrap();
    let (meta, iloc) = (find(b"meta"), find(b"iloc"));
    let word = |at: usize| u32::from_be_bytes(file[at..at + 4].try_into().unwrap());
    // The type, the version, the field widths and the count come first.
    let entries = iloc + 12;
    let count = u32::from(u16::from_be_bytes([file[iloc + 10], file[iloc + 11]]));
    let added = count * 8;
    let end = entries + count as usize * 16;
    let mut out = file[..entries].to_vec();
    for entry in file[entries..end].as_chunks::<16>().0 {
        let at = |at: usize| u32::from_be_bytes(entry[at..at + 4].try_into().unwrap());
        // What is not in the `meta` box moves with its end.
        let moved = if entry[3] == 0 { added } else { 0 };
        let (start, len) = (at(8) + moved, at(12));
        out.extend([&entry[..6], &[0, 2]].concat());
        for part in [start, len / 2, start + len / 2, len - len / 2] {
            out.extend(part.to_be_bytes());
        }
    }
    out.extend(&file[end..]);
    for kind in [meta, iloc] {
        out[kind - 4..kind].copy_from_slice(&(word(kind - 4) + added).to_be_bytes());
    }
    out
}

/// `av1` behind an OBU of padding of `len` bytes.
fn padded(av1: &[u8], len: usize) -> Vec<u8> {
    let size = [0, 7, 14, 21].map(|shift| (len >> shift) as u8 & 0x7F | 0x80);
    let size = [size[0], size[1], size[2], size[3] & 0x7F];
    [&[15 << 3 | 2][..], &size, &vec![0; len], av1].concat()
}

/// Data in pieces is copied for the decoder. In turns the copies of a row are
/// there together, which is not done when they are large.
#[test]
fn estimates_hold_for_data_in_pieces() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let tile = (384, 512);
    let av1 = av1_of(&planar(Layout::I420, 8, tile, false));
    for len in [100, 6 << 20] {
        let tiles = vec![padded(&av1, len); 3];
        let row = files::file(&grid(3, 1, tile, tiles), None, &[]);
        let row = fragmented(&row);
        check(&format!("3x1 in pieces, {len} bytes of padding"), &row);
        let still = read(&row, DecodeLimits::default()).unwrap();
        let taken = measure(still, DecodeOutput::Rows);
        // Large copies are there one at a time, not all three.
        assert!(taken < len as u64 + (3 << 20), "{len}: took {taken}");
    }
}

#[test]
fn data_in_pieces_is_not_copied_to_be_refused() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let size = (64, 64);
    let av1 = padded(&av1_of(&planar(Layout::I420, 8, size, false)), 4 << 20);
    let file = fragmented(&files::file(&Image::single(av1, size), None, &[]));
    let most = |limits| {
        let before = USED.load(SeqCst);
        MOST.store(before, SeqCst);
        let result = read(&file, limits).map(drop);
        (result, MOST.load(SeqCst) - before)
    };
    // Finding the sequence header takes no copy either.
    let (result, taken) = most(DecodeLimits::default());
    assert_eq!(result, Ok(()));
    assert!(taken < 64 << 10, "took {taken}");
    let (result, taken) = most(DecodeLimits::default().with_max_memory(1 << 20));
    assert!(matches!(result, Err(DecodeError::TooMuchMemory { .. })));
    assert!(taken < 64 << 10, "took {taken}");
}
