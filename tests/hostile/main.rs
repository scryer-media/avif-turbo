//! Damaged files: whatever the bytes say, a decode ends with a picture or an
//! error, in bounded time and memory, and with the same samples on every path
//! and any number of threads. Where dav1d gets a picture, there is one, and
//! with the `asm` feature of `dav1d-oracle` its samples are the same.
//!
//! The files are made here from the ones in `tests/` by a seeded generator,
//! so each has a number that makes it again. In a debug build the decoder
//! checks that no two borrows of its shared buffers overlap, those of the
//! assembly included.
//!
//! These variables make a longer run of the tests, or of one file:
//!
//! - `DAV1FE_HOSTILE_COUNT`: how many files each test makes;
//! - `DAV1FE_HOSTILE_FIRST`: the number of the first;
//! - `DAV1FE_HOSTILE_LANES`: how many are decoded at the same time;
//! - `DAV1FE_HOSTILE_KEEP`: a directory for the files that fail, and for the
//!   one each lane is at, in case the process ends.

mod files;
mod headers;

use std::{
    alloc::{GlobalAlloc, Layout, System},
    env, fs,
    panic::{AssertUnwindSafe, catch_unwind},
    path::{Path, PathBuf},
    sync::{
        Mutex,
        atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed},
        mpsc,
    },
    time::Duration,
};

use dav1fe::{AlphaOutput, CodedPlanes, DecodeError, EncodeOptions, Samples, encode_rgba8, read};
use rav1d::{PlanarImageComponent, Rav1dError, RowDecoder, Rows, Scratch, Settings};

use files::Image;

/// The most pixels a picture may have. The largest stream has 89,039.
const MAX_PIXELS: u32 = 1 << 17;
/// The most bytes that may be asked for at once. Three planes of that many
/// pixels with 16 bits, or the RGBA of 16 bits, are a megabyte.
const MAX_ALLOCATION: usize = 8 << 20;
/// A decode takes milliseconds; this is for a machine that does much else.
const DEADLINE: Duration = Duration::from_secs(120);
const THREADS: [u16; 2] = [1, 4];

/// The allocator, with a record of the largest allocation.
struct Watched;

static LARGEST: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call goes on to the system's allocator as it is.
unsafe impl GlobalAlloc for Watched {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LARGEST.fetch_max(layout.size(), Relaxed);
        // SAFETY: the caller keeps the rules of this same call.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        LARGEST.fetch_max(layout.size(), Relaxed);
        // SAFETY: as in `alloc`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, old: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        LARGEST.fetch_max(size, Relaxed);
        // SAFETY: as in `alloc`.
        unsafe { System.realloc(old, layout, size) }
    }

    unsafe fn dealloc(&self, old: *mut u8, layout: Layout) {
        // SAFETY: as in `alloc`.
        unsafe { System.dealloc(old, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Watched = Watched;

/// SplitMix64.
pub struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ z >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ z >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ z >> 31
    }

    pub fn below(&mut self, end: u64) -> u64 {
        self.next() % end
    }

    pub fn pick<'a, T>(&mut self, from: &'a [T]) -> &'a T {
        &from[self.below(from.len() as u64) as usize]
    }

    /// Another value for a field of `bits` bits: near the old one, at an end
    /// of what fits, or any.
    pub fn field(&mut self, old: Option<u32>, bits: u32) -> u32 {
        let most = u32::MAX >> (32 - bits);
        let old = old.unwrap_or(0);
        most & match self.below(8) {
            0 => 0,
            1 => most,
            2 => old.wrapping_add(1),
            3 => old.wrapping_sub(1),
            4 => old ^ 1 << self.below(bits.into()),
            5 => 1 << self.below(bits.into()),
            _ => self.next() as u32,
        }
    }
}

fn tests_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests")
}

/// Every AV1 still in `tests/`, with its name.
pub fn streams() -> Vec<(String, Vec<u8>)> {
    let mut streams: Vec<_> = fs::read_dir(tests_dir().join("streams"))
        .unwrap()
        .map(|entry| {
            let path = entry.unwrap().path();
            let name = path.file_stem().unwrap().to_string_lossy().into_owned();
            (name, fs::read(path).unwrap())
        })
        .collect();
    streams.sort();
    let sizes = fs::read(tests_dir().join("sizes.obus")).unwrap();
    let mut rest = &sizes[..];
    while let Some((len, more)) = rest.split_first_chunk() {
        let (still, more) = more.split_at(u32::from_le_bytes(*len) as usize);
        streams.push((format!("size {}", streams.len()), still.to_vec()));
        rest = more;
    }
    streams
}

/// The planes of a picture, one after the other: whether each is alpha, how
/// wide it is in bytes, and its samples.
type Planes = Vec<(bool, usize, Vec<u8>)>;

fn add_rows(joined: &mut Planes, index: usize, alpha: bool, planes: &CodedPlanes<'_>) {
    for (at, plane) in planes.planes().iter().enumerate() {
        let sample = if planes.bit_depth() > 8 { 2 } else { 1 };
        if joined.len() == index + at {
            joined.push((alpha, plane.width() * sample, Vec::new()));
        }
        let out = &mut joined[index + at].2;
        for y in 0..plane.height() {
            for samples in plane.row(y) {
                add_samples(out, samples);
            }
        }
    }
}

fn add_samples(out: &mut Vec<u8>, samples: Samples<'_>) {
    match samples {
        Samples::U8(samples) => out.extend_from_slice(samples),
        Samples::U16(samples) => out.extend(samples.iter().flat_map(|s| s.to_ne_bytes())),
    }
}

/// Decodes a file on every path. Returns why it has no picture.
fn check_file(file: &[u8]) -> Result<(), DecodeError> {
    let still =
        |threads| read(file, u64::from(MAX_PIXELS)).map(|still| still.with_threads(threads));
    let mut seen: Option<Result<(Planes, Vec<u8>), DecodeError>> = None;
    for threads in THREADS {
        let whole = still(threads)
            .and_then(|still| still.decode())
            .and_then(|picture| {
                let mut planes = Planes::new();
                add_rows(&mut planes, 0, false, &picture.color_planes()?);
                if let Some(alpha) = picture.alpha_plane()? {
                    let index = planes.len();
                    add_rows(&mut planes, index, true, &alpha);
                }
                let mut pixels = vec![1; picture.rgba_len()];
                picture.write_rgba(&mut pixels, AlphaOutput::Straight)?;
                Ok((planes, pixels))
            });
        let direct = still(threads).and_then(|still| {
            let mut pixels = vec![2; still.rgba_len()];
            still.write_rgba(&mut pixels, AlphaOutput::Straight)?;
            Ok(pixels)
        });
        let rows = still(threads).and_then(|still| {
            let mut planes = Planes::new();
            still.decode_rows(|rows| {
                let index = if rows.is_alpha() {
                    planes.iter().filter(|plane| !plane.0).count()
                } else {
                    0
                };
                for (at, plane) in rows.planes().iter().enumerate() {
                    if planes.len() == index + at {
                        planes.push((rows.is_alpha(), 0, Vec::new()));
                    }
                    let (_, width, out) = &mut planes[index + at];
                    for y in plane.rows() {
                        let before = out.len();
                        add_samples(out, plane.row(y).expect("a row there is"));
                        *width = out.len() - before;
                    }
                }
                Ok::<_, DecodeError>(())
            })?;
            Ok(planes)
        });
        // A picture whose planes cannot be handed out may still convert.
        match (&whole, &direct, &rows) {
            (Ok((planes, pixels)), Ok(direct), Ok(rows)) => {
                assert!(pixels == direct, "other pixels on {threads} threads");
                assert!(planes == rows, "other rows on {threads} threads");
            }
            (Err(_), _, Err(_)) => {}
            _ => panic!(
                "{threads} threads: {:?} whole, {:?} converted, {:?} in rows",
                whole.as_ref().err(),
                direct.as_ref().err(),
                rows.as_ref().err()
            ),
        }
        match &seen {
            None => seen = Some(whole),
            Some(Ok(seen)) => assert!(
                whole.as_ref().is_ok_and(|whole| whole == seen),
                "not the same on {threads} threads"
            ),
            Some(Err(_)) => assert!(whole.is_err(), "a picture on {threads} threads only"),
        }
    }
    seen.expect("one number of threads").map(|_| ())
}

const COMPONENTS: [PlanarImageComponent; 3] = [
    PlanarImageComponent::Y,
    PlanarImageComponent::U,
    PlanarImageComponent::V,
];

/// Decodes AV1 data with the decoder alone, without the checks of a file, and
/// compares it with dav1d: its samples too, with `compare`.
fn check_stream(av1: &[u8], compare: bool) {
    let mut settings = Settings::new();
    settings.set_frame_size_limit(MAX_PIXELS);
    let options = dav1d_oracle::Options {
        frame_size_limit: MAX_PIXELS,
        ..Default::default()
    };
    let expected = dav1d_oracle::decode(av1, &options);
    let count = expected
        .as_ref()
        .map_or(0, |picture| picture.layout().planes());

    // The planes so far, without what pads their rows.
    let mut planes = vec![Vec::new(); 3];
    let mut add = |rows: &Rows<'_>| {
        for (index, component) in COMPONENTS.into_iter().enumerate().take(count) {
            let plane = expected.as_ref().unwrap().plane(index).unwrap();
            let len = plane.row(0).unwrap().len();
            let stride = rows.stride(component) as usize;
            for row in rows.plane(component).chunks(stride) {
                planes[index].extend_from_slice(&row[..len]);
            }
        }
        true
    };
    let mut in_steps = || -> Result<(), Rav1dError> {
        let mut decoder = RowDecoder::new(av1, &settings)?;
        let mut scratch = Scratch::new()?;
        while decoder.step(&mut scratch, &mut add)? {}
        Ok(())
    };
    let result = in_steps();
    if let Ok(expected) = &expected {
        // Without a feature the last active segment is 0 (section 5.9.14 of the
        // specification), and each segment number is clipped to that one. dav1d
        // takes it for -1 and clips none, so it goes on with numbers that no
        // stream can have, and reads other symbols after them.
        if result.is_err() && headers::has_equal_segments(av1) {
            return;
        }
        assert_eq!(result, Ok(()), "dav1d has a picture");
        for (index, plane_rows) in planes.iter().enumerate().take(count) {
            if !compare {
                break;
            }
            let plane = expected.plane(index).unwrap();
            let wanted: Vec<u8> = (0..plane.height())
                .flat_map(|y| plane.row(y).unwrap())
                .copied()
                .collect();
            assert!(
                *plane_rows == wanted || headers::has_equal_segments(av1),
                "plane {index} is not dav1d's"
            );
        }
    }
}

/// A damaged file, and what was done to it.
struct Damaged {
    says: String,
    /// The AV1 data, when it is one still.
    av1: Option<Vec<u8>>,
    file: Vec<u8>,
}

fn setting(name: &str) -> Option<u64> {
    let value = env::var(format!("DAV1FE_HOSTILE_{name}")).ok()?;
    Some(value.parse().expect("a number"))
}

/// Decodes `count` files that `make` makes from random numbers.
fn run(test: &str, count: u64, make: impl Fn(&mut Random) -> Damaged + Sync) {
    let first = setting("FIRST").unwrap_or(0);
    let end = first + setting("COUNT").unwrap_or(count);
    let lanes = setting("LANES").unwrap_or(2) as usize;
    let keep = env::var_os("DAV1FE_HOSTILE_KEEP").map(PathBuf::from);
    let salt = test.bytes().fold(0xCBF2_9CE4_8422_2325, |hash: u64, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01B3)
    });
    let next = AtomicU64::new(first);
    let pictures = AtomicU64::new(0);
    let failed = Mutex::new(Vec::new());
    let made = |number| {
        make(&mut Random(
            salt ^ u64::wrapping_mul(number, 0xD6E8_FEB8_6659_FD93),
        ))
    };
    let lane = &|index: usize, done: mpsc::Sender<()>| {
        loop {
            let number = next.fetch_add(1, Relaxed);
            if number >= end {
                break;
            }
            let damaged = made(number);
            if let Some(keep) = &keep {
                fs::write(keep.join(format!("{test}-lane-{index}")), &damaged.file).unwrap();
            }
            match catch_unwind(AssertUnwindSafe(|| {
                if let Some(av1) = &damaged.av1 {
                    // On samples out of the range that an encoder makes, dav1d's
                    // portable code and its assembly differ from each other.
                    check_stream(av1, dav1d_oracle::has_assembly());
                }
                check_file(&damaged.file).is_ok()
            })) {
                Ok(true) => _ = pictures.fetch_add(1, Relaxed),
                Ok(false) => {}
                // The message of the panic is out already.
                Err(_) => {
                    println!("{test} {number} failed: {}", damaged.says);
                    if let Some(keep) = &keep {
                        fs::write(keep.join(format!("{test}-{number}.avif")), &damaged.file)
                            .unwrap();
                        if let Some(av1) = &damaged.av1 {
                            fs::write(keep.join(format!("{test}-{number}.obu")), av1).unwrap();
                        }
                    }
                    failed.lock().unwrap().push(number);
                }
            }
            done.send(()).unwrap();
        }
    };
    LARGEST.store(0, Relaxed);
    std::thread::scope(|scope| {
        for index in 0..lanes {
            // One more thread for each lane, to see that it goes on.
            let (done, waits) = mpsc::channel();
            scope.spawn(move || lane(index, done));
            scope.spawn(move || {
                loop {
                    match waits.recv_timeout(DEADLINE) {
                        Ok(()) => {}
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            // There is no way to end a thread that hangs.
                            eprintln!("{test}: no end to one of the last files, lane {index}");
                            std::process::abort();
                        }
                    }
                }
            });
        }
    });
    let failed = failed.into_inner().unwrap();
    let largest = LARGEST.load(Relaxed);
    println!(
        "{test}: {} files, {} with a picture, {} failed; largest allocation {largest} bytes",
        end - first,
        pictures.into_inner(),
        failed.len()
    );
    assert!(failed.is_empty(), "{test}: {failed:?}");
    assert!(largest <= MAX_ALLOCATION, "{largest} bytes at once");
}

/// Changes bytes or bits, mostly where the headers are.
fn overwrite(data: &mut [u8], headers: usize, random: &mut Random) -> String {
    let mut says = String::new();
    for _ in 0..1 + random.below(4) {
        let end = if random.below(3) == 0 {
            data.len()
        } else {
            headers.min(data.len())
        };
        let at = random.below(end as u64) as usize;
        let old = data[at];
        data[at] = if random.below(2) == 0 {
            old ^ 1 << random.below(8)
        } else {
            random.field(Some(old.into()), 8) as u8
        };
        says += &format!("byte {at}: {old} to {}; ", data[at]);
    }
    says
}

/// Damages the AV1 data of a still. `others` is where OBUs of another still
/// can come from.
fn damage(av1: &mut Vec<u8>, others: &[(String, Vec<u8>)], random: &mut Random) -> String {
    let mut obus = headers::split(av1);
    match random.below(16) {
        0..8 => {
            let Some(says) = headers::change(&mut obus, random) else {
                return overwrite(av1, 48, random);
            };
            *av1 = headers::join(&obus);
            if random.below(4) == 0 {
                return says + &overwrite(av1, 48, random);
            }
            says
        }
        8..11 => overwrite(av1, 48, random),
        11 => {
            // At the end of an OBU, or anywhere.
            let mut ends = vec![0];
            for count in 1..obus.len() {
                ends.push(headers::join(&obus[..count]).len());
            }
            let end = if random.below(3) == 0 {
                *random.pick(&ends)
            } else {
                random.below(av1.len() as u64) as usize
            };
            av1.truncate(end);
            format!("cut at {end}")
        }
        12 => {
            // The sizes agree with what is left.
            let obu = random.below(obus.len() as u64) as usize;
            let payload = &mut obus[obu].payload;
            let end = random.below(payload.len() as u64 + 1) as usize;
            payload.truncate(end);
            *av1 = headers::join(&obus);
            format!("OBU {obu} cut at {end}")
        }
        kind => {
            let from = random.below(obus.len() as u64) as usize;
            let to = random.below(obus.len() as u64 + 1) as usize;
            let says = match kind {
                13 => {
                    let obu = obus[from].clone();
                    obus.insert(to, obu);
                    format!("OBU {from} again at {to}")
                }
                14 => {
                    let obu = obus.remove(from);
                    obus.insert(to.min(obus.len()), obu);
                    format!("OBU {from} moved to {to}")
                }
                _ => {
                    let (name, other) = random.pick(others);
                    let other = headers::split(other);
                    let obu = random.pick(&other).clone();
                    let kind = obu.kind;
                    match obus.iter_mut().find(|old| old.kind == kind) {
                        Some(old) if random.below(4) != 0 => *old = obu,
                        _ => obus.insert(to, obu),
                    }
                    format!("OBU of type {kind} from {name}")
                }
            };
            *av1 = headers::join(&obus);
            says
        }
    }
}

/// The size a file must give for `av1` to be decoded at all.
fn size_of(av1: &[u8], otherwise: (u32, u32)) -> (u32, u32) {
    // Damaged OBUs cannot be split.
    catch_quietly(|| headers::sequence_of(&headers::split(av1)))
        .flatten()
        .map_or(otherwise, |header| (header.width, header.height))
}

/// `None` when `f` panics, without a message.
fn catch_quietly<T>(f: impl FnOnce() -> T) -> Option<T> {
    QUIET.set(true);
    let result = catch_unwind(AssertUnwindSafe(f));
    QUIET.set(false);
    result.ok()
}

thread_local! {
    static QUIET: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn quiet_hook() {
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        if !QUIET.get() {
            hook(info);
        }
    }));
}

#[test]
fn damaged_streams_end_in_a_picture_or_an_error() {
    quiet_hook();
    let (streams, sizes): (Vec<_>, Vec<_>) = streams()
        .into_iter()
        .partition(|(name, _)| !name.starts_with("size"));
    run("streams", 2400, |random| {
        let from = if random.below(3) == 0 {
            &sizes
        } else {
            &streams
        };
        let (name, stream) = random.pick(from);
        let mut av1 = stream.clone();
        let mut says = format!("{name}: {}", damage(&mut av1, from, random));
        if random.below(8) == 0
            && catch_quietly(|| headers::split(&av1)).is_some_and(|o| !o.is_empty())
        {
            // The first damage may leave fields that do not fit their OBU.
            let mut twice = av1.clone();
            if let Some(more) = catch_quietly(|| damage(&mut twice, from, random)) {
                av1 = twice;
                says += &format!(", then {more}");
            }
        }
        let size = size_of(&av1, (64, 64));
        Damaged {
            says,
            file: files::file(&Image::single(av1.clone(), size), None, &[]),
            av1: Some(av1),
        }
    });
}

/// Pictures with alpha and grids, whole.
fn whole_files() -> Vec<(Image, Option<Image>, bool)> {
    let still = |name: &str| {
        let av1 = fs::read(tests_dir().join("streams").join(name)).unwrap();
        let size = size_of(&av1, (0, 0));
        (av1, size)
    };
    let mut files = Vec::new();
    // One tile, shown at several places of a grid, or several tiles.
    let grids: &[(&[&str], u8, u8)] = &[
        (&["tiles-420-8.obu"], 1, 1),
        (&["palette-420-10.obu"], 2, 2),
        (&["cdef-400-10.obu"], 3, 1),
        (&["restoration-64-444-8.obu"], 1, 2),
        (&["superres-444-10.obu"], 2, 1),
        (&["grain-444-10.obu"], 2, 2),
        (&["block-copy-444-8.obu"], 2, 1),
    ];
    for &(names, columns, rows) in grids {
        let (av1, tile) = still(names[0]);
        // Subsampled tiles of odd width cannot be put side by side.
        let size = if columns * rows == 1 {
            tile
        } else {
            (
                tile.0 * u32::from(columns) - 3,
                tile.1 * u32::from(rows) - 5,
            )
        };
        let image = Image {
            columns,
            rows,
            tile,
            size,
            tiles: vec![av1; usize::from(columns * rows)],
        };
        files.push((image, None, columns == 2));
    }
    // Tiles from the encoder, with and without alpha. The high ones are
    // decoded in turns.
    let coded = |width: u32, height: u32, salt: u32| {
        let rgba: Vec<u8> = (0..width * height)
            .flat_map(|at| {
                let (x, y) = (at % width, at / width);
                let noise = (at ^ salt).wrapping_mul(0x9E37_79B9) >> 28;
                [x * 2 + noise, y + noise, x ^ y, x * 3 + y].map(|v| v as u8)
            })
            .collect();
        let mut opaque = rgba.clone();
        opaque.iter_mut().skip(3).step_by(4).for_each(|a| *a = 255);
        let file = encode_rgba8(&opaque, width, height, &EncodeOptions::new(9, 60)).unwrap();
        let at = file.windows(4).position(|kind| kind == b"mdat").unwrap();
        file[at + 4..].to_vec()
    };
    for (tile, columns, rows) in [((64, 1000), 2, 1), ((64, 64), 5, 4)] {
        let count = u32::from(columns) * u32::from(rows);
        let image = Image {
            columns,
            rows,
            tile,
            size: (
                tile.0 * u32::from(columns) - 9,
                tile.1 * u32::from(rows) - 7,
            ),
            tiles: (0..count).map(|salt| coded(tile.0, tile.1, salt)).collect(),
        };
        files.push((image.clone(), None, false));
        files.push((image.clone(), Some(image), true));
    }
    let single = Image::single(coded(90, 70, 9), (90, 70));
    files.push((single.clone(), Some(single), true));
    files
}

#[test]
fn damaged_files_end_in_a_picture_or_an_error() {
    quiet_hook();
    let whole = whole_files();
    for (color, alpha, turned) in &whole {
        let shown = if *turned {
            files::views(color.size)
        } else {
            Vec::new()
        };
        assert_eq!(
            check_file(&files::file(color, alpha.as_ref(), &shown)),
            Ok(())
        );
    }
    run("files", 800, |random| {
        let (color, alpha, turned) = random.pick(&whole);
        let (mut color, mut alpha) = (color.clone(), alpha.clone());
        let shown = if *turned {
            files::views(color.size)
        } else {
            Vec::new()
        };
        let mut says = String::new();
        let kind = random.below(8);
        if kind < 3 {
            // One tile is damaged, and the others are not.
            let image = match &mut alpha {
                Some(alpha) if random.below(2) == 0 => alpha,
                _ => &mut color,
            };
            let index = random.below(image.tiles.len() as u64) as usize;
            let others = [(String::from("it"), image.tiles[0].clone())];
            says = format!("tile {index}: ");
            says += &damage(&mut image.tiles[index], &others, random);
        }
        let mut file = files::file(&color, alpha.as_ref(), &shown);
        if kind > 1 {
            says += &files::change(&mut file, random);
        }
        if kind == 7 {
            let end = random.below(file.len() as u64) as usize;
            file.truncate(end);
            says += &format!("cut at {end}");
        }
        Damaged {
            says,
            av1: None,
            file,
        }
    });
}

/// Files that a decode once failed on.
#[test]
fn files_found_before_end_in_a_picture_or_an_error() {
    for entry in fs::read_dir(tests_dir().join("hostile/found")).unwrap() {
        let path = entry.unwrap().path();
        println!("{}", path.display());
        let bytes = fs::read(&path).unwrap();
        if path.extension().is_some_and(|extension| extension == "obu") {
            check_stream(&bytes, true);
            let size = size_of(&bytes, (64, 64));
            _ = check_file(&files::file(&Image::single(bytes, size), None, &[]));
        } else {
            _ = check_file(&bytes);
        }
    }
}
