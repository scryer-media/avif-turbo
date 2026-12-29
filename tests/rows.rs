//! Holds the rows that [`avif_turbo::dec::decode_rows`] gives to the pictures that
//! [`avif_turbo::dec::Decoder`] makes of the same conformance streams.

#[path = "stills/streams.rs"]
mod streams;
#[allow(dead_code)]
#[path = "stills/vectors.rs"]
mod vectors;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::thread;

use avif_turbo::dec::{
    Decoder, Picture, PixelLayout, PlanarImageComponent, Rav1dError, RowDecoder, Rows, Scratch,
    Settings, decode_picture, decode_rows,
};

use crate::vectors::VECTORS;

const COMPONENTS: [PlanarImageComponent; 3] = [
    PlanarImageComponent::Y,
    PlanarImageComponent::U,
    PlanarImageComponent::V,
];

/// The streams with vectors, and the temporal units those are for.
fn units() -> impl Iterator<Item = (String, Vec<u8>)> {
    let mut by_path: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for vector in VECTORS {
        by_path.entry(vector.path).or_default().push(vector.unit);
    }
    by_path.into_iter().flat_map(|(path, wanted)| {
        let file = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/dav1d-test-data")
            .join(path);
        let units = streams::temporal_units(path, &std::fs::read(file).unwrap());
        wanted
            .into_iter()
            .map(move |unit| (format!("{path} unit {unit}"), units[unit].clone()))
    })
}

fn decode(data: &[u8], settings: &Settings) -> Picture {
    let mut decoder = Decoder::with_settings(settings).unwrap();
    match decoder.send_data(data.into()) {
        Ok(()) | Err(Rav1dError::TryAgain) => {}
        Err(error) => panic!("{error}"),
    }
    decoder.get_picture().unwrap()
}

/// The bytes in a row of a plane, and by how much its rows are subsampled.
fn shape(
    component: PlanarImageComponent,
    width: u32,
    depth: usize,
    layout: PixelLayout,
) -> (usize, u32) {
    let (ss_hor, ss_ver) = match (component, layout) {
        (PlanarImageComponent::Y, _) | (_, PixelLayout::I444) => (0, 0),
        (_, PixelLayout::I420) => (1, 1),
        (_, PixelLayout::I422) => (1, 0),
        (_, PixelLayout::I400) => return (0, 0),
    };
    let samples = (width as usize + ss_hor) >> ss_hor;
    (samples * depth.div_ceil(8), ss_ver)
}

/// Whether the samples of `rows` are those of `picture`.
fn same_samples(rows: &Rows<'_>, picture: &Picture) -> bool {
    let kind = (rows.width(), rows.height(), rows.bit_depth());
    assert_eq!(
        kind,
        (picture.width(), picture.height(), picture.bit_depth())
    );
    assert_eq!(rows.pixel_layout(), picture.pixel_layout());
    COMPONENTS.into_iter().all(|component| {
        let (len, ss_ver) = shape(component, kind.0, kind.2, rows.pixel_layout());
        if len == 0 {
            return rows.plane(component).is_empty();
        }
        let range = rows.rows();
        let (start, end) = (range.start >> ss_ver, (range.end + ss_ver) >> ss_ver);
        let stride = rows.stride(component) as usize;
        assert_eq!(rows.plane(component).len(), (end - start) as usize * stride);
        let expected = picture.plane(component);
        let expected = expected.chunks(picture.stride(component) as usize);
        rows.plane(component)
            .chunks(stride)
            .zip(expected.skip(start as usize))
            .all(|(actual, expected)| actual[..len] == expected[..len])
    })
}

/// The streams are shared out over this many tests, which run side by side.
/// As one test they took longer than all the others of the crate together.
const PARTS: usize = 8;

/// Every unit whose place in [`units`] leaves `part` when divided by [`PARTS`].
fn rows_are_those_of_the_picture(part: usize) {
    let mut in_parts = 0;
    let mut wrong = Vec::new();
    let units = units().enumerate().filter(|(at, _)| at % PARTS == part);
    for (_, (name, data)) in units {
        for (apply_grain, n_threads) in [(false, 1), (true, 1), (false, 4)] {
            let mut settings = Settings::new();
            settings.set_apply_grain(apply_grain);
            settings.set_n_threads(n_threads).unwrap();
            let picture = decode(&data, &settings);
            let (mut next, mut calls, mut same) = (0, 0, true);
            let result = decode_rows(&data, &settings, &mut |rows| {
                same &= rows.rows().start == next && same_samples(rows, &picture);
                next = rows.rows().end;
                calls += 1;
                true
            });
            if result.is_err() || next != picture.height() || !same {
                wrong.push(format!(
                    "{name}, grain {apply_grain}, {n_threads} threads: {result:?}"
                ));
            }
            in_parts += u32::from(calls > 1);
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert!(
        in_parts > 500 / PARTS as u32,
        "only {in_parts} pictures came in parts"
    );
}

macro_rules! rows_are_those_of_the_picture {
    ($($name:ident: $part:expr,)*) => {
        $(
            #[test]
            fn $name() {
                rows_are_those_of_the_picture($part);
            }
        )*
        const _: () = assert!([$($part),*].len() == PARTS);
    };
}

rows_are_those_of_the_picture! {
    rows_are_those_of_the_picture_1: 0,
    rows_are_those_of_the_picture_2: 1,
    rows_are_those_of_the_picture_3: 2,
    rows_are_those_of_the_picture_4: 3,
    rows_are_those_of_the_picture_5: 4,
    rows_are_those_of_the_picture_6: 5,
    rows_are_those_of_the_picture_7: 6,
    rows_are_those_of_the_picture_8: 7,
}

/// Pictures of several tiles, by rows and as a whole, on more and on fewer threads
/// than there are tiles, many times: threads meet in another order each time.
#[cfg(not(target_family = "wasm"))]
#[test]
fn threads_give_the_samples_of_one_however_they_meet() {
    /// What holds the calling thread up now and then, so that the others have
    /// to wait for rows to be given away.
    const PAUSE: std::time::Duration = std::time::Duration::from_micros(200);
    const ROUNDS: u32 = 12;
    let one_thread = Settings::new();
    for (path, unit) in [
        // Tiles across by tiles down, and what superblock rows they have.
        ("8-bit/features/section5.obu", 0), // 3x3, 5 in a ring of 4
        ("8-bit/features/non_uniform_tiling.ivf", 0), // 1x4, 5 in a ring of 4
        ("8-bit/data/00000079.ivf", 0),     // 6x5, 5 in a ring of 4
        ("8-bit/data/00000237.ivf", 0),     // 5x4, 4
        ("8-bit/data/00000071.ivf", 0),     // 6x2, 5
        ("10-bit/argon/test5606.obu", 0),   // 1x6, 6 in a ring of 4
        ("12-bit/argon/test15549_5522_4902.obu", 0), // 2x2, 3
        ("multi-bit/argon/test10100_579_8614.obu", 12), // 2x4, 12
        // With loop restoration, the last one also with super-resolution.
        ("8-bit/data/00000017.ivf", 0), // 1x1, 5 in a ring of 4
        ("10-bit/film_grain/av1-1-b10-23-film_grain-50.ivf", 0), // 1x1, 5 in a ring of 4
        ("8-bit/data/00000846.ivf", 0), // 3x1, 4
    ] {
        let file = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/dav1d-test-data")
            .join(path);
        let data = &streams::temporal_units(path, &std::fs::read(file).unwrap())[unit];
        let picture = &decode(data, &one_thread);
        // All at the same time, so that threads also lose the processor.
        thread::scope(|scope| {
            for n_threads in [2, 3, 4, 8] {
                scope.spawn(move || {
                    let mut settings = Settings::new();
                    settings.set_n_threads(n_threads).unwrap();
                    for round in 0..ROUNDS {
                        let name = format!("{path}, {n_threads} threads, round {round}");
                        let (mut next, mut same) = (0, true);
                        let result = decode_rows(data, &settings, &mut |rows| {
                            same &= rows.rows().start == next && same_samples(rows, picture);
                            next = rows.rows().end;
                            if round % 3 == 2 {
                                thread::sleep(PAUSE);
                            }
                            true
                        });
                        assert_eq!((result, next), (Ok(()), picture.height()), "{name}");
                        assert!(same, "{name}");
                    }
                    let whole = decode(data, &settings);
                    for component in COMPONENTS {
                        let kind = (whole.width(), whole.bit_depth(), whole.pixel_layout());
                        let (len, _) = shape(component, kind.0, kind.1, kind.2);
                        if len == 0 {
                            continue;
                        }
                        let rows = |picture: &Picture| {
                            let stride = picture.stride(component) as usize;
                            let plane = picture.plane(component);
                            let rows = plane.chunks(stride).map(|row| row[..len].to_vec());
                            rows.collect::<Vec<_>>()
                        };
                        assert!(rows(&whole) == rows(picture), "{path}, {n_threads} threads");
                    }
                });
            }
        });
    }
}

/// Small stills whose sides end at every place in a superblock that the filters treat
/// differently, with CDEF, loop restoration, super-resolution or all of them on.
/// The first of them have few superblock rows, which are all held,
/// and the others more than that.
#[test]
fn stills_of_all_sizes_are_the_same_on_threads() {
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/sizes.obus");
    let file = std::fs::read(file).unwrap();
    let mut rest = &file[..];
    let mut stills = Vec::new();
    while let Some((len, more)) = rest.split_first_chunk() {
        let (still, more) = more.split_at(u32::from_le_bytes(*len) as usize);
        stills.push(still);
        rest = more;
    }
    assert_eq!(stills.len(), 256);

    let wrong = Mutex::new(Vec::new());
    let next = AtomicUsize::new(0);
    let work = || {
        while let Some(data) = stills.get(next.fetch_add(1, Relaxed)) {
            let picture = decode(data, &Settings::new());
            for n_threads in [1, 2, 3, 4, 8] {
                let mut settings = Settings::new();
                settings.set_n_threads(n_threads).unwrap();
                let (mut next, mut same) = (0, true);
                let result = decode_rows(data, &settings, &mut |rows| {
                    same &= rows.rows().start == next && same_samples(rows, &picture);
                    next = rows.rows().end;
                    true
                });
                if result.is_err() || next != picture.height() || !same {
                    wrong.lock().unwrap().push(format!(
                        "{}x{}, {} bits, {:?}, {n_threads} threads",
                        picture.width(),
                        picture.height(),
                        picture.bit_depth(),
                        picture.pixel_layout(),
                    ));
                }
            }
        }
    };
    thread::scope(|scope| {
        // WebAssembly has the calling thread only.
        for _ in 1..if cfg!(target_family = "wasm") { 1 } else { 4 } {
            scope.spawn(work);
        }
        work();
    });
    let wrong = wrong.into_inner().unwrap();
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// Pictures of different kinds, decoded in turns with one [`Scratch`].
#[test]
fn pictures_decoded_in_turns_are_those_decoded_alone() {
    let settings = Settings::new();
    // Every fifth, for time.
    let units: Vec<_> = units().step_by(5).collect();
    let mut in_parts = 0;
    for units in units.chunks(6) {
        let mut scratch = Scratch::new().unwrap();
        let mut decoders: Vec<_> = (units.iter())
            .map(|(name, data)| {
                let decoder = RowDecoder::new(data, &settings).unwrap();
                in_parts += u32::from(decoder.gives_parts());
                (name, decoder, decode(data, &settings), 0)
            })
            .collect();
        while !decoders.is_empty() {
            decoders.retain_mut(|(name, decoder, picture, next)| {
                let more = decoder.step(&mut scratch, &mut |rows| {
                    assert_eq!(rows.rows().start, *next, "{name}");
                    assert!(same_samples(rows, picture), "{name}");
                    *next = rows.rows().end;
                    true
                });
                let more = more.unwrap();
                assert_eq!(more, *next != picture.height(), "{name}");
                more
            });
        }
    }
    assert!(in_parts > 50, "only {in_parts} pictures came in parts");
}

#[test]
fn a_picture_is_decoded_from_borrowed_data() {
    let (name, data) = units().next().unwrap();
    let settings = Settings::new();
    let expected = decode(&data, &settings);
    let picture = decode_picture(&data, &settings).unwrap();
    for component in COMPONENTS {
        assert!(
            picture.plane(component) == expected.plane(component),
            "{name}"
        );
    }
}

#[test]
fn rows_stop_when_asked_and_data_without_a_picture_has_none() {
    let settings = Settings::new();
    let (name, data) = units()
        .find(|(_, data)| decode(data, &settings).height() > 128)
        .unwrap();
    let mut calls = 0;
    let result = decode_rows(&data, &settings, &mut |_| {
        calls += 1;
        false
    });
    assert_eq!((result, calls), (Err(Rav1dError::Stopped), 1), "{name}");

    let mut unused = |_: &Rows<'_>| -> bool { unreachable!() };
    // A temporal delimiter alone.
    let result = decode_rows(&[0x12, 0], &settings, &mut unused);
    assert_eq!(result, Err(Rav1dError::TryAgain));
    let result = decode_rows(&[], &settings, &mut unused);
    assert_eq!(result, Err(Rav1dError::InvalidArgument));
}
