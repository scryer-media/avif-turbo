//! Pictures that come a few rows at a time give the files of whole ones.

use super::{workers::Workers, *};
use crate::{Channel, Layout, Samples, SamplesMut};

#[derive(Clone, Copy, Debug)]
enum Alpha {
    Opaque,
    /// Partly transparent beside fully transparent, below some opaque rows.
    From(u32),
    /// Partly transparent only, which leaves the colour as it is.
    Veil(u32),
    /// One pixel of the last row.
    Last,
}

fn card(width: u32, height: u32, alpha: Alpha) -> Vec<u8> {
    let mut state = 77u32;
    let mut out = Vec::new();
    for y in 0..height {
        for x in 0..width {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = state >> 24;
            let a = match alpha {
                Alpha::From(row) if y >= row => match (x / 5 + y / 7) % 4 {
                    0 => 0,
                    1 => noise,
                    _ => 255,
                },
                Alpha::Veil(row) if y >= row => 100 + noise % 100,
                Alpha::Last if (x, y) == (width - 1, height - 1) => 0,
                _ => 255,
            };
            out.extend([x + noise / 9, y * 2 + noise / 5, x ^ y, a].map(|v| v as u8));
        }
    }
    out
}

/// Encodes `rgba` from its rows, and holds what is asked for to what the
/// documentation says of it.
fn by_rows(rgba: &[u8], width: u32, height: u32, options: &EncodeOptions<'_>) -> Vec<u8> {
    let row = width as usize * 4;
    let mut next = 0;
    let file = encode_rgba8_rows(width, height, options, |rows, out| {
        assert_eq!(rows.start, next);
        assert!(!rows.is_empty() && rows.len() <= 64);
        assert_eq!(out.len(), rows.len() * row);
        next = rows.end;
        out.copy_from_slice(&rgba[rows.start as usize * row..rows.end as usize * row]);
        Ok::<_, EncodeError>(())
    });
    assert_eq!(next, height);
    file.expect("encodes")
}

/// Encodes `rgba` from its rows, which are asked for more than once, and gives
/// how often.
fn rereading(
    rgba: &[u8],
    width: u32,
    height: u32,
    options: &EncodeOptions<'_>,
) -> (Vec<u8>, usize) {
    let row = width as usize * 4;
    let (mut next, mut passes) = (height, 0);
    let file = encode_rgba8_reread(width, height, options, |rows, out| {
        if next == height {
            next = 0;
            passes += 1;
        }
        assert_eq!(rows.start, next);
        assert!(!rows.is_empty() && rows.len() <= 64);
        next = rows.end;
        out.copy_from_slice(&rgba[rows.start as usize * row..rows.end as usize * row]);
        Ok::<_, EncodeError>(())
    });
    assert_eq!(next, height);
    (file.expect("encodes"), passes)
}

/// Tiles coded one row of them at a time are those of the picture that is all
/// there, whichever thread codes them.
#[test]
fn rows_of_tiles_give_the_file_of_the_whole_picture() {
    let (width, height) = (701, 1003);
    let pools = [1, 3].map(|threads| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
        pool.build().expect("a pool")
    });
    for alpha in [
        Alpha::Opaque,
        Alpha::From(0),
        Alpha::From(129),
        Alpha::Veil(500),
        Alpha::Last,
    ] {
        let rgba = card(width, height, alpha);
        for speed in 4..=10 {
            // All shapes with tallied seams and without, the rest for one.
            if !matches!(alpha, Alpha::Opaque) && ![4, 10].contains(&speed) {
                continue;
            }
            let case = format!("{alpha:?}, speed {speed}");
            let options = EncodeOptions::new(speed, 70).with_threads(3);
            let whole = by_rows(&rgba, width, height, &options);
            for pool in &pools {
                let threads = pool.current_num_threads();
                let options = options.with_threads(threads as u16);
                let (file, passes) = pool.install(|| rereading(&rgba, width, height, &options));
                assert!(file == whole, "{case}, {threads} threads");
                let expected = match alpha {
                    Alpha::Opaque => 2,
                    _ => 3,
                };
                assert_eq!(passes, expected, "{case}");
                let slice = pool.install(|| encode_rgba8(&rgba, width, height, &options));
                assert!(slice.expect(&case) == whole, "{case}, {threads} threads");
            }
        }
    }
}

/// Speed 3 takes larger tiles, so only a large picture has rows of them.
#[test]
fn speed_3_reads_again() {
    let (width, height) = (1024, 2112);
    let rgba = [90, 120, 150, 255].repeat((width * height) as usize);
    for quality in [55, 56] {
        let options = EncodeOptions::new(3, quality);
        let (file, passes) = rereading(&rgba, width, height, &options);
        assert!(file == by_rows(&rgba, width, height, &options));
        assert_eq!(passes, 2, "quality {quality}");
    }
}

#[test]
fn rows_give_the_file_of_the_whole_picture() {
    let sizes = [
        (1, 1),
        (1, 65),
        (67, 1),
        (63, 64),
        (75, 129),
        (250, 375),
        (641, 363),
    ];
    // First transparent rows on, before and after the edges of the bands.
    let shapes = [
        Alpha::Opaque,
        Alpha::From(0),
        Alpha::From(1),
        Alpha::From(63),
        Alpha::From(64),
        Alpha::From(65),
        Alpha::From(100),
        Alpha::Veil(0),
        Alpha::Veil(64),
        Alpha::Last,
    ];
    for (width, height) in sizes {
        for (index, alpha) in shapes.into_iter().enumerate() {
            let rgba = card(width, height, alpha);
            // Every speed on some pictures, and the fastest on all of them.
            let slow = [Some(4), Some(7), None][index % 3];
            for speed in slow.into_iter().chain([10]) {
                let case = format!("{width}x{height} {alpha:?}, speed {speed}");
                let options = EncodeOptions::new(speed, 80);
                let rows = by_rows(&rgba, width, height, &options);
                let borrowed = encode_rgba8(&rgba, width, height, &options).expect(&case);
                assert!(rows == borrowed, "{case}");
                let owned = encode_rgba8(rgba.clone(), width, height, &options).expect(&case);
                assert!(owned == borrowed, "{case}, owned");
                let (file, _) = rereading(&rgba, width, height, &options);
                assert!(file == borrowed, "{case}, read again");
            }
        }
    }
}

/// The planes of a banded picture are those the conversion and the clean-up
/// of the whole picture give.
#[test]
fn planes_are_those_of_the_whole_picture() {
    use super::{clean::reference::reference_clean, still::ycbcr};
    for (width, height) in [(9, 1), (31, 64), (40, 65), (33, 200)] {
        for alpha in [
            Alpha::Opaque,
            Alpha::From(0),
            Alpha::From(1),
            Alpha::From(63),
            Alpha::From(64),
            Alpha::From(65),
            Alpha::Veil(64),
            Alpha::Last,
        ] {
            let rgba = card(width, height, alpha);
            let (w, h) = (width as usize, height as usize);
            let raw = rgba.as_chunks::<4>().0;
            let colors: Vec<[u8; 3]> = reference_clean(&rgba, w, h)
                .unwrap_or_else(|| raw.iter().map(|px| [px[0], px[1], px[2]]).collect());
            let mut source = Whole {
                rgba: &rgba,
                width: w,
            };
            let options = EncodeOptions::new(10, 80);
            let picture = rgba::gather(&mut source, (w, h), 1, &options, &Workers::Caller).unwrap();
            for (at, &[r, g, b]) in colors.iter().enumerate() {
                let (x, y) = (at % w, at / w);
                let got = picture
                    .color
                    .planes
                    .each_ref()
                    .map(|p| p.data[y * p.cfg.stride + x]);
                assert_eq!(got, ycbcr(r, g, b), "{width}x{height} {alpha:?} {x},{y}");
            }
            assert_eq!(picture.alpha().is_some(), !rgba::is_opaque(&rgba));
            if let Some(alpha) = picture.alpha() {
                let plane = &alpha.planes[0];
                for (at, px) in raw.iter().enumerate() {
                    assert_eq!(plane.data[at / w * plane.cfg.stride + at % w], px[3]);
                }
            }
        }
    }
}

#[test]
fn rows_of_planes_give_the_file_of_the_planes() {
    planes_by_rows(75, 131, &[8, 10, 12], 1);
    // Rows of tiles are coded from planes that can be read again here.
    planes_by_rows(701, 603, &[8, 10], 2);
}

/// `times` is how often the rows are asked for where they may be more than once.
fn planes_by_rows(width: u32, height: u32, depths: &[u8], times: usize) {
    let cicp = Cicp::new(1, 13, 6, true);
    for &depth in depths {
        for layout in [Layout::I400, Layout::I420, Layout::I422, Layout::I444] {
            for with_alpha in [false, true] {
                let case = format!("{depth}-bit {layout:?}, alpha {with_alpha}");
                let sample = |channel: Channel, x: usize, y: usize| {
                    let level = 30 + (x * 2 + y + 50 * channel as usize) % 190;
                    ((level << (depth - 8)) + x % (1 << (depth - 8))) as u16
                };
                let channels: Vec<_> = (layout.channels().iter().copied())
                    .chain([Channel::Alpha])
                    .collect();
                let wide: Vec<Vec<u16>> = (channels.iter())
                    .map(|&channel| {
                        let (w, h) = layout.plane_size(channel, width, height).unwrap();
                        (0..h as usize)
                            .flat_map(|y| (0..w as usize).map(move |x| sample(channel, x, y)))
                            .collect()
                    })
                    .collect();
                let narrow: Vec<Vec<u8>> = (wide.iter())
                    .map(|plane| plane.iter().map(|&v| v as u8).collect())
                    .collect();
                let planes: Vec<_> = (channels.iter().enumerate())
                    .map(|(at, &channel)| {
                        let (w, _) = layout.plane_size(channel, width, height).unwrap();
                        let samples = match depth {
                            8 => Samples::U8(&narrow[at]),
                            _ => Samples::U16(&wide[at]),
                        };
                        InputPlane::new(samples, w as usize)
                    })
                    .collect();
                let (alpha, color) = planes.split_last().unwrap();
                let mut image = PlanarImage::new(width, height, layout, depth, cicp, color);
                let mut format = PlanarFormat::new(width, height, layout, depth, cicp);
                if with_alpha {
                    image = image.with_alpha(*alpha);
                    format = format.with_alpha();
                }
                let options = EncodeOptions::new(10, 80);
                let whole = encode_planes(&image, &options).expect(&case);
                let (mut next, mut passes) = (height, 0);
                let mut fill = |rows: &mut InputRows<'_>| {
                    if next == height {
                        next = 0;
                        passes += 1;
                    }
                    assert_eq!(rows.rows().start, next);
                    next = rows.rows().end;
                    assert_eq!(rows.plane_mut(Channel::Alpha).is_some(), with_alpha);
                    for plane in rows.planes_mut() {
                        let channel = plane.channel();
                        assert!(plane.row_mut(plane.rows().end).is_none());
                        for y in plane.rows() {
                            match plane.row_mut(y).unwrap() {
                                SamplesMut::U8(row) => (row.iter_mut().enumerate())
                                    .for_each(|(x, out)| *out = sample(channel, x, y) as u8),
                                SamplesMut::U16(row) => (row.iter_mut().enumerate())
                                    .for_each(|(x, out)| *out = sample(channel, x, y)),
                            }
                        }
                    }
                    Ok::<_, EncodeError>(())
                };
                let rows = encode_planes_rows(&format, &options, &mut fill);
                assert!(rows.expect(&case) == whole, "{case}");
                let again = encode_planes_reread(&format, &options, &mut fill);
                assert!(again.expect(&case) == whole, "{case}, read again");
                assert_eq!((next, passes), (height, 1 + times), "{case}");
            }
        }
    }
}

#[derive(Debug, PartialEq)]
enum Failure {
    Encode(EncodeError),
    Source,
}

impl From<EncodeError> for Failure {
    fn from(error: EncodeError) -> Self {
        Self::Encode(error)
    }
}

#[test]
fn a_source_that_fails_is_not_asked_again() {
    let options = EncodeOptions::new(10, 80);
    let mut calls = 0;
    let stopped = encode_rgba8_rows(20, 200, &options, |rows, _| {
        calls += 1;
        if rows.start < BAND_ROWS as u32 {
            Ok(())
        } else {
            Err(Failure::Source)
        }
    });
    assert_eq!((stopped, calls), (Err(Failure::Source), 2));

    // Whichever time the rows are asked for.
    let rgba = card(400, 601, Alpha::From(300));
    let bands = 601_usize.div_ceil(BAND_ROWS);
    for stop in [1, bands, bands + 3, 2 * bands + 1, 2 * bands + 9] {
        let mut calls = 0;
        let stopped = encode_rgba8_reread(400, 601, &options, |rows, out| {
            calls += 1;
            if calls == stop {
                return Err(Failure::Source);
            }
            out.copy_from_slice(&rgba[rows.start as usize * 1600..rows.end as usize * 1600]);
            Ok(())
        });
        assert_eq!((stopped, calls), (Err(Failure::Source), stop));
    }

    let format = PlanarFormat::new(20, 200, Layout::I400, 10, Cicp::new(1, 13, 6, true));
    let mut calls = 0;
    let stopped = encode_planes_rows(&format, &options, |_| {
        calls += 1;
        Err(Failure::Source)
    });
    assert_eq!((stopped, calls), (Err(Failure::Source), 1));

    // A sample that is too large is found with the rows it is in.
    let mut calls = 0;
    let refused = encode_planes_rows(&format, &options, |rows| {
        calls += 1;
        if let SamplesMut::U16(samples) = rows.planes_mut()[0].samples_mut() {
            samples.fill(1023 + u16::from(calls == 2));
        }
        Ok::<_, Failure>(())
    });
    let plane = Channel::Luma;
    let error = Failure::Encode(EncodeError::SampleValue { plane });
    assert_eq!((refused, calls), (Err(error), 2));
}

#[test]
fn what_is_refused_is_refused_before_a_row_is_asked_for() {
    let refusal = |width, height, options: EncodeOptions<'_>| {
        encode_rgba8_rows(width, height, &options, |_, _| -> Result<(), EncodeError> {
            panic!("asked for a row")
        })
    };
    let good = EncodeOptions::new(6, 80);
    for (width, height) in [(0, 5), (5, 0), (65_536, 1), (20_000, 20_000)] {
        let error = EncodeError::Dimensions { width, height };
        assert_eq!(refusal(width, height, good), Err(error));
    }
    let error = EncodeError::Speed(0);
    assert_eq!(refusal(5, 5, EncodeOptions::new(0, 80)), Err(error));
    let error = EncodeError::Quality(0);
    assert_eq!(refusal(5, 5, EncodeOptions::new(6, 0)), Err(error));
    let format = PlanarFormat::new(5, 5, Layout::I420, 9, Cicp::new(1, 13, 6, true));
    let refused = encode_planes_rows(&format, &good, |_| -> Result<(), EncodeError> {
        panic!("asked for a row")
    });
    assert_eq!(refused, Err(EncodeError::BitDepth(9)));
}
