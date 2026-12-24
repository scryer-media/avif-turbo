//! What the encoder writes, read back with dav1d.

use aom_oracle::{
    BUILT, COMMIT, Color, Error, Layout, Options, Picture, Samples, Tools, VERSION, encode,
    encode_with, library_version,
};

const WIDTH: u32 = 75;
const HEIGHT: u32 = 53;

/// Gradients in every plane, with `max` the largest sample.
fn planes(layout: Layout, max: u32) -> Vec<Vec<u16>> {
    let chroma = match layout {
        Layout::I400 => vec![],
        Layout::I420 => vec![(WIDTH.div_ceil(2), HEIGHT.div_ceil(2)); 2],
        Layout::I422 => vec![(WIDTH.div_ceil(2), HEIGHT); 2],
        Layout::I444 => vec![(WIDTH, HEIGHT); 2],
    };
    [(WIDTH, HEIGHT)]
        .into_iter()
        .chain(chroma)
        .enumerate()
        .map(|(index, (width, height))| {
            let pixels = (0..height).flat_map(|y| (0..width).map(move |x| (x, y)));
            let value = |(x, y)| match index {
                0 => x * max / width,
                1 => y * max / height,
                _ => (x + y) * max / (width + height),
            };
            pixels.map(|pixel| value(pixel) as u16).collect()
        })
        .collect()
}

fn encoded(layout: Layout, bit_depth: u32, options: &Options) -> Vec<u8> {
    let planes = planes(layout, (1 << bit_depth) - 1);
    let narrow: Vec<Vec<u8>> = planes
        .iter()
        .map(|plane| plane.iter().map(|&sample| sample as u8).collect())
        .collect();
    let narrow: Vec<&[u8]> = narrow.iter().map(Vec::as_slice).collect();
    let wide: Vec<&[u16]> = planes.iter().map(Vec::as_slice).collect();
    let picture = Picture {
        width: WIDTH,
        height: HEIGHT,
        layout,
        samples: match bit_depth {
            8 => Samples::Eight(&narrow),
            10 => Samples::Ten(&wide),
            _ => Samples::Twelve(&wide),
        },
        color: Color {
            primaries: 1,
            transfer: 13,
            matrix: 6,
            full_range: true,
        },
    };
    encode(&picture, options).expect("the picture encodes")
}

#[test]
#[cfg_attr(not(libaom), ignore = "LIBAOM_SOURCE is not set")]
fn writes_stills_dav1d_reads_back() {
    let layouts = [
        (Layout::I400, dav1d_oracle::Layout::I400),
        (Layout::I420, dav1d_oracle::Layout::I420),
        (Layout::I422, dav1d_oracle::Layout::I422),
        (Layout::I444, dav1d_oracle::Layout::I444),
    ];
    for bit_depth in [8, 10, 12] {
        for (layout, expected_layout) in layouts {
            // Lossless, so the samples have to be the very same.
            let options = Options {
                cq_level: 0,
                cpu_used: 9,
                ..Options::default()
            };
            let obus = encoded(layout, bit_depth, &options);
            let picture = dav1d_oracle::decode(&obus, &dav1d_oracle::Options::default())
                .expect("dav1d decodes the still");
            assert_eq!(
                (picture.width(), picture.height()),
                (WIDTH as usize, HEIGHT as usize)
            );
            assert_eq!(picture.layout(), expected_layout);
            assert_eq!(picture.bit_depth(), bit_depth as i32);
            let color = picture.color();
            assert_eq!((color.primaries, color.transfer, color.matrix), (1, 13, 6));
            assert!(color.full_range);
            for (index, expected) in planes(layout, (1 << bit_depth) - 1).iter().enumerate() {
                let plane = picture.plane(index).expect("the layout has this plane");
                assert!(
                    plane.samples() == *expected,
                    "{bit_depth}-bit {layout:?}: plane {index} differs"
                );
            }
        }
    }
}

#[test]
#[cfg_attr(not(libaom), ignore = "LIBAOM_SOURCE is not set")]
fn follows_the_level_and_the_threads() {
    let size = |cq_level, threads, tiles| {
        let options = Options {
            cq_level,
            threads,
            cpu_used: 9,
            tile_columns_log2: tiles,
            tile_rows_log2: tiles,
        };
        let obus = encoded(Layout::I444, 8, &options);
        dav1d_oracle::decode(&obus, &dav1d_oracle::Options::default()).expect("it decodes");
        obus.len()
    };
    assert!(size(10, 1, 0) > size(60, 1, 0));
    assert!(size(30, 2, 1) > 0);
}

#[test]
fn refuses_what_breaks_its_rules() {
    let luma = [0; 6];
    let chroma = [0; 2];
    let picture = |width, height, layout, samples| Picture {
        width,
        height,
        layout,
        samples,
        color: Color::default(),
    };
    let refused = |picture: Picture<'_>, options: Options| {
        encode(&picture, &options).expect_err("the input breaks a rule")
    };
    let options = Options::default();
    let grey: [&[u8]; 1] = [&luma];
    let color: [&[u8]; 3] = [&luma, &chroma, &chroma[..1]];
    let eight = Samples::Eight(&grey);
    assert_eq!(
        refused(picture(0, 2, Layout::I400, eight), options),
        Error::Size
    );
    assert_eq!(
        refused(picture(65_537, 2, Layout::I400, eight), options),
        Error::Size
    );
    assert_eq!(
        refused(picture(3, 3, Layout::I400, eight), options),
        Error::Planes
    );
    assert_eq!(
        refused(picture(3, 2, Layout::I444, eight), options),
        Error::Planes
    );
    let color = Samples::Eight(&color);
    assert_eq!(
        refused(picture(3, 2, Layout::I420, color), options),
        Error::Planes
    );

    let wide: [&[u16]; 1] = [&[0, 1, 2, 3, 4, 1024]];
    let ten = Samples::Ten(&wide);
    assert_eq!(
        refused(picture(3, 2, Layout::I400, ten), options),
        Error::Sample
    );

    for options in [
        Options {
            threads: 0,
            ..options
        },
        Options {
            threads: 65,
            ..options
        },
        Options {
            cq_level: 64,
            ..options
        },
        Options {
            cpu_used: 10,
            ..options
        },
        Options {
            tile_columns_log2: 7,
            ..options
        },
        Options {
            tile_rows_log2: 7,
            ..options
        },
    ] {
        assert_eq!(
            refused(picture(3, 2, Layout::I400, eight), options),
            Error::Options
        );
    }
}

#[test]
fn names_the_libaom_it_builds() {
    assert_eq!(COMMIT.len(), 40);
    assert!(COMMIT.bytes().all(|byte| byte.is_ascii_hexdigit()));
    assert_eq!(library_version().is_some(), BUILT);
    if let Some(version) = library_version() {
        assert!(version.contains(VERSION), "the library says {version}");
    }
}

#[test]
fn refuses_tools_out_of_range() {
    let grey: [&[u8]; 1] = [&[0; 6]];
    let picture = Picture {
        width: 3,
        height: 2,
        layout: Layout::I400,
        samples: Samples::Eight(&grey),
        color: Color::default(),
    };
    for tools in [
        Tools {
            superres_denominator: Some(8),
            ..Tools::default()
        },
        Tools {
            superres_denominator: Some(17),
            ..Tools::default()
        },
        Tools {
            film_grain: Some(17),
            ..Tools::default()
        },
        Tools {
            tile_groups: Some(0),
            ..Tools::default()
        },
        Tools {
            tile_widths: &[1, 0],
            ..Tools::default()
        },
        Tools {
            tile_heights: &[1; 65],
            ..Tools::default()
        },
    ] {
        let refused = encode_with(&picture, &Options::default(), &tools);
        assert_eq!(refused, Err(Error::Options), "{tools:?}");
    }
}
