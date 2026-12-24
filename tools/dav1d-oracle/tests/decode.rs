//! The oracle against rav1e: what rav1e says it reconstructed is what dav1d
//! has to decode, for every bit depth and chroma layout.

use dav1d_oracle::{
    COMMIT, Error, Layout, Options, Tiles, VERSION, decode, has_assembly, library_version,
};
use rav1e::prelude::*;

const WIDTH: usize = 75;
const HEIGHT: usize = 53;

struct Still {
    obus: Vec<u8>,
    /// The planes the encoder reconstructed, rows packed.
    planes: Vec<Vec<u16>>,
}

/// Encodes a picture with gradients, edges and texture in every plane.
fn still<T: Pixel>(
    bit_depth: usize,
    chroma_sampling: ChromaSampling,
    tile_columns: usize,
) -> Still {
    let mut encoder = EncoderConfig::with_speed_preset(8);
    encoder.width = WIDTH;
    encoder.height = HEIGHT;
    encoder.bit_depth = bit_depth;
    encoder.chroma_sampling = chroma_sampling;
    encoder.pixel_range = PixelRange::Full;
    encoder.still_picture = true;
    encoder.quantizer = 60;
    encoder.tile_cols = tile_columns;
    let mut context: Context<T> = Config::new()
        .with_encoder_config(encoder)
        .with_threads(1)
        .new_context()
        .expect("the settings are valid");

    let max = (1_usize << bit_depth) - 1;
    let mut frame = context.new_frame();
    for (index, plane) in frame.planes.iter_mut().enumerate() {
        if index > 0 && chroma_sampling == ChromaSampling::Cs400 {
            break;
        }
        let mut region = plane.mut_slice(Default::default());
        for (y, row) in region.rows_iter_mut().enumerate() {
            for (x, sample) in row.iter_mut().enumerate() {
                let value = (x * 37 * (index + 1) + y * 91 + (x * y) % 23 * 40) % (max + 1);
                let value = if (x / 9 + y / 7) % 3 == 0 { max } else { value };
                *sample = T::cast_from(value);
            }
        }
    }
    context
        .send_frame(frame)
        .expect("the encoder takes a frame");
    context.flush();
    let packet = context.receive_packet().expect("a still is one packet");
    let rec = packet.rec.expect("the encoder gives its reconstruction");

    let planes = match chroma_sampling {
        ChromaSampling::Cs400 => 1,
        _ => 3,
    };
    let planes = rec.planes[..planes].iter().map(|plane| {
        let width = WIDTH.div_ceil(1 << plane.cfg.xdec);
        let height = HEIGHT.div_ceil(1 << plane.cfg.ydec);
        plane
            .rows_iter()
            .take(height)
            .flat_map(|row| &row[..width])
            .map(|&sample| u16::cast_from(sample))
            .collect()
    });
    Still {
        planes: planes.collect(),
        obus: packet.data,
    }
}

fn check(bit_depth: usize) {
    for (sampling, layout) in [
        (ChromaSampling::Cs400, Layout::I400),
        (ChromaSampling::Cs420, Layout::I420),
        (ChromaSampling::Cs422, Layout::I422),
        (ChromaSampling::Cs444, Layout::I444),
    ] {
        let still = match bit_depth {
            8 => still::<u8>(bit_depth, sampling, 1),
            _ => still::<u16>(bit_depth, sampling, 1),
        };
        let picture = decode(&still.obus, &Options::default()).expect("dav1d decodes the still");
        assert_eq!((picture.width(), picture.height()), (WIDTH, HEIGHT));
        assert_eq!(picture.layout(), layout);
        assert_eq!(picture.bit_depth(), bit_depth as i32);
        assert!(picture.color().full_range);
        assert!(picture.plane(still.planes.len()).is_none());
        for (index, expected) in still.planes.iter().enumerate() {
            let plane = picture.plane(index).expect("the layout has this plane");
            assert!(plane.row(plane.height()).is_none());
            assert!(
                plane.samples() == *expected,
                "{bit_depth}-bit {layout:?}: plane {index} differs from the reconstruction"
            );
        }
    }
}

#[test]
fn decodes_8_bit_stills_of_every_layout() {
    check(8);
}

#[test]
fn decodes_10_bit_stills_of_every_layout() {
    check(10);
}

#[test]
fn decodes_12_bit_stills_of_every_layout() {
    check(12);
}

/// The picture is two superblocks wide and one high.
#[test]
fn tells_how_many_tiles_there_are() {
    for (columns, columns_log2) in [(1, 0), (2, 1)] {
        let still = still::<u8>(8, ChromaSampling::Cs444, columns as usize);
        let picture = decode(&still.obus, &Options::default()).expect("dav1d decodes the still");
        let expected = Tiles {
            columns,
            rows: 1,
            columns_log2,
            rows_log2: 0,
        };
        assert_eq!(picture.tiles(), expected);
    }
}

#[test]
fn refuses_what_is_not_a_still() {
    let still = still::<u8>(8, ChromaSampling::Cs420, 1);
    let refused = |obus: &[u8], options| decode(obus, &options).expect_err("no picture");
    let options = Options::default();
    assert_eq!(refused(&[], options), Error::NoPicture);
    assert_eq!(refused(&[0xFF; 64], options), Error::Invalid);
    let half = &still.obus[..still.obus.len() / 2];
    assert_eq!(refused(half, options), Error::Invalid);

    let pixels = (WIDTH * HEIGHT) as u32;
    let limited = |frame_size_limit| Options {
        frame_size_limit,
        ..options
    };
    assert_eq!(refused(&still.obus, limited(pixels - 1)), Error::TooLarge);
    assert!(decode(&still.obus, &limited(pixels)).is_ok());

    let threads = |threads| Options { threads, ..options };
    assert_eq!(refused(&still.obus, threads(0)), Error::Threads(0));
    assert_eq!(refused(&still.obus, threads(257)), Error::Threads(257));
}

#[test]
fn names_the_dav1d_it_holds() {
    assert_eq!(library_version(), VERSION);
    assert_eq!(COMMIT.len(), 40);
    assert!(COMMIT.bytes().all(|byte| byte.is_ascii_hexdigit()));
}

#[test]
fn has_assembly_when_asked_for_it() {
    assert_eq!(has_assembly(), cfg!(feature = "asm"));
}
