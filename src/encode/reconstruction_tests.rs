//! What dav1d decodes a still to, against what the encoder says it does.

use crate::av1::enc::{FILTERED_BLOCKS, prelude::*};
use dav1d_oracle::Options;

use super::{
    planar::Sample,
    screening::{base_quantizer, quantizer_fit, weighted_quantizer},
    small::for_size,
    still::{Format, StillRole, encoder, finish_av1, prepare_av1},
    tuning::{quality_to_quantizer, speed_settings},
};

/// A slope with hard edges, over which every other square of 40 samples is
/// noisy, so that flat, directional and busy blocks all occur.
fn fill<T: Sample>(frame: &mut Frame<T>, size: (usize, usize), depth: usize) {
    let mut noise = 0x2545_f491_u32;
    for (index, plane) in frame.planes.iter_mut().enumerate() {
        let (across, down) = (plane.cfg.xdec, plane.cfg.ydec);
        let mut slice = plane.mut_slice(Default::default());
        for (y, row) in slice
            .rows_iter_mut()
            .take(size.1.div_ceil(1 << down))
            .enumerate()
        {
            for (x, out) in row
                .iter_mut()
                .take(size.0.div_ceil(1 << across))
                .enumerate()
            {
                noise ^= noise << 13;
                noise ^= noise >> 17;
                noise ^= noise << 5;
                let slope = (x * (3 + index) + y * 2) % 140;
                let edge = if (x / 23 + y / 31 + index) % 3 == 0 {
                    60
                } else {
                    0
                };
                let busy = if (x / 40 + y / 40) % 2 == 0 { 48 } else { 2 };
                let level = (slope + edge) as u32 + (noise >> 8) % busy;
                *out =
                    T::cast_from((level << (depth - 8)) | (noise >> 24 & ((1 << (depth - 8)) - 1)));
            }
        }
    }
}

/// Encodes a still as this crate does, and once more keeping the encoder's
/// reconstruction; then holds what dav1d decodes to that.
fn check<T: Sample>(size: (usize, usize), tiles: usize, speed: u8, quality: u8, format: Format) {
    let (width, height) = size;
    let case = case(size, tiles, speed, quality, format);
    let ctx = encoder::<T>(width, height, speed, quality, tiles, format, true).expect(&case);
    let mut frame = ctx.new_frame();
    fill(&mut frame, size, format.bit_depth);
    let written = finish_av1(prepare_av1(ctx, frame).expect(&case)).expect(&case);

    let packet = encode::<T>(size, tiles, speed, quality, format, |_| ());
    assert!(
        packet.data == written,
        "{case}: these are not the bytes written"
    );
    decodes_as_reconstructed(&packet, size, tiles, format, &case);
}

fn case(
    (width, height): (usize, usize),
    tiles: usize,
    speed: u8,
    quality: u8,
    format: Format,
) -> String {
    format!(
        "{width}x{height}, {tiles} tiles, speed {speed}, quality {quality}, {}-bit {:?}",
        format.bit_depth, format.chroma_sampling
    )
}

/// Encodes the still with the settings of its speed as `adjust` leaves them,
/// and keeps the reconstruction.
fn encode<T: Sample>(
    size: (usize, usize),
    tiles: usize,
    speed: u8,
    quality: u8,
    format: Format,
    adjust: impl Fn(&mut SpeedSettings),
) -> Packet<T> {
    let (width, height) = size;
    let case = case(size, tiles, speed, quality, format);
    let quantizer = quality_to_quantizer(f32::from(quality));
    let colour = !matches!(format.role, StillRole::AlphaPlane);
    let weighted = weighted_quantizer(speed, format.role);
    let mut speed_settings = for_size(
        speed_settings(speed, quantizer).0,
        speed,
        width,
        height,
        format,
    );
    adjust(&mut speed_settings);
    let config = Config::new().with_encoder_config(EncoderConfig {
        width,
        height,
        time_base: Rational::new(1, 1),
        bit_depth: format.bit_depth,
        chroma_sampling: format.chroma_sampling,
        pixel_range: format.pixel_range,
        color_description: colour.then_some(ColorDescription {
            transfer_characteristics: format.transfer,
            color_primaries: format.primaries,
            matrix_coefficients: format.matrix,
        }),
        quantizer: base_quantizer(quantizer, speed, format.role).into(),
        fit_quantizer: quantizer_fit(speed, format.role),
        tune: Tune::Psychovisual,
        tiles,
        speed_settings,
        quant_matrices: weighted,
        shared_dc_quantizer: weighted,
        reconstruction: true,
        ..EncoderConfig::with_speed_preset(speed)
    });
    let mut ctx: Context<T> = config.new_context().expect(&case);
    let mut frame = ctx.new_frame();
    fill(&mut frame, size, format.bit_depth);
    ctx.send_frame(frame).expect(&case);
    ctx.flush();
    ctx.receive_packet().expect(&case)
}

/// Holds what dav1d decodes a packet to against its reconstruction.
fn decodes_as_reconstructed<T: Sample>(
    packet: &Packet<T>,
    size: (usize, usize),
    tiles: usize,
    format: Format,
    case: &str,
) {
    let ours = packet.rec.as_ref().expect(case);
    let decoded = dav1d_oracle::decode(&packet.data, &Options::default()).expect(case);
    assert_eq!((decoded.width(), decoded.height()), size, "{case}");
    let found = decoded.tiles();
    assert_eq!(found.columns * found.rows, tiles as i32, "{case}");
    let planes = if format.chroma_sampling == ChromaSampling::Cs400 {
        1
    } else {
        3
    };
    for index in 0..planes {
        let plane = decoded.plane(index).expect(case);
        let samples = plane.samples();
        let rows = samples.chunks(plane.width());
        assert_eq!(rows.len(), plane.height(), "{case}");
        for (y, (theirs, ours)) in rows.zip(ours.planes[index].rows_iter()).enumerate() {
            let same = theirs
                .iter()
                .zip(ours)
                .all(|(&theirs, &ours)| u32::from(theirs) == ours.into());
            assert!(same, "{case}: plane {index}, row {y} is not the encoder's");
        }
    }
}

#[test]
fn dav1d_decodes_to_the_encoders_reconstruction() {
    let rgba8 = Format::RGBA8;
    let deep = |bit_depth, chroma_sampling| Format {
        bit_depth,
        chroma_sampling,
        ..rgba8
    };
    for speed in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] {
        // The quality decides whether transforms are searched.
        for quality in [60, 85] {
            // Less than a superblock, less than a block, and several tiles in
            // a picture larger than a thumbnail.
            for (size, tiles) in [((61, 50), 1), ((5, 3), 1), ((240, 180), 4)] {
                check::<u8>(size, tiles, speed, quality, rgba8);
                check::<u8>(size, tiles, speed, quality, rgba8.alpha());
                check::<u16>(size, tiles, speed, quality, deep(10, ChromaSampling::Cs420));
                check::<u16>(size, tiles, speed, quality, deep(10, ChromaSampling::Cs422));
                check::<u16>(size, tiles, speed, quality, deep(12, ChromaSampling::Cs444));
            }
        }
    }
}

/// The same at speed 1, where blocks of colour are predicted by filters, and
/// at speed 2, where none is.
#[test]
fn dav1d_decodes_filtered_blocks() {
    for (speed, filters) in [(1, true), (2, false)] {
        let filtered = || FILTERED_BLOCKS.get();
        let before = filtered();
        check::<u8>((90, 70), 1, speed, 70, Format::RGBA8);
        assert_eq!(filtered() > before, filters, "speed {speed}");
        let before = filtered();
        check::<u8>((90, 70), 1, speed, 70, Format::RGBA8.alpha());
        assert_eq!(filtered(), before, "speed {speed}, alpha");
    }
}

/// Each setting for how a picture looks, on its own: it changes what is
/// written, and dav1d still decodes that to the reconstruction.
#[test]
fn dav1d_decodes_each_setting_for_looks() {
    type Set = fn(&mut SpeedSettings);
    let settings: [(&str, Set); 7] = [
        ("ac_bias", |s| s.ac_bias = 1.),
        ("noise_norm", |s| s.transform.noise_norm = 1),
        ("deblock_sharpness", |s| s.deblock_sharpness = 7),
        ("chroma_offsets", |s| s.chroma_offsets = true),
        ("variance_boost", |s| s.variance_boost = 3),
        ("sharp_levels", |s| {
            s.variance_boost = 3;
            s.transform.sharp_levels = true;
        }),
        ("still_lambda", |s| s.still_lambda = true),
    ];
    fn none(s: &mut SpeedSettings) {
        s.ac_bias = 0.;
        s.transform.noise_norm = 0;
        s.deblock_sharpness = 0;
        s.chroma_offsets = false;
        s.variance_boost = 0;
        s.transform.sharp_levels = false;
        s.still_lambda = false;
    }
    fn each<T: Sample>(settings: &[(&str, Set)], tiles: usize, format: Format) {
        let size = if tiles > 1 { (150, 70) } else { (90, 70) };
        for quality in [60, 85] {
            let plain = encode::<T>(size, tiles, 1, quality, format, none);
            for (name, set) in settings {
                let packet = encode::<T>(size, tiles, 1, quality, format, |s| {
                    none(s);
                    set(s);
                });
                let case = format!("{name}, {}", case(size, tiles, 1, quality, format));
                assert!(packet.data != plain.data, "{case}: nothing changed");
                decodes_as_reconstructed(&packet, size, tiles, format, &case);
            }
        }
    }
    each::<u8>(&settings, 1, Format::RGBA8);
    let deep = Format {
        bit_depth: 10,
        chroma_sampling: ChromaSampling::Cs420,
        ..Format::RGBA8
    };
    each::<u16>(&settings, 2, deep);
}

/// Superblocks with quantizers of their own, over several tiles, at each depth
/// and with chroma of each size. The levels of luma being sharp or not makes a
/// difference only with them.
#[test]
fn dav1d_decodes_superblock_quantizers() {
    fn each<T: Sample>(tiles: usize, quality: u8, format: Format) {
        // Whole superblocks and parts of some, in tiles of 128 samples.
        let size = if tiles > 1 { (270, 140) } else { (200, 70) };
        let of = |boost, sharp| {
            encode::<T>(size, tiles, 1, quality, format, |s| {
                s.variance_boost = boost;
                s.transform.sharp_levels = sharp;
                // Fewer block sizes take less time.
                s.partition.partition_range.min = BlockSize::BLOCK_8X8;
            })
        };
        let case = case(size, tiles, 1, quality, format);
        let (without, sharp, chosen) = (of(0, true), of(3, true), of(3, false));
        assert!(without.data == of(0, false).data, "{case}: sharp alone");
        assert!(sharp.data != without.data, "{case}: nothing boosted");
        assert!(sharp.data != chosen.data, "{case}: nothing sharp");
        for packet in [sharp, chosen] {
            decodes_as_reconstructed(&packet, size, tiles, format, &case);
        }
    }
    let of = |bit_depth, chroma_sampling| Format {
        bit_depth,
        chroma_sampling,
        ..Format::RGBA8
    };
    let pq = |format| Format {
        transfer: TransferCharacteristics::SMPTE2084,
        ..format
    };
    for quality in [40, 85] {
        each::<u8>(1, quality, of(8, ChromaSampling::Cs444));
        each::<u8>(6, quality, of(8, ChromaSampling::Cs420));
        each::<u16>(6, quality, of(10, ChromaSampling::Cs444));
        each::<u16>(1, quality, pq(of(10, ChromaSampling::Cs420)));
    }
    each::<u16>(1, 85, of(12, ChromaSampling::Cs422));
}
