//! What dav1d decodes a still to, against what the encoder says it does.

use crate::av1::enc::{
    ANGLE_TRANSFORMS, BLOCKS_GIVEN_UP, CHROMA_BY_RANK, CHROMA_OF_ITS_OWN, EXTENDED_PARTITIONS,
    FILTERED_BLOCKS, FORCED_RESTORATION, MIXED_TRANSFORMS, MODES_RULED_OUT, MOVED_FACTORS,
    NAMED_CDEF_STRENGTHS, PARTITIONS_RULED_OUT, PLAIN_LEVELS, PLANES_BY_STATS,
    PREDICTIONS_RULED_OUT, RESTORED_UNITS, RestorationType, TRANSFORMS_RULED_OUT, WIDE_CHOICES,
    prelude::*,
};
use dav1d_oracle::Options;
use std::ops::Range;

use super::{
    EncodeOptions, RowEncoder, encode_rgba8, encode_rgba8_reread, encode_rgba8_rows,
    planar::Sample,
    screening::{base_quantizer, quantizer_fit, weighted_quantizer},
    slow,
    small::for_size,
    still::{Format, StillRole, encoder, finish_av1, prepare_av1},
    tuning::{quality_to_quantizer, speed_settings},
};
use crate::error::EncodeError;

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
    let weighted = weighted_quantizer(speed, format);
    let for_error = slow::for_error(format);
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
        fit_quantizer: quantizer_fit(speed, format),
        tune: if for_error {
            Tune::Psnr
        } else {
            Tune::Psychovisual
        },
        tiles,
        speed_settings,
        quant_matrices: weighted,
        shared_dc_quantizer: weighted,
        one_quantizer_index: for_error,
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
    let settings: [(&str, Set); 12] = [
        ("ac_bias", |s| s.ac_bias = 1.),
        ("noise_norm", |s| s.transform.noise_norm = 1),
        ("deblock_sharpness", |s| s.deblock_sharpness = 7),
        ("key_frame_lambda", |s| s.key_frame_lambda = true),
        ("chroma_offsets", |s| s.chroma_offsets = true),
        ("variance_boost", |s| s.variance_boost = 3),
        ("sharp_levels", |s| {
            s.variance_boost = 3;
            s.transform.sharp_levels = true;
        }),
        ("still_lambda", |s| s.still_lambda = true),
        ("cdef_search", |s| s.cdef_search = true),
        ("loop_restoration", |s| s.loop_restoration = true),
        ("extended_partitions", |s| s.partition.extended = true),
        ("tx_type_per_block", |s| {
            s.transform.tx_type_per_block = true
        }),
    ];
    fn none(s: &mut SpeedSettings) {
        s.ac_bias = 0.;
        s.transform.noise_norm = 0;
        s.deblock_sharpness = 0;
        s.key_frame_lambda = false;
        s.chroma_offsets = false;
        s.variance_boost = 0;
        s.transform.sharp_levels = false;
        s.still_lambda = false;
        s.cdef_search = false;
        s.loop_restoration = false;
        s.partition.extended = false;
        s.transform.tx_type_per_block = false;
    }
    fn each<T: Sample>(settings: &[(&str, Set)], tiles: usize, format: Format) {
        let size = if tiles > 1 { (150, 70) } else { (150, 134) };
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

/// Each way the full search leaves something out, on its own and with the
/// others: it does, and dav1d still decodes what is written to the
/// reconstruction. No other speed or alpha has any.
#[test]
fn dav1d_decodes_pruned_searches() {
    type Set = fn(&mut SpeedSettings, bool);
    let settings: [Set; 6] = [
        |s, on| s.prediction.prune_modes_by_gradient = on,
        |s, on| s.prediction.prune_modes_by_model = on,
        |s, on| s.transform.reduced_intra_types = on,
        |s, on| s.transform.fewer_square_sizes = on,
        |s, on| s.transform.bound_tx_blocks = on,
        |s, on| s.transform.plain_levels_far_off = on,
    ];
    /// What each left out so far. Modes and filters have a setting together.
    fn left_out() -> [usize; 6] {
        let [modes, filters] = PREDICTIONS_RULED_OUT.get();
        let [types, sizes, blocks] = TRANSFORMS_RULED_OUT.get();
        [
            MODES_RULED_OUT.get(),
            modes.min(filters),
            types,
            sizes,
            blocks,
            PLAIN_LEVELS.get(),
        ]
    }
    fn during(encode: impl FnOnce()) -> [bool; 6] {
        let before = left_out();
        encode();
        let after = left_out();
        std::array::from_fn(|i| after[i] > before[i])
    }
    fn each<T: Sample>(settings: &[Set; 6], tiles: usize, format: Format) {
        let size = if tiles > 1 { (150, 70) } else { (150, 134) };
        for quality in [60, 85] {
            let case = case(size, tiles, 1, quality, format);
            let with = |on: [bool; 6]| {
                let case = format!("{on:?}, {case}");
                let found = during(|| {
                    let packet = encode::<T>(size, tiles, 1, quality, format, |s| {
                        for (set, on) in settings.iter().zip(on) {
                            set(s, on);
                        }
                    });
                    decodes_as_reconstructed(&packet, size, tiles, format, &case);
                });
                // Several tiles are searched on threads that count for themselves.
                if tiles == 1 {
                    assert_eq!(found, on, "{case}");
                }
            };
            with([false; 6]);
            with([true; 6]);
            for alone in 0..6 {
                with(std::array::from_fn(|i| i == alone));
            }
        }
    }
    each::<u8>(&settings, 1, Format::RGBA8);
    let deep = Format {
        bit_depth: 10,
        chroma_sampling: ChromaSampling::Cs420,
        ..Format::RGBA8
    };
    each::<u16>(&settings, 1, deep);
    each::<u16>(&settings, 2, deep);
    let none = during(|| {
        check::<u8>((90, 70), 1, 3, 85, Format::RGBA8);
        check::<u8>((90, 70), 1, 1, 85, Format::RGBA8.alpha());
    });
    assert_eq!(none, [false; 6]);
}

/// Each way the full search ranks before it weighs, on its own and with the
/// others: it does, and dav1d still decodes what is written to the
/// reconstruction. No other speed or alpha does.
#[test]
fn dav1d_decodes_ranked_searches() {
    type Set = fn(&mut SpeedSettings, bool);
    const SETTINGS: [Set; 2] = [
        |s, on| s.prediction.rank_chroma_modes = on,
        |s, on| s.restoration_by_stats = on,
    ];
    fn during(encode: impl FnOnce()) -> [bool; 2] {
        let ranked = || {
            let [left_out, plain] = CHROMA_BY_RANK.get();
            [left_out.min(plain), PLANES_BY_STATS.get()]
        };
        let before = ranked();
        encode();
        let after = ranked();
        std::array::from_fn(|i| after[i] > before[i])
    }
    fn each<T: Sample>(tiles: usize, bit_depth: usize, chroma_sampling: ChromaSampling) {
        let format = Format {
            bit_depth,
            chroma_sampling,
            ..Format::RGBA8
        };
        let size = if tiles > 1 { (150, 70) } else { (150, 134) };
        for quality in [60, 85] {
            let case = case(size, tiles, 1, quality, format);
            for on in [[false; 2], [true; 2], [true, false], [false, true]] {
                let case = format!("{on:?}, {case}");
                let found = during(|| {
                    let packet = encode::<T>(size, tiles, 1, quality, format, |s| {
                        for (set, on) in SETTINGS.iter().zip(on) {
                            set(s, on);
                        }
                    });
                    decodes_as_reconstructed(&packet, size, tiles, format, &case);
                });
                // Several tiles are searched on threads that count for themselves.
                if tiles == 1 {
                    assert_eq!(found, on, "{case}");
                }
            }
        }
    }
    for chroma_sampling in [ChromaSampling::Cs420, ChromaSampling::Cs444] {
        each::<u8>(1, 8, chroma_sampling);
        each::<u16>(1, 10, chroma_sampling);
    }
    each::<u16>(2, 10, ChromaSampling::Cs420);
    let none = during(|| {
        check::<u8>((90, 70), 1, 2, 85, Format::RGBA8);
        check::<u8>((90, 70), 1, 1, 85, Format::RGBA8.alpha());
    });
    assert_eq!(none, [false; 2]);
}

/// The search of the partitions with what each block may cost at most, and with
/// those left out that cost too much: each does something, and dav1d still
/// decodes what is written to the reconstruction. No other speed or alpha does.
#[test]
fn dav1d_decodes_partitions_searched_in_part() {
    fn during(encode: impl FnOnce()) -> [usize; 4] {
        let all = || {
            let [quarters, halves, strips] = PARTITIONS_RULED_OUT.get();
            [BLOCKS_GIVEN_UP.get(), quarters, halves, strips]
        };
        let before = all();
        encode();
        let after = all();
        std::array::from_fn(|i| after[i] - before[i])
    }
    fn each<T: Sample>(tiles: usize, bit_depth: usize, chroma_sampling: ChromaSampling) {
        let format = Format {
            bit_depth,
            chroma_sampling,
            ..Format::RGBA8
        };
        let size = if tiles > 1 { (150, 70) } else { (150, 134) };
        for quality in [60, 85] {
            let case = case(size, tiles, 1, quality, format);
            for on in [[false; 2], [true; 2], [true, false], [false, true]] {
                let case = format!("{on:?}, {case}");
                let found = during(|| {
                    let packet = encode::<T>(size, tiles, 1, quality, format, |s| {
                        [s.partition.bounded_blocks, s.partition.prune_by_costs] = on;
                    });
                    decodes_as_reconstructed(&packet, size, tiles, format, &case);
                });
                // Several tiles are searched on threads that count for themselves.
                if tiles == 1 {
                    let [bounded, pruned] = on;
                    let found = found.map(|n| n > 0);
                    // The models are not asked where chroma has no blocks for
                    // the upright shapes, and nothing else rules strips out.
                    let strips = pruned && chroma_sampling != ChromaSampling::Cs422;
                    assert_eq!(found, [bounded, pruned, pruned, strips], "{case}");
                }
            }
        }
    }
    for chroma_sampling in [ChromaSampling::Cs420, ChromaSampling::Cs444] {
        each::<u8>(1, 8, chroma_sampling);
        each::<u16>(1, 10, chroma_sampling);
    }
    each::<u8>(1, 8, ChromaSampling::Cs422);
    each::<u16>(2, 10, ChromaSampling::Cs420);
    each::<u8>(2, 8, ChromaSampling::Cs444);
    let none = during(|| {
        check::<u8>((90, 70), 1, 3, 85, Format::RGBA8);
        check::<u8>((90, 70), 1, 1, 85, Format::RGBA8.alpha());
    });
    assert_eq!(none, [0; 4]);
}

/// Every mode at every angle, of luma and then of chroma, with the modes that
/// predict badly left out and without. Chroma has modes that neither luma nor
/// DC prediction has, and luma has angles of modes that are not the best
/// without one. Without the setting, at speed 2 and in alpha none is searched.
#[test]
fn dav1d_decodes_every_mode() {
    fn choices(encode: impl FnOnce()) -> [usize; 3] {
        let all = || {
            let [chroma, turned] = WIDE_CHOICES.get();
            [chroma, turned, CHROMA_OF_ITS_OWN.get()]
        };
        let before = all();
        encode();
        let after = all();
        std::array::from_fn(|i| after[i] - before[i])
    }
    fn each<T: Sample>(bit_depth: usize, chroma_sampling: ChromaSampling) {
        let format = Format {
            bit_depth,
            chroma_sampling,
            ..Format::RGBA8
        };
        for (wide, pruned) in [(true, true), (true, false), (false, true)] {
            // One tile, as each thread counts for itself.
            let size = (90, 70);
            let case = case(size, 1, 1, 70, format);
            let case = format!("wide {wide}, pruned {pruned}, {case}");
            let [chroma, turned, coded] = choices(|| {
                let packet = encode::<T>(size, 1, 1, 70, format, |s| {
                    s.prediction.wide_mode_search = wide;
                    s.prediction.prune_modes_by_gradient = pruned;
                    s.prediction.prune_modes_by_model = pruned;
                });
                decodes_as_reconstructed(&packet, size, 1, format, &case);
            });
            let has_chroma = chroma_sampling != ChromaSampling::Cs400;
            assert_eq!(turned > 0, wide, "{case}");
            assert_eq!(chroma > 0, wide && has_chroma, "{case}");
            if wide {
                assert_eq!(coded > 0, has_chroma, "{case}");
            }
        }
        let packet = encode::<T>((150, 70), 2, 1, 70, format, |_| ());
        decodes_as_reconstructed(&packet, (150, 70), 2, format, "two tiles");
    }
    for chroma_sampling in [
        ChromaSampling::Cs420,
        ChromaSampling::Cs422,
        ChromaSampling::Cs444,
        ChromaSampling::Cs400,
    ] {
        each::<u8>(8, chroma_sampling);
        each::<u16>(10, chroma_sampling);
    }
    let none = choices(|| {
        check::<u8>((90, 70), 1, 3, 70, Format::RGBA8);
        check::<u8>((90, 70), 1, 1, 70, Format::RGBA8.alpha());
    });
    assert_eq!(none, [0; 3]);
}

/// What a block is weighed by: the transform of each angle, the rate that
/// libaom counts, and how much of its luma chroma is predicted from.
/// Each on its own and all of them, at each size of chroma, in one tile and in
/// several. What each does is counted, and none of it happens without the
/// setting, at speed 2 or in alpha.
#[test]
fn dav1d_decodes_what_is_weighed_as_in_libaom() {
    /// Transforms of angles, and blocks predicted from more or less luma.
    fn during(encode: impl FnOnce()) -> [usize; 2] {
        let all = || [ANGLE_TRANSFORMS.get(), MOVED_FACTORS.get()];
        let before = all();
        encode();
        let after = all();
        std::array::from_fn(|i| after[i] - before[i])
    }
    fn each<T: Sample>(
        bit_depth: usize,
        chroma_sampling: ChromaSampling,
        moved: &mut usize,
    ) -> usize {
        let mut other_angles = 0;
        let format = Format {
            bit_depth,
            chroma_sampling,
            ..Format::RGBA8
        };
        for (size, tiles) in [((150, 134), 1), ((150, 70), 2)] {
            let case = case(size, tiles, 1, 60, format);
            let with = |on: [bool; 3], moved: &mut usize| {
                let case = format!("{on:?}, {case}");
                let mut data = Vec::new();
                let [angles, factors] = during(|| {
                    let packet = encode::<T>(size, tiles, 1, 60, format, |s| {
                        s.prediction.angle_transforms = on[0];
                        s.key_frame_lambda = on[1];
                        s.prediction.cfl_by_cost = on[2];
                    });
                    decodes_as_reconstructed(&packet, size, tiles, format, &case);
                    data = packet.data;
                });
                // Several tiles are searched on threads that count for themselves.
                if tiles == 1 {
                    assert_eq!(angles > 0, on[0], "{case}");
                }
                assert!(on[2] || factors == 0, "{case}");
                *moved += factors;
                data
            };
            let none = with([false; 3], moved);
            with([true; 3], moved);
            other_angles += usize::from(with([true, false, false], moved) != none);
            assert!(with([false, true, false], moved) != none, "{case}: rate");
            with([false, false, true], moved);
        }
        other_angles
    }
    let (mut moved, mut other_angles) = (0, 0);
    for chroma_sampling in [
        ChromaSampling::Cs420,
        ChromaSampling::Cs422,
        ChromaSampling::Cs444,
        ChromaSampling::Cs400,
    ] {
        other_angles += each::<u8>(8, chroma_sampling, &mut moved);
        other_angles += each::<u16>(10, chroma_sampling, &mut moved);
    }
    assert!(other_angles > 0, "no angle has another transform");
    assert!(moved > 0, "the search kept the factors of every block");
    let none = during(|| {
        check::<u8>((90, 70), 1, 3, 60, Format::RGBA8);
        check::<u8>((90, 70), 1, 1, 60, Format::RGBA8.alpha());
    });
    assert_eq!(none, [0; 2]);
}

/// Pictures coded for squared error, with chroma of each size, at 8 and 10
/// bits, in one tile and in two. Every speed writes other bytes for them, and
/// the same for alpha.
#[test]
fn dav1d_decodes_pictures_coded_for_squared_error() {
    fn differ<T: Sample>(
        size: (usize, usize),
        tiles: usize,
        speed: u8,
        quality: u8,
        looks: Format,
    ) -> bool {
        let error = Format {
            for_error: true,
            ..looks
        };
        check::<T>(size, tiles, speed, quality, error);
        let of = |format| encode::<T>(size, tiles, speed, quality, format, |_| ()).data;
        of(looks) != of(error)
    }
    for chroma_sampling in [
        ChromaSampling::Cs420,
        ChromaSampling::Cs422,
        ChromaSampling::Cs444,
        ChromaSampling::Cs400,
    ] {
        let of = |bit_depth| Format {
            bit_depth,
            chroma_sampling,
            ..Format::RGBA8
        };
        for (size, tiles) in [((150, 134), 1), ((150, 70), 2)] {
            for quality in [50, 85] {
                let eight = differ::<u8>(size, tiles, 1, quality, of(8));
                let ten = differ::<u16>(size, tiles, 1, quality, of(10));
                assert!(eight && ten, "{size:?} {chroma_sampling:?} {quality}");
            }
        }
    }
    for speed in 2..=10 {
        let other = differ::<u8>((90, 70), 1, speed, 70, Format::RGBA8);
        assert!(other, "speed {speed}");
    }
    for speed in 1..=10 {
        let same = !differ::<u8>((90, 70), 1, speed, 70, Format::RGBA8.alpha());
        assert!(same, "speed {speed}, alpha");
    }
}

/// A picture is coded for squared error when the options ask for it, and then
/// in every way in.
#[test]
fn the_tune_reaches_every_way_in() {
    let for_error = |options: EncodeOptions<'static>| options.with_tune(crate::Tune::Psnr);
    let of = |speed| {
        EncodeOptions::new(speed, 70)
            .with_threads(2)
            .with_exif(b"MM")
            .with_icc_profile(b"icc")
            .with_xmp(b"xmp")
    };
    assert!(!of(1).for_error() && !of(1).rgba8().for_error);
    assert!(for_error(of(1)).for_error() && for_error(of(1)).rgba8().for_error);

    let (width, height) = (70, 50);
    let pixels: Vec<u8> = (0..width * height)
        .flat_map(|i: u32| [i % 251, i / 7 % 256, i * 5 % 199, 255 - i % 9].map(|v| v as u8))
        .collect();
    let rows = |rows: Range<u32>, out: &mut [u8]| {
        let row = width as usize * 4;
        out.copy_from_slice(&pixels[rows.start as usize * row..rows.end as usize * row]);
        Ok::<_, EncodeError>(())
    };
    let whole = |options: &EncodeOptions<'_>| {
        encode_rgba8(&pixels[..], width, height, options).expect("it encodes")
    };
    for speed in [1, 2, 6] {
        let error = for_error(of(speed));
        let file = whole(&error);
        assert!(file != whole(&of(speed)), "speed {speed}");
        let read = encode_rgba8_rows(width, height, &error, rows);
        assert!(read.expect("it encodes") == file, "speed {speed}, rows");
        let read = encode_rgba8_reread(width, height, &error, rows);
        assert!(read.expect("it encodes") == file, "speed {speed}, reread");
        let mut encoder = RowEncoder::rgba8(width, height, &error).expect("an encoder");
        encoder.push_rows(&pixels).expect("rows");
        let pushed = encoder.finish().expect("it encodes");
        assert!(pushed == file, "speed {speed}, pushed");
    }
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

/// Blocks of 64x64 that name their own strengths of CDEF, in pictures of one
/// tile and of several, whose sides are no multiple of 64. The file is the same
/// whether or not the reconstruction is asked for, and on several threads.
#[test]
fn dav1d_decodes_searched_cdef() {
    let deep = |bit_depth, chroma_sampling| Format {
        bit_depth,
        chroma_sampling,
        ..Format::RGBA8
    };
    let named = NAMED_CDEF_STRENGTHS.get();
    for (size, tiles) in [((198, 134), 1), ((240, 180), 4)] {
        check::<u8>(size, tiles, 1, 70, Format::RGBA8);
        check::<u8>(size, tiles, 1, 70, deep(8, ChromaSampling::Cs420));
        check::<u16>(size, tiles, 1, 60, deep(10, ChromaSampling::Cs422));
        check::<u16>(size, tiles, 1, 60, deep(10, ChromaSampling::Cs444));
        check::<u8>(size, tiles, 1, 70, deep(8, ChromaSampling::Cs400));
    }
    assert!(
        NAMED_CDEF_STRENGTHS.get() > named,
        "no block named its strengths"
    );
}

/// How many restoration units `encode` gives a Wiener filter and how many a
/// self-guided one.
fn restored_units(encode: impl FnOnce()) -> [usize; 2] {
    let before = RESTORED_UNITS.get();
    encode();
    let after = RESTORED_UNITS.get();
    [after[0] - before[0], after[1] - before[1]]
}

/// Filters of each kind from all over their range, in units of each size, in
/// pictures of one tile and of several whose sides are no multiple of a unit.
#[test]
fn dav1d_decodes_every_restoration() {
    fn each<T: Sample>(kind: RestorationType, units: [usize; 2], format: Format) {
        for (size, tiles) in [((331, 205), 1), ((331, 205), 4), ((198, 121), 2)] {
            let case = case(size, tiles, 1, 60, format);
            let case = format!("{kind:?} in units of {units:?}, {case}");
            let restored = restored_units(|| {
                FORCED_RESTORATION.set(Some((kind, units)));
                let packet = encode::<T>(size, tiles, 1, 60, format, |s| {
                    // What the blocks are does not matter here.
                    s.partition.partition_range.min = BlockSize::BLOCK_32X32;
                    s.partition.extended = false;
                    s.cdef_search = false;
                });
                FORCED_RESTORATION.set(None);
                decodes_as_reconstructed(&packet, size, tiles, format, &case);
            });
            assert!(units[0] == 256 || restored != [0; 2], "{case}");
        }
    }
    let of = |bit_depth, chroma_sampling| Format {
        bit_depth,
        chroma_sampling,
        ..Format::RGBA8
    };
    for kind in [
        RestorationType::Wiener,
        RestorationType::SelfGuided,
        RestorationType::Switchable,
    ] {
        for units in [[64, 64], [128, 64], [128, 128], [256, 128], [256, 256]] {
            let halved = units[1] < units[0];
            each::<u8>(kind, units, of(8, ChromaSampling::Cs420));
            each::<u16>(kind, units, of(10, ChromaSampling::Cs420));
            if !halved {
                each::<u16>(kind, units, of(10, ChromaSampling::Cs422));
                each::<u8>(kind, units, of(8, ChromaSampling::Cs444));
                each::<u16>(kind, units, of(12, ChromaSampling::Cs444));
                each::<u16>(kind, units, of(10, ChromaSampling::Cs400));
            }
        }
    }
}

/// Pictures restored as the encoder chooses. The file is the same whether or
/// not the reconstruction is asked for. No other speed or alpha has any.
#[test]
fn dav1d_decodes_restored_pictures() {
    let deep = Format {
        bit_depth: 10,
        chroma_sampling: ChromaSampling::Cs420,
        ..Format::RGBA8
    };
    let one = restored_units(|| check::<u8>((198, 134), 1, 1, 60, Format::RGBA8));
    let several = restored_units(|| check::<u16>((240, 180), 4, 1, 60, deep));
    assert!(one != [0; 2] && several != [0; 2], "{one:?}, {several:?}");
    let none = restored_units(|| {
        check::<u8>((198, 134), 1, 2, 60, Format::RGBA8);
        check::<u8>((198, 134), 1, 1, 60, Format::RGBA8.alpha());
    });
    assert_eq!(none, [0; 2]);
}

/// Restoration without CDEF, or with the strengths of CDEF that follow from the
/// quantizer.
#[test]
fn dav1d_decodes_restoration_without_a_cdef_search() {
    let format = Format {
        chroma_sampling: ChromaSampling::Cs420,
        ..Format::RGBA8
    };
    for (size, tiles) in [((150, 134), 1), ((270, 140), 6)] {
        for cdef in [false, true] {
            let before = RESTORED_UNITS.get();
            let packet = encode::<u8>(size, tiles, 1, 60, format, |s| {
                s.cdef = cdef;
                s.cdef_search = false;
                // Fewer block sizes take less time.
                s.partition.partition_range.min = BlockSize::BLOCK_8X8;
            });
            let case = format!("cdef {cdef}, {}", case(size, tiles, 1, 60, format));
            assert!(RESTORED_UNITS.get() != before, "{case}: nothing restored");
            decodes_as_reconstructed(&packet, size, tiles, format, &case);
        }
    }
}

/// Blocks in each extended partition, in pictures of one tile and of several,
/// whose sides are no multiple of 64. Chroma of 4:2:2 has no blocks for the
/// upright ones, and no other speed or alpha has any. No shape is left out for
/// what others cost, and bits count as they do in the search for looks, so that
/// all of them occur.
#[test]
fn dav1d_decodes_extended_partitions() {
    fn every<T: Sample>(size: (usize, usize), tiles: usize, quality: u8, format: Format) {
        let case = case(size, tiles, 1, quality, format);
        let packet = encode::<T>(size, tiles, 1, quality, format, |s| {
            s.partition.bounded_blocks = false;
            s.partition.prune_by_costs = false;
            s.key_frame_lambda = false;
            s.prediction.angle_transforms = false;
        });
        decodes_as_reconstructed(&packet, size, tiles, format, &case);
    }
    let deep = |bit_depth, chroma_sampling| Format {
        bit_depth,
        chroma_sampling,
        ..Format::RGBA8
    };
    let count = |encode: &dyn Fn((usize, usize), usize)| {
        let before = EXTENDED_PARTITIONS.get();
        encode((150, 134), 1);
        encode((240, 180), 4);
        encode((320, 256), 1);
        let after = EXTENDED_PARTITIONS.get();
        std::array::from_fn::<_, 6, _>(|i| after[i] - before[i])
    };
    for chroma_sampling in [
        ChromaSampling::Cs420,
        ChromaSampling::Cs422,
        ChromaSampling::Cs444,
        ChromaSampling::Cs400,
    ] {
        let format = deep(8, chroma_sampling);
        let eight = count(&|size, tiles| {
            for quality in [50, 80] {
                every::<u8>(size, tiles, quality, format);
            }
        });
        let format = deep(10, chroma_sampling);
        let ten = count(&|size, tiles| {
            for quality in [40, 60] {
                every::<u16>(size, tiles, quality, format);
            }
        });
        let chosen: Vec<_> = (0..6).map(|i| eight[i] + ten[i] > 0).collect();
        let upright = chroma_sampling != ChromaSampling::Cs422;
        assert_eq!(
            chosen,
            [true, true, upright, upright, true, upright],
            "{chroma_sampling:?}: {eight:?}, {ten:?}"
        );
    }
    let faster = count(&|size, tiles| check::<u8>(size, tiles, 2, 70, Format::RGBA8));
    let alpha = Format::RGBA8.alpha();
    let alpha = count(&|size, tiles| check::<u8>(size, tiles, 1, 70, alpha));
    assert_eq!([faster, alpha], [[0; 6]; 2]);
}

/// Blocks whose transform blocks have types of their own, in pictures of one
/// tile and of several. No other speed or alpha has any.
#[test]
fn dav1d_decodes_transform_types_that_differ() {
    let count = |encode: &dyn Fn()| {
        let before = MIXED_TRANSFORMS.get();
        encode();
        MIXED_TRANSFORMS.get() - before
    };
    for chroma_sampling in [ChromaSampling::Cs420, ChromaSampling::Cs444] {
        for bit_depth in [8, 10] {
            let format = Format {
                bit_depth,
                chroma_sampling,
                ..Format::RGBA8
            };
            for (size, tiles) in [((90, 70), 1), ((198, 134), 2)] {
                let mixed = count(&|| match bit_depth {
                    8 => check::<u8>(size, tiles, 1, 85, format),
                    _ => check::<u16>(size, tiles, 1, 85, format),
                });
                assert!(mixed > 0, "{size:?} {chroma_sampling:?} {bit_depth}");
            }
        }
    }
    let alpha = Format::RGBA8.alpha();
    let none = count(&|| {
        check::<u8>((90, 70), 1, 3, 85, Format::RGBA8);
        check::<u8>((90, 70), 1, 1, 85, alpha);
    });
    assert_eq!(none, 0);
}
