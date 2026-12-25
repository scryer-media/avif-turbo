// Copyright (c) 2026, The avif-turbo contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! The exact bytes of still pictures, as hashes taken from the encoder as it
//! was imported, but without loop restoration. A change that only removes code
//! leaves every one alone.

#![allow(clippy::manual_is_multiple_of)]

use avif_turbo::enc::prelude::*;
use ChromaSampling::{Cs400, Cs420, Cs422, Cs444};

/// The quantizers of qualities 55 and 80, which the settings below split on.
const QUANTIZER_55: u8 = 153;
const QUANTIZER_80: u8 = 121;

/// The speed presets as adjusted for a single still picture.
fn still_settings(speed: u8, quantizer: u8) -> SpeedSettings {
  let above_55 = quantizer < QUANTIZER_55;
  let below_80 = quantizer > QUANTIZER_80;
  let max_block = if below_80 { 16 } else { 64 };
  let mut s = SpeedSettings::from_preset(speed);
  s.fast_deblock = speed >= 7 && !below_80;
  s.transform.reduced_tx_set = speed == 4 || speed >= 9;
  s.transform.tx_domain_rate = speed >= 10;
  s.transform.rdo_tx_decision = speed <= 4 && !below_80;
  s.cdef = above_55 && speed <= 9;
  s.prediction.fine_directional_intra = speed <= 6;
  s.prediction.prediction_modes = if speed <= 1 {
    PredictionModesSetting::ComplexAll
  } else {
    PredictionModesSetting::Simple
  };
  let (min, max) = match speed {
    0 => (4, 64.min(max_block)),
    1 if above_55 => (4, 64.min(max_block)),
    2 if above_55 => (4, 32.min(max_block)),
    1..=4 => (4, 16),
    5..=8 => (8, 16),
    _ => (16, 16),
  };
  let block = |side: usize| BlockSize::from_width_and_height(side, side);
  s.partition.partition_range = PartitionRange::new(block(min), block(max));
  s
}

fn config(
  width: usize, height: usize, chroma_sampling: ChromaSampling,
  bit_depth: usize, speed: u8, quantizer: u8, tiles: usize,
) -> EncoderConfig {
  EncoderConfig {
    width,
    height,
    time_base: Rational::new(1, 1),
    sample_aspect_ratio: Rational::new(1, 1),
    bit_depth,
    chroma_sampling,
    chroma_sample_position: ChromaSamplePosition::Unknown,
    pixel_range: PixelRange::Full,
    color_description: (chroma_sampling != Cs400).then_some(
      ColorDescription {
        transfer_characteristics: TransferCharacteristics::SRGB,
        color_primaries: ColorPrimaries::BT709,
        matrix_coefficients: MatrixCoefficients::BT601,
      },
    ),
    quantizer: quantizer.into(),
    tune: Tune::Psychovisual,
    tiles,
    speed_settings: still_settings(speed, quantizer),
    ..Default::default()
  }
}

/// One plane of a synthetic picture: a slope, some hard edges, and noise that
/// covers half of it, so flat, directional and busy blocks all occur.
fn sample(x: usize, y: usize, plane: usize, noise: u32, depth: usize) -> u32 {
  let max = (1u32 << depth) - 1;
  let slope = ((x * (5 + plane) + y * 3) % 512) as u32;
  let slope = if slope < 256 { slope } else { 511 - slope };
  let edge = if (x / 23 + y / 31 + plane) % 3 == 0 { 70 } else { 0 };
  let stripe = if (x + 2 * y) % 48 < 6 { 35 } else { 0 };
  let noise = if (x / 40 + y / 40) % 2 == 0 { noise % 48 } else { noise % 3 };
  let value = (slope * 3 / 5 + edge + stripe + noise).min(255);
  // Spread over the depth's range, with the low bits in use too.
  ((value << (depth - 8)) + (noise & ((1 << (depth - 8)) - 1))).min(max)
}

/// One plane of a picture of small marks in a few flat colours, with bands of
/// chroma that luma does not follow.
fn screen(x: usize, y: usize, plane: usize, depth: usize) -> u32 {
  let (cx, cy, gx, gy) = (x / 8, y / 8, x % 8, y % 8);
  let ink = (1..6).contains(&gx)
    && (1..7).contains(&gy)
    && match (cx * 7 + cy * 13) % 5 {
      0 => gx == 1 || gy == 6,
      1 => gx == 3 || gy == 1,
      2 => gx + gy == 7 || gy == 3,
      3 => gx == 1 || gx == 5 || gy == 1,
      _ => false,
    };
  let accent = (cy / 2 + cx / 3) % 3 == 0;
  let band = ((x + 2 * y) / 6) % 3;
  let value = match (plane, ink, accent) {
    (0, true, _) => 24,
    (0, false, true) => 168,
    (0, false, false) => 232,
    (1, true, _) => 96,
    (1, false, _) => [128, 160, 112][band],
    (_, true, _) => 150,
    (_, false, _) => [128, 80, 140][band],
  };
  value << (depth - 8)
}

type Fill = fn(usize, usize, usize, u32, usize) -> u32;

fn fill<T: Pixel>(frame: &mut Frame<T>, cfg: &EncoderConfig, sample: Fill) {
  let mut seed = 0x2545_f491u32;
  let planes = if cfg.chroma_sampling == Cs400 { 1 } else { 3 };
  for (p, plane) in frame.planes[..planes].iter_mut().enumerate() {
    let width = (cfg.width + plane.cfg.xdec) >> plane.cfg.xdec;
    let height = (cfg.height + plane.cfg.ydec) >> plane.cfg.ydec;
    let mut slice = plane.mut_slice(Default::default());
    for (y, row) in slice.rows_iter_mut().take(height).enumerate() {
      for (x, px) in row[..width].iter_mut().enumerate() {
        // xorshift32
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        *px = T::cast_from(sample(x, y, p, seed >> 8, cfg.bit_depth));
      }
    }
  }
}

/// Encodes with and without the decoded picture. The bytes must not differ.
fn encode_as<T: Pixel>(
  cfg: &EncoderConfig, threads: usize, sample: Fill,
) -> Vec<u8> {
  let cfg = &EncoderConfig { reconstruction: true, ..cfg.clone() };
  let with = encode_once::<T>(cfg, threads, sample);
  let cfg = &EncoderConfig { reconstruction: false, ..cfg.clone() };
  let without = encode_once::<T>(cfg, threads, sample);
  assert!(with == without, "the decoded picture changes the bytes: {cfg:?}");
  with
}

fn encode_once<T: Pixel>(
  cfg: &EncoderConfig, threads: usize, sample: Fill,
) -> Vec<u8> {
  let config =
    Config::new().with_encoder_config(cfg.clone()).with_threads(threads);
  let mut ctx: Context<T> = config.new_context().expect("valid settings");
  let mut frame = ctx.new_frame();
  fill(&mut frame, cfg, sample);
  ctx.send_frame(frame).expect("the frame is accepted");
  ctx.flush();
  let mut av1 = Vec::new();
  loop {
    match ctx.receive_packet() {
      Ok(mut packet) => {
        assert_eq!(packet.rec.is_some(), cfg.reconstruction);
        av1.append(&mut packet.data);
      }
      Err(EncoderStatus::LimitReached) => break,
      Err(err) => panic!("encode failed: {err}"),
    }
  }
  av1
}

fn encode(cfg: &EncoderConfig, threads: usize) -> Vec<u8> {
  encode_picture(cfg, threads, sample)
}

fn encode_picture(
  cfg: &EncoderConfig, threads: usize, sample: Fill,
) -> Vec<u8> {
  if cfg.bit_depth == 8 {
    encode_as::<u8>(cfg, threads, sample)
  } else {
    encode_as::<u16>(cfg, threads, sample)
  }
}

/// 64-bit FNV-1a.
fn hash(bytes: &[u8]) -> u64 {
  bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
    (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
  })
}

/// Encodes every case and compares its length and hash, reporting all the
/// differences at once.
fn check(cases: &[(String, EncoderConfig, (usize, u64))]) {
  let mut wrong = Vec::new();
  for (name, cfg, expected) in cases {
    let bytes = encode(cfg, 2);
    let actual = (bytes.len(), hash(&bytes));
    if actual != *expected {
      wrong.push(format!("{name}: ({}, {:#018x})", actual.0, actual.1));
    }
  }
  assert!(wrong.is_empty(), "changed output:\n{}", wrong.join("\n"));
}

type Size = (usize, usize);

fn check_table(table: &[(Size, ChromaSampling, usize, u8, u8, usize, u64)]) {
  let cases: Vec<_> = table
    .iter()
    .map(|&((w, h), chroma, depth, speed, quantizer, len, hash)| {
      (
        format!("{w}x{h} {chroma:?} {depth}-bit s{speed} q{quantizer}"),
        config(w, h, chroma, depth, speed, quantizer, 1),
        (len, hash),
      )
    })
    .collect();
  check(&cases);
}

#[test]
fn eight_bit_444_bytes() {
  check_table(&[
    ((150, 101), Cs444, 8, 1, 60, 12551, 0xc7e0_ae9f_782b_5bf4),
    ((64, 64), Cs444, 8, 1, 130, 1943, 0xec32_5a27_edf6_c9c0),
    ((33, 70), Cs444, 8, 1, 200, 293, 0xfbee_cb60_736d_a040),
    ((97, 56), Cs444, 8, 2, 60, 4665, 0x3288_8668_322c_3bab),
    ((150, 101), Cs444, 8, 2, 130, 7171, 0x1035_f7a5_69d3_01be),
    ((64, 64), Cs444, 8, 2, 200, 446, 0xaded_027d_9183_576e),
    ((33, 70), Cs444, 8, 4, 60, 2229, 0x4013_4831_edc8_b12f),
    ((97, 56), Cs444, 8, 4, 130, 2664, 0x55bd_a0c6_4680_2484),
    ((150, 101), Cs444, 8, 4, 200, 1565, 0x25d4_40bc_f7f4_e2df),
    ((64, 64), Cs444, 8, 6, 60, 3600, 0xa799_ecf9_5132_884f),
    ((33, 70), Cs444, 8, 6, 130, 1311, 0xd755_a5cb_a5b9_306c),
    ((97, 56), Cs444, 8, 6, 200, 638, 0x91e4_de3e_c555_6d7c),
    ((150, 101), Cs444, 8, 7, 60, 13684, 0x1495_bda7_bdc1_5078),
    ((64, 64), Cs444, 8, 7, 130, 2052, 0x2b92_748f_5539_4c57),
    ((33, 70), Cs444, 8, 7, 200, 346, 0x29d4_2138_26c4_0c41),
    ((97, 56), Cs444, 8, 8, 60, 4881, 0xe9cc_aee3_62aa_6898),
    ((150, 101), Cs444, 8, 8, 130, 7452, 0x8d59_89ea_d770_d203),
    ((64, 64), Cs444, 8, 8, 200, 463, 0x5602_58f3_98b6_21b1),
    ((33, 70), Cs444, 8, 9, 60, 2607, 0x7d44_e659_ace9_645c),
    ((97, 56), Cs444, 8, 9, 130, 3065, 0x8fe6_988f_13ca_52a8),
    ((150, 101), Cs444, 8, 9, 200, 1691, 0x284d_9f34_b4e9_8115),
    ((64, 64), Cs444, 8, 10, 60, 4411, 0x197f_18b1_88cd_24b5),
    ((33, 70), Cs444, 8, 10, 130, 1529, 0x47ce_8e35_fe96_a5ec),
    ((97, 56), Cs444, 8, 10, 200, 733, 0x6404_340b_4dc0_fd72),
    ((1, 1), Cs444, 8, 6, 60, 45, 0x340c_6e4b_93cf_c599),
    ((5, 3), Cs444, 8, 1, 130, 62, 0x8640_611e_4051_3e77),
    ((17, 9), Cs444, 8, 4, 20, 362, 0x6977_fab1_4cb8_2a36),
    ((260, 131), Cs444, 8, 1, 20, 40988, 0x6a8b_b3a0_6851_a554),
    ((260, 131), Cs444, 8, 6, 250, 1204, 0x3a43_f9df_8ee4_e7f2),
  ]);
}

#[test]
fn monochrome_bytes() {
  check_table(&[
    ((150, 101), Cs400, 8, 1, 60, 4649, 0xb2f6_6342_26c5_93fa),
    ((64, 64), Cs400, 8, 4, 130, 758, 0x2f94_25b0_72e6_22bd),
    ((33, 70), Cs400, 8, 6, 60, 883, 0x87c5_2b85_8166_5fbf),
    ((97, 56), Cs400, 8, 7, 200, 223, 0x0cbc_f0fa_cb00_9574),
    ((150, 101), Cs400, 8, 10, 60, 5937, 0xab89_618f_8075_869e),
    ((7, 2), Cs400, 8, 6, 60, 44, 0x166d_5c88_7ce1_1135),
    ((97, 56), Cs400, 10, 4, 60, 1816, 0x8d43_7cac_7194_8739),
    ((97, 56), Cs400, 10, 6, 130, 1035, 0xc12a_1f23_ea68_34e2),
    ((33, 70), Cs400, 12, 10, 60, 1063, 0xc25a_3d50_fa87_cb5d),
  ]);
}

#[test]
fn subsampled_bytes() {
  check_table(&[
    ((150, 101), Cs420, 8, 1, 60, 7390, 0xddff_a4d8_528b_a752),
    ((64, 64), Cs420, 8, 4, 130, 1469, 0x0e5e_2f45_5052_ebae),
    ((33, 70), Cs420, 8, 6, 200, 349, 0xe6ce_bd56_5be5_f9b4),
    ((97, 56), Cs420, 8, 7, 60, 3063, 0x55c7_1ac5_2347_b90e),
    ((150, 101), Cs420, 8, 10, 130, 5246, 0xb5c2_5734_8d23_6ee3),
    ((64, 64), Cs422, 8, 1, 200, 426, 0x38df_4eac_b19f_8848),
    ((33, 70), Cs422, 8, 4, 60, 1761, 0xa19d_d484_4d12_9257),
    ((97, 56), Cs422, 8, 6, 130, 2324, 0x2449_dd4a_9057_163a),
    ((150, 101), Cs422, 8, 7, 200, 1585, 0x148a_2911_bbed_811b),
    ((64, 64), Cs422, 8, 10, 60, 3204, 0xbf2b_0231_07a3_cfbd),
    ((3, 5), Cs420, 8, 6, 60, 78, 0x2020_ee8d_437f_3447),
    ((18, 10), Cs422, 8, 4, 60, 266, 0x6687_cb30_b051_d6a9),
  ]);
}

#[test]
fn high_bit_depth_bytes() {
  check_table(&[
    ((150, 101), Cs444, 10, 1, 60, 12960, 0x243c_9b46_64bb_7a66),
    ((64, 64), Cs420, 10, 1, 60, 2383, 0xc115_114f_5738_513f),
    ((33, 70), Cs444, 12, 1, 130, 1261, 0xaa05_f6ba_afd5_0c43),
    ((97, 56), Cs444, 10, 4, 130, 2702, 0xcdff_8145_edc7_59e6),
    ((150, 101), Cs420, 10, 4, 200, 1411, 0xb015_d2b5_6f6d_58b5),
    ((64, 64), Cs444, 12, 4, 200, 439, 0xdbb6_6cb3_a020_01b7),
    ((33, 70), Cs444, 10, 6, 60, 2422, 0x6707_b054_7ede_0ab2),
    ((97, 56), Cs420, 10, 6, 60, 3145, 0xab42_4304_c0bd_c783),
    ((150, 101), Cs444, 12, 6, 130, 7471, 0x619e_e87e_6242_a06a),
    ((64, 64), Cs444, 10, 7, 130, 2062, 0x3cad_c762_8d1d_fa4e),
    ((33, 70), Cs420, 10, 7, 200, 353, 0x98d5_1b4c_07b8_21be),
    ((97, 56), Cs444, 12, 7, 200, 650, 0xc20b_29c3_f2a4_ab60),
    ((150, 101), Cs444, 10, 10, 60, 18602, 0x518f_49bb_c534_3113),
    ((64, 64), Cs420, 10, 10, 60, 2670, 0x591c_f840_7a3b_efcc),
    ((33, 70), Cs444, 12, 10, 130, 1547, 0xd31a_11b0_2471_a7e6),
    ((97, 56), Cs422, 10, 4, 60, 3913, 0xd151_ab0c_1d9c_b6cb),
    ((97, 56), Cs420, 12, 6, 60, 3175, 0x0e6e_9f38_e424_0b09),
    ((97, 56), Cs422, 12, 7, 130, 2319, 0x5fc5_b8e2_e406_71ec),
  ]);
}

/// Settings a caller may choose that the presets above leave alone.
#[test]
fn optional_tool_bytes() {
  let base = || config(150, 101, Cs444, 8, 4, 60, 1);
  let mut cases = Vec::new();
  let mut case = |name: &str,
                  change: &dyn Fn(&mut EncoderConfig),
                  expected: (usize, u64)| {
    let mut cfg = base();
    change(&mut cfg);
    cases.push((name.to_owned(), cfg, expected));
  };
  case("psnr", &|c| c.tune = Tune::Psnr, (13530, 0x14b8_4406_52ff_c610));
  case(
    "psnr, pixel domain distortion",
    &|c| {
      c.tune = Tune::Psnr;
      c.speed_settings.transform.tx_domain_distortion = false;
    },
    (13582, 0x93bb_b64a_d5e5_22b1),
  );
  case(
    "pixel domain distortion",
    &|c| c.speed_settings.transform.tx_domain_distortion = false,
    (12794, 0xf911_9c81_94a7_8908),
  );
  case(
    "no segmentation",
    &|c| c.speed_settings.segmentation = SegmentationLevel::Disabled,
    (12779, 0x9b25_d69e_609d_14e9),
  );
  case(
    "complex segmentation",
    &|c| c.speed_settings.segmentation = SegmentationLevel::Complex,
    (12570, 0xc19b_751c_0cd6_4746),
  );
  case(
    "full segmentation",
    &|c| c.speed_settings.segmentation = SegmentationLevel::Full,
    (12596, 0x998b_8af9_3ed5_d7f2),
  );
  case(
    "rectangles",
    &|c| {
      c.speed_settings.partition.non_square_partition_max_threshold =
        BlockSize::BLOCK_64X64;
    },
    (12696, 0x70a0_1af6_2de9_39db),
  );
  case(
    "coefficient rate tables",
    &|c| c.speed_settings.transform.coeff_rate_tables = true,
    (12745, 0x4b23_6997_e92f_523c),
  );
  case(
    "coefficient rate tables, preset 6",
    &|c| {
      c.speed_settings = SpeedSettings::from_preset(6);
      c.speed_settings.transform.coeff_rate_tables = true;
    },
    (13505, 0x078c_9fd8_ab0f_fcaa),
  );
  case(
    "pruned transform search",
    &|c| {
      c.speed_settings.transform.reduced_tx_set = false;
      c.speed_settings.transform.prune_tx_search = true;
    },
    (12650, 0x8d84_efb5_063f_4957),
  );
  case(
    "quantization matrices",
    &|c| c.quant_matrices = true,
    (10832, 0x0d45_c996_1feb_14ab),
  );
  case(
    "quantization matrices, 4:2:0 10-bit preset 6",
    &|c| {
      c.speed_settings = SpeedSettings::from_preset(6);
      c.chroma_sampling = Cs420;
      c.bit_depth = 10;
      c.quant_matrices = true;
    },
    (7141, 0xbb6e_b5ad_08e1_ddff),
  );
  case(
    "shared DC quantizer",
    &|c| c.shared_dc_quantizer = true,
    (12773, 0x592b_92c3_0a71_540b),
  );
  let screened = |c: &mut EncoderConfig| {
    c.speed_settings = SpeedSettings::from_preset(6);
    c.speed_settings.transform.coeff_rate_tables = true;
    c.speed_settings.transform.reduced_tx_set = false;
    c.speed_settings.partition.partition_range =
      PartitionRange::new(BlockSize::BLOCK_8X8, BlockSize::BLOCK_32X32);
    c.speed_settings.screening = Some(ScreeningSettings::default());
  };
  case(
    "a quantizer fitted to the picture",
    &|c| {
      c.fit_quantizer = Some(|quantizer, texture| {
        quantizer - (40. * texture.grain + 20. * texture.smooth) as u8
      });
    },
    (13150, 0x8f49_d9f5_afe8_aa3f),
  );
  case("screened search", &|c| screened(c), (13497, 0xa065_0f27_ba7c_3b8b));
  case(
    "screened search, every setting, matrices and palette",
    &|c| {
      screened(c);
      c.quant_matrices = true;
      c.palette = true;
      c.speed_settings.screening = Some(ScreeningSettings {
        luma_modes: 3,
        turned_modes: 2,
        every_transform: true,
        chroma_modes: 2,
        more_chroma_modes: true,
        split_8x8: Some(4),
        few_4x4_modes: true,
        level_choice: 0.5,
        transform_window: Some(1.15),
        ..Default::default()
      });
    },
    (10535, 0x9013_7acd_5fbb_0e7f),
  );
  case(
    "screened search with halves and smaller transforms",
    &|c| {
      screened(c);
      c.quant_matrices = true;
      c.speed_settings.segment_slack = 1.05;
      c.speed_settings.screening = Some(ScreeningSettings {
        split_8x8: Some(16),
        halve_8x8: Some(8),
        halve_16x16: Some(8),
        divide_within: 1.1,
        split_transforms: Some(4),
        level_choice: 0.5,
        ..Default::default()
      });
    },
    (10684, 0x93fd_6abc_0a9d_7848),
  );
  case(
    "screened search, 4:2:0 10-bit",
    &|c| {
      screened(c);
      c.chroma_sampling = Cs420;
      c.bit_depth = 10;
    },
    (7990, 0x8188_15e8_a0b0_882f),
  );
  case("palette", &|c| c.palette = true, (12454, 0xbb8f_a1f5_41f8_964b));
  case("quantizer 0", &|c| c.quantizer = 0, (33105, 0xfe81_274e_9c7b_d2c1));
  case("quantizer 255", &|c| c.quantizer = 255, (560, 0x3212_26d7_69db_6d57));
  case(
    "preset 0",
    &|c| c.speed_settings = SpeedSettings::from_preset(0),
    (12385, 0x87d5_2a69_b5da_7ec6),
  );
  case(
    "preset 6",
    &|c| c.speed_settings = SpeedSettings::from_preset(6),
    (13564, 0x476a_ea7f_14dc_7de6),
  );
  case(
    "preset 9",
    &|c| c.speed_settings = SpeedSettings::from_preset(9),
    (15620, 0x0c81_dbc2_c302_2d04),
  );
  case(
    "preset 10",
    &|c| c.speed_settings = SpeedSettings::from_preset(10),
    (17478, 0x7833_9e82_973e_8ee1),
  );
  case(
    "limited range",
    &|c| {
      c.pixel_range = PixelRange::Limited;
      c.color_description = None;
    },
    (12762, 0x0e86_e3e8_1792_702a),
  );
  case(
    "wide pixels",
    &|c| c.sample_aspect_ratio = Rational::new(4, 3),
    (12769, 0x05bd_c929_def2_934e),
  );
  case(
    "light levels",
    &|c| {
      c.content_light = Some(ContentLight {
        max_content_light_level: 1000,
        max_frame_average_light_level: 400,
      });
      c.mastering_display = Some(MasteringDisplay {
        primaries: [ChromaticityPoint { x: 1, y: 2 }; 3],
        white_point: ChromaticityPoint { x: 3, y: 4 },
        max_luminance: 5,
        min_luminance: 6,
      });
    },
    (12801, 0xb535_20f3_6d94_55ca),
  );
  case(
    "fixed tile grid",
    &|c| {
      c.tiles = 0;
      c.tile_cols = 2;
      c.tile_rows = 2;
    },
    (12983, 0xc09f_3cbf_49fd_0b76),
  );
  case("level", &|c| c.level_idx = Some(8), (12765, 0xc7f3_9592_7c7f_df77));
  check(&cases);
}

/// The palette search, on a picture made for it and off it.
#[test]
fn palette_bytes() {
  let mut wrong = Vec::new();
  for (size, chroma, depth, speed, tiles, expected) in [
    ((150, 101), Cs444, 8, 4, 1, (3738, 0x3da4_d7b3_e858_ae35)),
    ((70, 46), Cs420, 8, 2, 1, (452, 0x5820_a98f_4e7a_1ea0)),
    ((97, 56), Cs422, 10, 6, 1, (1065, 0xed0e_f1e6_3056_5897)),
    ((150, 101), Cs400, 12, 7, 1, (919, 0xf72d_2c72_64c4_7371)),
    ((300, 200), Cs444, 10, 4, 4, (14826, 0xbdd4_469a_426f_2cd4)),
  ] {
    let mut cfg = config(size.0, size.1, chroma, depth, speed, 100, tiles);
    let marks: Fill = |x, y, plane, _, depth| screen(x, y, plane, depth);
    let without = encode_picture(&cfg, 2, marks);
    cfg.palette = true;
    let with = encode_picture(&cfg, 2, marks);
    let actual = (with.len(), hash(&with));
    if actual != expected || with.len() >= without.len() {
      wrong.push(format!(
        "{size:?} {chroma:?} {depth}-bit s{speed}: ({}, {:#018x}), {} without",
        actual.0,
        actual.1,
        without.len()
      ));
    }
  }
  assert!(wrong.is_empty(), "changed output:\n{}", wrong.join("\n"));
}

/// Estimated rates cannot weigh a palette, so the setting does nothing there.
#[test]
fn estimated_rates_leave_palettes_out() {
  let mut cfg = config(150, 101, Cs444, 8, 10, 100, 1);
  assert!(cfg.speed_settings.transform.tx_domain_rate);
  let marks: Fill = |x, y, plane, _, depth| screen(x, y, plane, depth);
  let without = encode_picture(&cfg, 1, marks);
  cfg.palette = true;
  assert!(without == encode_picture(&cfg, 1, marks));
}

/// Several tiles, and the same bytes however many threads encode them.
#[test]
fn tiled_bytes_do_not_depend_on_threads() {
  let mut cases = Vec::new();
  for (chroma, depth, speed, quantizer, expected) in [
    (Cs444, 8, 6, 60, (208568, 0x26de_15a8_2225_0c4c)),
    (Cs444, 8, 1, 130, (106922, 0x7535_47af_ae13_d687)),
    (Cs400, 8, 6, 60, (76681, 0x7828_a434_879c_7fdb)),
    (Cs420, 10, 4, 60, (118318, 0x14dc_1030_a5a9_9b2c)),
    (Cs420, 8, 10, 130, (78858, 0x6191_faee_8be7_eb81)),
  ] {
    let cfg = config(610, 395, chroma, depth, speed, quantizer, 6);
    let tiles = Config::new()
      .with_encoder_config(cfg.clone())
      .tiling_info()
      .expect("valid settings");
    assert!(tiles.cols * tiles.rows >= 6);
    let one = encode(&cfg, 1);
    let several = encode(&cfg, 5);
    assert!(one == several, "thread count changed the {chroma:?} bytes");
    cases.push((format!("tiled {chroma:?} s{speed}"), cfg, expected));
  }
  check(&cases);
}

/// Views of the picture never reach past the tile they are cut from, whatever
/// part of the last block or superblock the picture fills.
#[test]
fn every_edge_position_encodes() {
  const SIDES: [usize; 10] = [1, 3, 8, 9, 16, 57, 63, 64, 65, 73];
  for (i, width) in SIDES.into_iter().enumerate() {
    for (j, height) in SIDES.into_iter().enumerate() {
      let chroma = [Cs420, Cs422, Cs444, Cs400][(i + j) % 4];
      let depth = [8, 10][j % 2];
      let speed = [2, 4, 6, 7, 10][(i + 2 * j) % 5];
      let cfg = config(width, height, chroma, depth, speed, 60, 1 + i % 3);
      assert!(!encode(&cfg, 2).is_empty(), "{cfg:?}");
    }
  }
}
