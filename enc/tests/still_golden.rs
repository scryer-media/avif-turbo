// Copyright (c) 2026, The dav1fe contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! The exact bytes of still pictures, as hashes taken from the encoder as it
//! was imported. A change that only removes code leaves every one alone.

use rav1e::prelude::*;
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
  s.lrf = above_55 && speed <= 8;
  s.sgr_complexity = if speed <= 2 {
    SGRComplexityLevel::Full
  } else {
    SGRComplexityLevel::Reduced
  };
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
    ((150, 101), Cs444, 8, 1, 60, 12562, 0x1ece_abd1_92e6_b547),
    ((64, 64), Cs444, 8, 1, 130, 1949, 0x1e21_166a_2dac_54e4),
    ((33, 70), Cs444, 8, 1, 200, 293, 0xfbee_cb60_736d_a040),
    ((97, 56), Cs444, 8, 2, 60, 4670, 0x8da7_9315_6650_ed60),
    ((150, 101), Cs444, 8, 2, 130, 7182, 0xb7e9_1ba0_c13c_6ee9),
    ((64, 64), Cs444, 8, 2, 200, 446, 0xaded_027d_9183_576e),
    ((33, 70), Cs444, 8, 4, 60, 2231, 0xa943_4413_236c_4d4c),
    ((97, 56), Cs444, 8, 4, 130, 2672, 0x7663_7b05_2f49_b18b),
    ((150, 101), Cs444, 8, 4, 200, 1565, 0x25d4_40bc_f7f4_e2df),
    ((64, 64), Cs444, 8, 6, 60, 3609, 0x84c9_496b_0caa_c568),
    ((33, 70), Cs444, 8, 6, 130, 1313, 0x55ed_aca1_15eb_7115),
    ((97, 56), Cs444, 8, 6, 200, 638, 0x91e4_de3e_c555_6d7c),
    ((150, 101), Cs444, 8, 7, 60, 13701, 0x9017_aa48_6e86_94b4),
    ((64, 64), Cs444, 8, 7, 130, 2061, 0x7a30_11e8_15ec_e007),
    ((33, 70), Cs444, 8, 7, 200, 346, 0x29d4_2138_26c4_0c41),
    ((97, 56), Cs444, 8, 8, 60, 4890, 0x74ed_06ec_651e_0882),
    ((150, 101), Cs444, 8, 8, 130, 7467, 0x6e9c_5dc8_5ea4_bb3e),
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
    ((260, 131), Cs444, 8, 1, 20, 40998, 0x3584_6ab9_fb2f_d3ed),
    ((260, 131), Cs444, 8, 6, 250, 1204, 0x3a43_f9df_8ee4_e7f2),
  ]);
}

#[test]
fn monochrome_bytes() {
  check_table(&[
    ((150, 101), Cs400, 8, 1, 60, 4650, 0x6643_f2c4_10e2_f800),
    ((64, 64), Cs400, 8, 4, 130, 761, 0x80c4_5a9c_d4dd_83e9),
    ((33, 70), Cs400, 8, 6, 60, 884, 0x812c_6991_2bc3_b6e2),
    ((97, 56), Cs400, 8, 7, 200, 223, 0x0cbc_f0fa_cb00_9574),
    ((150, 101), Cs400, 8, 10, 60, 5937, 0xab89_618f_8075_869e),
    ((7, 2), Cs400, 8, 6, 60, 44, 0x166d_5c88_7ce1_1135),
    ((97, 56), Cs400, 10, 4, 60, 1818, 0xcb09_efd4_c5a7_ebb5),
    ((97, 56), Cs400, 10, 6, 130, 1038, 0xc782_80f0_d14a_d7bb),
    ((33, 70), Cs400, 12, 10, 60, 1063, 0xc25a_3d50_fa87_cb5d),
  ]);
}

#[test]
fn subsampled_bytes() {
  check_table(&[
    ((150, 101), Cs420, 8, 1, 60, 7395, 0xe2f1_a691_ed84_19f9),
    ((64, 64), Cs420, 8, 4, 130, 1474, 0x83ea_29a9_285a_5ccb),
    ((33, 70), Cs420, 8, 6, 200, 349, 0xe6ce_bd56_5be5_f9b4),
    ((97, 56), Cs420, 8, 7, 60, 3068, 0xa786_fb5a_b698_4417),
    ((150, 101), Cs420, 8, 10, 130, 5246, 0xb5c2_5734_8d23_6ee3),
    ((64, 64), Cs422, 8, 1, 200, 426, 0x38df_4eac_b19f_8848),
    ((33, 70), Cs422, 8, 4, 60, 1763, 0xca49_cd4e_6191_1609),
    ((97, 56), Cs422, 8, 6, 130, 2328, 0x76c5_0e25_d7a5_4af4),
    ((150, 101), Cs422, 8, 7, 200, 1585, 0x148a_2911_bbed_811b),
    ((64, 64), Cs422, 8, 10, 60, 3204, 0xbf2b_0231_07a3_cfbd),
    ((3, 5), Cs420, 8, 6, 60, 78, 0x2020_ee8d_437f_3447),
    ((18, 10), Cs422, 8, 4, 60, 266, 0x6687_cb30_b051_d6a9),
  ]);
}

#[test]
fn high_bit_depth_bytes() {
  check_table(&[
    ((150, 101), Cs444, 10, 1, 60, 12968, 0x22af_5725_fbc4_5819),
    ((64, 64), Cs420, 10, 1, 60, 2387, 0x24db_5312_a5de_430e),
    ((33, 70), Cs444, 12, 1, 130, 1262, 0x77f4_cbec_f2a4_3053),
    ((97, 56), Cs444, 10, 4, 130, 2709, 0xd007_0506_98d7_5bc8),
    ((150, 101), Cs420, 10, 4, 200, 1411, 0xb015_d2b5_6f6d_58b5),
    ((64, 64), Cs444, 12, 4, 200, 439, 0xdbb6_6cb3_a020_01b7),
    ((33, 70), Cs444, 10, 6, 60, 2424, 0x9e1d_18d3_41b9_fa67),
    ((97, 56), Cs420, 10, 6, 60, 3151, 0xe824_ba75_940a_05c0),
    ((150, 101), Cs444, 12, 6, 130, 7486, 0xa628_c0b3_189e_cfbd),
    ((64, 64), Cs444, 10, 7, 130, 2070, 0x5f58_4dd4_f9f3_48e3),
    ((33, 70), Cs420, 10, 7, 200, 353, 0x98d5_1b4c_07b8_21be),
    ((97, 56), Cs444, 12, 7, 200, 650, 0xc20b_29c3_f2a4_ab60),
    ((150, 101), Cs444, 10, 10, 60, 18602, 0x518f_49bb_c534_3113),
    ((64, 64), Cs420, 10, 10, 60, 2670, 0x591c_f840_7a3b_efcc),
    ((33, 70), Cs444, 12, 10, 130, 1547, 0xd31a_11b0_2471_a7e6),
    ((97, 56), Cs422, 10, 4, 60, 3917, 0x92ad_f23d_8aea_97f7),
    ((97, 56), Cs420, 12, 6, 60, 3180, 0x3f20_e501_a17e_3697),
    ((97, 56), Cs422, 12, 7, 130, 2324, 0xcd94_3673_ad5b_1921),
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
  case("psnr", &|c| c.tune = Tune::Psnr, (13535, 0x143c_f622_e8dc_ebce));
  case(
    "psnr, pixel domain distortion",
    &|c| {
      c.tune = Tune::Psnr;
      c.speed_settings.transform.tx_domain_distortion = false;
    },
    (13590, 0x00f2_f1a0_a67c_678a),
  );
  case(
    "pixel domain distortion",
    &|c| c.speed_settings.transform.tx_domain_distortion = false,
    (12808, 0xb285_cb0b_4264_1839),
  );
  case(
    "cdef search",
    &|c| c.cdef_search = true,
    (12773, 0xc101_4e60_d86a_f30f),
  );
  case(
    "no segmentation",
    &|c| c.speed_settings.segmentation = SegmentationLevel::Disabled,
    (12788, 0xb2bc_5a54_8cd0_08f2),
  );
  case(
    "complex segmentation",
    &|c| c.speed_settings.segmentation = SegmentationLevel::Complex,
    (12578, 0xd68e_8482_bda6_bc06),
  );
  case(
    "full segmentation",
    &|c| c.speed_settings.segmentation = SegmentationLevel::Full,
    (12607, 0xfcf6_1f0f_e693_9075),
  );
  case(
    "restoration on skip",
    &|c| c.speed_settings.lru_on_skip = true,
    (12770, 0x24ee_e1d1_020f_8573),
  );
  case(
    "rectangles",
    &|c| {
      c.speed_settings.partition.non_square_partition_max_threshold =
        BlockSize::BLOCK_64X64;
    },
    (12704, 0x7cf3_2fd3_204c_ec3c),
  );
  case(
    "coefficient rate tables",
    &|c| c.speed_settings.transform.coeff_rate_tables = true,
    (12754, 0x9ba9_ed91_abf1_a2cc),
  );
  case(
    "coefficient rate tables, preset 6",
    &|c| {
      c.speed_settings = SpeedSettings::from_preset(6);
      c.speed_settings.transform.coeff_rate_tables = true;
    },
    (13521, 0x9745_6568_84ba_f3ce),
  );
  case(
    "pruned transform search",
    &|c| {
      c.speed_settings.transform.reduced_tx_set = false;
      c.speed_settings.transform.prune_tx_search = true;
    },
    (12657, 0xf4e7_69dc_683d_f1c6),
  );
  case(
    "quantization matrices",
    &|c| c.quant_matrices = true,
    (10846, 0x8c7f_542c_284e_4b90),
  );
  case(
    "quantization matrices, 4:2:0 10-bit preset 6",
    &|c| {
      c.speed_settings = SpeedSettings::from_preset(6);
      c.chroma_sampling = Cs420;
      c.bit_depth = 10;
      c.quant_matrices = true;
    },
    (7153, 0x81e1_fba1_1bce_f7aa),
  );
  case(
    "shared DC quantizer",
    &|c| c.shared_dc_quantizer = true,
    (12783, 0x07d7_d250_250c_5c3f),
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
        quantizer - (40. * texture.rough + 20. * texture.smooth) as u8
      });
    },
    (14823, 0xa278_b27b_72fd_faca),
  );
  case("screened search", &|c| screened(c), (13513, 0xba28_bf4f_2230_a6eb));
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
    (10551, 0xc28b_e4e1_d1c2_35fe),
  );
  case(
    "screened search, 4:2:0 10-bit",
    &|c| {
      screened(c);
      c.chroma_sampling = Cs420;
      c.bit_depth = 10;
    },
    (7999, 0x84d3_7340_0b63_2c53),
  );
  case("palette", &|c| c.palette = true, (12457, 0x29f6_f83b_446f_f53e));
  case("quantizer 0", &|c| c.quantizer = 0, (33108, 0x6147_bb40_4680_fcd4));
  case("quantizer 255", &|c| c.quantizer = 255, (561, 0x96b4_b2a1_6b56_12c4));
  case(
    "preset 0",
    &|c| c.speed_settings = SpeedSettings::from_preset(0),
    (12390, 0x7de5_df0a_ffea_b537),
  );
  case(
    "preset 6",
    &|c| c.speed_settings = SpeedSettings::from_preset(6),
    (13580, 0xf1b9_19f5_c814_a351),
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
    (12767, 0x7185_a5f7_4f4b_cd79),
  );
  case(
    "wide pixels",
    &|c| c.sample_aspect_ratio = Rational::new(4, 3),
    (12774, 0xc10f_cb9c_e730_7579),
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
    (12806, 0x3551_811f_ba82_3201),
  );
  case(
    "fixed tile grid",
    &|c| {
      c.tiles = 0;
      c.tile_cols = 2;
      c.tile_rows = 2;
    },
    (12989, 0xac40_a3a0_6b4c_af27),
  );
  case("level", &|c| c.level_idx = Some(8), (12770, 0x8bc3_b765_f138_63de));
  check(&cases);
}

/// The palette search, on a picture made for it and off it.
#[test]
fn palette_bytes() {
  let mut wrong = Vec::new();
  for (size, chroma, depth, speed, tiles, expected) in [
    ((150, 101), Cs444, 8, 4, 1, (3739, 0x3623_6b74_917e_4d9d)),
    ((70, 46), Cs420, 8, 2, 1, (454, 0xebe8_9c1d_2c70_7e20)),
    ((97, 56), Cs422, 10, 6, 1, (1067, 0x0010_6eab_34e3_77ad)),
    ((150, 101), Cs400, 12, 7, 1, (920, 0x78a3_9f29_942a_d4a7)),
    ((300, 200), Cs444, 10, 4, 4, (14833, 0x1051_a813_9873_beff)),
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
    (Cs444, 8, 6, 60, (208929, 0xd1d9_c0e6_6848_1438)),
    (Cs444, 8, 1, 130, (107162, 0x2717_7f4a_b1c2_d1c9)),
    (Cs400, 8, 6, 60, (76801, 0x036b_1384_8081_510e)),
    (Cs420, 10, 4, 60, (118431, 0xf27a_6fba_b3b6_878a)),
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
