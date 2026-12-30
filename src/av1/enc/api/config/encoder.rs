// Copyright (c) 2020-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use itertools::*;

use crate::av1::enc::activity::Texture;
use crate::av1::enc::api::color::*;
use crate::av1::enc::api::config::GrainTableSegment;
use crate::av1::enc::api::{Rational, SpeedSettings};
use crate::av1::enc::encoder::Tune;

use std::fmt;

/// Gives the quantizer of a picture from the one asked for and what the
/// picture is made of.
pub type QuantizerFit = fn(u8, Texture) -> u8;

/// Encoder settings which impact the produced bitstream.
#[derive(Clone, Debug)]
pub struct EncoderConfig {
  // output size
  /// Width of the frames in pixels.
  pub width: usize,
  /// Height of the frames in pixels.
  pub height: usize,
  /// Sample aspect ratio (for anamorphic video).
  pub sample_aspect_ratio: Rational,
  /// Video time base.
  pub time_base: Rational,

  // data format and ancillary color information
  /// Bit depth.
  pub bit_depth: usize,
  /// Chroma subsampling.
  pub chroma_sampling: ChromaSampling,
  /// Chroma sample position.
  pub chroma_sample_position: ChromaSamplePosition,
  /// Pixel value range.
  pub pixel_range: PixelRange,
  /// Content color description (primaries, transfer characteristics, matrix).
  pub color_description: Option<ColorDescription>,
  /// HDR mastering display parameters.
  pub mastering_display: Option<MasteringDisplay>,
  /// HDR content light parameters.
  pub content_light: Option<ContentLight>,

  /// AV1 level index to target (0-31).
  /// If None, allow the encoder to decide.
  /// Currently, rav1e is unable to guarantee that the output bitstream
  /// meets the rate limitations of the specified level.
  pub level_idx: Option<u8>,

  // encoder configuration
  /// The base quantizer to use.
  pub quantizer: usize,
  /// Adjusts the quantizer to the picture, where `tune` is
  /// [`Tune::Psychovisual`]. Off by default.
  pub fit_quantizer: Option<QuantizerFit>,
  /// Whether the packet returns the decoded picture.
  ///
  /// The encoded bytes are the same without it, and the encoder then skips
  /// the filter passes that only finish the decoded picture.
  pub reconstruction: bool,
  /// Weighs the quantizer step of each coefficient by a matrix chosen from
  /// the quantizer, coarser for the higher frequencies. Off by default.
  pub quant_matrices: bool,
  /// Quantizes the DC of chroma as finely as the DC of luma at 4:4:4, where
  /// chroma otherwise takes a coarser step. Off by default.
  pub shared_dc_quantizer: bool,
  /// Gives the DC and the AC of every plane the quantizer index of the frame,
  /// and counts the error of every plane alike. It takes the place of
  /// `shared_dc_quantizer`. Off by default.
  pub one_quantizer_index: bool,
  /// Searches for blocks that few colours describe better than the other
  /// modes do, as in screenshots and drawings. Off by default. The search
  /// needs measured rates, so `tx_domain_rate` leaves it out.
  pub palette: bool,
  /// Codes the tiles on the calling thread, one after the other, without
  /// Rayon. Off by default. The encoded bytes are the same.
  pub serial: bool,
  /// Metric to tune the quality for.
  pub tune: Tune,
  /// Parameters for grain synthesis.
  pub film_grain_params: Option<Vec<GrainTableSegment>>,
  /// Number of tiles horizontally. Must be a power of two.
  ///
  /// Overridden by [`tiles`], if present.
  ///
  /// [`tiles`]: #structfield.tiles
  pub tile_cols: usize,
  /// Number of tiles vertically. Must be a power of two.
  ///
  /// Overridden by [`tiles`], if present.
  ///
  /// [`tiles`]: #structfield.tiles
  pub tile_rows: usize,
  /// Total number of tiles desired.
  ///
  /// Encoder will try to optimally split to reach this number of tiles,
  /// rounded up. Overrides [`tile_cols`] and [`tile_rows`].
  ///
  /// [`tile_cols`]: #structfield.tile_cols
  /// [`tile_rows`]: #structfield.tile_rows
  pub tiles: usize,

  /// Settings which affect the encoding speed vs. quality trade-off.
  pub speed_settings: SpeedSettings,
}

/// Default preset for `EncoderConfig`: it is a balance between quality and
/// speed. See [`with_speed_preset()`].
///
/// [`with_speed_preset()`]: struct.EncoderConfig.html#method.with_speed_preset
impl Default for EncoderConfig {
  fn default() -> Self {
    const DEFAULT_SPEED: u8 = 6;
    Self::with_speed_preset(DEFAULT_SPEED)
  }
}

impl EncoderConfig {
  /// This is a preset which provides default settings according to a speed
  /// value in the specific range 0–10. Each speed value corresponds to a
  /// different preset. See [`from_preset()`]. If the input value is greater
  /// than 10, it will result in the same settings as 10.
  ///
  /// [`from_preset()`]: struct.SpeedSettings.html#method.from_preset
  pub fn with_speed_preset(speed: u8) -> Self {
    EncoderConfig {
      width: 640,
      height: 480,
      sample_aspect_ratio: Rational { num: 1, den: 1 },
      time_base: Rational { num: 1, den: 30 },

      bit_depth: 8,
      chroma_sampling: ChromaSampling::Cs420,
      chroma_sample_position: ChromaSamplePosition::Unknown,
      pixel_range: Default::default(),
      color_description: None,
      mastering_display: None,
      content_light: None,

      level_idx: None,

      quantizer: 100,
      fit_quantizer: None,
      reconstruction: true,
      quant_matrices: false,
      shared_dc_quantizer: false,
      one_quantizer_index: false,
      palette: false,
      serial: false,
      tune: Tune::default(),
      film_grain_params: None,
      tile_cols: 0,
      tile_rows: 0,
      tiles: 0,
      speed_settings: SpeedSettings::from_preset(speed),
    }
  }

  /// Returns the video frame rate computed from [`time_base`].
  ///
  /// [`time_base`]: #structfield.time_base
  pub fn frame_rate(&self) -> f64 {
    Rational::from_reciprocal(self.time_base).as_f64()
  }

  /// Computes the render width and height of the stream based
  /// on [`width`], [`height`], and [`sample_aspect_ratio`].
  ///
  /// [`width`]: #structfield.width
  /// [`height`]: #structfield.height
  /// [`sample_aspect_ratio`]: #structfield.sample_aspect_ratio
  pub fn render_size(&self) -> (usize, usize) {
    let sar = self.sample_aspect_ratio.as_f64();

    if sar > 1.0 {
      ((self.width as f64 * sar).round() as usize, self.height)
    } else {
      (self.width, (self.height as f64 / sar).round() as usize)
    }
  }

  /// Whether block distortions are weighted by a scale of their own.
  #[inline]
  pub const fn temporal_rdo(&self) -> bool {
    // Note: This function is called frequently, unlike most other functions here.

    // `distortion_scale` returns a scaling factor for the distortion of an 8x8
    // block (4x4 blocks simply use the scaling of the enclosing 8x8 block). As
    // long as distortion is always computed on <= 8x8 blocks, this has the
    // property that the scaled distortion of a 2Nx2N block is always equal to
    // the sum of the scaled distortions of the NxN sub-blocks it's made of,
    // this is a necessary property to be able to do RDO between multiple
    // partition sizes properly. Unfortunately, when tx domain distortion is
    // used, distortion is only known at the tx block level which might be
    // bigger than 8x8. So the scales are always disabled in that case.
    !self.speed_settings.transform.tx_domain_distortion
  }

  /// Describes whether the output is targeted as HDR
  pub fn is_hdr(&self) -> bool {
    self
      .color_description
      .map(|colors| {
        colors.transfer_characteristics == TransferCharacteristics::SMPTE2084
      })
      .unwrap_or(false)
  }

  /// The film grain of the picture, which is shown at timestamp zero.
  pub(crate) fn film_grain(&self) -> Option<&GrainTableSegment> {
    self
      .film_grain_params
      .as_ref()?
      .iter()
      .find(|entry| entry.start_time == 0 && entry.end_time > 0)
  }
}

impl fmt::Display for EncoderConfig {
  fn fmt(&self, f: &mut fmt::Formatter) -> Result<(), fmt::Error> {
    let pairs = [
      ("quantizer", self.quantizer.to_string()),
      ("tune", self.tune.to_string()),
      ("fast_deblock", self.speed_settings.fast_deblock.to_string()),
      ("cdef", self.speed_settings.cdef.to_string()),
      (
        "min_block_size",
        self.speed_settings.partition.partition_range.min.to_string(),
      ),
      (
        "max_block_size",
        self.speed_settings.partition.partition_range.max.to_string(),
      ),
      (
        "non_square_partition_max_threshold",
        self
          .speed_settings
          .partition
          .non_square_partition_max_threshold
          .to_string(),
      ),
      (
        "reduced_tx_set",
        self.speed_settings.transform.reduced_tx_set.to_string(),
      ),
      (
        "tx_domain_distortion",
        self.speed_settings.transform.tx_domain_distortion.to_string(),
      ),
      (
        "tx_domain_rate",
        self.speed_settings.transform.tx_domain_rate.to_string(),
      ),
      (
        "coeff_rate_tables",
        self.speed_settings.transform.coeff_rate_tables.to_string(),
      ),
      (
        "prune_tx_search",
        self.speed_settings.transform.prune_tx_search.to_string(),
      ),
      (
        "rdo_tx_decision",
        self.speed_settings.transform.rdo_tx_decision.to_string(),
      ),
      (
        "tx_type_per_block",
        self.speed_settings.transform.tx_type_per_block.to_string(),
      ),
      (
        "extended_partitions",
        self.speed_settings.partition.extended.to_string(),
      ),
      (
        "bounded_blocks",
        self.speed_settings.partition.bounded_blocks.to_string(),
      ),
      (
        "prune_partitions_by_costs",
        self.speed_settings.partition.prune_by_costs.to_string(),
      ),
      (
        "reduced_intra_types",
        self.speed_settings.transform.reduced_intra_types.to_string(),
      ),
      (
        "fewer_square_sizes",
        self.speed_settings.transform.fewer_square_sizes.to_string(),
      ),
      (
        "bound_tx_blocks",
        self.speed_settings.transform.bound_tx_blocks.to_string(),
      ),
      (
        "plain_levels_far_off",
        self.speed_settings.transform.plain_levels_far_off.to_string(),
      ),
      ("level_choice", self.speed_settings.transform.level_choice.to_string()),
      ("noise_norm", self.speed_settings.transform.noise_norm.to_string()),
      ("sharp_levels", self.speed_settings.transform.sharp_levels.to_string()),
      ("ac_bias", self.speed_settings.ac_bias.to_string()),
      ("deblock_sharpness", self.speed_settings.deblock_sharpness.to_string()),
      ("key_frame_lambda", self.speed_settings.key_frame_lambda.to_string()),
      ("chroma_offsets", self.speed_settings.chroma_offsets.to_string()),
      ("variance_boost", self.speed_settings.variance_boost.to_string()),
      ("still_lambda", self.speed_settings.still_lambda.to_string()),
      ("cdef_search", self.speed_settings.cdef_search.to_string()),
      ("loop_restoration", self.speed_settings.loop_restoration.to_string()),
      (
        "restoration_by_stats",
        self.speed_settings.restoration_by_stats.to_string(),
      ),
      (
        "prediction_modes",
        self.speed_settings.prediction.prediction_modes.to_string(),
      ),
      (
        "fine_directional_intra",
        self.speed_settings.prediction.fine_directional_intra.to_string(),
      ),
      (
        "filter_intra",
        self.speed_settings.prediction.filter_intra.to_string(),
      ),
      (
        "prune_modes_by_gradient",
        self.speed_settings.prediction.prune_modes_by_gradient.to_string(),
      ),
      (
        "prune_modes_by_model",
        self.speed_settings.prediction.prune_modes_by_model.to_string(),
      ),
      (
        "wide_mode_search",
        self.speed_settings.prediction.wide_mode_search.to_string(),
      ),
      (
        "angle_transforms",
        self.speed_settings.prediction.angle_transforms.to_string(),
      ),
      (
        "rank_chroma_modes",
        self.speed_settings.prediction.rank_chroma_modes.to_string(),
      ),
      ("cfl_by_cost", self.speed_settings.prediction.cfl_by_cost.to_string()),
      ("direct", format!("{:?}", self.speed_settings.direct)),
    ];
    write!(
      f,
      "{}",
      pairs.iter().map(|pair| format!("{}={}", pair.0, pair.1)).join(" ")
    )
  }
}
