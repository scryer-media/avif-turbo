// Copyright (c) 2020-2023, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use num_derive::*;

use crate::av1::enc::partition::BlockSize;

use std::fmt;

// NOTE: Add Structures at the end.
/// Contains the speed settings.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct SpeedSettings {
  /// Enables fast deblocking filter.
  pub fast_deblock: bool,

  /// Enables CDEF.
  pub cdef: bool,

  /// Chooses the strengths of CDEF for the frame and for each 64x64 by the
  /// error they leave, in place of one pair that follows from the quantizer.
  /// It needs `cdef`, and gives way to `direct`. No preset turns it on.
  ///
  /// Enabled is slower, and holds the whole picture and its reconstruction.
  pub cdef_search: bool,

  /// Restores the frame after CDEF with Wiener and self-guided filters, which
  /// are chosen for each part of it by the error they leave and the bits they
  /// take. Pictures with a side under 32 have none, and it gives way to
  /// `direct`. No preset turns it on.
  ///
  /// Enabled is slower, and holds the whole picture and two reconstructions.
  pub loop_restoration: bool,

  /// Chooses the size of the restoration units and what each plane may name by
  /// the error that the statistics of the units give, and then filters only
  /// the units of that size, to measure what may win. Does nothing without
  /// `loop_restoration`. No preset turns it on.
  ///
  /// Enabled is faster.
  pub restoration_by_stats: bool,

  /// Search level for segmentation.
  ///
  /// Full search is at least twice as slow.
  pub segmentation: SegmentationLevel,

  /// How much the rate of a choice counts against its distortion, as a
  /// factor of what the quantizer asks for.
  pub rate_weight: f32,

  /// Has a bit count against the squared error by the quantizer index as in
  /// libaom, for a key frame that is tuned for that error: in the choice of
  /// modes, in place of `rate_weight` and of what the quantizer of this encoder
  /// asks for, and in the full search's choice of levels, in place of the
  /// factor of `level_choice`. `level_choice` still says whether levels are
  /// chosen at all. No preset turns it on.
  pub key_frame_lambda: bool,

  /// How far the activity of a block may be from what its neighbours'
  /// segment stands for, as a factor, for the screened and the direct search
  /// to code it in that segment. At one they never do.
  pub segment_slack: f32,

  /// How much a block counts as worse for having more or less texture than the
  /// source, beside its squared error. Zero does not count it, and no preset
  /// does. One is what SVT-AV1-HDR uses. Direct and searched blocks both have
  /// it; the screened search does not.
  ///
  /// Enabled is slower.
  pub ac_bias: f32,

  /// The most sharpness the deblocking filter is given, up to 7. A fine
  /// quantizer has all of it, and a coarse one none. At zero, as in every
  /// preset, it is never sharpened.
  pub deblock_sharpness: u8,

  /// Sets the quantizers of chroma by the offsets SVT-AV1-HDR has for still
  /// pictures, in place of this encoder's own. No preset does.
  pub chroma_offsets: bool,

  /// Gives the superblocks whose luma varies little a finer quantizer, as
  /// SVT-AV1-HDR does for still pictures. From 1 to 4, the higher the finer;
  /// zero, as in every preset, gives none. It takes the place of segments; a
  /// block is still weighed by its activity.
  pub variance_boost: u8,

  /// Has rate count up to 1.56 times as much at middle quantizers, as
  /// SVT-AV1-HDR does for still pictures. No preset does. It comes on top of
  /// `rate_weight`.
  pub still_lambda: bool,

  // NOTE: put enums and basic type fields above
  /// Speed settings related to partition decision
  pub partition: PartitionSpeedSettings,

  /// Speed settings related to transform size and type decision
  pub transform: TransformSpeedSettings,

  /// Speed settings related to intra prediction mode selection
  pub prediction: PredictionSpeedSettings,

  /// Decides square blocks of 8 to 32 samples with the screened search,
  /// which transforms only the modes that rank first by SATD. It needs
  /// `coeff_rate_tables`, and gives way to `rdo_tx_decision` and to
  /// transform-domain distortion. No preset turns it on.
  pub screening: Option<ScreeningSettings>,

  /// Decides blocks from what prediction leaves of the source, and codes
  /// each once, in place of the searches the other settings shape. Of the
  /// partition range it keeps to blocks from 8x8 up. No preset sets it.
  pub direct: Option<DirectSettings>,
}

/// Settings of the blocks that are decided without coding candidates.
#[derive(Clone, Copy, Debug, Default)]
pub struct DirectSettings {
  /// A block is not split when prediction leaves less than this of it, in
  /// thousandths of a sample per sample at a multiplier of one.
  ///
  /// Higher is faster.
  pub flat: u16,

  /// Codes a 16x16 both whole and split when the estimates are less than
  /// this many percent apart, and keeps the cheaper.
  ///
  /// Higher is slower.
  pub close_layouts: u16,

  /// How many levels flatter the quantizer matrices of chroma are at 4:4:4
  /// than those of a searched picture.
  ///
  /// Higher keeps saturated colours closer to the source.
  pub flatter_chroma: u8,
}

impl Default for SpeedSettings {
  /// The default settings are equivalent to speed 0
  fn default() -> Self {
    SpeedSettings {
      fast_deblock: false,
      cdef: true,
      cdef_search: false,
      loop_restoration: false,
      restoration_by_stats: false,
      segmentation: SegmentationLevel::Complex,
      rate_weight: 1.,
      key_frame_lambda: false,
      segment_slack: 1.,
      ac_bias: 0.,
      deblock_sharpness: 0,
      chroma_offsets: false,
      variance_boost: 0,
      still_lambda: false,
      partition: PartitionSpeedSettings {
        non_square_partition_max_threshold: BlockSize::BLOCK_64X64,
        extended: false,
        bounded_blocks: false,
        prune_by_costs: false,
        partition_range: PartitionRange::new(
          BlockSize::BLOCK_4X4,
          BlockSize::BLOCK_64X64,
        ),
      },
      transform: TransformSpeedSettings {
        reduced_tx_set: false,
        // TX domain distortion is always faster, with no significant quality change,
        // although it will be ignored when Tune == Psychovisual.
        tx_domain_distortion: true,
        tx_domain_rate: false,
        coeff_rate_tables: false,
        prune_tx_search: false,
        rdo_tx_decision: true,
        tx_type_per_block: false,
        reduced_intra_types: false,
        fewer_square_sizes: false,
        bound_tx_blocks: false,
        plain_levels_far_off: false,
        level_choice: 0.,
        noise_norm: 0,
        sharp_levels: false,
      },
      prediction: PredictionSpeedSettings {
        prediction_modes: PredictionModesSetting::ComplexAll,
        fine_directional_intra: true,
        filter_intra: false,
        prune_modes_by_gradient: false,
        prune_modes_by_model: false,
        wide_mode_search: false,
        angle_transforms: false,
        rank_chroma_modes: false,
        cfl_by_cost: false,
      },
      screening: None,
      direct: None,
    }
  }
}

impl SpeedSettings {
  /// Set the speed setting according to a numeric speed preset.
  pub fn from_preset(speed: u8) -> Self {
    // The default settings are equivalent to speed 0
    let mut settings = SpeedSettings::default();

    if speed >= 1 {
      settings.segmentation = SegmentationLevel::Simple;
    }

    if speed >= 2 {
      settings.partition.non_square_partition_max_threshold =
        BlockSize::BLOCK_8X8;
    }

    if speed >= 3 {
      settings.partition.partition_range =
        PartitionRange::new(BlockSize::BLOCK_8X8, BlockSize::BLOCK_64X64);
    }

    if speed >= 6 {
      settings.transform.rdo_tx_decision = false;
      settings.transform.reduced_tx_set = true;
    }

    if speed >= 7 {
      settings.prediction.prediction_modes = PredictionModesSetting::Simple;
      settings.fast_deblock = true;
    }

    if speed >= 9 {
      // 8x8 is fast enough to use until very high speed levels,
      // because 8x8 with reduced TX set is faster but with equivalent
      // or better quality compared to 16x16 (to which reduced TX set does not apply).
      settings.partition.partition_range =
        PartitionRange::new(BlockSize::BLOCK_16X16, BlockSize::BLOCK_32X32);
    }

    if speed >= 10 {
      settings.partition.partition_range =
        PartitionRange::new(BlockSize::BLOCK_32X32, BlockSize::BLOCK_32X32);
    }

    settings
  }
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(test, derive(Default))]
/// Speed settings related to transform size and type decision
pub struct TransformSpeedSettings {
  /// Enables reduced transform set.
  ///
  /// Enabled is faster.
  pub reduced_tx_set: bool,

  /// Enables using transform-domain distortion instead of pixel-domain.
  ///
  /// Enabled is faster.
  pub tx_domain_distortion: bool,

  /// Enables using transform-domain rate estimation.
  ///
  /// Enabled is faster.
  pub tx_domain_rate: bool,

  /// Enables pricing the coefficients of a candidate from cost tables that
  /// are filled once per superblock, instead of coding every symbol. No preset
  /// turns it on.
  ///
  /// Enabled is faster.
  pub coeff_rate_tables: bool,

  /// Enables leaving transform types and sizes that look unlikely out of the
  /// search that `rdo_tx_decision` turns on, and ending that search for a mode
  /// that already costs more than another. No preset turns it on.
  ///
  /// Enabled is faster.
  pub prune_tx_search: bool,

  /// Enables searching transform size and type with RDO.
  ///
  /// Enabled is slower.
  pub rdo_tx_decision: bool,

  /// Chooses a transform type for each transform block of a block, and not one
  /// for all of them, where `rdo_tx_decision` searches types and distortion is
  /// measured in pixels. No preset turns it on.
  ///
  /// Enabled is slower.
  pub tx_type_per_block: bool,

  /// Searches five of the seven transform types that the smaller transforms
  /// of intra blocks have, those that go with the prediction. No preset turns
  /// it on.
  ///
  /// Enabled is faster.
  pub reduced_intra_types: bool,

  /// Searches two transform sizes, not three, for a square block. No preset
  /// turns it on.
  ///
  /// Enabled is faster.
  pub fewer_square_sizes: bool,

  /// Gives up a transform size as soon as its transform blocks cost more
  /// together than the best way to code the block so far, and a transform
  /// block whose types are all far too costly. Needs `tx_type_per_block` and
  /// `prune_tx_search`. No preset turns it on.
  ///
  /// Enabled is faster.
  pub bound_tx_blocks: bool,

  /// Only rounds the levels of a transform block whose prediction is far off
  /// for its quantizer, in the search and in what is coded. `level_choice`,
  /// `sharp_levels` and `noise_norm` then do nothing for it. No preset turns
  /// it on.
  ///
  /// Enabled is faster.
  pub plain_levels_far_off: bool,

  /// How much a bit counts against the error when the full search chooses each
  /// level between two, as a factor of lambda. Every trial and what is coded
  /// have their levels chosen so. At zero levels are only rounded. Needs
  /// `coeff_rate_tables`. The screened search has a factor of its own.
  pub level_choice: f32,

  /// Raises one level of a luma transform block that comes out smoother than
  /// the source, when it gains enough by it. From 1 to 4, the higher the
  /// less it has to gain; zero never does, and nor does any preset. Only
  /// where `level_choice` chooses the levels.
  pub noise_norm: u8,

  /// Leaves the levels of luma at the nearest, whatever they cost, in a
  /// picture whose superblocks have quantizers of their own. No preset does.
  /// Only where `level_choice` chooses the other levels.
  pub sharp_levels: bool,
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(test, derive(Default))]
/// Speed settings related to partition decision
pub struct PartitionSpeedSettings {
  /// Allow non-square partition type outside of frame borders
  /// on any blocks at or below this size.
  pub non_square_partition_max_threshold: BlockSize,

  /// Tries every shape that blocks from 16x16 up may be divided in: halves
  /// whatever the threshold above says, halves of which one is divided again,
  /// and four strips. `screening` and `direct` do without. No preset turns it
  /// on.
  ///
  /// Enabled is slower.
  pub extended: bool,

  /// Searches each block of the full search with what is left of the best
  /// partition so far, and gives it up once it costs more. Only with
  /// `wide_mode_search`. No preset turns it on.
  ///
  /// Enabled is faster.
  pub bounded_blocks: bool,

  /// Weighs the quarters of a block in the full search before its other
  /// partitions, and leaves out those that the costs so far speak against. No
  /// preset turns it on.
  ///
  /// Enabled is faster.
  pub prune_by_costs: bool,

  /// Range of partition sizes that can be used. Larger ranges are slower.
  ///
  /// Must be based on square block sizes, so e.g. 8×4 isn't allowed here.
  pub partition_range: PartitionRange,
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(test, derive(Default))]
/// Speed settings related to intra prediction mode selection
pub struct PredictionSpeedSettings {
  /// Prediction modes to search.
  ///
  /// Complex settings are slower.
  pub prediction_modes: PredictionModesSetting,

  /// Use fine directional intra prediction
  pub fine_directional_intra: bool,

  /// Weighs the five filters of luma in blocks of up to 32x32. The full search
  /// alone does, and no preset turns it on.
  ///
  /// Enabled is slower.
  pub filter_intra: bool,

  /// Leaves directional modes of luma out of the full search that the
  /// gradients of the source speak against. No preset turns it on.
  ///
  /// Enabled is faster.
  pub prune_modes_by_gradient: bool,

  /// Leaves modes and filters of luma out of the full search whose prediction
  /// is far worse than that of others, before they are transformed. No preset
  /// turns it on.
  ///
  /// Enabled is faster.
  pub prune_modes_by_model: bool,

  /// Weighs every mode of luma at every angle in the full search, by what luma
  /// costs, and then every mode of chroma at every angle with the luma that is
  /// best. `prediction_modes` does not limit it, and without
  /// `fine_directional_intra` it has no angles but those of the modes. No
  /// preset turns it on.
  ///
  /// Enabled is slower.
  pub wide_mode_search: bool,

  /// Decides the transform of luma for each angle by the prediction at that
  /// angle, where the wide search otherwise takes that of the mode without a
  /// delta. Only with `wide_mode_search`. No preset turns it on.
  ///
  /// Enabled is slower.
  pub angle_transforms: bool,

  /// Ranks every mode of chroma that `wide_mode_search` goes through by its
  /// prediction, and weighs only the best few, with levels that are only
  /// rounded until one has won. Does nothing without that search. No preset
  /// turns it on.
  ///
  /// Enabled is faster.
  pub rank_chroma_modes: bool,

  /// Weighs how much of its luma a chroma plane is predicted from by what
  /// coding it costs, near what leaves the least error, which is taken
  /// otherwise. Only in the full search. No preset turns it on.
  ///
  /// Enabled is slower.
  pub cfl_by_cost: bool,
}

/// What the screened search tries.
///
/// The flatness thresholds are variances of 8x8 blocks of the source, in
/// units of the square of the quantizer step.
#[derive(Clone, Copy, Debug)]
pub struct ScreeningSettings {
  /// How many luma modes are transformed and weighed.
  pub luma_modes: usize,
  /// The factor of the best rank within which a luma mode is weighed.
  pub luma_window: f32,
  /// How many directional modes have their angle refined.
  pub turned_modes: usize,
  /// Weighs the chosen luma mode with every pair of DCT and ADST and with no
  /// transform too. It is always weighed with the DCT, with the transform type
  /// that goes with it and, in blocks up to 8x8, with a DCT along one
  /// direction only.
  pub every_transform: bool,
  /// Gives up a luma mode or transform type when the sum of its coefficients
  /// is not within this factor of the least of those before it.
  pub transform_window: Option<f32>,
  /// The share of its coefficients that a block must reach, counted to the
  /// last one that is not zero, for a transform type to be weighed that is
  /// neither the DCT nor the one that goes with the mode.
  pub min_coefficients: f32,
  /// An 8x8 block is tried as four of 4x4 when more luma coefficients than
  /// this are coded, counted in the same way. `None` never tries it.
  pub split_8x8: Option<u16>,
  /// An 8x8 block is tried as two halves, above each other and beside each
  /// other, when more luma coefficients than this are coded, counted in the
  /// same way. `None` never tries it, and nor does a picture whose chroma is
  /// subsampled.
  pub halve_8x8: Option<u16>,
  /// The same for a 16x16 block, which may also be tried as four of 8x8.
  pub halve_16x16: Option<u16>,
  /// An 8x8 block whose luma was tried in smaller transform blocks is tried
  /// in halves and quarters only when that cost at most this many times what
  /// the whole did: where the one is far off, the others are too.
  pub divide_within: f32,
  /// The luma of a block of up to 16x16 is tried in transform blocks of the
  /// next smaller size, in the mode chosen for the whole, when more of its
  /// coefficients than this in 64 are coded, counted in the same way. `None`
  /// never tries it.
  pub split_transforms: Option<u16>,
  /// Ranks only DC, vertical, horizontal, Paeth, smooth and the mode of the
  /// 8x8 block for a 4x4 block.
  pub few_4x4_modes: bool,
  /// How much a bit counts against the error when each level is chosen
  /// between two, as a factor of lambda. At zero levels are only rounded.
  /// Only with quantization matrices. The modes and the transforms are
  /// compared with rounded levels, and those of the best are then chosen.
  pub level_choice: f32,
  /// How many chroma modes are transformed and weighed.
  pub chroma_modes: usize,
  /// The factor of the best rank within which a chroma mode is weighed.
  pub chroma_window: f32,
  /// Ranks more chroma modes than DC, the luma mode and chroma from luma.
  pub more_chroma_modes: bool,
  /// A 16x16 block whose busiest part is not above this stays whole.
  pub flat_16x16: f32,
  /// A 32x32 block is coded whole when its busiest part is not above this,
  /// and split otherwise.
  pub flat_32x32: f32,
  /// A 16x16 block is split when its busiest part has this many times the
  /// variance of its flattest.
  pub contrast: f32,
  /// How much the part of a luma sample's error that is above
  /// `spared_error` steps of the quantizer adds, squared, to the error of
  /// its block. An error that one sample carries alone shows on a mask, and
  /// is lost in the sum over a block. Zero adds nothing, and saves the
  /// reconstruction this needs.
  pub excess_weight: f32,
  /// How many steps of the quantizer an error may have before
  /// `excess_weight` counts the rest.
  pub spared_error: f32,
}

impl Default for ScreeningSettings {
  fn default() -> Self {
    ScreeningSettings {
      luma_modes: 2,
      luma_window: 1.05,
      turned_modes: 1,
      every_transform: false,
      transform_window: None,
      min_coefficients: 0.4,
      split_8x8: None,
      halve_8x8: None,
      halve_16x16: None,
      divide_within: f32::INFINITY,
      split_transforms: None,
      few_4x4_modes: false,
      level_choice: 0.,
      chroma_modes: 2,
      chroma_window: 1.5,
      more_chroma_modes: false,
      flat_16x16: 0.05,
      flat_32x32: 0.1,
      contrast: 3.,
      excess_weight: 0.,
      spared_error: 1.,
    }
  }
}

/// Range of block sizes to use.
#[derive(Clone, Copy, Debug)]
pub struct PartitionRange {
  pub(crate) min: BlockSize,
  pub(crate) max: BlockSize,
}

impl PartitionRange {
  /// Creates a new partition range with min and max partition sizes.
  ///
  /// # Panics
  ///
  /// - Panics if `max` is larger than `min`.
  /// - Panics if either `min` or `max` are not square.
  pub fn new(min: BlockSize, max: BlockSize) -> Self {
    assert!(max >= min);
    // Topdown search checks the min block size for PARTITION_SPLIT only, so
    // the min block size must be square.
    assert!(min.is_sqr());
    // Rectangular max partition sizes have not been tested.
    assert!(max.is_sqr());

    Self { min, max }
  }
}

#[cfg(test)]
impl Default for PartitionRange {
  fn default() -> Self {
    PartitionRange::new(BlockSize::BLOCK_4X4, BlockSize::BLOCK_64X64)
  }
}

/// Prediction modes to search.
#[derive(Clone, Copy, Debug, PartialOrd, PartialEq, Eq, FromPrimitive)]
#[cfg_attr(test, derive(Default))]
pub enum PredictionModesSetting {
  /// Only simple prediction modes.
  #[cfg_attr(test, default)]
  Simple,
  /// Search all prediction modes.
  ComplexAll,
}

impl fmt::Display for PredictionModesSetting {
  fn fmt(&self, f: &mut fmt::Formatter) -> Result<(), fmt::Error> {
    write!(
      f,
      "{}",
      match self {
        PredictionModesSetting::Simple => "Simple",
        PredictionModesSetting::ComplexAll => "Complex-All",
      }
    )
  }
}

/// Search level for segmentation
#[derive(Clone, Copy, Debug, PartialOrd, PartialEq, Eq, FromPrimitive)]
pub enum SegmentationLevel {
  /// No segmentation is signalled.
  Disabled,
  /// Segmentation index is derived from source statistics.
  Simple,
  /// Segmentation index range is derived from source statistics.
  Complex,
  /// Search all segmentation indices.
  Full,
}

impl fmt::Display for SegmentationLevel {
  fn fmt(&self, f: &mut fmt::Formatter) -> Result<(), fmt::Error> {
    write!(
      f,
      "{}",
      match self {
        SegmentationLevel::Disabled => "Disabled",
        SegmentationLevel::Simple => "Simple",
        SegmentationLevel::Complex => "Complex",
        SegmentationLevel::Full => "Full",
      }
    )
  }
}
