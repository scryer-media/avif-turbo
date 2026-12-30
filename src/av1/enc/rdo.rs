// Copyright (c) 2001-2016, Alliance for Open Media. All rights reserved
// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

#![allow(non_camel_case_types)]

use std::fmt;
use std::mem::MaybeUninit;

use arrayvec::*;

use crate::av1::enc::activity::ActivityScale;
use crate::av1::enc::api::*;
use crate::av1::enc::cfl_search;
use crate::av1::enc::chroma_rank;
use crate::av1::enc::context::*;
use crate::av1::enc::cpu_features::CpuFeatureLevel;
use crate::av1::enc::dist::*;
use crate::av1::enc::ec::{Writer, WriterCounter, OD_BITRES};
use crate::av1::enc::encode_block_pre_cdef;
use crate::av1::enc::encoder::{
  palette_samples, write_block_modes, write_chroma_tx_blocks,
  write_luma_tx_blocks, FirstResidual, FrameInvariants, TrialLimit,
  IMPORTANCE_BLOCK_SIZE,
};
use crate::av1::enc::frame::*;
use crate::av1::enc::hog_prune::UnlikelyModes;
use crate::av1::enc::kept::{BlockTrials, PlaneKey};
use crate::av1::enc::mode_search::{self, LUMA_MODES};
use crate::av1::enc::model_prune::ModelPrune;
use crate::av1::enc::palette::{self, PaletteInfo};
use crate::av1::enc::partition::PartitionType::*;
use crate::av1::enc::partition::*;
use crate::av1::enc::predict::{
  luma_ac, AngleDelta, CflFit, FilterIntraMode, IntraEdgeFilterParameters,
  IntraParam, PredictionMode, RAV1E_INTRA_MODES,
};
use crate::av1::enc::quick::{root, RANK_BIT_WEIGHT, ROUNDED_EXCESS};
use crate::av1::enc::rdo_tables::*;
use crate::av1::enc::svt::ac_bias::{self, SourceEnergies};
use crate::av1::enc::svt::transform_types;
use crate::av1::enc::tiling::*;
use crate::av1::enc::transform::{
  TxSet, TxSize, TxType, TxTypes, RAV1E_TX_TYPES,
};
use crate::av1::enc::tx_prune::{low_contrast, SatdPrune};
use crate::av1::enc::tx_type_prune::{transform_depth, SearchedTypes};
use crate::av1::enc::util::{init_slice_repeat_mut, Aligned, Pixel};
use crate::av1::enc::write_tx_blocks;
use crate::av1::enc::Tune;

#[derive(Copy, Clone, PartialEq, Eq)]
pub enum RDOType {
  PixelDistRealRate,
  TxDistRealRate,
  TxDistEstRate,
  /// Only the pixels are wanted: nothing is weighed or written.
  ReconOnly,
}

impl RDOType {
  /// For coding again a block that was weighed, to have its pixels. The choice
  /// of its levels reads the contexts of the transform blocks before, which
  /// only writing them sets.
  pub(crate) fn again<T: Pixel>(fi: &FrameInvariants<T>) -> Self {
    if fi.config.speed_settings.transform.level_choice > 0. {
      RDOType::PixelDistRealRate
    } else {
      RDOType::ReconOnly
    }
  }

  #[inline]
  pub const fn needs_tx_dist(self) -> bool {
    match self {
      // Pixel-domain distortion and exact ec rate
      RDOType::PixelDistRealRate => false,
      // Tx-domain distortion and exact ec rate
      RDOType::TxDistRealRate => true,
      // Tx-domain distortion and txdist-based rate
      RDOType::TxDistEstRate => true,
      RDOType::ReconOnly => false,
    }
  }
  #[inline]
  pub const fn needs_coeff_rate(self) -> bool {
    match self {
      RDOType::PixelDistRealRate => true,
      RDOType::TxDistRealRate => true,
      RDOType::TxDistEstRate => false,
      RDOType::ReconOnly => false,
    }
  }
}

#[derive(Clone)]
pub struct PartitionGroupParameters {
  pub rd_cost: f64,
  pub part_type: PartitionType,
  pub part_modes: ArrayVec<PartitionParameters, 4>,
  /// The cost of the block if it is not divided, without that of the
  /// partition, or zero if it is not known.
  pub whole: f64,
  /// How the block is coded, for its parent to code it again. Only with
  /// `prune_by_costs`, and for square blocks.
  pub coded: Vec<CodedBlock>,
  /// How many blocks in this one are divided in each extended shape.
  #[cfg(test)]
  pub extended: [usize; 6],
}

/// A square block as its search left it. Its quarters follow it, each with
/// what it is divided in.
#[derive(Clone)]
pub struct CodedBlock {
  pub bo: TileBlockOffset,
  pub bsize: BlockSize,
  pub partition: PartitionType,
  /// The parts, unless they are quarters.
  pub modes: ArrayVec<PartitionParameters, 4>,
}

#[derive(Clone, Debug)]
pub struct PartitionParameters {
  pub rd_cost: f64,
  pub bo: TileBlockOffset,
  pub bsize: BlockSize,
  pub pred_mode_luma: PredictionMode,
  pub palette: PaletteInfo,
  pub filter_intra: Option<FilterIntraMode>,
  pub pred_mode_chroma: PredictionMode,
  pub pred_cfl_params: CFLParams,
  pub angle_delta: AngleDelta,
  pub skip: bool,
  pub has_coeff: bool,
  pub tx_size: TxSize,
  pub tx_types: TxTypes,
  pub sidx: u8,
}

impl Default for PartitionParameters {
  fn default() -> Self {
    PartitionParameters {
      rd_cost: f64::MAX,
      bo: TileBlockOffset::default(),
      bsize: BlockSize::BLOCK_32X32,
      pred_mode_luma: PredictionMode::default(),
      palette: PaletteInfo::default(),
      filter_intra: None,
      pred_mode_chroma: PredictionMode::default(),
      pred_cfl_params: CFLParams::default(),
      angle_delta: AngleDelta::default(),
      skip: false,
      has_coeff: true,
      tx_size: TxSize::TX_4X4,
      tx_types: TxTypes::uniform(TxType::DCT_DCT),
      sidx: 0,
    }
  }
}

pub fn estimate_rate(qindex: u8, ts: TxSize, fast_distortion: u64) -> u64 {
  let bs_index = ts as usize;
  let q_bin_idx = (qindex as usize) / RDO_QUANT_DIV;
  let bin_idx_down =
    ((fast_distortion) / RATE_EST_BIN_SIZE).min((RDO_NUM_BINS - 2) as u64);
  let bin_idx_up = (bin_idx_down + 1).min((RDO_NUM_BINS - 1) as u64);
  let x0 = (bin_idx_down * RATE_EST_BIN_SIZE) as i64;
  let x1 = (bin_idx_up * RATE_EST_BIN_SIZE) as i64;
  let y0 = RDO_RATE_TABLE[q_bin_idx][bs_index][bin_idx_down as usize] as i64;
  let y1 = RDO_RATE_TABLE[q_bin_idx][bs_index][bin_idx_up as usize] as i64;
  let slope = ((y1 - y0) << 8) / (x1 - x0);
  (y0 + (((fast_distortion as i64 - x0) * slope) >> 8)).max(0) as u64
}

pub fn cdef_dist_wxh<T: Pixel, F: Fn(Area, BlockSize) -> DistortionScale>(
  src1: &PlaneRegion<'_, T>, src2: &PlaneRegion<'_, T>, w: usize, h: usize,
  bit_depth: usize, compute_bias: F, cpu: CpuFeatureLevel,
) -> Distortion {
  debug_assert!(src1.plane_cfg.xdec == 0);
  debug_assert!(src1.plane_cfg.ydec == 0);
  debug_assert!(src2.plane_cfg.xdec == 0);
  debug_assert!(src2.plane_cfg.ydec == 0);

  let mut sum = Distortion::zero();
  for y in (0..h).step_by(8) {
    for x in (0..w).step_by(8) {
      let kernel_h = (h - y).min(8);
      let kernel_w = (w - x).min(8);
      let area = Area::StartingAt { x: x as isize, y: y as isize };

      let value = RawDistortion(cdef_dist_kernel(
        &src1.subregion(area),
        &src2.subregion(area),
        kernel_w,
        kernel_h,
        bit_depth,
        cpu,
      ) as u64);

      // cdef is always called on non-subsampled planes, so BLOCK_8X8 is
      // correct here.
      sum += value * compute_bias(area, BlockSize::BLOCK_8X8);
    }
  }
  sum
}

/// Sum of Squared Error for a wxh block
/// Currently limited to w and h of valid blocks
pub fn sse_wxh<T: Pixel, F: Fn(Area, BlockSize) -> DistortionScale>(
  src1: &PlaneRegion<'_, T>, src2: &PlaneRegion<'_, T>, w: usize, h: usize,
  compute_bias: F, bit_depth: usize, cpu: CpuFeatureLevel,
) -> Distortion {
  // See get_weighted_sse in src/dist.rs.
  // Provide a scale to get_weighted_sse for each square region of this size.
  const CHUNK_SIZE: usize = IMPORTANCE_BLOCK_SIZE >> 1;

  // To bias the distortion correctly, compute it in blocks up to the size
  // importance block size in a non-subsampled plane.
  let imp_block_w = CHUNK_SIZE << src1.plane_cfg.xdec;
  let imp_block_h = CHUNK_SIZE << src1.plane_cfg.ydec;

  let imp_bsize = BlockSize::from_width_and_height(imp_block_w, imp_block_h);

  let n_imp_blocks_w = w.div_ceil(CHUNK_SIZE);
  let n_imp_blocks_h = h.div_ceil(CHUNK_SIZE);

  // TODO: Copying biases into a buffer is slow. It would be best if biases were
  // passed directly. To do this, we would need different versions of the
  // weighted sse function for decimated/subsampled data. Also requires
  // eliminating use of unbiased sse.
  // It should also be noted that the current copy code does not auto-vectorize.

  // Copy biases into a buffer.
  let mut buf_storage = Aligned::new(
    [MaybeUninit::<u32>::uninit(); 128 / CHUNK_SIZE * 128 / CHUNK_SIZE],
  );
  let buf_stride = n_imp_blocks_w.next_power_of_two();
  let buf = init_slice_repeat_mut(
    &mut buf_storage.data[..buf_stride * n_imp_blocks_h],
    0,
  );

  for block_y in 0..n_imp_blocks_h {
    for block_x in 0..n_imp_blocks_w {
      let block = Area::StartingAt {
        x: (block_x * CHUNK_SIZE) as isize,
        y: (block_y * CHUNK_SIZE) as isize,
      };
      buf[block_y * buf_stride + block_x] = compute_bias(block, imp_bsize).0;
    }
  }

  Distortion(get_weighted_sse(
    src1, src2, buf, buf_stride, w, h, bit_depth, cpu,
  ))
}

// TODO consider saturating_sub later
#[allow(clippy::implicit_saturating_sub)]
pub const fn clip_visible_bsize(
  frame_w: usize, frame_h: usize, bsize: BlockSize, x: usize, y: usize,
) -> (usize, usize) {
  let blk_w = bsize.width();
  let blk_h = bsize.height();

  let visible_w: usize = if x + blk_w <= frame_w {
    blk_w
  } else if x >= frame_w {
    0
  } else {
    frame_w - x
  };

  let visible_h: usize = if y + blk_h <= frame_h {
    blk_h
  } else if y >= frame_h {
    0
  } else {
    frame_h - y
  };

  (visible_w, visible_h)
}

/// The part of the block at `tile_bo` that is inside the picture, in luma
/// samples.
fn visible_size<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, bsize: BlockSize,
  tile_bo: TileBlockOffset,
) -> (usize, usize) {
  let frame_bo = ts.to_frame_block_offset(tile_bo);
  clip_visible_bsize(
    fi.width,
    fi.height,
    bsize,
    frame_bo.0.x << MI_SIZE_LOG2,
    frame_bo.0.y << MI_SIZE_LOG2,
  )
}

/// What the texture that a block loses or gains adds to its distortion, where
/// `SpeedSettings::ac_bias` counts it.
fn texture_distortion<T: Pixel>(
  fi: &FrameInvariants<T>, src: &PlaneRegion<'_, T>, rec: &PlaneRegion<'_, T>,
  w: usize, h: usize, weight: DistortionScale, known: &SourceEnergies,
) -> Distortion {
  let strength = fi.config.speed_settings.ac_bias;
  if strength == 0. {
    return Distortion::zero();
  }
  let depth = fi.sequence.bit_depth;
  let gap = ac_bias::distortion(src, rec, w, h, depth, strength, known);
  RawDistortion::new(gap) * weight
}

/// The pixel-domain distortion of the luma of a block.
pub(crate) fn compute_luma_distortion<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, bsize: BlockSize,
  tile_bo: TileBlockOffset,
) -> ScaledDistortion {
  let area = Area::BlockStartingAt { bo: tile_bo.0 };
  let input_region = ts.input_tile.planes[0].subregion(area);
  let rec_region = ts.rec.planes[0].subregion(area);

  let (visible_w, visible_h) = visible_size(fi, ts, bsize, tile_bo);
  if visible_w == 0 || visible_h == 0 {
    return ScaledDistortion::zero();
  }

  let weight = block_weight(fi, ts.to_frame_block_offset(tile_bo));
  let mut distortion = match fi.config.tune {
    Tune::Psychovisual => cdef_dist_wxh(
      &input_region,
      &rec_region,
      visible_w,
      visible_h,
      fi.sequence.bit_depth,
      |_, _| weight,
      fi.cpu_feature_level,
    ),
    Tune::Psnr => sse_wxh(
      &input_region,
      &rec_region,
      visible_w,
      visible_h,
      |_, _| weight,
      fi.sequence.bit_depth,
      fi.cpu_feature_level,
    ),
  };
  distortion += texture_distortion(
    fi,
    &input_region,
    &rec_region,
    visible_w,
    visible_h,
    weight,
    &ts.source_energies[0],
  );
  distortion * fi.dist_scale[0]
}

/// The pixel-domain distortion of chroma plane `p` of a block that codes
/// chroma.
pub(crate) fn compute_chroma_distortion<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, bsize: BlockSize,
  tile_bo: TileBlockOffset, p: usize,
) -> ScaledDistortion {
  let area = Area::BlockStartingAt { bo: tile_bo.0 };
  let (visible_w, visible_h) = visible_size(fi, ts, bsize, tile_bo);
  if visible_w == 0 || visible_h == 0 {
    return ScaledDistortion::zero();
  }

  let PlaneConfig { xdec, ydec, .. } = ts.input.planes[1].cfg;
  let chroma_w = if bsize.width() >= 8 || xdec == 0 {
    (visible_w + xdec) >> xdec
  } else {
    (4 + visible_w + xdec) >> xdec
  };
  let chroma_h = if bsize.height() >= 8 || ydec == 0 {
    (visible_h + ydec) >> ydec
  } else {
    (4 + visible_h + ydec) >> ydec
  };

  let input_region = ts.input_tile.planes[p].subregion(area);
  let rec_region = ts.rec.planes[p].subregion(area);
  let weight = block_weight(fi, ts.to_frame_block_offset(tile_bo));
  let mut distortion = sse_wxh(
    &input_region,
    &rec_region,
    chroma_w,
    chroma_h,
    |_, _| weight,
    fi.sequence.bit_depth,
    fi.cpu_feature_level,
  );
  distortion += texture_distortion(
    fi,
    &input_region,
    &rec_region,
    chroma_w,
    chroma_h,
    weight,
    &ts.source_energies[p],
  );
  distortion * fi.dist_scale[p]
}

// Compute the transform-domain distortion for an encode
fn compute_tx_distortion<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, bsize: BlockSize,
  is_chroma_block: bool, tile_bo: TileBlockOffset, tx_dist: ScaledDistortion,
  skip: bool, luma_only: bool,
) -> ScaledDistortion {
  assert!(fi.config.tune == Tune::Psnr);
  let area = Area::BlockStartingAt { bo: tile_bo.0 };
  let input_region = ts.input_tile.planes[0].subregion(area);
  let rec_region = ts.rec.planes[0].subregion(area);

  let (visible_w, visible_h) = if !skip {
    (bsize.width(), bsize.height())
  } else {
    let frame_bo = ts.to_frame_block_offset(tile_bo);
    clip_visible_bsize(
      fi.width,
      fi.height,
      bsize,
      frame_bo.0.x << MI_SIZE_LOG2,
      frame_bo.0.y << MI_SIZE_LOG2,
    )
  };

  if visible_w == 0 || visible_h == 0 {
    return ScaledDistortion::zero();
  }

  let weight = block_weight(fi, ts.to_frame_block_offset(tile_bo));
  let mut distortion = if skip {
    sse_wxh(
      &input_region,
      &rec_region,
      visible_w,
      visible_h,
      |_, _| weight,
      fi.sequence.bit_depth,
      fi.cpu_feature_level,
    ) * fi.dist_scale[0]
  } else {
    tx_dist
  };

  if is_chroma_block
    && !luma_only
    && skip
    && fi.sequence.chroma_sampling != ChromaSampling::Cs400
  {
    let PlaneConfig { xdec, ydec, .. } = ts.input.planes[1].cfg;
    let chroma_w = if bsize.width() >= 8 || xdec == 0 {
      (visible_w + xdec) >> xdec
    } else {
      (4 + visible_w + xdec) >> xdec
    };
    let chroma_h = if bsize.height() >= 8 || ydec == 0 {
      (visible_h + ydec) >> ydec
    } else {
      (4 + visible_h + ydec) >> ydec
    };

    for p in 1..3 {
      let input_region = ts.input_tile.planes[p].subregion(area);
      let rec_region = ts.rec.planes[p].subregion(area);
      distortion += sse_wxh(
        &input_region,
        &rec_region,
        chroma_w,
        chroma_h,
        |_, _| weight,
        fi.sequence.bit_depth,
        fi.cpu_feature_level,
      ) * fi.dist_scale[p];
    }
  }
  distortion
}

/// Compute a scaling factor to multiply the distortion of a block by.
///
/// # Panics
///
/// - If called with a `bsize` larger than 8x8
pub fn distortion_scale<T: Pixel>(
  fi: &FrameInvariants<T>, bsize: BlockSize,
) -> DistortionScale {
  if !fi.config.temporal_rdo() {
    return DistortionScale::default();
  }
  // EncoderConfig::temporal_rdo() should always return false in situations
  // where distortion is computed on > 8x8 blocks, so we should never hit this
  // assert.
  assert!(bsize <= BlockSize::BLOCK_8X8);

  fi.coded_frame_data.distortion_scale
}

/// What the distortion of a block of up to a superblock counts, whatever is in
/// it: the scale of the frame, and the weight of its superblock where that has
/// a quantizer of its own.
pub(crate) fn block_weight<T: Pixel>(
  fi: &FrameInvariants<T>, frame_bo: PlaneBlockOffset,
) -> DistortionScale {
  let scale = distortion_scale(fi, BlockSize::BLOCK_8X8);
  match &fi.delta_q {
    Some(delta_q) => scale * delta_q.at(frame_bo).weight,
    None => scale,
  }
}

/// Mean product of the distortion scale and the activity scales over a block,
/// and the weight of its superblock.
pub fn spatiotemporal_scale<T: Pixel>(
  fi: &FrameInvariants<T>, frame_bo: PlaneBlockOffset, bsize: BlockSize,
) -> DistortionScale {
  if !fi.config.temporal_rdo() && fi.config.tune != Tune::Psychovisual {
    return DistortionScale::default();
  }

  let coded_data = &fi.coded_frame_data;

  let x0 = frame_bo.0.x >> IMPORTANCE_BLOCK_TO_BLOCK_SHIFT;
  let y0 = frame_bo.0.y >> IMPORTANCE_BLOCK_TO_BLOCK_SHIFT;
  let x1 = (x0 + bsize.width_imp_b()).min(coded_data.w_in_imp_b);
  let y1 = (y0 + bsize.height_imp_b()).min(coded_data.h_in_imp_b);
  let den = (((x1 - x0) * (y1 - y0)) as u64) << DistortionScale::SHIFT;

  // calling this on each slice individually improves autovectorization
  // compared to using `Iterator::take`
  #[inline(always)]
  fn take_slice<T>(slice: &[T], n: usize) -> &[T] {
    slice.get(..n).unwrap_or(slice)
  }

  let scale = coded_data.distortion_scale.0 as u64;
  let mut sum = 0;
  for y in y0..y1 {
    sum += take_slice(
      &coded_data.activity_scales[y * coded_data.w_in_imp_b..][x0..x1],
      MAX_SB_IN_IMP_B,
    )
    .iter()
    .map(|&a| scale * u64::from(DistortionScale::from(a).0))
    .sum::<u64>();
  }
  let scale = DistortionScale(((sum + (den >> 1)) / den) as u32);
  match &fi.delta_q {
    Some(delta_q) => scale * delta_q.at(frame_bo).weight,
    None => scale,
  }
}

/// Fixed point arithmetic version of distortion scale
#[repr(transparent)]
#[derive(Copy, Clone)]
pub struct DistortionScale(pub u32);

#[repr(transparent)]
pub struct RawDistortion(u64);

#[repr(transparent)]
pub struct Distortion(pub u64);

#[repr(transparent)]
#[derive(Copy, Clone, Default)]
pub struct ScaledDistortion(u64);

impl DistortionScale {
  /// Bits past the radix point
  const SHIFT: u32 = 14;
  /// Number of bits used. Determines the max value.
  /// 28 bits is quite excessive.
  const BITS: u32 = 28;
  /// Maximum internal value
  const MAX: u64 = (1 << Self::BITS) - 1;

  #[inline]
  pub const fn new(num: u64, den: u64) -> Self {
    let raw = (num << Self::SHIFT).saturating_add(den / 2) / den;
    let mask = (raw <= Self::MAX) as u64;
    Self((mask * raw + (1 - mask) * Self::MAX) as u32)
  }

  pub fn inv_mean(slice: &[ActivityScale]) -> Self {
    use crate::av1::enc::util::{bexp64, blog32_q11};
    let scales = slice.iter().map(|&scale| Self::from(scale));
    let sum = scales.map(|s| blog32_q11(s.0) as i64).sum::<i64>();
    let log_inv_mean_q11 =
      (Self::SHIFT << 11) as i64 - sum / slice.len() as i64;
    Self(
      bexp64((log_inv_mean_q11 + (Self::SHIFT << 11) as i64) << (57 - 11))
        .clamp(1, (1 << Self::BITS) - 1) as u32,
    )
  }

  /// Binary logarithm in Q11
  #[inline]
  pub const fn blog16(self) -> i16 {
    use crate::av1::enc::util::blog32_q11;
    (blog32_q11(self.0) - ((Self::SHIFT as i32) << 11)) as i16
  }

  /// Binary logarithm in Q57
  #[inline]
  pub const fn blog64(self) -> i64 {
    use crate::av1::enc::util::{blog64, q57};
    blog64(self.0 as i64) - q57(Self::SHIFT as i32)
  }

  /// Multiply, round and shift
  /// Internal implementation, so don't use multiply trait.
  #[inline]
  pub const fn mul_u64(self, dist: u64) -> u64 {
    (self.0 as u64 * dist + (1 << Self::SHIFT >> 1)) >> Self::SHIFT
  }
}

impl std::ops::Mul for DistortionScale {
  type Output = Self;

  /// Multiply, round and shift
  #[inline]
  fn mul(self, rhs: Self) -> Self {
    Self(
      (((self.0 as u64 * rhs.0 as u64) + (1 << (Self::SHIFT - 1)))
        >> Self::SHIFT)
        .clamp(1, (1 << Self::BITS) - 1) as u32,
    )
  }
}

impl std::ops::MulAssign for DistortionScale {
  fn mul_assign(&mut self, rhs: Self) {
    *self = *self * rhs;
  }
}

// Default value for DistortionScale is a fixed point 1
impl Default for DistortionScale {
  #[inline]
  fn default() -> Self {
    Self(1 << Self::SHIFT)
  }
}

impl fmt::Debug for DistortionScale {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(f, "{}", f64::from(*self))
  }
}

impl From<f64> for DistortionScale {
  #[inline]
  fn from(scale: f64) -> Self {
    let den = 1 << (Self::SHIFT + 1);
    Self::new((scale * den as f64) as u64, den)
  }
}

impl From<DistortionScale> for f64 {
  #[inline]
  fn from(scale: DistortionScale) -> Self {
    scale.0 as f64 / (1 << DistortionScale::SHIFT) as f64
  }
}

impl RawDistortion {
  #[inline]
  pub const fn new(dist: u64) -> Self {
    Self(dist)
  }
}

impl std::ops::Mul<DistortionScale> for RawDistortion {
  type Output = Distortion;
  #[inline]
  fn mul(self, rhs: DistortionScale) -> Distortion {
    Distortion(rhs.mul_u64(self.0))
  }
}

impl Distortion {
  #[inline]
  pub const fn zero() -> Self {
    Self(0)
  }
}

impl std::ops::Mul<DistortionScale> for Distortion {
  type Output = ScaledDistortion;
  #[inline]
  fn mul(self, rhs: DistortionScale) -> ScaledDistortion {
    ScaledDistortion(rhs.mul_u64(self.0))
  }
}

impl std::ops::AddAssign for Distortion {
  #[inline]
  fn add_assign(&mut self, other: Self) {
    self.0 += other.0;
  }
}

impl ScaledDistortion {
  #[inline]
  pub const fn zero() -> Self {
    Self(0)
  }
}

impl std::ops::AddAssign for ScaledDistortion {
  #[inline]
  fn add_assign(&mut self, other: Self) {
    self.0 += other.0;
  }
}

pub fn compute_rd_cost<T: Pixel>(
  fi: &FrameInvariants<T>, rate: u32, distortion: ScaledDistortion,
) -> f64 {
  let rate_in_bits = (rate as f64) / ((1 << OD_BITRES) as f64);
  fi.lambda.mul_add(rate_in_bits, distortion.0 as f64)
}

/// The rate, in `tell_frac` units, from which a block of this distortion
/// costs more than `bound`.
pub(crate) fn rate_limit<T: Pixel>(
  fi: &FrameInvariants<T>, bound: f64, distortion: ScaledDistortion,
) -> u32 {
  let bits = (bound - distortion.0 as f64) / fi.lambda;
  // The conversion saturates, so without a bound there is no limit. The two
  // units added are more than what rounding can take away.
  ((bits * (1 << OD_BITRES) as f64) as u32).saturating_add(2)
}

/// Ends the trial of a block when its first chroma plane is coded and the
/// second would come too late.
pub(crate) struct ChromaBound {
  /// What the block may cost.
  bound: f64,
  /// What the writer told before the block, and the distortion of its luma.
  tell: u32,
  luma: ScaledDistortion,
  /// The distortion of the first chroma plane, once it is coded, and what the
  /// writer told then.
  first: ScaledDistortion,
  first_tell: u32,
}

impl ChromaBound {
  /// Takes the distortion of the first plane, and says whether the block
  /// costs too much already. `tell` is what the writer tells now.
  pub(crate) fn exceeded<T: Pixel>(
    &mut self, fi: &FrameInvariants<T>, tell: u32, first: ScaledDistortion,
  ) -> bool {
    self.first = first;
    self.first_tell = tell;
    let mut distortion = self.luma;
    distortion += first;
    compute_rd_cost(fi, tell - self.tell, distortion) >= self.bound
  }
}

/// What the coefficients of one plane type of a block cost.
#[derive(Copy, Clone, Default)]
struct PlaneCost {
  rate: u32,
  distortion: ScaledDistortion,
  has_coeff: bool,
}

pub fn rdo_tx_size_type<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, tile_bo: TileBlockOffset,
  luma_mode: PredictionMode, skip: bool,
) -> (TxSize, TxTypes) {
  let decision = decide_transform(
    fi,
    ts,
    cw,
    bsize,
    tile_bo,
    luma_mode,
    0,
    skip,
    f64::MAX,
    None,
  )
  .expect("some transform costs less than the maximum");
  (decision.tx_size, decision.tx_types)
}

#[derive(Copy, Clone)]
struct TxDecision {
  tx_size: TxSize,
  tx_types: TxTypes,
  /// Of the luma of the block at the angle searched, if a search ran.
  cost: Option<PlaneCost>,
}

/// `bound` is what the whole block costs in the best way found so far. A
/// pruned search is over when no transform codes the luma for less, and
/// returns `None`. The luma of the decision is the last that `keep` accepts.
// libaom: av1_pick_uniform_tx_size_type_yrd, ref_best_rd
fn decide_transform<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, tile_bo: TileBlockOffset,
  luma_mode: PredictionMode, angle_delta: i8, skip: bool, bound: f64,
  mut keep: Option<(&mut BlockTrials<T>, PlaneKey)>,
) -> Option<TxDecision> {
  let mut tx_size = max_txsize_rect_lookup[bsize as usize];

  let mut best_tx_types = TxTypes::uniform(TxType::DCT_DCT);
  let mut best_tx_size = tx_size;
  let mut best_cost = None;

  let do_rdo_tx_size =
    fi.tx_mode_select && fi.config.speed_settings.transform.rdo_tx_decision;
  let rdo_tx_depth = if !do_rdo_tx_size {
    0
  } else if fi.config.speed_settings.transform.fewer_square_sizes {
    transform_depth(bsize.is_sqr())
  } else {
    2
  };
  let mut cw_checkpoint: Option<ContextWriterCheckpoint> = None;

  let prune = fi.config.speed_settings.transform.prune_tx_search;
  let mut best_rd = if prune { bound } else { f64::MAX };
  let mut searched = false;

  for depth in 0..=rdo_tx_depth {
    let tx_set = get_tx_set(tx_size, fi.use_reduced_tx_set);

    let do_rdo_tx_type = tx_set > TxSet::TX_SET_DCTONLY
      && fi.config.speed_settings.transform.rdo_tx_decision
      && !skip;

    if !do_rdo_tx_size && !do_rdo_tx_type {
      break;
    };

    let tx_types =
      if do_rdo_tx_type { RAV1E_TX_TYPES } else { &[TxType::DCT_DCT] };

    // Luma plane transform type decision
    searched = true;
    let earlier_rd = best_rd;
    let keep_trial = keep.as_mut().map(|(trials, key)| (&mut **trials, *key));
    let for_each_tx_block = do_rdo_tx_type
      && tx_size.block_size() != bsize
      && fi.config.speed_settings.transform.tx_type_per_block
      && !fi.use_tx_domain_distortion;
    // A size that is no better with the first type is left there, as it is
    // where a block has one type.
    let first = if for_each_tx_block {
      let first = rdo_tx_type_decision(
        fi,
        ts,
        cw,
        &mut cw_checkpoint,
        luma_mode,
        angle_delta,
        bsize,
        tile_bo,
        tx_size,
        tx_set,
        &[TxType::DCT_DCT],
        best_rd,
        None,
      );
      Some(first).filter(|first| first.1 > best_rd)
    } else {
      None
    };
    let (tx_types, rd_cost, cost) =
      if let Some((tx_type, rd_cost, cost)) = first {
        (TxTypes::uniform(tx_type), rd_cost, cost)
      } else if for_each_tx_block {
        let checkpoint = cw_checkpoint.get_or_insert_with(|| {
          cw.checkpoint(&tile_bo, fi.sequence.chroma_sampling)
        });
        decide_types_of_tx_blocks(
          fi,
          ts,
          cw,
          checkpoint,
          luma_mode,
          angle_delta,
          bsize,
          tile_bo,
          tx_size,
          best_rd,
          keep_trial,
        )
      } else {
        let (tx_type, rd_cost, cost) = rdo_tx_type_decision(
          fi,
          ts,
          cw,
          &mut cw_checkpoint,
          luma_mode,
          angle_delta,
          bsize,
          tile_bo,
          tx_size,
          tx_set,
          tx_types,
          best_rd,
          keep_trial,
        );
        (TxTypes::uniform(tx_type), rd_cost, cost)
      };

    if rd_cost < best_rd {
      best_tx_size = tx_size;
      best_tx_types = tx_types;
      best_cost = Some(cost);
      best_rd = rd_cost;
    }

    debug_assert!(tx_size.width_log2() <= bsize.width_log2());
    debug_assert!(tx_size.height_log2() <= bsize.height_log2());
    debug_assert!(
      tx_size.sqr() <= TxSize::TX_32X32
        || tx_types == TxTypes::uniform(TxType::DCT_DCT)
    );

    // libaom: choose_tx_size_type_from_rd
    if prune && depth == 1 && rd_cost > earlier_rd {
      let source = ts.input_tile.planes[0]
        .subregion(Area::BlockStartingAt { bo: tile_bo.0 });
      let (w, h) = visible_size(fi, ts, bsize, tile_bo);
      if low_contrast(&source, w, h, fi.sequence.bit_depth) {
        break;
      }
    }

    let next_tx_size = sub_tx_size_map[tx_size as usize];

    if next_tx_size == tx_size {
      break;
    } else {
      tx_size = next_tx_size;
    };
  }

  if searched && best_cost.is_none() {
    return None;
  }
  Some(TxDecision {
    tx_size: best_tx_size,
    tx_types: best_tx_types,
    cost: best_cost,
  })
}

#[cfg(test)]
thread_local! {
  /// How often this thread decided the transform of an angle by its own
  /// prediction, where luma could then cost less than in the modes before.
  pub(crate) static ANGLE_TRANSFORMS: std::cell::Cell<usize> =
    const { std::cell::Cell::new(0) };
}

/// What is already known of one block, whichever mode is tried on it next.
///
/// Nothing is kept of a block with a palette.
struct BlockMemo<T: Pixel> {
  /// Transform decisions by luma mode, filter and segment, all of which the
  /// key has. They are of predictions without an angle delta, which stand for
  /// every delta of a mode unless `angle_transforms` decides for each. Those
  /// are used once, and not kept.
  transforms: ArrayVec<(PlaneKey, TxDecision), 16>,
  /// Luma costs by mode, angle delta, filter and segment, and with them the
  /// transform. Only filled when the cost of a plane does not depend on what
  /// is coded before it.
  luma: ArrayVec<(PlaneKey, PlaneCost), { LUMA_MODES + 5 }>,
  /// The same for chroma.
  chroma: ArrayVec<(PlaneKey, PlaneCost), 32>,
  /// The levels and the reconstruction of what may win. Not used where the
  /// trials do not reconstruct as the coding of a block does.
  trials: Box<BlockTrials<T>>,
  /// Whether luma alone costs less than the block may, where chroma is
  /// searched apart from it.
  luma_fits: bool,
}

fn known_cost(
  costs: &[(PlaneKey, PlaneCost)], key: PlaneKey,
) -> Option<PlaneCost> {
  costs.iter().find(|(k, _)| *k == key).map(|(_, cost)| *cost)
}

/// A way to code a block.
struct BlockTrial {
  luma_mode: PredictionMode,
  chroma_mode: PredictionMode,
  angle_delta: AngleDelta,
  skip: bool,
  cfl: CFLParams,
  tx_size: TxSize,
  tx_types: TxTypes,
  sidx: u8,
  /// Leaves chroma out of the cost, and what names its mode.
  luma_only: bool,
  /// Only rounds the levels of chroma. The cost then ranks its mode, and
  /// nothing of the trial is kept.
  plain_chroma: bool,
}

/// The cost of a block, and whether it has coefficients, or `None` as soon as
/// the cost is known to reach `best_rd`.
///
/// The segment and the palette are those set in `cw`. The caller rolls `cw`
/// back.
fn weigh_block<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, tile_bo: TileBlockOffset,
  trial: &BlockTrial, with_partition: bool, rdo_type: RDOType,
  need_recon_pixel: bool, best_rd: f64, memo: &mut BlockMemo<T>,
) -> Option<(f64, bool)> {
  let &BlockTrial { luma_mode, chroma_mode, angle_delta, .. } = trial;
  let &BlockTrial { skip, cfl, tx_size, tx_types, sidx, .. } = trial;
  let PlaneConfig { xdec, ydec, .. } = ts.input.planes[1].cfg;
  let is_chroma_block =
    has_chroma(tile_bo, bsize, xdec, ydec, fi.sequence.chroma_sampling);

  // Rates from the cost tables add up in any order, and distortions always
  // do, so what was weighed for one mode holds for the next.
  let keep = rdo_type == RDOType::PixelDistRealRate
    && !skip
    && cw.bc.palette(tile_bo).size == [0; 2];
  let reuse = keep && fi.config.speed_settings.transform.coeff_rate_tables;
  let luma_key = (luma_mode, angle_delta.y, cw.bc.filter_intra, sidx);
  let chroma_key = (chroma_mode, angle_delta.uv, None, sidx);

  let known_chroma = if !is_chroma_block
    || trial.luma_only
    || fi.sequence.chroma_sampling == ChromaSampling::Cs400
  {
    Some(PlaneCost::default())
  } else if reuse && !chroma_mode.is_cfl() {
    known_cost(&memo.chroma, chroma_key)
  } else {
    None
  };
  let known_luma = if reuse { known_cost(&memo.luma, luma_key) } else { None };
  if let (Some(luma), Some(chroma)) = (known_luma, known_chroma) {
    // The modes of the block only add to this.
    let mut distortion = luma.distortion;
    distortion += chroma.distortion;
    if compute_rd_cost(fi, luma.rate + chroma.rate, distortion) >= best_rd {
      return None;
    }
  }

  let wr = &mut WriterCounter::new();
  let mut tell = wr.tell_frac();
  // A square in an extended partition is not divided further, and says
  // nothing of it.
  if with_partition
    && bsize >= BlockSize::BLOCK_8X8
    && bsize.is_sqr()
    && !ts.partition.is_extended()
  {
    cw.write_partition(wr, tile_bo, PartitionType::PARTITION_NONE, bsize);
  }
  encode_block_pre_cdef(&fi.sequence, ts, cw, wr, bsize, tile_bo, skip);
  let chroma_mode_bits = (trial.luma_only && is_chroma_block).then(|| {
    let luma = luma_mode as usize;
    let cdf: &[u16] = if bsize.cfl_allowed() {
      &cw.fc.uv_mode_cfl_cdf[luma]
    } else {
      &cw.fc.uv_mode_cdf[luma]
    };
    wr.symbol_bits(chroma_mode as u32, cdf)
  });
  write_block_modes(
    fi,
    ts,
    cw,
    wr,
    luma_mode,
    chroma_mode,
    angle_delta,
    bsize,
    tile_bo,
    skip,
    cfl,
    tx_size,
  );
  if let Some(bits) = chroma_mode_bits {
    tell += bits.min(wr.tell_frac() - tell);
  }

  if fi.use_tx_domain_distortion && !need_recon_pixel {
    let limit = rate_limit(fi, best_rd, ScaledDistortion::zero());
    let mut limit = TrialLimit::rate(limit.saturating_add(tell));
    let (has_coeff, tx_dist) = write_tx_blocks(
      fi,
      ts,
      cw,
      wr,
      luma_mode,
      chroma_mode,
      angle_delta,
      tile_bo,
      bsize,
      tx_size,
      tx_types,
      skip,
      cfl,
      rdo_type,
      need_recon_pixel,
      &mut limit,
    );
    if limit.exceeded {
      return None;
    }
    let rate = wr.tell_frac() - tell;
    let distortion = compute_tx_distortion(
      fi,
      ts,
      bsize,
      is_chroma_block,
      tile_bo,
      tx_dist,
      skip,
      false,
    );
    return Some((compute_rd_cost(fi, rate, distortion), has_coeff));
  }

  let mut distortion = ScaledDistortion::zero();
  if let Some(chroma) = known_chroma {
    wr.add_bits_frac(chroma.rate);
    distortion += chroma.distortion;
  }

  let luma = if let Some(luma) = known_luma {
    wr.add_bits_frac(luma.rate);
    luma
  } else {
    let limit = rate_limit(fi, best_rd, distortion);
    let mut limit = TrialLimit::rate(limit.saturating_add(tell));
    if keep {
      let trials = &mut *memo.trials;
      limit.record = Some(trials.luma.trial.begin());
      limit.edges = Some(&mut trials.edges);
    }
    let start = wr.tell_frac();
    let (has_coeff, _) = write_luma_tx_blocks(
      fi,
      ts,
      cw,
      wr,
      luma_mode,
      angle_delta.y,
      tile_bo,
      bsize,
      tx_size,
      tx_types,
      skip,
      rdo_type,
      need_recon_pixel,
      &mut limit,
    );
    if limit.exceeded {
      return None;
    }
    let luma = PlaneCost {
      rate: wr.tell_frac() - start,
      distortion: compute_luma_distortion(fi, ts, bsize, tile_bo),
      has_coeff,
    };
    if reuse {
      let _ = memo.luma.try_push((luma_key, luma));
    }
    luma
  };
  distortion += luma.distortion;
  // Rate and distortion only grow from here.
  if compute_rd_cost(fi, wr.tell_frac() - tell, distortion) >= best_rd {
    return None;
  }

  let mut deferred = false;
  let chroma = if let Some(chroma) = known_chroma {
    chroma
  } else {
    let limit = rate_limit(fi, best_rd, distortion);
    let mut limit = TrialLimit::rate(limit.saturating_add(tell));
    if keep {
      let trials = &mut *memo.trials;
      limit.record = Some(trials.chroma.trial.begin());
      limit.edges = Some(&mut trials.edges);
    }
    limit.chroma = Some(ChromaBound {
      // DC prediction is tried with other luma modes too, which makes its
      // whole cost worth knowing.
      bound: if reuse
        && chroma_mode == PredictionMode::DC_PRED
        && !trial.plain_chroma
      {
        f64::INFINITY
      } else {
        best_rd
      },
      tell,
      luma: distortion,
      first: ScaledDistortion::zero(),
      first_tell: 0,
    });
    limit.plain = trial.plain_chroma;
    let start = wr.tell_frac();
    let (has_coeff, _) = write_chroma_tx_blocks(
      fi,
      ts,
      cw,
      wr,
      chroma_mode,
      angle_delta.uv,
      tile_bo,
      bsize,
      tx_size,
      skip,
      cfl,
      rdo_type,
      need_recon_pixel,
      &mut limit,
    );
    if limit.exceeded {
      return None;
    }
    let mut chroma_distortion =
      compute_chroma_distortion(fi, ts, bsize, tile_bo, 2);
    if let Some(chroma) = &limit.chroma {
      chroma_distortion += chroma.first;
    }
    let chroma = PlaneCost {
      rate: wr.tell_frac() - start,
      distortion: chroma_distortion,
      has_coeff,
    };
    deferred = limit.deferred;
    if reuse && !chroma_mode.is_cfl() && !deferred {
      let _ = memo.chroma.try_push((chroma_key, chroma));
    }
    distortion += chroma.distortion;
    chroma
  };

  #[cfg(test)]
  chroma_rank::count(1, usize::from(deferred));
  let rd = compute_rd_cost(fi, wr.tell_frac() - tell, distortion);
  if keep && rd < best_rd {
    if known_luma.is_none() {
      memo.trials.luma.accept(luma_key, &ts.rec, 0..1, tile_bo, bsize);
    }
    if known_chroma.is_none() && !deferred {
      memo.trials.chroma.accept(chroma_key, &ts.rec, 1..3, tile_bo, bsize);
    }
  }
  Some((rd, luma.has_coeff | chroma.has_coeff))
}

/// Weighs a luma mode with each of the chroma modes. Without any, it weighs
/// luma alone.
#[inline]
fn luma_chroma_mode_rdo<T: Pixel>(
  luma_mode: PredictionMode, palette: &PaletteInfo,
  filter_intra: Option<FilterIntraMode>, fi: &FrameInvariants<T>,
  bsize: BlockSize, tile_bo: TileBlockOffset, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, rdo_type: RDOType,
  cw_checkpoint: &ContextWriterCheckpoint, best: &mut PartitionParameters,
  mode_set_chroma: &[PredictionMode], angle_delta: AngleDelta,
  memo: &mut BlockMemo<T>,
) {
  // Find the best chroma prediction mode for the current luma prediction mode
  use crate::av1::enc::segmentation::select_segment;

  // Intra modes are never tried as skip blocks.
  let skip = false;
  let keep = rdo_type == RDOType::PixelDistRealRate && palette.size == [0; 2];
  let luma_only = mode_set_chroma.is_empty();
  let mode_set_chroma = if luma_only {
    // Any that has no angle and allows no palette.
    &[PredictionMode::SMOOTH_PRED]
  } else {
    mode_set_chroma
  };

  cw.bc.set_palette(tile_bo, bsize, palette);
  cw.bc.filter_intra = filter_intra;

  for sidx in select_segment(fi, ts, tile_bo, bsize, skip) {
    cw.bc.blocks.set_segmentation_idx(tile_bo, bsize, sidx);

    // An angle has the transform that goes with its own prediction, or that
    // of the mode without a delta.
    let own_transform = luma_only
      && angle_delta.y != 0
      && fi.config.speed_settings.prediction.angle_transforms;
    let searched_delta = if own_transform { angle_delta.y } else { 0 };
    let transform_key = (luma_mode, searched_delta, filter_intra, sidx);
    // That the mode costs too much without a delta says nothing of the mode
    // with it.
    let transform_bound = if luma_only && angle_delta.y != searched_delta {
      f64::MAX
    } else {
      best.rd_cost
    };
    let known = memo
      .transforms
      .iter()
      .find(|d| palette.size[0] == 0 && d.0 == transform_key);
    let TxDecision { tx_size, tx_types, .. } = if let Some(d) = known {
      d.1
    } else {
      let Some(decision) = decide_transform(
        fi,
        ts,
        cw,
        bsize,
        tile_bo,
        luma_mode,
        searched_delta,
        skip,
        transform_bound,
        keep.then(|| (&mut *memo.trials, transform_key)),
      ) else {
        continue;
      };
      if palette.size[0] == 0 {
        // What does not fit is only worked out again.
        if !own_transform {
          let _ = memo.transforms.try_push((transform_key, decision));
        }
        if let Some(cost) = decision.cost {
          let _ = memo.luma.try_push((transform_key, cost));
        }
      }
      #[cfg(test)]
      if own_transform {
        ANGLE_TRANSFORMS.set(ANGLE_TRANSFORMS.get() + 1);
      }
      decision
    };
    for &chroma_mode in mode_set_chroma.iter() {
      // TODO(yushin): luma and chroma would have different decision based on chroma format
      let need_recon_pixel = tx_size.block_size() != bsize || luma_only;

      let cost = weigh_block(
        fi,
        ts,
        cw,
        bsize,
        tile_bo,
        &BlockTrial {
          luma_mode,
          chroma_mode,
          angle_delta,
          skip,
          cfl: CFLParams::default(),
          tx_size,
          tx_types,
          sidx,
          luma_only,
          plain_chroma: false,
        },
        true,
        rdo_type,
        need_recon_pixel,
        best.rd_cost,
        memo,
      );
      if let Some((rd, has_coeff)) = cost {
        if rd < best.rd_cost {
          best.rd_cost = rd;
          best.pred_mode_luma = luma_mode;
          best.palette = *palette;
          best.filter_intra = filter_intra;
          best.pred_mode_chroma = chroma_mode;
          best.angle_delta = angle_delta;
          best.skip = skip;
          best.has_coeff = has_coeff;
          best.tx_size = tx_size;
          best.tx_types = tx_types;
          best.sidx = sidx;
          let trials = &mut *memo.trials;
          let luma_key = (luma_mode, angle_delta.y, filter_intra, sidx);
          let chroma_key = (chroma_mode, angle_delta.uv, None, sidx);
          trials.luma.choose(keep.then_some(luma_key));
          trials.chroma.choose(keep.then_some(chroma_key));
        }
      }

      cw.rollback(cw_checkpoint);
    }
  }
}

/// RDO-based mode decision
///
/// `budget` is what the block may cost. When no mode costs less, the cost
/// returned is not below the budget, and nothing else of the answer counts.
///
/// # Panics
///
/// - If the best RD found is negative.
///   This should never happen and indicates a development error.
// libaom: av1_rd_pick_intra_mode_sb, best_rd
pub fn rdo_mode_decision<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, tile_bo: TileBlockOffset,
  budget: f64,
) -> PartitionParameters {
  let PlaneConfig { xdec, ydec, .. } = ts.input.planes[1].cfg;
  let cw_checkpoint = cw.checkpoint(&tile_bo, fi.sequence.chroma_sampling);

  let rdo_type = if fi.use_tx_domain_rate {
    RDOType::TxDistEstRate
  } else if fi.use_tx_domain_distortion {
    RDOType::TxDistRealRate
  } else {
    RDOType::PixelDistRealRate
  };

  let is_chroma_block =
    has_chroma(tile_bo, bsize, xdec, ydec, fi.sequence.chroma_sampling);

  let search_palette = fi.config.palette
    && rdo_type.needs_coeff_rate()
    && palette::allow_palette(bsize);
  let quick = crate::av1::enc::quick::applies(fi, bsize);
  if quick && !search_palette {
    return crate::av1::enc::quick::decide(fi, ts, cw, bsize, tile_bo, budget);
  }

  let mut memo = BlockMemo {
    transforms: ArrayVec::new(),
    luma: ArrayVec::new(),
    chroma: ArrayVec::new(),
    trials: ts.kept.trials(tile_bo, bsize),
    luma_fits: false,
  };
  let mut best = if quick {
    crate::av1::enc::quick::decide(fi, ts, cw, bsize, tile_bo, budget)
  } else {
    intra_frame_rdo_mode_decision(
      fi,
      ts,
      cw,
      bsize,
      tile_bo,
      &cw_checkpoint,
      rdo_type,
      is_chroma_block,
      budget,
      &mut memo,
    )
  };

  if search_palette {
    // libaom: av1_rd_pick_intra_sby_mode searches the palette after the
    // other luma modes.
    search_palette_luma(
      fi,
      ts,
      cw,
      bsize,
      tile_bo,
      &cw_checkpoint,
      rdo_type,
      &mut best,
      &mut memo,
    );
  }

  // Where luma leaves room for it, chroma may still be cheap enough if it is
  // predicted from luma.
  if best.rd_cost >= budget && !memo.luma_fits {
    ts.kept.hand_back(memo.trials);
    return best;
  }

  cw.bc.set_palette(tile_bo, bsize, &best.palette);
  cw.bc.filter_intra = best.filter_intra;
  let whole = quick && best.palette.size == [0; 2];
  let wide = !quick && fi.config.speed_settings.prediction.wide_mode_search;
  if is_chroma_block && bsize.cfl_allowed() && !whole {
    cw.bc.blocks.set_segmentation_idx(tile_bo, bsize, best.sidx);

    let chroma_mode = PredictionMode::UV_CFL_PRED;
    let cw_checkpoint = cw.checkpoint(&tile_bo, fi.sequence.chroma_sampling);
    let angle_delta = AngleDelta { y: best.angle_delta.y, uv: 0 };

    // Chroma is predicted from the luma that was chosen.
    let keep =
      rdo_type == RDOType::PixelDistRealRate && best.palette.size == [0; 2];
    let filter_intra = best.filter_intra;
    let luma_key =
      (best.pred_mode_luma, angle_delta.y, filter_intra, best.sidx);
    if keep && memo.trials.luma.best().holds(luma_key) {
      let luma = memo.trials.luma.best();
      luma.restore(&mut ts.rec, 0..1, tile_bo, bsize);
    } else {
      let mut limit = TrialLimit::none();
      limit.record = keep.then(|| memo.trials.luma.trial.begin());
      write_luma_tx_blocks(
        fi,
        ts,
        cw,
        &mut WriterCounter::new(),
        best.pred_mode_luma,
        angle_delta.y,
        tile_bo,
        bsize,
        best.tx_size,
        best.tx_types,
        false,
        RDOType::again(fi),
        true,
        &mut limit,
      );
      cw.rollback(&cw_checkpoint);
      if keep {
        let luma = &mut memo.trials.luma;
        luma.accept(luma_key, &ts.rec, 0..1, tile_bo, bsize);
        luma.choose(Some(luma_key));
      }
    }
    if fi.sequence.chroma_sampling != ChromaSampling::Cs400 {
      let edges = &mut memo.trials.edges;
      let mut cfl = rdo_cfl_alpha(ts, tile_bo, bsize, best.tx_size, fi, edges);
      if fi.config.speed_settings.prediction.cfl_by_cost
        && rdo_type == RDOType::PixelDistRealRate
        && !best.skip
      {
        cfl = cfl.and_then(|cfl| {
          let from = &cw_checkpoint;
          cfl_by_cost(fi, ts, cw, bsize, tile_bo, &best, cfl, from, &mut memo)
        });
      }
      if let Some(cfl) = cfl {
        // For CFL, tx-domain distortion is not an option, and luma should be
        // always reconstructed.
        let cost = weigh_block(
          fi,
          ts,
          cw,
          bsize,
          tile_bo,
          &BlockTrial {
            luma_mode: best.pred_mode_luma,
            chroma_mode,
            angle_delta,
            skip: best.skip,
            cfl,
            tx_size: best.tx_size,
            tx_types: best.tx_types,
            sidx: best.sidx,
            luma_only: false,
            plain_chroma: false,
          },
          // The wide search holds it against modes with the same luma, whose
          // costs all have the partition in them.
          wide,
          rdo_type,
          true,
          best.rd_cost,
          &mut memo,
        );
        if let Some((rd, has_coeff)) = cost {
          if rd < best.rd_cost {
            best.rd_cost = rd;
            best.pred_mode_chroma = chroma_mode;
            best.angle_delta = angle_delta;
            best.has_coeff = has_coeff;
            best.pred_cfl_params = cfl;
            let chroma_key = keep.then_some((chroma_mode, 0, None, best.sidx));
            memo.trials.chroma.choose(chroma_key);
          }
        }

        cw.rollback(&cw_checkpoint);
      }
    }
  }

  // libaom: av1_rd_pick_intra_sbuv_mode tries the chroma palette after the
  // other chroma modes.
  if search_palette
    && is_chroma_block
    && fi.sequence.chroma_sampling != ChromaSampling::Cs400
  {
    cw.bc.blocks.set_segmentation_idx(tile_bo, bsize, best.sidx);
    search_palette_chroma(
      fi, ts, cw, bsize, tile_bo, rdo_type, &mut best, &mut memo,
    );
    cw.bc.set_palette(tile_bo, bsize, &best.palette);
  }
  if best.rd_cost >= budget {
    ts.kept.hand_back(memo.trials);
    return best;
  }
  if best.palette.size != [0; 2] {
    if let Some(quick) = &mut ts.quick {
      quick.forget(bsize, tile_bo);
    }
  }

  cw.bc.blocks.set_mode(tile_bo, bsize, best.pred_mode_luma);

  assert!(best.rd_cost >= 0_f64);

  if rdo_type == RDOType::PixelDistRealRate && best.palette.size == [0; 2] {
    let of = (tile_bo, bsize, best.tx_size, best.tx_types);
    ts.kept.keep(of, &memo.trials);
  }
  ts.kept.hand_back(memo.trials);

  PartitionParameters {
    bo: tile_bo,
    bsize,
    pred_mode_luma: best.pred_mode_luma,
    palette: best.palette,
    filter_intra: best.filter_intra,
    pred_mode_chroma: best.pred_mode_chroma,
    pred_cfl_params: best.pred_cfl_params,
    angle_delta: best.angle_delta,
    rd_cost: best.rd_cost,
    skip: best.skip,
    has_coeff: best.has_coeff,
    tx_size: best.tx_size,
    tx_types: best.tx_types,
    sidx: best.sidx,
  }
}

/// Searches luma palettes against the best decision so far, keeping its chroma
/// mode.
// libaom: av1_rd_pick_palette_intra_sby
fn search_palette_luma<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, tile_bo: TileBlockOffset,
  cw_checkpoint: &ContextWriterCheckpoint, rdo_type: RDOType,
  best: &mut PartitionParameters, memo: &mut BlockMemo<T>,
) {
  let bit_depth = fi.sequence.bit_depth;
  let data = palette_samples(fi, ts, bsize, tile_bo, false);
  let mut counts = [0u32; 1 << 12];
  let (colors, threshold) =
    palette::count_colors(data.iter().copied(), bit_depth, &mut counts);
  if !palette::search_allowed(threshold) {
    return;
  }
  let cache = cw.palette_cache(tile_bo, 0);
  let chroma_mode = [if best.pred_mode_chroma.is_cfl() {
    PredictionMode::DC_PRED
  } else {
    best.pred_mode_chroma
  }];
  let angle_delta = AngleDelta { y: 0, uv: best.angle_delta.uv };
  palette::search_luma(&data, &counts, colors, bit_depth, &cache, |y| {
    let mut info = PaletteInfo::default();
    info.size[0] = y.len() as u8;
    info.colors[0][..y.len()].copy_from_slice(y);
    let before = best.rd_cost;
    luma_chroma_mode_rdo(
      PredictionMode::DC_PRED,
      &info,
      None,
      fi,
      bsize,
      tile_bo,
      ts,
      cw,
      rdo_type,
      cw_checkpoint,
      best,
      &chroma_mode,
      angle_delta,
      memo,
    );
    best.rd_cost < before
  });
}

/// Searches chroma palettes against the best decision so far, keeping its
/// luma.
// libaom: av1_rd_pick_palette_intra_sbuv
fn search_palette_chroma<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, tile_bo: TileBlockOffset,
  rdo_type: RDOType, best: &mut PartitionParameters, memo: &mut BlockMemo<T>,
) {
  let bit_depth = fi.sequence.bit_depth;
  let data = palette_samples(fi, ts, bsize, tile_bo, true);
  let mut counts = [0u32; 1 << 12];
  let mut count = |plane: usize| {
    let samples = data.iter().copied().skip(plane).step_by(2);
    palette::count_colors(samples, bit_depth, &mut counts)
  };
  let (colors_u, threshold_u) = count(0);
  let (colors_v, threshold_v) = count(1);
  if !palette::search_allowed(threshold_u.max(threshold_v)) {
    return;
  }
  let cache = cw.palette_cache(tile_bo, 1);
  let cw_checkpoint = cw.checkpoint(&tile_bo, fi.sequence.chroma_sampling);
  let colors = colors_u.max(colors_v);
  let angle_delta = AngleDelta { y: best.angle_delta.y, uv: 0 };
  palette::search_chroma(&data, colors, bit_depth, &cache, |u, v| {
    let mut info = best.palette;
    info.size[1] = u.len() as u8;
    info.colors[1][..u.len()].copy_from_slice(u);
    info.colors[2][..v.len()].copy_from_slice(v);
    cw.bc.set_palette(tile_bo, bsize, &info);

    let cost = weigh_block(
      fi,
      ts,
      cw,
      bsize,
      tile_bo,
      &BlockTrial {
        luma_mode: best.pred_mode_luma,
        chroma_mode: PredictionMode::DC_PRED,
        angle_delta,
        skip: best.skip,
        cfl: CFLParams::default(),
        tx_size: best.tx_size,
        tx_types: best.tx_types,
        sidx: best.sidx,
        luma_only: false,
        plain_chroma: false,
      },
      false,
      rdo_type,
      true,
      best.rd_cost,
      memo,
    );
    if let Some((rd, has_coeff)) = cost {
      if rd < best.rd_cost {
        best.rd_cost = rd;
        best.pred_mode_chroma = PredictionMode::DC_PRED;
        best.angle_delta = angle_delta;
        best.has_coeff = has_coeff;
        best.pred_cfl_params = CFLParams::default();
        best.palette = info;
      }
    }
    cw.rollback(&cw_checkpoint);
  });
}

/// Predicts the luma of a block into the reconstruction, whole, and returns
/// the sum of its transformed differences from the source.
fn predicted_satd<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  tile_bo: TileBlockOffset, tx_size: TxSize, luma_mode: PredictionMode,
  intra_param: IntraParam, ief_params: IntraEdgeFilterParameters,
  edges: &IntraEdge<'_, T>,
) -> u32 {
  let tile_rect = ts.tile_rect();
  let rec = &mut ts.rec.planes[0];
  let mut rec_region =
    rec.subregion_mut(Area::BlockStartingAt { bo: tile_bo.0 });
  // FIXME: If tx partition is used, luma_mode.predict_intra() should be called for each tx block
  luma_mode.predict_intra(
    tile_rect,
    &mut rec_region,
    tx_size,
    fi.sequence.bit_depth,
    &[0i16; 2],
    intra_param,
    luma_mode.is_directional().then_some(ief_params),
    edges,
    fi.cpu_feature_level,
  );

  let plane_org =
    ts.input_tile.planes[0].subregion(Area::BlockStartingAt { bo: tile_bo.0 });
  let plane_ref = rec_region.as_const();

  get_satd(
    &plane_org,
    &plane_ref,
    tx_size.width(),
    tx_size.height(),
    fi.sequence.bit_depth,
    fi.cpu_feature_level,
  )
}

fn intra_frame_rdo_mode_decision<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, tile_bo: TileBlockOffset,
  cw_checkpoint: &ContextWriterCheckpoint, rdo_type: RDOType,
  is_chroma_block: bool, budget: f64, memo: &mut BlockMemo<T>,
) -> PartitionParameters {
  if fi.config.speed_settings.prediction.wide_mode_search {
    return wide_mode_decision(
      fi,
      ts,
      cw,
      bsize,
      tile_bo,
      cw_checkpoint,
      rdo_type,
      is_chroma_block,
      budget,
      memo,
    );
  }

  let mut best =
    PartitionParameters { rd_cost: budget, ..PartitionParameters::default() };
  let mut modes = ArrayVec::<_, INTRA_MODES>::new();

  // Reduce number of prediction modes at higher speed levels
  let num_modes_rdo = if fi.config.speed_settings.prediction.prediction_modes
    == PredictionModesSetting::ComplexAll
  {
    7
  } else {
    3
  };

  let intra_mode_set = RAV1E_INTRA_MODES;
  let settings = &fi.config.speed_settings.prediction;
  let filters =
    fi.sequence.enable_filter_intra && FilterIntraMode::allowed(bsize);
  let mut model = settings.prune_modes_by_model.then(ModelPrune::new);
  let mut filter_satds = [0; FilterIntraMode::ALL.len()];

  // Find mode with lowest rate cost
  {
    use crate::av1::enc::ec::cdf_to_pdf;

    let probs_all = cdf_to_pdf(cw.get_cdf_intra_mode_kf(tile_bo));

    modes.try_extend_from_slice(intra_mode_set).unwrap();
    modes.sort_by_key(|&a| !probs_all[a as usize]);
  }

  // If tx partition (i.e. fi.tx_mode_select) is enabled, the below intra prediction screening
  // may be improved by emulating prediction for each tx block.
  let satds = {
    let satds = {
      // FIXME: If tx partition is used, this whole sads block should be fixed
      let tx_size = bsize.tx_size();
      let edge_buf = {
        let rec = &ts.rec.planes[0].as_const();
        let po = tile_bo.plane_offset(rec.plane_cfg);
        // FIXME: If tx partition is used, there should be edges for each tx block
        memo.trials.edges.get(
          0,
          rec,
          tile_bo,
          bsize,
          po,
          tx_size,
          fi.sequence.bit_depth,
          None,
          IntraParam::None,
          ts.partition.goes_by_columns(),
        )
      };

      let above_block_info = ts.above_block_info(tile_bo, 0, 0);
      let left_block_info = ts.left_block_info(tile_bo, 0, 0);
      let ief_params =
        IntraEdgeFilterParameters::new(0, above_block_info, left_block_info);

      let mut satds_all = [0; INTRA_MODES];
      // The likeliest modes are weighed whatever this says, unless it may
      // leave them out.
      let ranked = if model.is_some() { 0 } else { num_modes_rdo / 2 };
      for &luma_mode in modes.iter().skip(ranked) {
        satds_all[luma_mode as usize] = predicted_satd(
          fi,
          ts,
          tile_bo,
          tx_size,
          luma_mode,
          IntraParam::None,
          ief_params,
          &edge_buf,
        );
      }
      if model.is_some() && filters {
        for (filter, satd) in
          FilterIntraMode::ALL.into_iter().zip(&mut filter_satds)
        {
          *satd = predicted_satd(
            fi,
            ts,
            tile_bo,
            tx_size,
            PredictionMode::DC_PRED,
            IntraParam::Filter(filter),
            ief_params,
            &edge_buf,
          );
        }
      }
      satds_all
    };

    modes[num_modes_rdo / 2..].sort_by_key(|&a| satds[a as usize]);
    satds
  };

  debug_assert!(num_modes_rdo >= 1);
  modes.truncate(num_modes_rdo);

  if settings.prune_modes_by_gradient {
    let source = ts.input_tile.planes[0]
      .subregion(Area::BlockStartingAt { bo: tile_bo.0 });
    let (w, h) = visible_size(fi, ts, bsize, tile_bo);
    let unlikely = UnlikelyModes::of(&source, w, h);
    modes.retain(|mode| !unlikely.contains(*mode));
    // DC_PRED has no direction to speak against.
    if modes.is_empty() {
      modes.push(PredictionMode::DC_PRED);
    }
  }
  if let Some(model) = &mut model {
    modes.retain(|mode| !model.rules_out_mode(satds[*mode as usize]));
  }

  modes.iter().for_each(|&luma_mode| {
    let mut mode_set_chroma = ArrayVec::<_, 2>::new();
    mode_set_chroma.push(luma_mode);
    if is_chroma_block && luma_mode != PredictionMode::DC_PRED {
      mode_set_chroma.push(PredictionMode::DC_PRED);
    }
    luma_chroma_mode_rdo(
      luma_mode,
      &PaletteInfo::default(),
      None,
      fi,
      bsize,
      tile_bo,
      ts,
      cw,
      rdo_type,
      cw_checkpoint,
      &mut best,
      &mode_set_chroma,
      AngleDelta::default(),
      memo,
    );
  });

  if best.rd_cost < budget
    && fi.config.speed_settings.prediction.fine_directional_intra
    && bsize.area() >= BlockSize::BLOCK_8X8.area()
  {
    // Find the best angle delta for the current best prediction mode
    let luma_deltas = best.pred_mode_luma.angle_delta_count();
    let chroma_deltas = best.pred_mode_chroma.angle_delta_count();

    let mode_set_chroma = [best.pred_mode_chroma];
    let mut best_angle_delta = best.angle_delta;
    let mut angle_delta_rdo = |y, uv| -> AngleDelta {
      if best.angle_delta.y != y || best.angle_delta.uv != uv {
        luma_chroma_mode_rdo(
          best.pred_mode_luma,
          &PaletteInfo::default(),
          None,
          fi,
          bsize,
          tile_bo,
          ts,
          cw,
          rdo_type,
          cw_checkpoint,
          &mut best,
          &mode_set_chroma,
          AngleDelta { y, uv },
          memo,
        );
      }
      best.angle_delta
    };

    for i in 0..luma_deltas {
      let angle_delta_y =
        if luma_deltas == 1 { 0 } else { i - MAX_ANGLE_DELTA as i8 };
      best_angle_delta = angle_delta_rdo(angle_delta_y, best_angle_delta.uv);
    }
    for j in 0..chroma_deltas {
      let angle_delta_uv =
        if chroma_deltas == 1 { 0 } else { j - MAX_ANGLE_DELTA as i8 };
      best_angle_delta = angle_delta_rdo(best_angle_delta.y, angle_delta_uv);
    }
  }

  // libaom: av1_rd_pick_intra_sby_mode weighs every filter once it has the
  // best of the other modes and its angle. Here the chroma of that best goes
  // with each. It weighs none where no mode was worth it.
  if filters && (model.is_none() || best.rd_cost < budget) {
    let mode_set_chroma = [best.pred_mode_chroma];
    let angle_delta = AngleDelta { y: 0, uv: best.angle_delta.uv };
    for (filter, satd) in FilterIntraMode::ALL.into_iter().zip(filter_satds) {
      if model.as_mut().is_some_and(|model| model.rules_out_filter(satd)) {
        continue;
      }
      luma_chroma_mode_rdo(
        PredictionMode::DC_PRED,
        &PaletteInfo::default(),
        Some(filter),
        fi,
        bsize,
        tile_bo,
        ts,
        cw,
        rdo_type,
        cw_checkpoint,
        &mut best,
        &mode_set_chroma,
        angle_delta,
        memo,
      );
    }
  }

  best
}

/// Weighs every luma mode at every angle by what luma costs, then every chroma
/// mode at every angle with the luma that is best. Chroma from luma is left to
/// the caller.
// libaom: av1_rd_pick_intra_mode_sb, av1_rd_pick_intra_sby_mode
fn wide_mode_decision<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, tile_bo: TileBlockOffset,
  cw_checkpoint: &ContextWriterCheckpoint, rdo_type: RDOType,
  is_chroma_block: bool, budget: f64, memo: &mut BlockMemo<T>,
) -> PartitionParameters {
  let mut best =
    PartitionParameters { rd_cost: budget, ..PartitionParameters::default() };
  let settings = &fi.config.speed_settings.prediction;
  let filters =
    fi.sequence.enable_filter_intra && FilterIntraMode::allowed(bsize);
  // As `write_block_modes` has it.
  let angles = settings.fine_directional_intra
    && bsize.area() >= BlockSize::BLOCK_8X8.area();

  let mut modes: ArrayVec<_, LUMA_MODES> =
    mode_search::luma_modes(angles).collect();
  if settings.prune_modes_by_gradient {
    let source = ts.input_tile.planes[0]
      .subregion(Area::BlockStartingAt { bo: tile_bo.0 });
    let (w, h) = visible_size(fi, ts, bsize, tile_bo);
    let unlikely = UnlikelyModes::of(&source, w, h);
    modes.retain(|(mode, _)| !unlikely.contains(*mode));
  }

  let mut model = settings.prune_modes_by_model.then(ModelPrune::new);
  if let Some(model) = &mut model {
    modes.retain(|&mut (mode, delta)| {
      let param = if mode.is_directional() {
        IntraParam::AngleDelta(delta)
      } else {
        IntraParam::None
      };
      let satd = block_satd(fi, ts, bsize, tile_bo, mode, param, memo);
      !model.rules_out_mode(satd)
    });
  }

  let mut filter_satds = [0; FilterIntraMode::ALL.len()];
  if model.is_some() && filters {
    for (filter, satd) in
      FilterIntraMode::ALL.into_iter().zip(&mut filter_satds)
    {
      let (mode, param) =
        (PredictionMode::DC_PRED, IntraParam::Filter(filter));
      *satd = block_satd(fi, ts, bsize, tile_bo, mode, param, memo);
    }
  }

  let mut weigh_luma = |mode, y, filter, best: &mut PartitionParameters| {
    luma_chroma_mode_rdo(
      mode,
      &PaletteInfo::default(),
      filter,
      fi,
      bsize,
      tile_bo,
      ts,
      cw,
      rdo_type,
      cw_checkpoint,
      best,
      &[],
      AngleDelta { y, uv: 0 },
      memo,
    )
  };
  #[cfg(test)]
  let mut unturned = None;
  for (mode, delta) in modes {
    weigh_luma(mode, delta, None, &mut best);
    #[cfg(test)]
    if delta == 0 {
      unturned = Some(best.pred_mode_luma);
    }
  }
  if best.rd_cost >= budget {
    return best;
  }
  if filters {
    for (filter, satd) in FilterIntraMode::ALL.into_iter().zip(filter_satds) {
      if model.as_mut().is_some_and(|model| model.rules_out_filter(satd)) {
        continue;
      }
      weigh_luma(PredictionMode::DC_PRED, 0, Some(filter), &mut best);
    }
  }
  memo.luma_fits = true;

  #[cfg(test)]
  let mut choices = mode_search::WIDE_CHOICES.get();
  #[cfg(test)]
  if best.angle_delta.y != 0 && unturned != Some(best.pred_mode_luma) {
    choices[1] += 1;
  }
  if is_chroma_block {
    search_chroma_modes(
      fi,
      ts,
      cw,
      bsize,
      tile_bo,
      cw_checkpoint,
      rdo_type,
      angles,
      budget,
      &mut best,
      memo,
    );
    #[cfg(test)]
    if best.rd_cost < budget
      && mode_search::is_of_its_own(best.pred_mode_chroma, best.pred_mode_luma)
    {
      choices[0] += 1;
    }
  } else {
    best.pred_mode_chroma = best.pred_mode_luma;
  }
  #[cfg(test)]
  mode_search::WIDE_CHOICES.set(choices);
  best
}

/// Chooses the chroma mode that goes best with the luma of `best`, whose cost
/// is that of luma alone and becomes that of the block. It stays at `budget`
/// if no mode costs less.
// libaom: av1_rd_pick_intra_sbuv_mode
fn search_chroma_modes<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, tile_bo: TileBlockOffset,
  cw_checkpoint: &ContextWriterCheckpoint, rdo_type: RDOType, angles: bool,
  budget: f64, best: &mut PartitionParameters, memo: &mut BlockMemo<T>,
) {
  let luma_cost = std::mem::replace(&mut best.rd_cost, budget);
  let keep = rdo_type == RDOType::PixelDistRealRate;
  cw.bc.set_palette(tile_bo, bsize, &best.palette);
  cw.bc.filter_intra = best.filter_intra;
  cw.bc.blocks.set_segmentation_idx(tile_bo, bsize, best.sidx);
  let settings = &fi.config.speed_settings.prediction;
  let candidates = settings.rank_chroma_modes.then(|| {
    let edges = &mut memo.trials.edges;
    rank_chroma_modes(
      fi,
      ts,
      cw,
      bsize,
      tile_bo,
      best.pred_mode_luma,
      angles,
      edges,
    )
  });
  let mut weigh = |mode, uv, bound, plain_chroma| {
    let angle_delta = AngleDelta { y: best.angle_delta.y, uv };
    let cost = weigh_block(
      fi,
      ts,
      cw,
      bsize,
      tile_bo,
      &BlockTrial {
        luma_mode: best.pred_mode_luma,
        chroma_mode: mode,
        angle_delta,
        skip: best.skip,
        cfl: CFLParams::default(),
        tx_size: best.tx_size,
        tx_types: best.tx_types,
        sidx: best.sidx,
        luma_only: false,
        plain_chroma,
      },
      true,
      rdo_type,
      true,
      bound,
      memo,
    );
    cw.rollback(cw_checkpoint);
    let (rd, has_coeff) = cost?;
    if rd < best.rd_cost && !plain_chroma {
      best.rd_cost = rd;
      best.pred_mode_chroma = mode;
      best.angle_delta = angle_delta;
      best.has_coeff = has_coeff;
      let key = keep.then_some((mode, uv, None, best.sidx));
      memo.trials.chroma.choose(key);
    }
    Some(rd)
  };
  let Some(candidates) = candidates else {
    mode_search::search_chroma(
      angles,
      luma_cost,
      budget,
      |mode, uv, bound| weigh(mode, uv, bound, false),
    );
    return;
  };
  // Choosing the levels takes something off the cost of rounded ones.
  let loose = budget + (budget - luma_cost) * (ROUNDED_EXCESS - 1.);
  let found =
    chroma_rank::cheapest(&candidates, angles, loose, |mode, uv, bound| {
      weigh(mode, uv, bound, true)
    });
  if let Some((mode, uv)) = found {
    // This is what is kept and coded, and what the cost of the block is of.
    weigh(mode, uv, budget, false);
  }
}

/// The chroma modes that are worth weighing, by the transformed differences
/// that the prediction of both planes leaves and by what naming the mode takes.
fn rank_chroma_modes<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>, cw: &ContextWriter,
  bsize: BlockSize, tile_bo: TileBlockOffset, luma_mode: PredictionMode,
  angles: bool, edges: &mut BlockEdges<T>,
) -> ArrayVec<(PredictionMode, i8), 4> {
  let PlaneConfig { xdec, ydec, .. } = ts.input.planes[1].cfg;
  let tx_size = bsize.largest_chroma_tx_size(xdec, ydec);
  let bit_depth = fi.sequence.bit_depth;
  let area = Area::BlockStartingAt { bo: tile_bo.0 };
  let tile_rect = ts.tile_rect().decimated(xdec, ydec);
  let weight = root(block_weight(fi, ts.to_frame_block_offset(tile_bo)));
  // Rates are in eighths of a bit.
  let per_eighth =
    RANK_BIT_WEIGHT * (fi.lambda as f32).sqrt() / (1 << OD_BITRES) as f32;
  let wr = WriterCounter::new();
  chroma_rank::candidates(angles, |mode, delta| {
    let luma = luma_mode as usize;
    let mut bits = if bsize.cfl_allowed() {
      wr.symbol_bits(mode as u32, &cw.fc.uv_mode_cfl_cdf[luma])
    } else {
      wr.symbol_bits(mode as u32, &cw.fc.uv_mode_cdf[luma])
    };
    if angles && mode.is_directional() {
      let of = mode as usize - PredictionMode::V_PRED as usize;
      let turned = i32::from(delta) + MAX_ANGLE_DELTA as i32;
      bits += wr.symbol_bits(turned as u32, &cw.fc.angle_delta_cdf[of]);
    }
    let param = IntraParam::AngleDelta(delta);
    let mut cost = bits as f32 * per_eighth;
    for p in 1..3 {
      let filter = mode.is_directional().then(|| {
        IntraEdgeFilterParameters::new(
          p,
          ts.above_block_info(tile_bo, xdec, ydec),
          ts.left_block_info(tile_bo, xdec, ydec),
        )
      });
      let rec = &mut ts.rec.planes[p];
      let edge = edges.get(
        p,
        &rec.as_const(),
        tile_bo,
        bsize,
        tile_bo.plane_offset(rec.plane_cfg),
        tx_size,
        bit_depth,
        Some(mode),
        param,
        ts.partition.goes_by_columns(),
      );
      let mut predicted = rec.subregion_mut(area);
      mode.predict_intra(
        tile_rect,
        &mut predicted,
        tx_size,
        bit_depth,
        &[0i16; 2],
        param,
        filter,
        &edge,
        fi.cpu_feature_level,
      );
      let satd = get_satd(
        &ts.input_tile.planes[p].subregion(area),
        &predicted.as_const(),
        tx_size.width(),
        tx_size.height(),
        bit_depth,
        fi.cpu_feature_level,
      );
      cost += satd as f32 * weight * root(fi.dist_scale[p]);
    }
    cost
  })
}

/// `predicted_satd` of a block as if it were one transform block.
fn block_satd<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>, bsize: BlockSize,
  tile_bo: TileBlockOffset, mode: PredictionMode, param: IntraParam,
  memo: &mut BlockMemo<T>,
) -> u32 {
  let tx_size = bsize.tx_size();
  let ief_params = IntraEdgeFilterParameters::new(
    0,
    ts.above_block_info(tile_bo, 0, 0),
    ts.left_block_info(tile_bo, 0, 0),
  );
  let edges = {
    let rec = &ts.rec.planes[0].as_const();
    let po = tile_bo.plane_offset(rec.plane_cfg);
    memo.trials.edges.get(
      0,
      rec,
      tile_bo,
      bsize,
      po,
      tx_size,
      fi.sequence.bit_depth,
      Some(mode),
      param,
      ts.partition.goes_by_columns(),
    )
  };
  predicted_satd(fi, ts, tile_bo, tx_size, mode, param, ief_params, &edges)
}

/// # Panics
///
/// - If the block size is invalid for subsampling.
pub fn rdo_cfl_alpha<T: Pixel>(
  ts: &mut TileStateMut<'_, T>, tile_bo: TileBlockOffset, bsize: BlockSize,
  luma_tx_size: TxSize, fi: &FrameInvariants<T>, edges: &mut BlockEdges<T>,
) -> Option<CFLParams> {
  let PlaneConfig { xdec, ydec, .. } = ts.input.planes[1].cfg;
  let uv_tx_size = bsize.largest_chroma_tx_size(xdec, ydec);
  debug_assert!(
    bsize.subsampled_size(xdec, ydec).unwrap() == uv_tx_size.block_size()
  );

  let frame_bo = ts.to_frame_block_offset(tile_bo);
  let (visible_tx_w, visible_tx_h) = clip_visible_bsize(
    (fi.width + xdec) >> xdec,
    (fi.height + ydec) >> ydec,
    uv_tx_size.block_size(),
    (frame_bo.0.x << MI_SIZE_LOG2) >> xdec,
    (frame_bo.0.y << MI_SIZE_LOG2) >> ydec,
  );

  if visible_tx_w == 0 || visible_tx_h == 0 {
    return None;
  };
  let mut ac = Aligned::<[MaybeUninit<i16>; 32 * 32]>::uninit_array();
  let ac = luma_ac(&mut ac.data, ts, tile_bo, bsize, luma_tx_size, fi);
  let best_alpha: ArrayVec<i16, 2> = (1..3)
    .map(|p| {
      let &PlaneConfig { xdec, ydec, .. } = ts.rec.planes[p].plane_cfg;
      let tile_rect = ts.tile_rect().decimated(xdec, ydec);
      let rec = &mut ts.rec.planes[p];
      let input = &ts.input_tile.planes[p];
      let po = tile_bo.plane_offset(rec.plane_cfg);
      let edge_buf = edges.get(
        p,
        &rec.as_const(),
        tile_bo,
        bsize,
        po,
        uv_tx_size,
        fi.sequence.bit_depth,
        Some(PredictionMode::UV_CFL_PRED),
        IntraParam::None,
        ts.partition.goes_by_columns(),
      );
      PredictionMode::UV_CFL_PRED.predict_intra(
        tile_rect,
        &mut rec.subregion_mut(Area::BlockStartingAt { bo: tile_bo.0 }),
        uv_tx_size,
        fi.sequence.bit_depth,
        ac,
        IntraParam::Alpha(0),
        None,
        &edge_buf,
        fi.cpu_feature_level,
      );
      let area = Area::BlockStartingAt { bo: tile_bo.0 };
      let mut buffer = Aligned::uninit_array();
      let fit = CflFit::new(
        &mut buffer,
        &input.subregion(area),
        ac,
        rec.subregion(area)[0][0],
        uv_tx_size.width(),
        (visible_tx_w, visible_tx_h),
        fi.sequence.bit_depth,
      );
      // Where samples clip, the prediction itself is measured.
      let mut alpha_cost = |alpha: i16| -> u64 {
        let mut rec_region =
          rec.subregion_mut(Area::BlockStartingAt { bo: tile_bo.0 });
        PredictionMode::UV_CFL_PRED.predict_intra(
          tile_rect,
          &mut rec_region,
          uv_tx_size,
          fi.sequence.bit_depth,
          ac,
          IntraParam::Alpha(alpha),
          None,
          &edge_buf,
          fi.cpu_feature_level,
        );
        sse_wxh(
          &input.subregion(Area::BlockStartingAt { bo: tile_bo.0 }),
          &rec_region.as_const(),
          visible_tx_w,
          visible_tx_h,
          |_, _| DistortionScale::default(), // We're not doing RDO here.
          fi.sequence.bit_depth,
          fi.cpu_feature_level,
        )
        .0
      };
      let mut best = (fit.flat(), 0);
      let mut count = 2;
      for alpha in 1i16..=16i16 {
        let cost = fit
          .errors(alpha)
          .unwrap_or_else(|| (alpha_cost(alpha), alpha_cost(-alpha)));
        if cost.0 < best.0 {
          best = (cost.0, alpha);
          count += 2;
        }
        if cost.1 < best.0 {
          best = (cost.1, -alpha);
          count += 2;
        }
        if count < alpha {
          break;
        }
      }
      best.1
    })
    .collect();

  if best_alpha[0] == 0 && best_alpha[1] == 0 {
    None
  } else {
    Some(CFLParams::from_alpha(best_alpha[0], best_alpha[1]))
  }
}

/// The factors of chroma from luma near `first` that cost the least with the
/// luma of `best`, which is reconstructed, or `None` if the block costs far
/// more with `first` than `best` does. Levels are only rounded to compare
/// them. It leaves `cw` as `cw_checkpoint` has it.
fn cfl_by_cost<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, tile_bo: TileBlockOffset,
  best: &PartitionParameters, first: CFLParams,
  cw_checkpoint: &ContextWriterCheckpoint, memo: &mut BlockMemo<T>,
) -> Option<CFLParams> {
  let luma_key =
    (best.pred_mode_luma, best.angle_delta.y, best.filter_intra, best.sidx);
  let luma = known_cost(&memo.luma, luma_key)
    .map_or(0., |luma| compute_rd_cost(fi, luma.rate, luma.distortion));
  // Choosing the levels takes something off the cost of rounded ones.
  let bound = (best.rd_cost - luma) * ROUNDED_EXCESS;

  let (sign_cdf, alpha_cdf) = (cw.fc.cfl_sign_cdf, cw.fc.cfl_alpha_cdf);
  let counter = WriterCounter::new();
  let naming = |[u, v]: [i16; 2]| {
    let cfl = CFLParams::from_alpha(u, v);
    let mut bits = counter.symbol_bits(cfl.joint_sign(), &sign_cdf);
    for (uv, factor) in [u, v].into_iter().enumerate() {
      if factor != 0 {
        let cdf = &alpha_cdf[cfl.context(uv)];
        bits += counter.symbol_bits(cfl.index(uv), cdf);
      }
    }
    compute_rd_cost(fi, bits, ScaledDistortion::zero())
  };
  let edges = &mut memo.trials.edges;
  let weigh = |[u, v]: [i16; 2]| {
    let wr = &mut WriterCounter::new();
    let start = wr.tell_frac();
    let mut limit = TrialLimit::none();
    limit.edges = Some(&mut *edges);
    limit.plain = true;
    // Only to have the cost of the first plane apart from the second.
    limit.chroma = Some(ChromaBound {
      bound: f64::INFINITY,
      tell: start,
      luma: ScaledDistortion::zero(),
      first: ScaledDistortion::zero(),
      first_tell: start,
    });
    write_chroma_tx_blocks(
      fi,
      ts,
      cw,
      wr,
      PredictionMode::UV_CFL_PRED,
      0,
      tile_bo,
      bsize,
      best.tx_size,
      false,
      CFLParams::from_alpha(u, v),
      RDOType::PixelDistRealRate,
      true,
      &mut limit,
    );
    cw.rollback(cw_checkpoint);
    let (first, between) = limit
      .chroma
      .map_or((ScaledDistortion::zero(), start), |c| (c.first, c.first_tell));
    let second = compute_chroma_distortion(fi, ts, bsize, tile_bo, 2);
    [
      compute_rd_cost(fi, between - start, first),
      compute_rd_cost(fi, wr.tell_frac() - between, second),
    ]
  };
  let factors = [first.alpha(0), first.alpha(1)];
  let [u, v] = cfl_search::cheapest(factors, bound, weigh, naming)?;
  Some(CFLParams::from_alpha(u, v))
}

/// RDO-based transform type decision
/// If `cw_checkpoint` is `None`, a checkpoint for cw's (`ContextWriter`) current
/// state is created and stored for later use.
///
/// # Panics
///
/// - If a writer checkpoint is never created before or within the function.
///   This should never happen and indicates a development error.
/// - If the best RD found is negative.
///   This should never happen and indicates a development error.
fn rdo_tx_type_decision<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, cw_checkpoint: &mut Option<ContextWriterCheckpoint>,
  mode: PredictionMode, angle_delta: i8, bsize: BlockSize,
  tile_bo: TileBlockOffset, tx_size: TxSize, tx_set: TxSet,
  tx_types: &[TxType], cur_best_rd: f64,
  mut keep: Option<(&mut BlockTrials<T>, PlaneKey)>,
) -> (TxType, f64, PlaneCost) {
  let mut best_type = TxType::DCT_DCT;
  let mut best_cost = PlaneCost::default();
  let mut best_rd = f64::MAX;

  let PlaneConfig { xdec, ydec, .. } = ts.input.planes[1].cfg;
  let is_chroma_block =
    has_chroma(tile_bo, bsize, xdec, ydec, fi.sequence.chroma_sampling);

  if cw_checkpoint.is_none() {
    // Only run the first call
    // Prevents creating multiple checkpoints for own version of cw
    *cw_checkpoint =
      Some(cw.checkpoint(&tile_bo, fi.sequence.chroma_sampling));
  }

  let rdo_type = if fi.use_tx_domain_distortion {
    RDOType::TxDistRealRate
  } else {
    RDOType::PixelDistRealRate
  };
  let need_recon_pixel = tx_size.block_size() != bsize;

  let mut prune =
    fi.config.speed_settings.transform.prune_tx_search.then(SatdPrune::new);

  let reduced = fi.config.speed_settings.transform.reduced_intra_types;
  let searched = if reduced && tx_types.len() > 1 {
    SearchedTypes::reduced(tx_set, mode, cw.bc.filter_intra)
  } else {
    SearchedTypes::ALL
  };

  let mut first = FirstResidual::new();

  let mut first_iteration = true;
  for &tx_type in tx_types {
    // Skip unsupported transform types
    if av1_tx_used[tx_set as usize][tx_type as usize] == 0
      || !searched.contains(tx_type)
    {
      continue;
    }

    let mut wr = WriterCounter::new();
    let tell = wr.tell_frac();
    // A type that cannot beat an earlier size is of no use either.
    let limit =
      rate_limit(fi, best_rd.min(cur_best_rd), ScaledDistortion::zero());
    let mut limit = TrialLimit::rate(limit.saturating_add(tell));
    limit.prune = prune.take();
    if let Some((trials, _)) = &mut keep {
      limit.record = Some(trials.luma.trial.begin());
      limit.edges = Some(&mut trials.edges);
    }
    limit.first = (tx_types.len() > 1).then_some(&mut first);
    if let Some(prune) = &mut limit.prune {
      prune.next_type();
    }
    let (has_coeff, tx_dist) = write_luma_tx_blocks(
      fi,
      ts,
      cw,
      &mut wr,
      mode,
      angle_delta,
      tile_bo,
      bsize,
      tx_size,
      TxTypes::uniform(tx_type),
      false,
      rdo_type,
      need_recon_pixel,
      &mut limit,
    );
    prune = limit.prune.take();
    if limit.exceeded {
      cw.rollback(cw_checkpoint.as_ref().unwrap());
      if first_iteration {
        break;
      }
      continue;
    }

    let rate = wr.tell_frac() - tell;
    let distortion = if fi.use_tx_domain_distortion {
      compute_tx_distortion(
        fi,
        ts,
        bsize,
        is_chroma_block,
        tile_bo,
        tx_dist,
        false,
        true,
      )
    } else {
      compute_luma_distortion(fi, ts, bsize, tile_bo)
    };
    cw.rollback(cw_checkpoint.as_ref().unwrap());

    let rd = compute_rd_cost(fi, rate, distortion);

    if first_iteration {
      // We use an optimization to early exit after testing the first
      // transform type if the cost is higher than the existing best.
      // The idea is that if this transform size is not better than he
      // previous size, it is not worth testing remaining modes for this size.
      if rd > cur_best_rd {
        break;
      }
      first_iteration = false;
    }

    if rd < best_rd {
      if let Some((trials, key)) = keep.as_mut().filter(|_| rd < cur_best_rd) {
        trials.luma.accept(*key, &ts.rec, 0..1, tile_bo, bsize);
      }
      best_rd = rd;
      best_type = tx_type;
      best_cost = PlaneCost { rate, distortion, has_coeff };
    }
  }

  assert!(best_rd >= 0_f64);

  (best_type, best_rd, best_cost)
}

/// As `rdo_tx_type_decision`, with a type for each transform block of a block
/// that has several.
fn decide_types_of_tx_blocks<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, checkpoint: &ContextWriterCheckpoint,
  mode: PredictionMode, angle_delta: i8, bsize: BlockSize,
  tile_bo: TileBlockOffset, tx_size: TxSize, bound: f64,
  mut keep: Option<(&mut BlockTrials<T>, PlaneKey)>,
) -> (TxTypes, f64, PlaneCost) {
  let record = keep.as_mut().map(|(trials, _)| trials.luma.trial.begin());
  let found = transform_types::search(
    fi,
    ts,
    cw,
    mode,
    angle_delta,
    bsize,
    tile_bo,
    tx_size,
    bound,
    record,
  );
  cw.rollback(checkpoint);
  let Some((tx_types, rate, has_coeff)) = found else {
    let none = TxTypes::uniform(TxType::DCT_DCT);
    return (none, f64::MAX, PlaneCost::default());
  };
  let distortion = compute_luma_distortion(fi, ts, bsize, tile_bo);
  let rd = compute_rd_cost(fi, rate, distortion);
  if let Some((trials, key)) = keep.filter(|_| rd < bound) {
    trials.luma.accept(key, &ts.rec, 0..1, tile_bo, bsize);
  }
  (tx_types, rd, PlaneCost { rate, distortion, has_coeff })
}

pub fn get_sub_partitions(
  four_partitions: &[TileBlockOffset; 4], partition: PartitionType,
) -> ArrayVec<TileBlockOffset, 4> {
  let mut partition_offsets = ArrayVec::<TileBlockOffset, 4>::new();

  partition_offsets.push(four_partitions[0]);

  if partition == PARTITION_NONE {
    return partition_offsets;
  }
  if partition == PARTITION_VERT || partition == PARTITION_SPLIT {
    partition_offsets.push(four_partitions[1]);
  };
  if partition == PARTITION_HORZ || partition == PARTITION_SPLIT {
    partition_offsets.push(four_partitions[2]);
  };
  if partition == PARTITION_SPLIT {
    partition_offsets.push(four_partitions[3]);
  };

  partition_offsets
}

#[test]
fn estimate_rate_test() {
  assert_eq!(estimate_rate(0, TxSize::TX_4X4, 0), RDO_RATE_TABLE[0][0][0]);
}
