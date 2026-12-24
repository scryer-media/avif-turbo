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

use crate::activity::ActivityScale;
use crate::api::*;
use crate::cdef::*;
use crate::context::*;
use crate::cpu_features::CpuFeatureLevel;
use crate::dist::*;
use crate::ec::{Writer, WriterCounter, OD_BITRES};
use crate::encode_block_pre_cdef;
use crate::encode_block_with_modes;
use crate::encoder::{
  palette_samples, write_block_modes, write_chroma_tx_blocks,
  write_luma_tx_blocks, CDEFSearchMethod, FirstResidual, FrameInvariants,
  TrialLimit, IMPORTANCE_BLOCK_SIZE,
};
use crate::frame::*;
use crate::kept::{BlockTrials, PlaneKey};
use crate::lrf::*;
use crate::palette::{self, PaletteInfo};
use crate::partition::PartitionType::*;
use crate::partition::*;
use crate::predict::{
  luma_ac, AngleDelta, CflFit, IntraEdgeFilterParameters, IntraParam,
  PredictionMode, RAV1E_INTRA_MODES,
};
use crate::rdo_tables::*;
use crate::tiling::*;
use crate::transform::{TxSet, TxSize, TxType, RAV1E_TX_TYPES};
use crate::tx_prune::{low_contrast, SatdPrune};
use crate::util::{init_slice_repeat_mut, Aligned, Pixel};
use crate::write_tx_blocks;
use crate::Tune;

#[derive(Copy, Clone, PartialEq, Eq)]
pub enum RDOType {
  PixelDistRealRate,
  TxDistRealRate,
  TxDistEstRate,
  /// Only the pixels are wanted: nothing is weighed or written.
  ReconOnly,
}

impl RDOType {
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
}

#[derive(Clone, Debug)]
pub struct PartitionParameters {
  pub rd_cost: f64,
  pub bo: TileBlockOffset,
  pub bsize: BlockSize,
  pub pred_mode_luma: PredictionMode,
  pub palette: PaletteInfo,
  pub pred_mode_chroma: PredictionMode,
  pub pred_cfl_params: CFLParams,
  pub angle_delta: AngleDelta,
  pub skip: bool,
  pub has_coeff: bool,
  pub tx_size: TxSize,
  pub tx_type: TxType,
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
      pred_mode_chroma: PredictionMode::default(),
      pred_cfl_params: CFLParams::default(),
      angle_delta: AngleDelta::default(),
      skip: false,
      has_coeff: true,
      tx_size: TxSize::TX_4X4,
      tx_type: TxType::DCT_DCT,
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

  let distortion = match fi.config.tune {
    Tune::Psychovisual => cdef_dist_wxh(
      &input_region,
      &rec_region,
      visible_w,
      visible_h,
      fi.sequence.bit_depth,
      |_, bsize| distortion_scale(fi, bsize),
      fi.cpu_feature_level,
    ),
    Tune::Psnr => sse_wxh(
      &input_region,
      &rec_region,
      visible_w,
      visible_h,
      |_, bsize| distortion_scale(fi, bsize),
      fi.sequence.bit_depth,
      fi.cpu_feature_level,
    ),
  };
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

  sse_wxh(
    &ts.input_tile.planes[p].subregion(area),
    &ts.rec.planes[p].subregion(area),
    chroma_w,
    chroma_h,
    |_, bsize| distortion_scale(fi, bsize),
    fi.sequence.bit_depth,
    fi.cpu_feature_level,
  ) * fi.dist_scale[p]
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

  let mut distortion = if skip {
    sse_wxh(
      &input_region,
      &rec_region,
      visible_w,
      visible_h,
      |_, bsize| distortion_scale(fi, bsize),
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
        |_, bsize| distortion_scale(fi, bsize),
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

/// Mean product of the distortion scale and the activity scales over a block.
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
  DistortionScale(((sum + (den >> 1)) / den) as u32)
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
    use crate::util::{bexp64, blog32_q11};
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
    use crate::util::blog32_q11;
    (blog32_q11(self.0) - ((Self::SHIFT as i32) << 11)) as i16
  }

  /// Binary logarithm in Q57
  #[inline]
  pub const fn blog64(self) -> i64 {
    use crate::util::{blog64, q57};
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
fn rate_limit<T: Pixel>(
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
  /// The distortion of the first chroma plane, once it is coded.
  first: ScaledDistortion,
}

impl ChromaBound {
  /// Takes the distortion of the first plane, and says whether the block
  /// costs too much already. `tell` is what the writer tells now.
  pub(crate) fn exceeded<T: Pixel>(
    &mut self, fi: &FrameInvariants<T>, tell: u32, first: ScaledDistortion,
  ) -> bool {
    self.first = first;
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
) -> (TxSize, TxType) {
  let decision = decide_transform(
    fi,
    ts,
    cw,
    bsize,
    tile_bo,
    luma_mode,
    skip,
    f64::MAX,
    None,
  )
  .expect("some transform costs less than the maximum");
  (decision.tx_size, decision.tx_type)
}

#[derive(Copy, Clone)]
struct TxDecision {
  tx_size: TxSize,
  tx_type: TxType,
  /// Of the luma of the block without an angle delta, if a search ran.
  cost: Option<PlaneCost>,
}

/// `bound` is what the whole block costs in the best way found so far. A
/// pruned search is over when no transform codes the luma for less, and
/// returns `None`. The luma of the decision is the last that `keep` accepts.
// libaom: av1_pick_uniform_tx_size_type_yrd, ref_best_rd
fn decide_transform<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, tile_bo: TileBlockOffset,
  luma_mode: PredictionMode, skip: bool, bound: f64,
  mut keep: Option<(&mut BlockTrials<T>, PlaneKey)>,
) -> Option<TxDecision> {
  let mut tx_size = max_txsize_rect_lookup[bsize as usize];

  let mut best_tx_type = TxType::DCT_DCT;
  let mut best_tx_size = tx_size;
  let mut best_cost = None;

  let do_rdo_tx_size =
    fi.tx_mode_select && fi.config.speed_settings.transform.rdo_tx_decision;
  let rdo_tx_depth = if do_rdo_tx_size { 2 } else { 0 };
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
    let (tx_type, rd_cost, cost) = rdo_tx_type_decision(
      fi,
      ts,
      cw,
      &mut cw_checkpoint,
      luma_mode,
      bsize,
      tile_bo,
      tx_size,
      tx_set,
      tx_types,
      best_rd,
      keep.as_mut().map(|(trials, key)| (&mut **trials, *key)),
    );

    if rd_cost < best_rd {
      best_tx_size = tx_size;
      best_tx_type = tx_type;
      best_cost = Some(cost);
      best_rd = rd_cost;
    }

    debug_assert!(tx_size.width_log2() <= bsize.width_log2());
    debug_assert!(tx_size.height_log2() <= bsize.height_log2());
    debug_assert!(
      tx_size.sqr() <= TxSize::TX_32X32 || tx_type == TxType::DCT_DCT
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
    tx_type: best_tx_type,
    cost: best_cost,
  })
}

/// What is already known of one block, whichever mode is tried on it next.
///
/// Nothing is kept of a block with a palette.
struct BlockMemo<T: Pixel> {
  /// Transform decisions by luma mode and segment. The transform search
  /// predicts without an angle delta, so its answer is the same for every
  /// delta of a mode.
  transforms: ArrayVec<(PredictionMode, u8, TxDecision), 16>,
  /// Luma costs by mode, angle delta and segment, and with them the
  /// transform. Only filled when the cost of a plane does not depend on what
  /// is coded before it.
  luma: ArrayVec<(PlaneKey, PlaneCost), 32>,
  /// The same for chroma.
  chroma: ArrayVec<(PlaneKey, PlaneCost), 32>,
  /// The levels and the reconstruction of what may win. Not used where the
  /// trials do not reconstruct as the coding of a block does.
  trials: Box<BlockTrials<T>>,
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
  tx_type: TxType,
  sidx: u8,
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
  let &BlockTrial { skip, cfl, tx_size, tx_type, sidx, .. } = trial;
  let PlaneConfig { xdec, ydec, .. } = ts.input.planes[1].cfg;
  let is_chroma_block =
    has_chroma(tile_bo, bsize, xdec, ydec, fi.sequence.chroma_sampling);

  // Rates from the cost tables add up in any order, and distortions always
  // do, so what was weighed for one mode holds for the next.
  let keep = rdo_type == RDOType::PixelDistRealRate
    && !skip
    && cw.bc.palette(tile_bo).size == [0; 2];
  let reuse = keep && fi.config.speed_settings.transform.coeff_rate_tables;
  let luma_key = (luma_mode, angle_delta.y, sidx);
  let chroma_key = (chroma_mode, angle_delta.uv, sidx);

  let known_chroma = if !is_chroma_block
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
  let tell = wr.tell_frac();
  if with_partition && bsize >= BlockSize::BLOCK_8X8 && bsize.is_sqr() {
    cw.write_partition(wr, tile_bo, PartitionType::PARTITION_NONE, bsize);
  }
  encode_block_pre_cdef(&fi.sequence, ts, cw, wr, bsize, tile_bo, skip);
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
      tx_type,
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
      tx_type,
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
      bound: if reuse && chroma_mode == PredictionMode::DC_PRED {
        f64::INFINITY
      } else {
        best_rd
      },
      tell,
      luma: distortion,
      first: ScaledDistortion::zero(),
    });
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
    if reuse && !chroma_mode.is_cfl() {
      let _ = memo.chroma.try_push((chroma_key, chroma));
    }
    distortion += chroma.distortion;
    chroma
  };

  let rd = compute_rd_cost(fi, wr.tell_frac() - tell, distortion);
  if keep && rd < best_rd {
    if known_luma.is_none() {
      memo.trials.luma.accept(luma_key, &ts.rec, 0..1, tile_bo, bsize);
    }
    if known_chroma.is_none() {
      memo.trials.chroma.accept(chroma_key, &ts.rec, 1..3, tile_bo, bsize);
    }
  }
  Some((rd, luma.has_coeff | chroma.has_coeff))
}

#[inline]
fn luma_chroma_mode_rdo<T: Pixel>(
  luma_mode: PredictionMode, palette: &PaletteInfo, fi: &FrameInvariants<T>,
  bsize: BlockSize, tile_bo: TileBlockOffset, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, rdo_type: RDOType,
  cw_checkpoint: &ContextWriterCheckpoint, best: &mut PartitionParameters,
  mode_set_chroma: &[PredictionMode], angle_delta: AngleDelta,
  memo: &mut BlockMemo<T>,
) {
  // Find the best chroma prediction mode for the current luma prediction mode
  use crate::segmentation::select_segment;

  // Intra modes are never tried as skip blocks.
  let skip = false;
  let keep = rdo_type == RDOType::PixelDistRealRate && palette.size == [0; 2];

  cw.bc.set_palette(tile_bo, bsize, palette);

  for sidx in select_segment(fi, ts, tile_bo, bsize, skip) {
    cw.bc.blocks.set_segmentation_idx(tile_bo, bsize, sidx);

    let known = memo
      .transforms
      .iter()
      .find(|d| palette.size[0] == 0 && d.0 == luma_mode && d.1 == sidx);
    let TxDecision { tx_size, tx_type, .. } = if let Some(d) = known {
      d.2
    } else {
      let Some(decision) = decide_transform(
        fi,
        ts,
        cw,
        bsize,
        tile_bo,
        luma_mode,
        skip,
        best.rd_cost,
        keep.then(|| (&mut *memo.trials, (luma_mode, 0, sidx))),
      ) else {
        continue;
      };
      if palette.size[0] == 0 {
        // What does not fit is only worked out again.
        let _ = memo.transforms.try_push((luma_mode, sidx, decision));
        if let Some(cost) = decision.cost {
          let _ = memo.luma.try_push(((luma_mode, 0, sidx), cost));
        }
      }
      decision
    };
    for &chroma_mode in mode_set_chroma.iter() {
      // TODO(yushin): luma and chroma would have different decision based on chroma format
      let need_recon_pixel = tx_size.block_size() != bsize;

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
          tx_type,
          sidx,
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
          best.pred_mode_chroma = chroma_mode;
          best.angle_delta = angle_delta;
          best.skip = skip;
          best.has_coeff = has_coeff;
          best.tx_size = tx_size;
          best.tx_type = tx_type;
          best.sidx = sidx;
          let trials = &mut *memo.trials;
          let luma_key = (luma_mode, angle_delta.y, sidx);
          let chroma_key = (chroma_mode, angle_delta.uv, sidx);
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
  let quick = crate::quick::applies(fi, bsize);
  if quick && !search_palette {
    return crate::quick::decide(fi, ts, cw, bsize, tile_bo, budget);
  }

  let mut memo = BlockMemo {
    transforms: ArrayVec::new(),
    luma: ArrayVec::new(),
    chroma: ArrayVec::new(),
    trials: ts.kept.trials(tile_bo, bsize),
  };
  let mut best = if quick {
    crate::quick::decide(fi, ts, cw, bsize, tile_bo, budget)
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

  if best.rd_cost >= budget {
    ts.kept.hand_back(memo.trials);
    return best;
  }

  cw.bc.set_palette(tile_bo, bsize, &best.palette);
  let whole = quick && best.palette.size == [0; 2];
  if is_chroma_block && bsize.cfl_allowed() && !whole {
    cw.bc.blocks.set_segmentation_idx(tile_bo, bsize, best.sidx);

    let chroma_mode = PredictionMode::UV_CFL_PRED;
    let cw_checkpoint = cw.checkpoint(&tile_bo, fi.sequence.chroma_sampling);
    let angle_delta = AngleDelta { y: best.angle_delta.y, uv: 0 };

    // Chroma is predicted from the luma that was chosen.
    let keep =
      rdo_type == RDOType::PixelDistRealRate && best.palette.size == [0; 2];
    let luma_key = (best.pred_mode_luma, angle_delta.y, best.sidx);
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
        best.tx_type,
        false,
        RDOType::ReconOnly,
        true,
        &mut limit,
      );
      if keep {
        let luma = &mut memo.trials.luma;
        luma.accept(luma_key, &ts.rec, 0..1, tile_bo, bsize);
        luma.choose(Some(luma_key));
      }
    }
    if fi.sequence.chroma_sampling != ChromaSampling::Cs400 {
      let edges = &mut memo.trials.edges;
      let cfl = rdo_cfl_alpha(ts, tile_bo, bsize, best.tx_size, fi, edges);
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
            tx_type: best.tx_type,
            sidx: best.sidx,
          },
          false,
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
            let chroma_key = keep.then_some((chroma_mode, 0, best.sidx));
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
  if best.palette.size != [0; 2] {
    if let Some(quick) = &mut ts.quick {
      quick.forget(bsize);
    }
  }

  cw.bc.blocks.set_mode(tile_bo, bsize, best.pred_mode_luma);

  assert!(best.rd_cost >= 0_f64);

  if rdo_type == RDOType::PixelDistRealRate && best.palette.size == [0; 2] {
    let of = (tile_bo, bsize, best.tx_size, best.tx_type);
    ts.kept.keep(of, &memo.trials);
  }
  ts.kept.hand_back(memo.trials);

  PartitionParameters {
    bo: tile_bo,
    bsize,
    pred_mode_luma: best.pred_mode_luma,
    palette: best.palette,
    pred_mode_chroma: best.pred_mode_chroma,
    pred_cfl_params: best.pred_cfl_params,
    angle_delta: best.angle_delta,
    rd_cost: best.rd_cost,
    skip: best.skip,
    has_coeff: best.has_coeff,
    tx_size: best.tx_size,
    tx_type: best.tx_type,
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
        tx_type: best.tx_type,
        sidx: best.sidx,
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

fn intra_frame_rdo_mode_decision<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, tile_bo: TileBlockOffset,
  cw_checkpoint: &ContextWriterCheckpoint, rdo_type: RDOType,
  is_chroma_block: bool, budget: f64, memo: &mut BlockMemo<T>,
) -> PartitionParameters {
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

  // Find mode with lowest rate cost
  {
    use crate::ec::cdf_to_pdf;

    let probs_all = cdf_to_pdf(cw.get_cdf_intra_mode_kf(tile_bo));

    modes.try_extend_from_slice(intra_mode_set).unwrap();
    modes.sort_by_key(|&a| !probs_all[a as usize]);
  }

  // If tx partition (i.e. fi.tx_mode_select) is enabled, the below intra prediction screening
  // may be improved by emulating prediction for each tx block.
  {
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
        )
      };

      let above_block_info = ts.above_block_info(tile_bo, 0, 0);
      let left_block_info = ts.left_block_info(tile_bo, 0, 0);
      let ief_params =
        IntraEdgeFilterParameters::new(0, above_block_info, left_block_info);

      let mut satds_all = [0; INTRA_MODES];
      for &luma_mode in modes.iter().skip(num_modes_rdo / 2) {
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
          IntraParam::None,
          luma_mode.is_directional().then_some(ief_params),
          &edge_buf,
          fi.cpu_feature_level,
        );

        let plane_org = ts.input_tile.planes[0]
          .subregion(Area::BlockStartingAt { bo: tile_bo.0 });
        let plane_ref = rec_region.as_const();

        satds_all[luma_mode as usize] = get_satd(
          &plane_org,
          &plane_ref,
          tx_size.width(),
          tx_size.height(),
          fi.sequence.bit_depth,
          fi.cpu_feature_level,
        );
      }
      satds_all
    };

    modes[num_modes_rdo / 2..].sort_by_key(|&a| satds[a as usize]);
  }

  debug_assert!(num_modes_rdo >= 1);

  modes.iter().take(num_modes_rdo).for_each(|&luma_mode| {
    let mut mode_set_chroma = ArrayVec::<_, 2>::new();
    mode_set_chroma.push(luma_mode);
    if is_chroma_block && luma_mode != PredictionMode::DC_PRED {
      mode_set_chroma.push(PredictionMode::DC_PRED);
    }
    luma_chroma_mode_rdo(
      luma_mode,
      &PaletteInfo::default(),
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
    && bsize >= BlockSize::BLOCK_8X8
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

  best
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
  mode: PredictionMode, bsize: BlockSize, tile_bo: TileBlockOffset,
  tx_size: TxSize, tx_set: TxSet, tx_types: &[TxType], cur_best_rd: f64,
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

  let mut first = FirstResidual::new();

  let mut first_iteration = true;
  for &tx_type in tx_types {
    // Skip unsupported transform types
    if av1_tx_used[tx_set as usize][tx_type as usize] == 0 {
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
      0,
      tile_bo,
      bsize,
      tx_size,
      tx_type,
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

#[inline(always)]
fn rdo_partition_none<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, tile_bo: TileBlockOffset,
  best_rd: f64, child_modes: &mut ArrayVec<PartitionParameters, 4>,
) -> Option<f64> {
  debug_assert!(tile_bo.0.x < ts.mi_width && tile_bo.0.y < ts.mi_height);

  let budget = split_budget(fi, best_rd);
  let mode = rdo_mode_decision(fi, ts, cw, bsize, tile_bo, budget);
  let cost = mode.rd_cost;
  if cost >= budget {
    return None;
  }

  child_modes.push(mode);

  Some(cost)
}

/// What a block may cost when `remaining` is left of the best cost of what
/// contains it: all there is, unless the settings bound the search.
// libaom: rd_pick_partition, best_remain_rdcost
fn split_budget<T: Pixel>(fi: &FrameInvariants<T>, remaining: f64) -> f64 {
  if fi.config.speed_settings.partition.bound_split_search {
    remaining
  } else {
    f64::MAX
  }
}

// VERTICAL, HORIZONTAL or simple SPLIT
#[inline(always)]
fn rdo_partition_simple<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w_pre_cdef: &mut W, w_post_cdef: &mut W,
  bsize: BlockSize, tile_bo: TileBlockOffset, partition: PartitionType,
  best_rd: f64, child_modes: &mut ArrayVec<PartitionParameters, 4>,
) -> Option<f64> {
  debug_assert!(tile_bo.0.x < ts.mi_width && tile_bo.0.y < ts.mi_height);
  let subsize = bsize.subsize(partition).unwrap();

  let cost = if bsize >= BlockSize::BLOCK_8X8 {
    let w: &mut W = if cw.bc.cdef_coded { w_post_cdef } else { w_pre_cdef };
    let tell = w.tell_frac();
    cw.write_partition(w, tile_bo, partition, bsize);
    compute_rd_cost(fi, w.tell_frac() - tell, ScaledDistortion::zero())
  } else {
    0.0
  };

  let hbsw = subsize.width_mi(); // Half the block size width in blocks
  let hbsh = subsize.height_mi(); // Half the block size height in blocks
  let four_partitions = [
    tile_bo,
    TileBlockOffset(BlockOffset { x: tile_bo.0.x + hbsw, y: tile_bo.0.y }),
    TileBlockOffset(BlockOffset { x: tile_bo.0.x, y: tile_bo.0.y + hbsh }),
    TileBlockOffset(BlockOffset {
      x: tile_bo.0.x + hbsw,
      y: tile_bo.0.y + hbsh,
    }),
  ];

  let partitions = get_sub_partitions(&four_partitions, partition);
  let last = partitions.len() - 1;

  let mut rd_cost_sum = 0.0;

  for (i, offset) in partitions.into_iter().enumerate() {
    let hbs = subsize.width_mi() >> 1;
    let has_cols = offset.0.x + hbs < ts.mi_width;
    let has_rows = offset.0.y + hbs < ts.mi_height;

    if has_cols && has_rows {
      let budget = split_budget(fi, best_rd - cost - rd_cost_sum);
      let mode_decision =
        rdo_mode_decision(fi, ts, cw, subsize, offset, budget);

      rd_cost_sum += mode_decision.rd_cost;

      if mode_decision.rd_cost >= budget || rd_cost_sum > best_rd {
        return None;
      }
      if i == last {
        // Coding a part is for the parts after it, and rolled back then.
        child_modes.push(mode_decision);
        break;
      }
      if subsize >= BlockSize::BLOCK_8X8 && subsize.is_sqr() {
        let w: &mut W =
          if cw.bc.cdef_coded { w_post_cdef } else { w_pre_cdef };
        cw.write_partition(w, offset, PartitionType::PARTITION_NONE, subsize);
      }
      encode_block_with_modes(
        fi,
        ts,
        cw,
        w_pre_cdef,
        w_post_cdef,
        subsize,
        offset,
        &mode_decision,
      );
      child_modes.push(mode_decision);
    } else {
      //rd_cost_sum += f64::MAX;
      return None;
    }
  }

  Some(cost + rd_cost_sum)
}

/// RDO-based single level partitioning decision
///
/// # Panics
///
/// - If the best RD found is negative.
///   This should never happen, and indicates a development error.
pub fn rdo_partition_decision<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w_pre_cdef: &mut W, w_post_cdef: &mut W,
  bsize: BlockSize, tile_bo: TileBlockOffset,
  cached_block: &PartitionGroupParameters, partition_types: &[PartitionType],
) -> PartitionGroupParameters {
  let mut best_partition = cached_block.part_type;
  let mut best_rd = cached_block.rd_cost;
  let mut best_pred_modes = cached_block.part_modes.clone();

  let cw_checkpoint = cw.checkpoint(&tile_bo, fi.sequence.chroma_sampling);
  let w_pre_checkpoint = w_pre_cdef.checkpoint();
  let w_post_checkpoint = w_post_cdef.checkpoint();

  for &partition in partition_types {
    // Do not re-encode results we already have
    if partition == cached_block.part_type {
      continue;
    }

    let mut child_modes = ArrayVec::<_, 4>::new();

    let cost = match partition {
      PARTITION_NONE if bsize <= BlockSize::BLOCK_64X64 => rdo_partition_none(
        fi,
        ts,
        cw,
        bsize,
        tile_bo,
        best_rd,
        &mut child_modes,
      ),
      PARTITION_SPLIT | PARTITION_HORZ | PARTITION_VERT => {
        rdo_partition_simple(
          fi,
          ts,
          cw,
          w_pre_cdef,
          w_post_cdef,
          bsize,
          tile_bo,
          partition,
          best_rd,
          &mut child_modes,
        )
      }
      _ => {
        unreachable!();
      }
    };

    if let Some(rd) = cost {
      if rd < best_rd {
        best_rd = rd;
        best_partition = partition;
        best_pred_modes.clone_from(&child_modes);
      }
    }
    cw.rollback(&cw_checkpoint);
    w_pre_cdef.rollback(&w_pre_checkpoint);
    w_post_cdef.rollback(&w_post_checkpoint);
  }

  assert!(best_rd >= 0_f64);

  PartitionGroupParameters {
    rd_cost: best_rd,
    part_type: best_partition,
    part_modes: best_pred_modes,
  }
}

fn rdo_loop_plane_error<T: Pixel>(
  offset_sbo: TileSuperBlockOffset, sb_w: usize, sb_h: usize,
  fi: &FrameInvariants<T>, blocks: &TileBlocks<'_>, test: &Frame<T>,
  src: &Tile<'_, T>, pli: usize,
) -> ScaledDistortion {
  ScaledDistortion(frame_loop_plane_error(
    offset_sbo, sb_w, sb_h, fi, blocks, test, src, pli,
  ))
}

pub(crate) fn frame_loop_plane_error<T: Pixel>(
  offset_sbo: TileSuperBlockOffset, sb_w: usize, sb_h: usize,
  fi: &FrameInvariants<T>, blocks: &TileBlocks<'_>, test: &Frame<T>,
  src: &Tile<'_, T>, pli: usize,
) -> u64 {
  let src_plane = &src.planes[pli];
  let test_plane = &test.planes[pli];
  let PlaneConfig { xdec, ydec, .. } = *src_plane.plane_cfg;
  debug_assert_eq!(xdec, test_plane.cfg.xdec);
  debug_assert_eq!(ydec, test_plane.cfg.ydec);

  // Each direction block is 8x8 in y, potentially smaller if subsampled in chroma
  // accumulating in-frame and unpadded
  let start = offset_sbo.block_offset(0, 0).0;
  let cols = blocks.cols().min(start.x + (sb_w << SUPERBLOCK_TO_BLOCK_SHIFT));
  let rows = blocks.rows().min(start.y + (sb_h << SUPERBLOCK_TO_BLOCK_SHIFT));
  let (w, h) = (8 >> xdec, 8 >> ydec);
  let bias = distortion_scale(fi, BlockSize::BLOCK_8X8);
  // One scale for each 4x4 of a block.
  let scale = Aligned::new([bias.0; 4]);

  let mut err = Distortion::zero();
  for y in (start.y..rows).step_by(2) {
    for x in (start.x..cols).step_by(2) {
      let area = Area::BlockStartingAt { bo: BlockOffset { x, y } };
      let src_region = src_plane.subregion(area);
      let test_region = test_plane.region(area);

      err += if pli == 0 {
        // For loop filters, We intentionally use cdef_dist even with
        // `--tune Psnr`. Using SSE instead gives no PSNR gain but has a
        // significant negative impact on other metrics and visual quality.
        RawDistortion(cdef_dist_kernel(
          &src_region,
          &test_region,
          w,
          h,
          fi.sequence.bit_depth,
          fi.cpu_feature_level,
        ) as u64)
          * bias
      } else {
        Distortion(get_weighted_sse(
          &src_region,
          &test_region,
          &scale.data,
          w / 4,
          w,
          h,
          fi.sequence.bit_depth,
          fi.cpu_feature_level,
        ))
      };
    }
  }
  (err * fi.dist_scale[pli]).0
}

/// Passed in a superblock offset representing the upper left corner of
/// the LRU area we're optimizing.  This area covers the largest LRU in
/// any of the present planes, but may consist of a number of
/// superblocks and full, smaller LRUs in the other planes
///
/// # Panics
///
/// - If both CDEF and LRF are disabled.
pub fn rdo_loop_decision<T: Pixel, W: Writer>(
  base_sbo: TileSuperBlockOffset, fi: &FrameInvariants<T>,
  ts: &mut TileStateMut<'_, T>, cw: &mut ContextWriter, w: &mut W,
) {
  let planes = if fi.sequence.chroma_sampling == ChromaSampling::Cs400 {
    1
  } else {
    MAX_PLANES
  };
  assert!(fi.sequence.enable_cdef || fi.sequence.enable_restoration);
  // Determine area of optimization: Which plane has the largest LRUs?
  // How many LRUs for each?
  let mut sb_w = 1; // how many superblocks wide the largest LRU
                    // is/how many SBs we're processing (same thing)
  let mut sb_h = 1; // how many superblocks wide the largest LRU
                    // is/how many SBs we're processing (same thing)
  let mut lru_w = [0; MAX_PLANES]; // how many LRUs we're processing
  let mut lru_h = [0; MAX_PLANES]; // how many LRUs we're processing
  for pli in 0..planes {
    let sb_h_shift = ts.restoration.planes[pli].rp_cfg.sb_h_shift;
    let sb_v_shift = ts.restoration.planes[pli].rp_cfg.sb_v_shift;
    if sb_w < (1 << sb_h_shift) {
      sb_w = 1 << sb_h_shift;
    }
    if sb_h < (1 << sb_v_shift) {
      sb_h = 1 << sb_v_shift;
    }
  }
  for pli in 0..planes {
    let sb_h_shift = ts.restoration.planes[pli].rp_cfg.sb_h_shift;
    let sb_v_shift = ts.restoration.planes[pli].rp_cfg.sb_v_shift;
    lru_w[pli] = sb_w / (1 << sb_h_shift);
    lru_h[pli] = sb_h / (1 << sb_v_shift);
  }

  // The superblock width/height determinations may be calling for us
  // to compute over superblocks that do not actually exist in the
  // frame (off the right or lower edge).  Trim sb width/height down
  // to actual superblocks.  Note that these last superblocks on the
  // right/bottom may themselves still span the edge of the frame, but
  // they do hold at least some visible pixels.
  sb_w = sb_w.min(ts.sb_width - base_sbo.0.x);
  sb_h = sb_h.min(ts.sb_height - base_sbo.0.y);

  // We have need to know the Y visible pixel limits as well (the
  // sb_w/sb_h figures above can be used to determine how many
  // allocated pixels, possibly beyond the visible frame, exist).
  let crop_w =
    fi.width - ((ts.sbo.0.x + base_sbo.0.x) << SUPERBLOCK_TO_PLANE_SHIFT);
  let crop_h =
    fi.height - ((ts.sbo.0.y + base_sbo.0.y) << SUPERBLOCK_TO_PLANE_SHIFT);
  let pixel_w = crop_w.min(sb_w << SUPERBLOCK_TO_PLANE_SHIFT);
  let pixel_h = crop_h.min(sb_h << SUPERBLOCK_TO_PLANE_SHIFT);

  // Based on `RestorationState::new`
  const MAX_SB_SHIFT: usize = 4;
  const MAX_SB_SIZE: usize = 1 << MAX_SB_SHIFT;
  const MAX_LRU_SIZE: usize = MAX_SB_SIZE;

  // sub-setted region of the TileBlocks for our working frame area.
  // Note that the size of this subset is what signals CDEF as to the
  // actual coded size.
  let mut tileblocks_subset = cw.bc.blocks.subregion_mut(
    base_sbo.block_offset(0, 0).0.x,
    base_sbo.block_offset(0, 0).0.y,
    sb_w << SUPERBLOCK_TO_BLOCK_SHIFT,
    sb_h << SUPERBLOCK_TO_BLOCK_SHIFT,
  );

  // cdef doesn't run on superblocks that are completely skipped.
  // Determine which super blocks are marked as skipped so we can avoid running
  // them. If all blocks are skipped, we can avoid some of the overhead related
  // to setting up for cdef.
  let mut cdef_skip = [true; MAX_SB_SIZE * MAX_SB_SIZE];
  let mut cdef_skip_all = true;
  if fi.sequence.enable_cdef
    && fi.cdef_search_method != CDEFSearchMethod::FullSearch
  {
    for sby in 0..sb_h {
      for sbx in 0..sb_w {
        let blocks = tileblocks_subset.subregion(16 * sbx, 16 * sby, 16, 16);
        let mut skip = true;
        for y in 0..blocks.rows() {
          for block in blocks[y].iter() {
            skip &= block.skip;
          }
        }
        cdef_skip[sby * MAX_SB_SIZE + sbx] = skip;
        cdef_skip_all &= skip;
      }
    }
  }

  // Unlike cdef, loop restoration will run regardless of whether blocks are
  // skipped or not. At the same time, the most significant improvement will
  // generally be from un-skipped blocks, so lru is only performed if there are
  // un-skipped blocks.
  // This should be the same as `cdef_skip_all`, except when cdef is disabled.
  let mut lru_skip_all = true;
  let mut lru_skip = [[true; MAX_PLANES]; MAX_LRU_SIZE * MAX_LRU_SIZE];
  if fi.sequence.enable_restoration {
    if fi.config.speed_settings.lru_on_skip {
      lru_skip_all = false;
      lru_skip = [[false; MAX_PLANES]; MAX_LRU_SIZE * MAX_LRU_SIZE];
    } else {
      for pli in 0..planes {
        // width, in sb, of an LRU in this plane
        let lru_sb_w = 1 << ts.restoration.planes[pli].rp_cfg.sb_h_shift;
        // height, in sb, of an LRU in this plane
        let lru_sb_h = 1 << ts.restoration.planes[pli].rp_cfg.sb_v_shift;
        for lru_y in 0..lru_h[pli] {
          // number of LRUs vertically
          for lru_x in 0..lru_w[pli] {
            // number of LRUs horizontally

            let loop_sbo = TileSuperBlockOffset(SuperBlockOffset {
              x: lru_x * lru_sb_w,
              y: lru_y * lru_sb_h,
            });

            if !ts.restoration.has_restoration_unit(
              base_sbo + loop_sbo,
              pli,
              false,
            ) {
              continue;
            }

            let start = loop_sbo.block_offset(0, 0).0;
            let size = TileSuperBlockOffset(SuperBlockOffset {
              x: lru_sb_w,
              y: lru_sb_h,
            })
            .block_offset(0, 0)
            .0;

            let blocks =
              tileblocks_subset.subregion(start.x, start.y, size.x, size.y);
            let mut skip = true;
            for y in 0..blocks.rows() {
              for block in blocks[y].iter() {
                skip &= block.skip;
              }
            }
            lru_skip[lru_y * MAX_LRU_SIZE + lru_x][pli] = skip;
            lru_skip_all &= skip;
          }
        }
      }
    }
  }

  // Each superblock has one CDEF index here: the strengths follow from the
  // quantizer, or a search over the whole frame picks them later.
  for sby in 0..sb_h {
    for sbx in 0..sb_w {
      if !cdef_skip[sby * MAX_SB_SIZE + sbx] {
        let loop_sbo =
          TileSuperBlockOffset(SuperBlockOffset { x: sbx, y: sby });
        tileblocks_subset.set_cdef(loop_sbo, 0);
      }
    }
  }

  // The filters run here only for the restoration search to read.
  if lru_skip_all {
    return;
  }

  // Loop filter RDO is an iterative process and we need temporary
  // scratch data to hold the results of deblocking, cdef, and the
  // loop reconstruction filter so that each can be partially updated
  // without recomputing the entire stack.  Construct
  // largest-LRU-sized frames for each, accounting for padding
  // required by deblocking, cdef and [optionally] LR.
  let rec_subset = ts
    .rec
    .subregion(Area::BlockRect {
      bo: base_sbo.block_offset(0, 0).0,
      width: (pixel_w + 7) >> 3 << 3,
      height: (pixel_h + 7) >> 3 << 3,
    })
    .scratch_copy();

  // const, no need to copy, just need the subregion (but do zero the
  // origin to match the other copies/new backing frames).
  let src_subset = ts
    .input_tile
    .subregion(Area::BlockRect {
      bo: base_sbo.block_offset(0, 0).0,
      width: (pixel_w + 7) >> 3 << 3,
      height: (pixel_h + 7) >> 3 << 3,
    })
    .home();

  let mut cdef_work =
    if !cdef_skip_all { Some(rec_subset.clone()) } else { None };
  let mut lrf_work = Frame {
    planes: {
      let new_plane = |pli: usize| {
        let PlaneConfig { xdec, ydec, width, height, .. } =
          rec_subset.planes[pli].cfg;
        Plane::new(width, height, xdec, ydec, 0, 0)
      };
      [new_plane(0), new_plane(1), new_plane(2)]
    },
  };

  // Precompute directional analysis for CDEF
  let cdef_dirs = cdef_work.is_some().then(|| {
    cdef_analyze_superblock_range(
      fi,
      &rec_subset,
      &tileblocks_subset.as_const(),
      sb_w,
      sb_h,
    )
  });

  // CDEF comes first, and the restoration filters are searched once, on its
  // output.
  if let (Some(cdef_dirs), Some(cdef_ref)) = (&cdef_dirs, &mut cdef_work) {
    for sby in 0..sb_h {
      for sbx in 0..sb_w {
        if cdef_skip[sby * MAX_SB_SIZE + sbx] {
          continue;
        }
        let loop_sbo =
          TileSuperBlockOffset(SuperBlockOffset { x: sbx, y: sby });
        cdef_filter_superblock(
          fi,
          &rec_subset,
          &mut cdef_ref.as_tile_mut(),
          &tileblocks_subset.as_const(),
          loop_sbo,
          0,
          &cdef_dirs[sby * sb_w + sbx],
        );
      }
    }
  }

  // search for improved restoration filter parameters
  let lrf_ref = &mut lrf_work;
  // When CDEF is enabled, we pull from the CDEF output; when it is not, from
  // the [optionally deblocked] reconstruction.
  let lrf_input = cdef_work.as_ref().unwrap_or(&rec_subset);
  for pli in 0..planes {
    // Nominal size of LRU in pixels before clipping to visible frame
    let unit_size = ts.restoration.planes[pli].rp_cfg.unit_size;
    // width, in sb, of an LRU in this plane
    let lru_sb_w = 1 << ts.restoration.planes[pli].rp_cfg.sb_h_shift;
    // height, in sb, of an LRU in this plane
    let lru_sb_h = 1 << ts.restoration.planes[pli].rp_cfg.sb_v_shift;
    let PlaneConfig { xdec, ydec, .. } = lrf_ref.planes[pli].cfg;
    for lru_y in 0..lru_h[pli] {
      // number of LRUs vertically
      for lru_x in 0..lru_w[pli] {
        // number of LRUs horizontally

        // determine whether this lru should be skipped
        if lru_skip[lru_y * MAX_LRU_SIZE + lru_x][pli] {
          continue;
        }

        let loop_sbo = TileSuperBlockOffset(SuperBlockOffset {
          x: lru_x * lru_sb_w,
          y: lru_y * lru_sb_h,
        });
        if ts.restoration.has_restoration_unit(base_sbo + loop_sbo, pli, false)
        {
          let src_plane = &src_subset.planes[pli]; // uncompressed input for reference
          let lrf_in_plane = &lrf_input.planes[pli];
          let lrf_po = loop_sbo.plane_offset(src_plane.plane_cfg);

          // Check the no filter option
          let mut best_lrf = RestorationFilter::None;
          let mut best_cost = {
            let err = rdo_loop_plane_error(
              loop_sbo,
              lru_sb_w,
              lru_sb_h,
              fi,
              &tileblocks_subset.as_const(),
              lrf_input,
              &src_subset,
              pli,
            );
            let rate = cw.fc.count_lrf_switchable(
              w,
              &ts.restoration.as_const(),
              best_lrf,
              pli,
            );
            compute_rd_cost(fi, rate, err)
          };

          // Look for a self guided filter
          // We need the cropped-to-visible-frame computation area of this LRU
          let vis_width = unit_size.min(
            (crop_w >> xdec)
              - loop_sbo.plane_offset(&lrf_ref.planes[pli].cfg).x as usize,
          );
          let vis_height = unit_size.min(
            (crop_h >> ydec)
              - loop_sbo.plane_offset(&lrf_ref.planes[pli].cfg).y as usize,
          );

          // todo: experiment with borrowing border pixels
          // rather than edge-extending. Right now this is
          // hard-clipping to the superblock boundary.
          let unit = LrUnit {
            x: lrf_po.x as usize,
            y: lrf_po.y as usize,
            w: vis_width,
            h: vis_height,
            crop_w: lrf_po.x as usize + vis_width,
            crop_h: lrf_po.y as usize + vis_height,
          };
          let kernels = sgrproj_unit_kernels(fi, &unit);
          if kernels {
            sgrproj_unit_search_load(
              fi,
              lrf_in_plane,
              &unit,
              &mut ts.lr_scratch,
            );
          } else {
            setup_integral_image(
              &mut ts.integral_buffer,
              SOLVE_IMAGE_STRIDE,
              vis_width,
              vis_height,
              vis_width,
              vis_height,
              &lrf_in_plane.slice(lrf_po),
              &lrf_in_plane.slice(lrf_po),
            );
          }

          for &set in get_sgr_sets(fi.config.speed_settings.sgr_complexity) {
            let input = src_plane
              .subregion(Area::StartingAt { x: lrf_po.x, y: lrf_po.y });
            let mut out = lrf_ref.planes[pli].region_mut(Area::Rect {
              x: lrf_po.x,
              y: lrf_po.y,
              width: vis_width,
              height: vis_height,
            });
            let xqd = if kernels {
              // One pass: the filter is applied from the outputs the
              // solve saved.
              let (xqd0, xqd1) = sgrproj_unit_search(
                set,
                fi,
                &input,
                &unit,
                &mut ts.lr_scratch,
                &mut out,
              );
              [xqd0, xqd1]
            } else {
              let (xqd0, xqd1) = sgrproj_solve(
                set,
                fi,
                &ts.integral_buffer,
                &input,
                &lrf_in_plane.slice(lrf_po),
                vis_width,
                vis_height,
              );
              sgrproj_stripe_filter(
                set,
                [xqd0, xqd1],
                fi,
                &ts.integral_buffer,
                SOLVE_IMAGE_STRIDE,
                &lrf_in_plane.slice(lrf_po),
                &mut out,
              );
              [xqd0, xqd1]
            };
            drop(out);
            let current_lrf = RestorationFilter::Sgrproj { set, xqd };
            let err = rdo_loop_plane_error(
              loop_sbo,
              lru_sb_w,
              lru_sb_h,
              fi,
              &tileblocks_subset.as_const(),
              lrf_ref,
              &src_subset,
              pli,
            );
            let rate = cw.fc.count_lrf_switchable(
              w,
              &ts.restoration.as_const(),
              current_lrf,
              pli,
            );
            let cost = compute_rd_cost(fi, rate, err);
            if cost < best_cost {
              best_cost = cost;
              best_lrf = current_lrf;
            }
          }

          if best_lrf != RestorationFilter::None {
            if let Some(ru) = ts.restoration.planes[pli]
              .restoration_unit_mut(base_sbo + loop_sbo)
            {
              ru.filter = best_lrf;
            }
          }
        }
      }
    }
  }
}

#[test]
fn estimate_rate_test() {
  assert_eq!(estimate_rate(0, TxSize::TX_4X4, 0), RDO_RATE_TABLE[0][0][0]);
}
