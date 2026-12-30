// Copyright (c) 2018-2023, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use std::collections::BTreeMap;
use std::io::Write;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::sync::{Arc, Mutex};
use std::{io, mem};

use arg_enum_proc_macro::ArgEnum;
use arrayvec::*;
use bitstream_io::{BigEndian, BitWrite, BitWriter};
use rayon::iter::*;

use crate::av1::enc::activity::{ActivityScale, TextureSum};
use crate::av1::enc::api::*;
use crate::av1::enc::cdef::*;
use crate::av1::enc::context::*;
use crate::av1::enc::deblock::*;
use crate::av1::enc::delta_q::{DeltaQ, SuperblockQuantizer};
use crate::av1::enc::direct::encode_superblock;
use crate::av1::enc::ec::*;
use crate::av1::enc::frame::*;
use crate::av1::enc::header::*;
use crate::av1::enc::kept::{CodedPlanes, KeptBlock, KeptBlocks, KeptLevels};
use crate::av1::enc::key_frame_lambda;
use crate::av1::enc::level_prune::has_plain_levels;
use crate::av1::enc::lrf::{FrameRestoration, RestorationCoder};
use crate::av1::enc::lrf_search;
use crate::av1::enc::palette::{self, allow_palette, BlockDims, PaletteInfo};
use crate::av1::enc::partition::*;
use crate::av1::enc::partition_prune::{self, PartCosts};
use crate::av1::enc::predict::{
  luma_ac, AngleDelta, FilterIntraMode, IntraEdgeFilterParameters, IntraParam,
  PredictionMode,
};
use crate::av1::enc::quantize::*;
use crate::av1::enc::quick::{choose_levels, Place};
use crate::av1::enc::rate::{QuantizerParameters, QSCALE};
use crate::av1::enc::rdo::*;
use crate::av1::enc::scan_order::av1_scan_orders;
use crate::av1::enc::segmentation::*;
use crate::av1::enc::svt::variance_boost::{self, BlockMeans};
use crate::av1::enc::svt::{
  cdef_search, lambda_weight, loop_sharpness, partition_shapes,
};
use crate::av1::enc::tiling::*;
use crate::av1::enc::transform::*;
use crate::av1::enc::tx_prune::SatdPrune;
use crate::av1::enc::util::*;

#[inline(always)]
fn poly2(q: f32, a: f32, b: f32, c: f32, max: i32) -> i32 {
  clamp((q * q).mul_add(a, q.mul_add(b, c)).round() as i32, 0, max)
}

pub static TEMPORAL_DELIMITER: [u8; 2] = [0x12, 0x00];

/// Size of blocks for the importance computation, in pixels.
pub const IMPORTANCE_BLOCK_SIZE: usize =
  1 << (IMPORTANCE_BLOCK_TO_BLOCK_SHIFT + BLOCK_TO_PLANE_SHIFT);

#[derive(ArgEnum, Copy, Clone, Debug, PartialEq, Eq, Default)]
#[repr(C)]
pub enum Tune {
  Psnr,
  #[default]
  Psychovisual,
}

#[derive(Copy, Clone, Debug)]
pub struct Sequence {
  /// OBU Sequence header of AV1
  pub profile: u8,
  pub bit_depth: usize,
  pub chroma_sampling: ChromaSampling,
  pub chroma_sample_position: ChromaSamplePosition,
  pub pixel_range: PixelRange,
  pub color_description: Option<ColorDescription>,
  pub mastering_display: Option<MasteringDisplay>,
  pub content_light: Option<ContentLight>,
  /// To turn on/off CDEF
  pub enable_cdef: bool,
  /// Whether the frame may be restored after CDEF
  pub enable_restoration: bool,
  /// Whether luma may be predicted by a filter
  pub enable_filter_intra: bool,
  pub level_idx: u8,
  pub film_grain_params_present: bool,
  pub tiling: TilingInfo,
}

impl Sequence {
  /// # Panics
  ///
  /// Panics if the resulting tile sizes would be too large.
  pub fn new(config: &EncoderConfig) -> Sequence {
    let width_bits = 32 - (config.width as u32).leading_zeros();
    let height_bits = 32 - (config.height as u32).leading_zeros();
    assert!(width_bits <= 16);
    assert!(height_bits <= 16);

    let profile = if config.bit_depth == 12
      || config.chroma_sampling == ChromaSampling::Cs422
    {
      2
    } else {
      u8::from(config.chroma_sampling == ChromaSampling::Cs444)
    };

    // The filters after deblocking are not useful for very small frame sizes.
    let large_enough = config.width >= 32 && config.height >= 32;

    let frame_rate = config.frame_rate();

    let mut tiling = TilingInfo::from_target_tiles(
      SUPERBLOCK_TO_PLANE_SHIFT,
      config.width,
      config.height,
      frame_rate,
      TilingInfo::tile_log2(1, config.tile_cols).unwrap(),
      TilingInfo::tile_log2(1, config.tile_rows).unwrap(),
      config.chroma_sampling == ChromaSampling::Cs422,
    );

    if config.tiles > 0 {
      let mut tile_rows_log2 = 0;
      let mut tile_cols_log2 = 0;
      while (tile_rows_log2 < tiling.max_tile_rows_log2)
        || (tile_cols_log2 < tiling.max_tile_cols_log2)
      {
        tiling = TilingInfo::from_target_tiles(
          SUPERBLOCK_TO_PLANE_SHIFT,
          config.width,
          config.height,
          frame_rate,
          tile_cols_log2,
          tile_rows_log2,
          config.chroma_sampling == ChromaSampling::Cs422,
        );

        if tiling.rows * tiling.cols >= config.tiles {
          break;
        };

        if ((tiling.tile_height_sb >= tiling.tile_width_sb)
          && (tiling.tile_rows_log2 < tiling.max_tile_rows_log2))
          || (tile_cols_log2 >= tiling.max_tile_cols_log2)
        {
          tile_rows_log2 += 1;
        } else {
          tile_cols_log2 += 1;
        }
      }
    }

    Sequence {
      tiling,
      profile,
      bit_depth: config.bit_depth,
      chroma_sampling: config.chroma_sampling,
      chroma_sample_position: config.chroma_sample_position,
      pixel_range: config.pixel_range,
      color_description: config.color_description,
      mastering_display: config.mastering_display,
      content_light: config.content_light,
      enable_cdef: config.speed_settings.cdef && large_enough,
      enable_restoration: config.speed_settings.loop_restoration
        && config.speed_settings.direct.is_none()
        && large_enough,
      enable_filter_intra: config.speed_settings.prediction.filter_intra,
      level_idx: config.level_idx.unwrap_or(31),
      film_grain_params_present: config
        .film_grain_params
        .as_ref()
        .map(|entries| !entries.is_empty())
        .unwrap_or(false),
    }
  }
}

#[derive(Debug)]
pub struct FrameState<T: Pixel> {
  pub sb_size_log2: usize,
  pub input: Picture<T>,
  /// The reconstruction, or an empty frame when each tile's is dropped with
  /// the tile.
  pub rec: Arc<Frame<T>>,
  pub max_tile_size_bytes: u32,
  pub deblock: DeblockState,
  /// The strengths of CDEF, once they are searched.
  pub(crate) searched_cdef: Option<CdefTable>,
  /// The restoration after CDEF, once it is chosen.
  pub(crate) restoration: Option<FrameRestoration>,
  pub segmentation: SegmentationState,
}

impl<T: Pixel> FrameState<T> {
  pub fn new(fi: &FrameInvariants<T>) -> Self {
    let chroma_sampling = fi.sequence.chroma_sampling;
    let frame = Frame::new(fi.width, fi.height, chroma_sampling);
    FrameState::with_picture(fi, Picture::from(Arc::new(frame)))
  }

  pub fn with_picture(fi: &FrameInvariants<T>, input: Picture<T>) -> Self {
    let PlaneConfig { width, height, .. } = input.planes[0].cfg;
    let (rec_width, rec_height) =
      if fi.keeps_frame() { (width, height) } else { (0, 0) };

    Self {
      sb_size_log2: fi.sb_size_log2(),
      input,
      rec: Arc::new(Frame::new(
        rec_width,
        rec_height,
        fi.sequence.chroma_sampling,
      )),
      max_tile_size_bytes: 0,
      deblock: Default::default(),
      searched_cdef: None,
      restoration: None,
      segmentation: Default::default(),
    }
  }

  pub fn apply_tile_state_mut<F, R>(&mut self, f: F) -> R
  where
    F: FnOnce(&mut TileStateMut<'_, T>) -> R,
  {
    let PlaneConfig { width, height, .. } = self.rec.planes[0].cfg;
    let sbo_0 = PlaneSuperBlockOffset(SuperBlockOffset { x: 0, y: 0 });
    let ts =
      &mut TileStateMut::new(self, sbo_0, self.sb_size_log2, width, height);

    f(ts)
  }
}

#[derive(Copy, Clone, Debug)]
pub struct DeblockState {
  pub levels: [u8; MAX_PLANES + 1], // Y vertical edges, Y horizontal, U, V
  pub sharpness: u8,
}

impl Default for DeblockState {
  fn default() -> Self {
    DeblockState { levels: [8, 8, 4, 4], sharpness: 0 }
  }
}

/// Segments differ in their quantizer alone.
#[derive(Copy, Clone, Debug, Default)]
pub struct SegmentationState {
  pub enabled: bool,
  /// The last segment in use.
  pub max_segment: u8,
  /// Difference between the quantizer index of each segment and the base
  /// quantizer index, zero for the segments that are not in use.
  pub qidx_delta: [i16; MAX_SEGMENTS],
  pub threshold: [DistortionScale; MAX_SEGMENTS - 1],
}

impl SegmentationState {
  pub fn update_threshold(&mut self, base_q_idx: u8, bd: usize) {
    let base_ac_q = ac_q(base_q_idx, 0, bd).get() as u64;
    let real_ac_q = ArrayVec::<_, MAX_SEGMENTS>::from_iter(
      self.qidx_delta[..=self.max_segment as usize]
        .iter()
        .map(|&delta| ac_q(base_q_idx, delta as i8, bd).get() as u64),
    );
    self.threshold.fill(DistortionScale(0));
    for ((q1, q2), threshold) in
      real_ac_q.iter().skip(1).zip(&real_ac_q).zip(&mut self.threshold)
    {
      *threshold = DistortionScale::new(base_ac_q.pow(2), q1 * q2);
    }
  }
}

// Frame Invariants are invariant inside a frame
#[derive(Debug, Clone)]
pub struct FrameInvariants<T: Pixel> {
  pub sequence: Arc<Sequence>,
  pub config: Arc<EncoderConfig>,
  pub width: usize,
  pub height: usize,
  pub render_width: u32,
  pub render_height: u32,
  pub render_and_frame_size_different: bool,
  pub sb_width: usize,
  pub sb_height: usize,
  pub w_in_b: usize,
  pub h_in_b: usize,
  pub use_reduced_tx_set: bool,
  pub partition_range: PartitionRange,
  pub cdef_damping: u8,
  pub cdef_y_strength: u8,
  pub cdef_uv_strength: u8,
  pub base_q_idx: u8,
  pub dc_delta_q: [i8; 3],
  pub ac_delta_q: [i8; 3],
  /// Quantization matrix level of each plane, all `QM_LEVEL_FLAT` when
  /// matrices are off.
  pub(crate) qm_levels: [u8; 3],
  pub lambda: f64,
  pub dist_scale: [DistortionScale; 3],
  pub use_tx_domain_distortion: bool,
  pub use_tx_domain_rate: bool,
  pub tx_mode_select: bool,
  pub enable_segmentation: bool,
  /// The quantizers of the superblocks, where they have their own.
  pub(crate) delta_q: Option<DeltaQ>,
  /// Target CPU feature level.
  pub cpu_feature_level: crate::av1::enc::cpu_features::CpuFeatureLevel,
  pub coded_frame_data: CodedFrameData,
  /// The pixel type of the planes the frame is coded from.
  pub pixel: PhantomData<T>,
}

/// Distortion weights computed from the source picture.
#[derive(Debug, Clone)]
pub struct CodedFrameData {
  /// Frame width in importance blocks.
  pub w_in_imp_b: usize,
  /// Frame height in importance blocks.
  pub h_in_imp_b: usize,
  /// Weight of the distortion of every block, `1 / mean(scale)`.
  pub distortion_scale: DistortionScale,
  /// Pre-computed `activity_scale`.
  pub activity_scales: Box<[ActivityScale]>,
  /// What the blocks are made of, where the quantizer depends on it.
  pub texture: TextureSum,
  /// The 8x8 blocks of luma, where `SpeedSettings::variance_boost` reads
  /// them.
  pub(crate) block_means: Box<[BlockMeans]>,
}

impl CodedFrameData {
  /// Takes the frame size in 4x4 blocks.
  pub fn new(w_in_b: usize, h_in_b: usize) -> CodedFrameData {
    // Width and height are padded to 8×8 block size.
    let w_in_imp_b = w_in_b / 2;
    let h_in_imp_b = h_in_b / 2;

    CodedFrameData {
      w_in_imp_b,
      h_in_imp_b,
      distortion_scale: DistortionScale::default(),
      activity_scales: vec![ActivityScale::default(); w_in_imp_b * h_in_imp_b]
        .into_boxed_slice(),
      texture: TextureSum::default(),
      block_means: Box::default(),
    }
  }

  // Assumes that we have already computed activity scales
  // Returns -0.5 log2(mean(scale))
  pub fn compute_distortion_scale(&mut self) -> i64 {
    self.distortion_scale = DistortionScale::inv_mean(&self.activity_scales);
    self.distortion_scale.blog64() >> 1
  }

  /// Combined weight of activity and distortion of every 8x8 block.
  pub fn block_scales(&self) -> impl Iterator<Item = DistortionScale> + '_ {
    let scales = self.activity_scales.iter().map(|&scale| scale.into());
    scales.map(|scale: DistortionScale| scale * self.distortion_scale)
  }
}

impl<T: Pixel> FrameInvariants<T> {
  #[allow(clippy::erasing_op, clippy::identity_op)]
  /// # Panics
  ///
  /// - If the size of `T` does not match the sequence's bit depth
  pub fn new(config: Arc<EncoderConfig>, sequence: Arc<Sequence>) -> Self {
    assert!(
      sequence.bit_depth <= mem::size_of::<T>() * 8,
      "bit depth cannot fit into u8"
    );

    let (width, height) = (config.width, config.height);
    let (render_width, render_height) = config.render_size();
    let render_and_frame_size_different =
      render_width != width || render_height != height;

    let use_reduced_tx_set = config.speed_settings.transform.reduced_tx_set;
    let use_tx_domain_distortion = config.tune == Tune::Psnr
      && config.speed_settings.transform.tx_domain_distortion;
    let tx_mode_select = config.speed_settings.transform.rdo_tx_decision
      || config
        .speed_settings
        .screening
        .is_some_and(|s| s.split_transforms.is_some());
    let use_tx_domain_rate = config.speed_settings.transform.tx_domain_rate;

    let w_in_b = 2 * config.width.align_power_of_two_and_shift(3); // MiCols, ((width+7)/8)<<3 >> MI_SIZE_LOG2
    let h_in_b = 2 * config.height.align_power_of_two_and_shift(3); // MiRows, ((height+7)/8)<<3 >> MI_SIZE_LOG2

    let mut coded_frame_data = CodedFrameData::new(w_in_b, h_in_b);
    // Segments are quantizers of single blocks too, by another measure.
    let boosted = config.speed_settings.variance_boost > 0;
    if boosted {
      let blocks = coded_frame_data.activity_scales.len();
      coded_frame_data.block_means =
        vec![BlockMeans::default(); blocks].into_boxed_slice();
    }

    Self {
      width,
      height,
      render_width: render_width as u32,
      render_height: render_height as u32,
      render_and_frame_size_different,
      sb_width: width.align_power_of_two_and_shift(6),
      sb_height: height.align_power_of_two_and_shift(6),
      w_in_b,
      h_in_b,
      use_reduced_tx_set,
      partition_range: config.speed_settings.partition.partition_range,
      cdef_damping: 3,
      cdef_y_strength: 0,
      cdef_uv_strength: 0,
      base_q_idx: config.quantizer as u8,
      qm_levels: [QM_LEVEL_FLAT; 3],
      dc_delta_q: [0; 3],
      ac_delta_q: [0; 3],
      lambda: 0.0,
      dist_scale: Default::default(),
      use_tx_domain_distortion,
      use_tx_domain_rate,
      tx_mode_select,
      cpu_feature_level: Default::default(),
      enable_segmentation: !boosted
        && config.speed_settings.segmentation != SegmentationLevel::Disabled,
      delta_q: None,
      sequence,
      config,
      coded_frame_data,
      pixel: PhantomData,
    }
  }

  fn pick_strength_from_q(&mut self, qps: &QuantizerParameters) {
    self.cdef_damping = 3 + (self.base_q_idx >> 6);
    let q = bexp64(qps.log_target_q + q57(QSCALE)) as f32;
    /* These coefficients were trained on libaom. */
    let y_f1 =
      poly2(q, 0.0000033731974_f32, 0.008070594_f32, 0.0187634_f32, 15);
    let y_f2 =
      poly2(q, 0.0000029167343_f32, 0.0027798624_f32, 0.0079405_f32, 3);
    let uv_f1 =
      poly2(q, -0.0000130790995_f32, 0.012892405_f32, -0.00748388_f32, 15);
    let uv_f2 =
      poly2(q, 0.0000032651783_f32, 0.00035520183_f32, 0.00228092_f32, 3);
    self.cdef_y_strength = (y_f1 * CDEF_SEC_STRENGTHS as i32 + y_f2) as u8;
    self.cdef_uv_strength = (uv_f1 * CDEF_SEC_STRENGTHS as i32 + uv_f2) as u8;
  }

  pub fn set_quantizers(&mut self, qps: &QuantizerParameters) {
    self.base_q_idx = qps.ac_qi[0];
    let base_q_idx = self.base_q_idx as i32;
    for pi in 0..3 {
      self.dc_delta_q[pi] = (qps.dc_qi[pi] as i32 - base_q_idx) as i8;
      self.ac_delta_q[pi] = (qps.ac_qi[pi] as i32 - base_q_idx) as i8;
    }
    self.set_matrix_levels();
    let settings = &self.config.speed_settings;
    let depth = self.sequence.bit_depth;
    self.lambda = if settings.key_frame_lambda {
      let looks = self.config.tune == Tune::Psychovisual;
      key_frame_lambda::lambda(self.base_q_idx, depth)
        * if looks { key_frame_lambda::FOR_LOOKS } else { 1. }
    } else {
      qps.lambda
        * f64::from(settings.rate_weight)
        * ((1 << (2 * (depth - 8))) as f64)
    };
    self.dist_scale = qps.dist_scale.map(DistortionScale::from);

    self.pick_strength_from_q(qps);
  }

  /// Has rate count more where `SpeedSettings::still_lambda` asks for it, by
  /// the final index of the frame.
  pub(crate) fn weigh_lambda(&mut self) {
    if self.config.speed_settings.still_lambda {
      self.lambda *= lambda_weight::lambda_weight(self.base_q_idx);
    }
  }

  fn set_matrix_levels(&mut self) {
    self.qm_levels = quant_matrix_levels(
      self.base_q_idx,
      self.ac_delta_q,
      self.sequence.chroma_sampling,
      self.config.speed_settings.direct.map_or(0, |d| d.flatter_chroma),
      self.config.quant_matrices,
    );
  }

  /// Gives the superblocks the quantizers `SpeedSettings::variance_boost` asks
  /// for, once `set_quantizers` has set those of the frame from `qps`. The
  /// index of the frame moves to the middle of theirs, and what depends on it
  /// follows. The planes keep their distance from it. The boost only makes
  /// quantizers finer, so it starts from a coarser index, one that leaves
  /// the mean of the superblocks at what the frame was given.
  pub(crate) fn boost_superblocks(&mut self, qps: &mut QuantizerParameters) {
    let strength = self.config.speed_settings.variance_boost;
    let data = &mut self.coded_frame_data;
    let blocks = mem::take(&mut data.block_means);
    let size = (data.w_in_imp_b, data.h_in_imp_b);
    let depth = self.sequence.bit_depth;
    let pq = self.config.color_description.is_some_and(|color| {
      color.transfer_characteristics == TransferCharacteristics::SMPTE2084
    });
    let before = self.base_q_idx;
    let boost =
      |from| variance_boost::boost(&blocks, size, from, depth, strength, pq);
    let (mut from, mut boosted) = (before, boost(before));
    for _ in 0..2 {
      let sum: usize = boosted.indices.iter().map(|&i| usize::from(i)).sum();
      let count = boosted.indices.len().max(1);
      let mean = ((sum + count / 2) / count) as i32;
      let moved = i32::from(from) + i32::from(before) - mean;
      let moved = moved.clamp(1, 255) as u8;
      if moved == from {
        break;
      }
      (from, boosted) = (moved, boost(moved));
    }
    let multiplier =
      |index| variance_boost::rate_multiplier(index, depth) as f64;
    self.base_q_idx = boosted.base;
    let log_step = |index| blog64(ac_q(index, 0, depth).get().into());
    qps.log_target_q += log_step(boosted.base) - log_step(before);
    self.set_matrix_levels();
    self.lambda *= boosted.lambda * multiplier(from) / multiplier(before);
    self.pick_strength_from_q(qps);
    let superblocks = boosted.indices.iter().map(|&qidx| {
      let weight = variance_boost::weight(qidx, boosted.base, depth);
      SuperblockQuantizer { qidx, weight }
    });
    self.delta_q = DeltaQ::new(
      boosted.base,
      boosted.res_log2,
      self.sb_width,
      superblocks.collect(),
    );
  }

  /// The sharpness of the deblocking filter.
  pub(crate) fn deblock_sharpness(&self) -> u8 {
    let most = self.config.speed_settings.deblock_sharpness;
    loop_sharpness::sharpness(self.base_q_idx, most)
  }

  /// Whether the strengths of CDEF are chosen by the error they leave. That
  /// needs all of the frame deblocked, whose tiles are written after.
  pub fn searches_cdef(&self) -> bool {
    let settings = &self.config.speed_settings;
    self.sequence.enable_cdef
      && settings.cdef_search
      && settings.direct.is_none()
  }

  /// Whether what tiles write depends on filters that are chosen for the whole
  /// frame, so that they are recorded and written after.
  pub fn records_tiles(&self) -> bool {
    self.searches_cdef() || self.sequence.enable_restoration
  }

  /// Whether the reconstruction and the blocks of the whole frame are kept.
  pub fn keeps_frame(&self) -> bool {
    self.config.reconstruction || self.records_tiles()
  }

  #[inline(always)]
  pub fn sb_size_log2(&self) -> usize {
    self.sequence.tiling.sb_size_log2
  }
}

fn write_key_frame_obus<T: Pixel>(
  packet: &mut dyn io::Write, fi: &FrameInvariants<T>,
) -> io::Result<()> {
  let mut buf1 = Vec::new();
  let mut buf2 = Vec::new();
  {
    let mut bw2 = BitWriter::endian(&mut buf2, BigEndian);
    bw2.write_sequence_header_obu(fi)?;
    bw2.write_bit(true)?; // trailing bit
    bw2.byte_align()?;
  }

  {
    let mut bw1 = BitWriter::endian(&mut buf1, BigEndian);
    bw1.write_obu_header(ObuType::OBU_SEQUENCE_HEADER)?;
  }
  packet.write_all(&buf1).unwrap();
  buf1.clear();

  {
    let mut bw1 = BitWriter::endian(&mut buf1, BigEndian);
    bw1.write_uleb128(buf2.len() as u64)?;
  }

  packet.write_all(&buf1).unwrap();
  buf1.clear();

  packet.write_all(&buf2).unwrap();
  buf2.clear();

  if fi.sequence.content_light.is_some() {
    let mut bw1 = BitWriter::endian(&mut buf1, BigEndian);
    bw1.write_sequence_metadata_obu(
      ObuMetaType::OBU_META_HDR_CLL,
      &fi.sequence,
    )?;
    packet.write_all(&buf1).unwrap();
    buf1.clear();
  }

  if fi.sequence.mastering_display.is_some() {
    let mut bw1 = BitWriter::endian(&mut buf1, BigEndian);
    bw1.write_sequence_metadata_obu(
      ObuMetaType::OBU_META_HDR_MDCV,
      &fi.sequence,
    )?;
    packet.write_all(&buf1).unwrap();
    buf1.clear();
  }

  Ok(())
}

/// Write into `dst` the difference between the blocks at `src1` and `src2`
pub(crate) fn diff<T: Pixel>(
  dst: &mut [MaybeUninit<i16>], src1: &PlaneRegion<'_, T>,
  src2: &PlaneRegion<'_, T>,
) {
  debug_assert!(dst.len() % src1.rect().width == 0);
  debug_assert_eq!(src1.rows_iter().count(), src1.rect().height);

  let width = src1.rect().width;
  let height = src1.rect().height;

  if width == 0
    || width != src2.rect().width
    || height == 0
    || src1.rows_iter().len() != src2.rows_iter().len()
  {
    debug_assert!(false);
    return;
  }

  /// Rows of a width known in advance need no loop but over the rows.
  #[inline(always)]
  fn diff_rows<T: Pixel, const W: usize>(
    dst: &mut [MaybeUninit<i16>], src1: &PlaneRegion<'_, T>,
    src2: &PlaneRegion<'_, T>,
  ) {
    for ((l, s1), s2) in
      dst.chunks_exact_mut(W).zip(src1.rows_iter()).zip(src2.rows_iter())
    {
      // Only once a whole row is read is it written, so the compiler need not
      // show that the rows do not overlap to use vectors.
      let s1: &[T; W] = s1[..W].try_into().unwrap();
      let s2: &[T; W] = s2[..W].try_into().unwrap();
      let row: [_; W] = std::array::from_fn(|i| {
        MaybeUninit::new(i16::cast_from(s1[i]) - i16::cast_from(s2[i]))
      });
      l.copy_from_slice(&row);
    }
  }

  match width {
    4 => diff_rows::<T, 4>(dst, src1, src2),
    8 => diff_rows::<T, 8>(dst, src1, src2),
    16 => diff_rows::<T, 16>(dst, src1, src2),
    32 => diff_rows::<T, 32>(dst, src1, src2),
    64 => diff_rows::<T, 64>(dst, src1, src2),
    _ => {
      for ((l, s1), s2) in
        dst.chunks_exact_mut(width).zip(src1.rows_iter()).zip(src2.rows_iter())
      {
        for ((r, v1), v2) in l.iter_mut().zip(s1).zip(s2) {
          r.write(i16::cast_from(*v1) - i16::cast_from(*v2));
        }
      }
    }
  }
}

/// Finds `src2` of `diff` again from its two other arguments.
fn undo_diff<T: Pixel>(
  src2: &mut PlaneRegionMut<'_, T>, src1: &PlaneRegion<'_, T>,
  residual: &[i16],
) {
  let width = src1.rect().width;
  for ((s2, s1), l) in src2
    .rows_iter_mut()
    .zip(src1.rows_iter())
    .zip(residual.chunks_exact(width))
  {
    for ((v2, v1), r) in s2.iter_mut().zip(s1).zip(l) {
      *v2 = T::cast_from(i16::cast_from(*v1) - *r);
    }
  }
}

pub(crate) fn get_qidx<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, cw: &ContextWriter,
  tile_bo: TileBlockOffset,
) -> u8 {
  if let Some(delta_q) = &fi.delta_q {
    return delta_q.at(ts.to_frame_block_offset(tile_bo)).qidx;
  }
  let sidx = cw.bc.blocks[tile_bo].segmentation_idx as usize;
  let delta = ts.segmentation.qidx_delta[sidx];
  clamp(fi.base_q_idx as i16 + delta, 0, 255) as u8
}

/// When a block that is only being weighed can be given up: its rate alone
/// already costs more than the best choice so far, or its transform type looks
/// worse than another.
pub struct TrialLimit<'a, T: Pixel> {
  /// What `Writer::tell_frac` reaches once the trial cannot win.
  rate: u32,
  /// The trial was given up, and what it returned means nothing.
  pub exceeded: bool,
  /// Compares transform types, when the search is to be pruned.
  pub(crate) prune: Option<SatdPrune>,
  /// Shared by the trials of the transform types of one transform block.
  pub(crate) first: Option<&'a mut FirstResidual>,
  /// Takes the levels of the transform blocks.
  pub(crate) record: Option<&'a mut CodedPlanes<T>>,
  /// The levels of the transform blocks, if they are known. Their
  /// reconstruction is then in place, and they are only written.
  pub(crate) known: Option<KeptLevels<'a, T>>,
  /// The edges of the block, which its trials share.
  pub(crate) edges: Option<&'a mut BlockEdges<T>>,
  /// Weighs the first chroma plane before the second is coded.
  pub(crate) chroma: Option<ChromaBound>,
  /// Only rounds levels that are to be chosen by their rate. The trial then
  /// ranks a way to code the block, and is not what is coded.
  pub(crate) plain: bool,
  /// Levels were rounded for `plain`. `record` is gone then.
  pub(crate) deferred: bool,
}

/// The residual of a luma transform block. Its prediction reads nothing of the
/// transform block itself, so it is the same for every transform type as long
/// as what is around it stays.
pub struct FirstResidual {
  samples: Aligned<[MaybeUninit<i16>; 32 * 32]>,
  /// How many of the samples are written: none, or all of the block's.
  len: usize,
  /// Which transform block it is of its block, across and down.
  at: (usize, usize),
}

impl FirstResidual {
  pub const fn new() -> Self {
    Self::of((0, 0))
  }

  /// For the transform block `at` so many across and down.
  pub const fn of(at: (usize, usize)) -> Self {
    FirstResidual { samples: Aligned::uninit_array(), len: 0, at }
  }

  fn get(&self) -> Option<&[i16]> {
    let samples = &self.samples.data[..self.len];
    // SAFETY: `set` wrote the first `len` samples, and a `MaybeUninit` is laid
    // out as what it holds.
    let samples =
      unsafe { std::slice::from_raw_parts(samples.as_ptr().cast(), self.len) };
    (!samples.is_empty()).then_some(samples)
  }

  /// Keeps nothing of a block that is too large to have a choice of types.
  fn set(&mut self, residual: &[i16]) {
    if let Some(samples) = self.samples.data.get_mut(..residual.len()) {
      for (to, &from) in samples.iter_mut().zip(residual) {
        to.write(from);
      }
      self.len = residual.len();
    }
  }
}

impl<T: Pixel> TrialLimit<'_, T> {
  /// For blocks that are coded, not weighed.
  pub const fn none() -> Self {
    Self::rate(u32::MAX)
  }

  pub const fn rate(rate: u32) -> Self {
    TrialLimit {
      rate,
      exceeded: false,
      prune: None,
      first: None,
      record: None,
      known: None,
      edges: None,
      chroma: None,
      plain: false,
      deferred: false,
    }
  }

  #[inline]
  fn check<W: Writer>(&mut self, w: &mut W) -> bool {
    self.exceeded = self.rate != u32::MAX && w.tell_frac() >= self.rate;
    self.exceeded
  }
}

/// Writes the levels of a transform block, or counts what they cost. `known`
/// is the rate of the levels, if their choice worked it out.
fn write_levels<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, cfg: &PlaneConfig, frame_bo: PlaneBlockOffset,
  cw: &mut ContextWriter, w: &mut W, p: usize, tx_bo: TileBlockOffset,
  qcoeffs: &[T::Coeff], eob: u16, known: Option<LevelRate>,
  mode: PredictionMode, tx_size: TxSize, tx_type: TxType, bsize: BlockSize,
) -> bool {
  let PlaneConfig { xdec, ydec, .. } = *cfg;
  let plane_bsize = bsize.subsampled_size(xdec, ydec).unwrap();
  debug_assert!((((fi.w_in_b - frame_bo.0.x) << MI_SIZE_LOG2) >> xdec) >= 4);
  debug_assert!((((fi.h_in_b - frame_bo.0.y) << MI_SIZE_LOG2) >> ydec) >= 4);
  let frame_clipped_txw: usize =
    (((fi.w_in_b - frame_bo.0.x) << MI_SIZE_LOG2) >> xdec)
      .min(tx_size.width());
  let frame_clipped_txh: usize =
    (((fi.h_in_b - frame_bo.0.y) << MI_SIZE_LOG2) >> ydec)
      .min(tx_size.height());

  // The rate was worked out with the contexts of a whole transform block.
  let whole = (frame_clipped_txw, frame_clipped_txh)
    == (tx_size.width(), tx_size.height());

  // libaom: av1_cost_coeffs_txb. A block that is only being weighed can be
  // priced from the superblock's tables; the coded syntax is the same.
  let counted = if fi.config.speed_settings.transform.coeff_rate_tables
    && w.counts_only()
  {
    cw.count_priced_levels(
      w,
      p,
      tx_bo,
      qcoeffs,
      eob,
      known.filter(|_| whole),
      mode,
      tx_size,
      tx_type,
      plane_bsize,
      xdec,
      ydec,
      fi.use_reduced_tx_set,
      frame_clipped_txw,
      frame_clipped_txh,
      fi.cpu_feature_level,
    )
  } else {
    None
  };
  counted.unwrap_or_else(|| {
    cw.write_coeffs_lv_map(
      w,
      p,
      tx_bo,
      qcoeffs,
      eob,
      mode,
      tx_size,
      tx_type,
      plane_bsize,
      xdec,
      ydec,
      fi.use_reduced_tx_set,
      frame_clipped_txw,
      frame_clipped_txh,
      fi.cpu_feature_level,
    )
  })
}

/// For a transform block,
/// predict, transform, quantize, write coefficients to a bitstream,
/// dequantize, inverse-transform.
///
/// # Panics
///
/// - If the block size is invalid for subsampling
/// - If a tx type other than DCT is used for 64x64 blocks
pub fn encode_tx_block<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>,
  ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter,
  w: &mut W,
  p: usize,
  // Offset in the luma plane of the partition enclosing this block.
  tile_partition_bo: TileBlockOffset,
  // tx block position within a partition, unit: tx block number
  bx: usize,
  by: usize,
  // Offset in the luma plane where this tx block is colocated. Note that for
  // a chroma block, this offset might be outside of the current partition.
  // For example in 4:2:0, four 4x4 luma partitions share one 4x4 chroma block,
  // this block is part of the last 4x4 partition, but its `tx_bo` offset
  // matches the offset of the first 4x4 partition.
  tx_bo: TileBlockOffset,
  mode: PredictionMode,
  tx_size: TxSize,
  tx_type: TxType,
  bsize: BlockSize,
  po: PlaneOffset,
  skip: bool,
  qidx: u8,
  ac: &[i16],
  pred_intra_param: IntraParam,
  rdo_type: RDOType,
  need_recon_pixel: bool,
  limit: &mut TrialLimit<T>,
) -> (bool, ScaledDistortion) {
  let input = ts.input;
  let cfg = &input.planes[p].cfg;
  let PlaneConfig { xdec, ydec, .. } = *cfg;
  let tile_rect = ts.tile_rect().decimated(xdec, ydec);
  let area = Area::BlockRect {
    bo: tx_bo.0,
    width: tx_size.width(),
    height: tx_size.height(),
  };

  if tx_bo.0.x >= ts.mi_width || tx_bo.0.y >= ts.mi_height {
    return (false, ScaledDistortion::zero());
  }

  debug_assert!(tx_bo.0.x < ts.mi_width);
  debug_assert!(tx_bo.0.y < ts.mi_height);

  debug_assert!(
    tx_size.sqr() <= TxSize::TX_32X32 || tx_type == TxType::DCT_DCT
  );

  // What the transform type is coded with
  let direction = match pred_intra_param {
    IntraParam::Filter(filter) => filter.intra_direction(),
    _ => mode,
  };
  let plane_bsize = bsize.subsampled_size(xdec, ydec).unwrap();

  debug_assert!(
    p != 0 || tx_size.block_size() == plane_bsize || need_recon_pixel,
    "plane={:#?}, tx_size.block_size()={:#?}, plane_bsize={:#?}, need_recon_pixel={:#?}",
    p, tx_size.block_size(), plane_bsize, need_recon_pixel
  );

  let frame_bo = ts.to_frame_block_offset(tx_bo);
  let coded_tx_area = av1_get_coded_tx_size(tx_size).area();
  let scan = av1_scan_orders[tx_size as usize][tx_type as usize].scan;
  let mut qcoeffs =
    Aligned::<[MaybeUninit<T::Coeff>; 32 * 32]>::uninit_array();
  if let Some(known) = &mut limit.known {
    let qcoeffs = init_slice_repeat_mut(
      &mut qcoeffs.data[..coded_tx_area],
      T::Coeff::cast_from(0),
    );
    let eob = known.next(qcoeffs);
    let has_coeff = write_levels(
      fi, cfg, frame_bo, cw, w, p, tx_bo, qcoeffs, eob, None, direction,
      tx_size, tx_type, bsize,
    );
    if limit.check(w) {
      return (has_coeff, ScaledDistortion::zero());
    }
    if let Some(record) = &mut limit.record {
      record.add_levels(qcoeffs, &scan[..usize::from(eob)]);
    }
    return (has_coeff, ScaledDistortion::zero());
  }

  let is_first =
    p == 0 && limit.first.as_ref().is_some_and(|first| first.at == (bx, by));
  let known = if is_first {
    limit.first.as_deref().and_then(FirstResidual::get)
  } else {
    None
  };

  let shared = known.is_some();

  let ief_params = if known.is_none() && mode.is_directional() {
    let (plane_xdec, plane_ydec) = if p == 0 { (0, 0) } else { (xdec, ydec) };
    let above_block_info =
      ts.above_block_info(tile_partition_bo, plane_xdec, plane_ydec);
    let left_block_info =
      ts.left_block_info(tile_partition_bo, plane_xdec, plane_ydec);
    Some(IntraEdgeFilterParameters::new(p, above_block_info, left_block_info))
  } else {
    None
  };

  if known.is_some() {
    // Predicted by an earlier trial.
  } else if matches!(pred_intra_param, IntraParam::Palette) {
    let palette_dims = palette_dims(fi, ts, bsize, tile_partition_bo, p);
    let rec = &mut ts.rec.planes[p];
    let planes = &ts.input_tile.planes;
    let planes: &[_] =
      if p == 0 { &[&planes[0]] } else { &[&planes[1], &planes[2]] };
    let origin = tile_partition_bo.plane_offset(&ts.input.planes[p].cfg);
    palette::predict(
      &mut rec.subregion_mut(area),
      tx_size.width(),
      tx_size.height(),
      planes,
      origin.x as usize,
      origin.y as usize,
      palette_dims,
      &cw.bc.palette(tile_partition_bo),
      p,
      (po.x - origin.x) as usize,
      (po.y - origin.y) as usize,
    );
  } else {
    let bit_depth = fi.sequence.bit_depth;
    let rec = &mut ts.rec.planes[p];
    let mut edge_buf = Aligned::uninit_array();
    let edge_buf = match &mut limit.edges {
      // The block is a single transform block.
      Some(edges) if tx_size.block_size() == plane_bsize => edges.get(
        p,
        &rec.as_const(),
        tile_partition_bo,
        bsize,
        po,
        tx_size,
        bit_depth,
        Some(mode),
        pred_intra_param,
        ts.partition.goes_by_columns(),
      ),
      _ => get_intra_edges(
        &mut edge_buf,
        &rec.as_const(),
        tile_partition_bo,
        bx,
        by,
        bsize,
        po,
        tx_size,
        bit_depth,
        Some(mode),
        pred_intra_param,
        ts.partition.goes_by_columns(),
      ),
    };

    mode.predict_intra(
      tile_rect,
      &mut rec.subregion_mut(area),
      tx_size,
      bit_depth,
      ac,
      pred_intra_param,
      ief_params,
      &edge_buf,
      fi.cpu_feature_level,
    );
  }

  if skip {
    return (false, ScaledDistortion::zero());
  }

  let block_bo = ts.to_frame_block_offset(tile_partition_bo);
  let rec = &mut ts.rec.planes[p];
  let mut residual = Aligned::<[MaybeUninit<i16>; 64 * 64]>::uninit_array();
  let mut coeffs = Aligned::<[MaybeUninit<T::Coeff>; 64 * 64]>::uninit_array();
  let mut rcoeffs =
    Aligned::<[MaybeUninit<T::Coeff>; 32 * 32]>::uninit_array();
  let residual = &mut residual.data[..tx_size.area()];
  let coeffs = &mut coeffs.data[..tx_size.area()];
  // A trial that is given up below has no more use for its record.
  let mut record = limit.record.take();
  let qcoeffs = init_slice_repeat_mut(
    &mut qcoeffs.data[..coded_tx_area],
    T::Coeff::cast_from(0),
  );
  let rcoeffs = &mut rcoeffs.data[..coded_tx_area];

  let (visible_tx_w, visible_tx_h) = clip_visible_bsize(
    (fi.width + xdec) >> xdec,
    (fi.height + ydec) >> ydec,
    tx_size.block_size(),
    (frame_bo.0.x << MI_SIZE_LOG2) >> xdec,
    (frame_bo.0.y << MI_SIZE_LOG2) >> ydec,
  );

  let residual = if let Some(known) = known {
    known
  } else {
    if visible_tx_w != 0 && visible_tx_h != 0 {
      diff(
        residual,
        &ts.input_tile.planes[p].subregion(area),
        &rec.subregion(area),
      );
    } else {
      residual.fill(MaybeUninit::new(0));
    }
    // SAFETY: `diff()` inits `tx_size.area()` elements when it matches size of `subregion(area)`
    let residual = unsafe { slice_assume_init_mut(residual) };
    if is_first && visible_tx_w != 0 && visible_tx_h != 0 {
      if let Some(first) = &mut limit.first {
        first.set(residual);
      }
    }
    residual
  };

  forward_transform(
    residual,
    coeffs,
    tx_size.width(),
    tx_size,
    tx_type,
    fi.sequence.bit_depth,
    fi.cpu_feature_level,
  );
  // SAFETY: forward_transform initialized coeffs
  let coeffs = unsafe { slice_assume_init_mut(coeffs) };

  if limit.prune.as_mut().is_some_and(|prune| prune.add(coeffs)) {
    limit.exceeded = true;
    return (true, ScaledDistortion::zero());
  }

  // Only two-dimensional transform types are weighted.
  let matrix = if tx_type < TxType::IDTX {
    quant_matrix(fi.qm_levels[p], p != 0, tx_size)
  } else {
    None
  };
  let settings = &fi.config.speed_settings.transform;
  let choose = settings.level_choice > 0.
    && rdo_type.needs_coeff_rate()
    && !(settings.plain_levels_far_off
      && has_plain_levels(
        residual,
        tx_size.width(),
        (visible_tx_w, visible_tx_h),
        ac_q(qidx, fi.ac_delta_q[p], fi.sequence.bit_depth).get(),
        fi.sequence.bit_depth,
      ));
  let deferred = choose && limit.plain;
  if deferred {
    limit.deferred = true;
    record = None;
  }
  let choose = choose && !deferred;
  let mut rate = None;
  let eob = match matrix {
    _ if choose => {
      let at = Place { bo: tx_bo, bsize, plane: p, tx_size, xdec, ydec };
      let eob;
      (eob, rate) = choose_levels(
        fi, &ts.qc, cw, &at, block_bo, coeffs, qcoeffs, tx_type, qidx, matrix,
      );
      eob
    }
    Some(matrix) => {
      let cpu = fi.cpu_feature_level;
      ts.qc
        .quantize_with_matrix(coeffs, qcoeffs, tx_size, tx_type, matrix, cpu)
    }
    None => {
      ts.qc.quantize(coeffs, qcoeffs, tx_size, tx_type, fi.cpu_feature_level)
    }
  };

  let has_coeff = if rdo_type != RDOType::ReconOnly
    && (need_recon_pixel || rdo_type.needs_coeff_rate())
  {
    write_levels(
      fi, cfg, frame_bo, cw, w, p, tx_bo, qcoeffs, eob, rate, direction,
      tx_size, tx_type, bsize,
    )
  } else {
    true
  };
  if limit.check(w) {
    return (has_coeff, ScaledDistortion::zero());
  }

  if let (true, Some(first)) = (shared, limit.first.as_deref()) {
    // Another trial has reconstructed over the prediction since.
    undo_diff(
      &mut rec.subregion_mut(area),
      &ts.input_tile.planes[p].subregion(area),
      first.get().unwrap_or_default(),
    );
  }

  // Reconstruct
  match matrix {
    Some(matrix) => dequantize_with_matrix(
      qidx,
      qcoeffs,
      rcoeffs,
      tx_size,
      fi.sequence.bit_depth,
      fi.dc_delta_q[p],
      fi.ac_delta_q[p],
      matrix,
      fi.cpu_feature_level,
    ),
    None => dequantize(
      qidx,
      qcoeffs,
      eob,
      rcoeffs,
      tx_size,
      fi.sequence.bit_depth,
      fi.dc_delta_q[p],
      fi.ac_delta_q[p],
      fi.cpu_feature_level,
    ),
  }
  // SAFETY: both forms of dequantize initialized rcoeffs
  let rcoeffs = unsafe { slice_assume_init_mut(rcoeffs) };

  if eob == 0 {
    // All zero coefficients is a no-op
  } else if !fi.use_tx_domain_distortion || need_recon_pixel {
    inverse_transform_add(
      rcoeffs,
      &mut rec.subregion_mut(area),
      eob,
      tx_size,
      tx_type,
      fi.sequence.bit_depth,
      fi.cpu_feature_level,
    );
  }

  let tx_dist =
    if rdo_type.needs_tx_dist() && visible_tx_w != 0 && visible_tx_h != 0 {
      // Store tx-domain distortion of this block
      // rcoeffs above 32 rows/cols aren't held in the array, because they are
      // always 0. The first 32x32 is stored first in coeffs so we can iterate
      // over coeffs and rcoeffs for the first 32 rows/cols. For the
      // coefficients above 32 rows/cols, we iterate over the rest of coeffs
      // with the assumption that rcoeff coefficients are zero.
      let mut raw_tx_dist = coeffs
        .iter()
        .zip(rcoeffs.iter())
        .map(|(&a, &b)| {
          let c = i32::cast_from(a) - i32::cast_from(b);
          (c * c) as u64
        })
        .sum::<u64>()
        + coeffs[rcoeffs.len()..]
          .iter()
          .map(|&a| {
            let c = i32::cast_from(a);
            (c * c) as u64
          })
          .sum::<u64>();

      let tx_dist_scale_bits = 2 * (3 - get_log_tx_scale(tx_size));
      let tx_dist_scale_rounding_offset = 1 << (tx_dist_scale_bits - 1);

      raw_tx_dist =
        (raw_tx_dist + tx_dist_scale_rounding_offset) >> tx_dist_scale_bits;

      if rdo_type == RDOType::TxDistEstRate {
        // look up rate and distortion in table
        let estimated_rate =
          estimate_rate(fi.base_q_idx, tx_size, raw_tx_dist);
        w.add_bits_frac(estimated_rate as u32);
      }

      let bias = block_weight(fi, block_bo);
      RawDistortion::new(raw_tx_dist) * bias * fi.dist_scale[p]
    } else {
      ScaledDistortion::zero()
    };

  if let Some(record) = &mut record {
    record.add_levels(qcoeffs, &scan[..usize::from(eob)]);
  }
  limit.record = record;

  (has_coeff, tx_dist)
}

pub fn encode_block_pre_cdef<T: Pixel, W: Writer>(
  seq: &Sequence, ts: &TileStateMut<'_, T>, cw: &mut ContextWriter, w: &mut W,
  bsize: BlockSize, tile_bo: TileBlockOffset, skip: bool,
) -> bool {
  cw.bc.blocks.set_skip(tile_bo, bsize, skip);
  cw.write_skip(w, tile_bo, skip);
  if ts.segmentation.enabled {
    cw.write_segmentation(
      w,
      tile_bo,
      bsize,
      skip,
      ts.segmentation.max_segment,
    );
  }
  if !skip && seq.enable_cdef {
    cw.bc.cdef_coded = true;
  }
  cw.bc.cdef_coded
}

/// Codes a block, taking from `kept` what its search found, if it did find it
/// and nothing around the block has changed since. What is coded is recorded in
/// `record`, for the block to be coded again. `edges` are those of the block,
/// as far as its search read them.
///
/// Returns whether there are coefficients.
///
/// # Panics
///
/// - If chroma from luma is chosen for a block size that does not allow it
pub(crate) fn encode_block_post_cdef<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w: &mut W, decision: &PartitionParameters,
  bsize: BlockSize, tile_bo: TileBlockOffset, skip: bool, tx_size: TxSize,
  tx_types: TxTypes, kept: Option<&KeptBlock<T>>,
  record: Option<&mut KeptBlock<T>>, mut edges: Option<&mut BlockEdges<T>>,
) -> bool {
  let PartitionParameters {
    pred_mode_luma: luma_mode,
    pred_mode_chroma: chroma_mode,
    angle_delta,
    pred_cfl_params: cfl,
    filter_intra,
    sidx,
    ..
  } = *decision;
  debug_assert_eq!(cw.bc.filter_intra, filter_intra);
  write_block_modes(
    fi,
    ts,
    cw,
    w,
    luma_mode,
    chroma_mode,
    angle_delta,
    bsize,
    tile_bo,
    skip,
    cfl,
    tx_size,
  );

  #[cfg(debug_assertions)]
  let before = cw.bc.checkpoint(&tile_bo, fi.sequence.chroma_sampling);

  let of = (tile_bo, bsize, tx_size, tx_types);
  let luma_key = (luma_mode, angle_delta.y, filter_intra, sidx);
  let chroma_key = (chroma_mode, angle_delta.uv, None, sidx);
  let [luma, chroma] = match kept {
    Some(kept) if !skip => kept.planes(of, luma_key, chroma_key),
    _ => [None; 2],
  };
  debug_assert!(record.is_none() || (!skip && kept.is_none()));
  let [mut new_luma, mut new_chroma] =
    record.map_or([None, None], |record| record.begin(of).map(Some));
  let mut limit = TrialLimit::none();
  limit.edges = edges.as_deref_mut();
  limit.record = new_luma.as_deref_mut();
  if let Some(luma) = luma {
    luma.restore(&mut ts.rec, 0..1, tile_bo, bsize);
    limit.known = Some(luma.levels());
  }
  let (luma_has_coeff, _) = write_luma_tx_blocks(
    fi,
    ts,
    cw,
    w,
    luma_mode,
    angle_delta.y,
    tile_bo,
    bsize,
    tx_size,
    tx_types,
    skip,
    RDOType::PixelDistRealRate,
    true,
    &mut limit,
  );
  if let Some(luma) = new_luma {
    luma.finish(luma_key, &ts.rec, 0..1, tile_bo, bsize);
  }
  let mut limit = TrialLimit::none();
  limit.edges = edges;
  limit.record = new_chroma.as_deref_mut();
  if let Some(chroma) = chroma {
    chroma.restore(&mut ts.rec, 1..3, tile_bo, bsize);
    limit.known = Some(chroma.levels());
  }
  let (chroma_has_coeff, _) = write_chroma_tx_blocks(
    fi,
    ts,
    cw,
    w,
    chroma_mode,
    angle_delta.uv,
    tile_bo,
    bsize,
    tx_size,
    skip,
    cfl,
    RDOType::PixelDistRealRate,
    true,
    &mut limit,
  );
  if let Some(chroma) = new_chroma {
    if fi.sequence.chroma_sampling != ChromaSampling::Cs400 {
      chroma.finish(chroma_key, &ts.rec, 1..3, tile_bo, bsize);
    }
  }
  #[cfg(debug_assertions)]
  assert_kept_is_coded(
    fi, ts, cw, &before, decision, bsize, tile_bo, tx_size, tx_types, luma,
    chroma,
  );
  luma_has_coeff | chroma_has_coeff
}

/// Codes a block again without writing it, to check what its search kept.
/// `before` has the contexts from before its coefficients.
#[cfg(debug_assertions)]
fn assert_kept_is_coded<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, before: &BlockContextCheckpoint,
  decision: &PartitionParameters, bsize: BlockSize, tile_bo: TileBlockOffset,
  tx_size: TxSize, tx_types: TxTypes, luma: Option<&CodedPlanes<T>>,
  chroma: Option<&CodedPlanes<T>>,
) {
  let after = cw.bc.checkpoint(&tile_bo, fi.sequence.chroma_sampling);
  cw.bc.rollback(before);
  let rdo_type = RDOType::again(fi);
  let w = &mut WriterCounter::new();
  let mut again = CodedPlanes::default();
  if let Some(luma) = luma {
    let mut limit = TrialLimit::none();
    limit.record = Some(again.begin());
    write_luma_tx_blocks(
      fi,
      ts,
      cw,
      w,
      decision.pred_mode_luma,
      decision.angle_delta.y,
      tile_bo,
      bsize,
      tx_size,
      tx_types,
      false,
      rdo_type,
      true,
      &mut limit,
    );
    let key = (
      decision.pred_mode_luma,
      decision.angle_delta.y,
      decision.filter_intra,
      decision.sidx,
    );
    again.finish(key, &ts.rec, 0..1, tile_bo, bsize);
    assert!(*luma == again, "the luma kept is not what is coded");
  }
  if let Some(chroma) = chroma {
    let mut limit = TrialLimit::none();
    limit.record = Some(again.begin());
    write_chroma_tx_blocks(
      fi,
      ts,
      cw,
      w,
      decision.pred_mode_chroma,
      decision.angle_delta.uv,
      tile_bo,
      bsize,
      tx_size,
      false,
      decision.pred_cfl_params,
      rdo_type,
      true,
      &mut limit,
    );
    let key = (
      decision.pred_mode_chroma,
      decision.angle_delta.uv,
      None,
      decision.sidx,
    );
    again.finish(key, &ts.rec, 1..3, tile_bo, bsize);
    assert!(*chroma == again, "the chroma kept is not what is coded");
  }
  cw.bc.rollback(&after);
}

/// Writes what a block says of itself between its CDEF index and its
/// coefficients.
///
/// # Panics
///
/// - If chroma from luma is chosen for a block size that does not allow it
pub fn write_block_modes<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w: &mut W, luma_mode: PredictionMode,
  chroma_mode: PredictionMode, angle_delta: AngleDelta, bsize: BlockSize,
  tile_bo: TileBlockOffset, skip: bool, cfl: CFLParams, tx_size: TxSize,
) {
  if mem::take(&mut cw.bc.delta_q_due) {
    // A superblock that is one block without coefficients has no use for one.
    let whole = bsize == BlockSize::BLOCK_64X64;
    if let Some(delta_q) = fi.delta_q.as_ref().filter(|_| !(whole && skip)) {
      let qidx = delta_q.at(ts.to_frame_block_offset(tile_bo)).qidx;
      let change = i32::from(qidx) - i32::from(cw.bc.current_qidx);
      cw.write_delta_qindex(w, change >> delta_q.res_log2);
      cw.bc.current_qidx = qidx;
    }
  }

  let PlaneConfig { xdec, ydec, .. } = ts.input.planes[1].cfg;
  if skip {
    cw.bc.reset_skip_context(
      tile_bo,
      bsize,
      xdec,
      ydec,
      fi.sequence.chroma_sampling,
    );
  }
  cw.bc.blocks.set_block_size(tile_bo, bsize);
  cw.bc.blocks.set_mode(tile_bo, bsize, luma_mode);
  cw.bc.blocks.set_tx_size(tile_bo, bsize, tx_size);

  cw.write_intra_mode_kf(w, tile_bo, luma_mode);

  // By area, as the specification orders its sizes: 4x16 and 16x4 have it.
  let has_angle_delta = bsize.area() >= BlockSize::BLOCK_8X8.area();
  if luma_mode.is_directional() && has_angle_delta {
    cw.write_angle_delta(w, angle_delta.y, luma_mode);
  }
  if has_chroma(tile_bo, bsize, xdec, ydec, fi.sequence.chroma_sampling) {
    cw.write_intra_uv_mode(w, chroma_mode, luma_mode, bsize);
    if chroma_mode.is_cfl() {
      assert!(bsize.cfl_allowed());
      cw.write_cfl_alphas(w, cfl);
    }
    if chroma_mode.is_directional() && has_angle_delta {
      cw.write_angle_delta(w, angle_delta.uv, chroma_mode);
    }
  }

  let has_palette = allow_palette(bsize);
  if has_palette {
    cw.write_palette_mode_info(
      w,
      bsize,
      tile_bo,
      luma_mode,
      chroma_mode,
      has_chroma(tile_bo, bsize, xdec, ydec, fi.sequence.chroma_sampling),
      fi.sequence.bit_depth,
    );
  }
  if fi.sequence.enable_filter_intra
    && luma_mode == PredictionMode::DC_PRED
    && FilterIntraMode::allowed(bsize)
    && cw.bc.palette(tile_bo).size[0] == 0
  {
    cw.write_filter_intra(w, bsize);
  }
  if has_palette {
    write_palette_tokens(fi, ts, cw, w, bsize, tile_bo);
  }

  // write tx_size here
  if fi.tx_mode_select {
    if bsize > BlockSize::BLOCK_4X4 {
      cw.write_tx_size_intra(w, tile_bo, bsize, tx_size);
    }
    cw.bc.update_tx_size_context(tile_bo, bsize, tx_size);
  }

  for y in 0..bsize.height_mi() {
    if tile_bo.0.y + y >= ts.mi_height {
      continue;
    }
    for x in 0..bsize.width_mi() {
      if tile_bo.0.x + x >= ts.mi_width {
        continue;
      }
      let bi = &mut ts.coded_block_info[tile_bo.0.y + y][tile_bo.0.x + x];
      bi.luma_mode = luma_mode;
      bi.chroma_mode = chroma_mode;
    }
  }
}

/// The part of a plane that a palette of the block at `tile_bo` covers.
fn palette_dims<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, bsize: BlockSize,
  tile_bo: TileBlockOffset, plane: usize,
) -> BlockDims {
  let PlaneConfig { xdec, ydec, .. } = ts.input.planes[plane].cfg;
  let frame_bo = ts.to_frame_block_offset(tile_bo);
  palette::block_dims(bsize, plane, xdec, ydec, frame_bo, fi.w_in_b, fi.h_in_b)
}

/// Writes the colour index maps of the planes with a palette.
// libaom: pack_map_tokens; AV1: palette_tokens
fn write_palette_tokens<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, cw: &mut ContextWriter,
  w: &mut W, bsize: BlockSize, tile_bo: TileBlockOffset,
) {
  let palette = cw.bc.palette(tile_bo);
  let planes = &ts.input_tile.planes;
  for (plane_type, &n) in palette.size.iter().enumerate() {
    if n == 0 {
      continue;
    }
    let dims = palette_dims(fi, ts, bsize, tile_bo, plane_type);
    let origin = tile_bo.plane_offset(&ts.input.planes[plane_type].cfg);
    let planes: &[_] =
      if plane_type == 0 { &[&planes[0]] } else { &[&planes[1], &planes[2]] };
    let mut map = [0u8; 64 * 64];
    palette::color_map(
      planes,
      origin.x as usize,
      origin.y as usize,
      dims,
      &palette,
      &mut map,
    );
    cw.write_palette_tokens(w, plane_type, n as usize, &map, dims);
  }
}

/// Samples of the block at `tile_bo` that a palette of luma, or of both
/// chroma planes with the values interleaved, would cover.
pub fn palette_samples<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, bsize: BlockSize,
  tile_bo: TileBlockOffset, chroma: bool,
) -> Vec<i16> {
  let plane = chroma as usize;
  let dims = palette_dims(fi, ts, bsize, tile_bo, plane);
  let origin = tile_bo.plane_offset(&ts.input.planes[plane].cfg);
  let planes = &ts.input_tile.planes;
  let planes: &[_] =
    if chroma { &[&planes[1], &planes[2]] } else { &[&planes[0]] };
  let mut data = Vec::with_capacity(planes.len() * dims.rows * dims.cols);
  palette::gather(
    planes,
    origin.x as usize,
    origin.y as usize,
    dims,
    &mut data,
  );
  data
}

/// # Panics
///
/// - If attempting to encode a lossless block (not yet supported)
pub fn write_tx_blocks<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w: &mut W, luma_mode: PredictionMode,
  chroma_mode: PredictionMode, angle_delta: AngleDelta,
  tile_bo: TileBlockOffset, bsize: BlockSize, tx_size: TxSize,
  tx_types: TxTypes, skip: bool, cfl: CFLParams, rdo_type: RDOType,
  need_recon_pixel: bool, limit: &mut TrialLimit<T>,
) -> (bool, ScaledDistortion) {
  let (luma_has_coeff, mut tx_dist) = write_luma_tx_blocks(
    fi,
    ts,
    cw,
    w,
    luma_mode,
    angle_delta.y,
    tile_bo,
    bsize,
    tx_size,
    tx_types,
    skip,
    rdo_type,
    need_recon_pixel,
    limit,
  );
  if limit.exceeded {
    return (luma_has_coeff, tx_dist);
  }
  let (chroma_has_coeff, chroma_tx_dist) = write_chroma_tx_blocks(
    fi,
    ts,
    cw,
    w,
    chroma_mode,
    angle_delta.uv,
    tile_bo,
    bsize,
    tx_size,
    skip,
    cfl,
    rdo_type,
    need_recon_pixel,
    limit,
  );
  tx_dist += chroma_tx_dist;
  (luma_has_coeff | chroma_has_coeff, tx_dist)
}

/// # Panics
///
/// - If attempting to encode a lossless block (not yet supported)
pub fn write_luma_tx_blocks<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w: &mut W, luma_mode: PredictionMode,
  angle_delta: i8, tile_bo: TileBlockOffset, bsize: BlockSize,
  tx_size: TxSize, tx_types: TxTypes, skip: bool, rdo_type: RDOType,
  need_recon_pixel: bool, limit: &mut TrialLimit<T>,
) -> (bool, ScaledDistortion) {
  let bw = bsize.width_mi() / tx_size.width_mi();
  let bh = bsize.height_mi() / tx_size.height_mi();

  let mut partition_has_coeff: bool = false;
  let mut tx_dist = ScaledDistortion::zero();

  for by in 0..bh {
    for bx in 0..bw {
      let (has_coeff, dist) = write_luma_tx_block(
        fi,
        ts,
        cw,
        w,
        luma_mode,
        angle_delta,
        tile_bo,
        bsize,
        tx_size,
        tx_types.get(by * bw + bx),
        (bx, by),
        skip,
        rdo_type,
        need_recon_pixel,
        limit,
      );
      partition_has_coeff |= has_coeff;
      tx_dist += dist;
      if limit.exceeded {
        return (partition_has_coeff, tx_dist);
      }
    }
  }

  (partition_has_coeff, tx_dist)
}

/// Codes the luma transform block `(bx, by)` of a block, counted in transform
/// blocks. Does nothing for one outside the tile.
///
/// # Panics
///
/// - If attempting to encode a lossless block (not yet supported)
pub(crate) fn write_luma_tx_block<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w: &mut W, luma_mode: PredictionMode,
  angle_delta: i8, tile_bo: TileBlockOffset, bsize: BlockSize,
  tx_size: TxSize, tx_type: TxType, (bx, by): (usize, usize), skip: bool,
  rdo_type: RDOType, need_recon_pixel: bool, limit: &mut TrialLimit<T>,
) -> (bool, ScaledDistortion) {
  let qidx = get_qidx(fi, ts, cw, tile_bo);
  let PaletteInfo { size: palette_size, .. } = cw.bc.palette(tile_bo);

  // TODO: Lossless is not yet supported.
  if !skip {
    assert_ne!(qidx, 0);
  }

  let tx_bo = TileBlockOffset(BlockOffset {
    x: tile_bo.0.x + bx * tx_size.width_mi(),
    y: tile_bo.0.y + by * tx_size.height_mi(),
  });
  if tx_bo.0.x >= ts.mi_width || tx_bo.0.y >= ts.mi_height {
    return (false, ScaledDistortion::zero());
  }
  if (bx, by) == (0, 0) {
    ts.qc.update(qidx, tx_size, fi.sequence.bit_depth, fi.dc_delta_q[0], 0);
  }
  let po = tx_bo.plane_offset(&ts.input.planes[0].cfg);
  encode_tx_block(
    fi,
    ts,
    cw,
    w,
    0,
    tile_bo,
    bx,
    by,
    tx_bo,
    luma_mode,
    tx_size,
    tx_type,
    bsize,
    po,
    skip,
    qidx,
    &[],
    if palette_size[0] > 0 {
      IntraParam::Palette
    } else if let Some(filter) = cw.bc.filter_intra {
      IntraParam::Filter(filter)
    } else {
      IntraParam::AngleDelta(angle_delta)
    },
    rdo_type,
    need_recon_pixel,
    limit,
  )
}

/// Does nothing for a block without chroma of its own. `tx_size` is that of
/// luma, which chroma from luma reads.
///
/// # Panics
///
/// - If attempting to encode a lossless block (not yet supported)
pub fn write_chroma_tx_blocks<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w: &mut W, chroma_mode: PredictionMode,
  angle_delta: i8, tile_bo: TileBlockOffset, bsize: BlockSize,
  tx_size: TxSize, skip: bool, cfl: CFLParams, rdo_type: RDOType,
  need_recon_pixel: bool, limit: &mut TrialLimit<T>,
) -> (bool, ScaledDistortion) {
  let mut partition_has_coeff: bool = false;
  let mut tx_dist = ScaledDistortion::zero();
  let PlaneConfig { xdec, ydec, .. } = ts.input.planes[1].cfg;
  if fi.sequence.chroma_sampling == ChromaSampling::Cs400
    || !has_chroma(tile_bo, bsize, xdec, ydec, fi.sequence.chroma_sampling)
  {
    return (partition_has_coeff, tx_dist);
  };

  let bw = bsize.width_mi() / tx_size.width_mi();
  let bh = bsize.height_mi() / tx_size.height_mi();
  let qidx = get_qidx(fi, ts, cw, tile_bo);
  let PaletteInfo { size: palette_size, .. } = cw.bc.palette(tile_bo);
  if !skip {
    assert_ne!(qidx, 0);
  }
  let mut ac = Aligned::<[MaybeUninit<i16>; 32 * 32]>::uninit_array();

  let uv_tx_size = bsize.largest_chroma_tx_size(xdec, ydec);

  // Chroma is never less than 4 samples wide or high.
  let bw_uv =
    ((bw * tx_size.width_mi()) >> xdec).max(1) / uv_tx_size.width_mi();
  let bh_uv =
    ((bh * tx_size.height_mi()) >> ydec).max(1) / uv_tx_size.height_mi();

  let ac_data = if chroma_mode.is_cfl() && limit.known.is_none() {
    luma_ac(&mut ac.data, ts, tile_bo, bsize, tx_size, fi)
  } else {
    [].as_slice()
  };

  let uv_tx_type = if uv_tx_size.width() >= 32 || uv_tx_size.height() >= 32 {
    TxType::DCT_DCT
  } else {
    uv_intra_mode_to_tx_type_context(chroma_mode)
  };

  for p in 1..3 {
    ts.qc.update(
      qidx,
      uv_tx_size,
      fi.sequence.bit_depth,
      fi.dc_delta_q[p],
      fi.ac_delta_q[p],
    );
    let alpha = cfl.alpha(p - 1);
    for by in 0..bh_uv {
      for bx in 0..bw_uv {
        let tx_bo = TileBlockOffset(BlockOffset {
          x: tile_bo.0.x + ((bx * uv_tx_size.width_mi()) << xdec)
            - ((bw * tx_size.width_mi() == 1) as usize) * xdec,
          y: tile_bo.0.y + ((by * uv_tx_size.height_mi()) << ydec)
            - ((bh * tx_size.height_mi() == 1) as usize) * ydec,
        });

        let mut po = tile_bo.plane_offset(&ts.input.planes[p].cfg);
        po.x += (bx * uv_tx_size.width()) as isize;
        po.y += (by * uv_tx_size.height()) as isize;
        let (has_coeff, dist) = encode_tx_block(
          fi,
          ts,
          cw,
          w,
          p,
          tile_bo,
          bx,
          by,
          tx_bo,
          chroma_mode,
          uv_tx_size,
          uv_tx_type,
          bsize,
          po,
          skip,
          qidx,
          ac_data,
          if chroma_mode.is_cfl() {
            IntraParam::Alpha(alpha)
          } else if palette_size[1] > 0 {
            IntraParam::Palette
          } else {
            IntraParam::AngleDelta(angle_delta)
          },
          rdo_type,
          need_recon_pixel,
          limit,
        );
        partition_has_coeff |= has_coeff;
        tx_dist += dist;
        if limit.exceeded {
          return (partition_has_coeff, tx_dist);
        }
      }
    }
    if let (1, Some(chroma)) = (p, &mut limit.chroma) {
      let first = compute_chroma_distortion(fi, ts, bsize, tile_bo, p);
      if chroma.exceeded(fi, w.tell_frac(), first) {
        limit.exceeded = true;
        return (partition_has_coeff, tx_dist);
      }
    }
  }

  (partition_has_coeff, tx_dist)
}

#[cfg(test)]
thread_local! {
  /// How often this thread coded a block whose luma is filtered.
  pub(crate) static FILTERED_BLOCKS: std::cell::Cell<usize> =
    const { std::cell::Cell::new(0) };
  /// How often this thread searched a frame whose blocks of 64x64 then name
  /// their strengths of CDEF.
  pub(crate) static NAMED_CDEF_STRENGTHS: std::cell::Cell<usize> =
    const { std::cell::Cell::new(0) };
  /// How many restoration units have a Wiener filter and how many a
  /// self-guided one, of the frames this thread chose them for.
  pub(crate) static RESTORED_UNITS: std::cell::Cell<[usize; 2]> =
    const { std::cell::Cell::new([0; 2]) };
  /// How many blocks this thread coded with transform types that differ, of
  /// the picture and of its search.
  pub(crate) static MIXED_TRANSFORMS: std::cell::Cell<usize> =
    const { std::cell::Cell::new(0) };
  /// How many blocks this thread coded in each extended partition, from
  /// `PARTITION_HORZ_A` on. Those of a search that lost are not counted.
  pub(crate) static EXTENDED_PARTITIONS: std::cell::Cell<[usize; 6]> =
    const { std::cell::Cell::new([0; 6]) };
  /// How many blocks the full search of this thread gave up, as they cost
  /// more than they may.
  pub(crate) static BLOCKS_GIVEN_UP: std::cell::Cell<usize> =
    const { std::cell::Cell::new(0) };
}

/// Codes a block as its search decided. Nothing around the block has changed
/// since, or it was coded again as it was.
pub fn encode_block_with_modes<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w_pre_cdef: &mut W, w_post_cdef: &mut W,
  bsize: BlockSize, tile_bo: TileBlockOffset,
  mode_decision: &PartitionParameters,
) {
  if crate::av1::enc::quick::code(
    fi,
    ts,
    cw,
    w_pre_cdef,
    w_post_cdef,
    bsize,
    tile_bo,
    mode_decision,
  ) {
    return;
  }
  let mut skip = mode_decision.skip;
  let mut cdef_coded = cw.bc.cdef_coded;

  // Set correct segmentation ID before encoding and before
  // rdo_tx_size_type().
  cw.bc.blocks.set_segmentation_idx(tile_bo, bsize, mode_decision.sidx);
  cw.bc.set_palette(tile_bo, bsize, &mode_decision.palette);
  cw.bc.filter_intra = mode_decision.filter_intra;
  #[cfg(test)]
  if mode_decision.filter_intra.is_some() {
    FILTERED_BLOCKS.set(FILTERED_BLOCKS.get() + 1);
  }

  let (tx_size, tx_types) = if !mode_decision.skip && !mode_decision.has_coeff
  {
    skip = true;
    if fi.config.speed_settings.partition.extended {
      // A block is predicted one transform block at a time, so without
      // coefficients it is still what the search weighed only at the size
      // the search chose. A long part of an extended partition predicted
      // whole can be far from it.
      (mode_decision.tx_size, mode_decision.tx_types)
    } else {
      let mode_luma = mode_decision.pred_mode_luma;
      rdo_tx_size_type(fi, ts, cw, bsize, tile_bo, mode_luma, skip)
    }
  } else {
    (mode_decision.tx_size, mode_decision.tx_types)
  };
  #[cfg(test)]
  if tx_types.differ() {
    MIXED_TRANSFORMS.set(MIXED_TRANSFORMS.get() + 1);
  }
  #[cfg(test)]
  {
    use crate::av1::enc::mode_search::{is_of_its_own, CHROMA_OF_ITS_OWN};
    let PartitionParameters { pred_mode_chroma, pred_mode_luma, .. } =
      *mode_decision;
    if is_of_its_own(pred_mode_chroma, pred_mode_luma) {
      CHROMA_OF_ITS_OWN.set(CHROMA_OF_ITS_OWN.get() + 1);
    }
  }

  cdef_coded = encode_block_pre_cdef(
    &fi.sequence,
    ts,
    cw,
    if cdef_coded { w_post_cdef } else { w_pre_cdef },
    bsize,
    tile_bo,
    skip,
  );
  let kept = ts.kept.take(tile_bo, bsize);
  encode_block_post_cdef(
    fi,
    ts,
    cw,
    if cdef_coded { w_post_cdef } else { w_pre_cdef },
    mode_decision,
    bsize,
    tile_bo,
    skip,
    tx_size,
    tx_types,
    kept.as_deref(),
    None,
    None,
  );
  ts.kept.put(tile_bo, bsize, kept);
}

/// Tells the contexts how a square block is divided.
fn update_partition_context(
  cw: &mut ContextWriter, bsize: BlockSize, tile_bo: TileBlockOffset,
  partition: PartitionType,
) {
  if partition.is_extended() {
    cw.bc.update_extended_partition_context(tile_bo, bsize, partition);
  } else if bsize >= BlockSize::BLOCK_8X8
    && (bsize == BlockSize::BLOCK_8X8
      || partition != PartitionType::PARTITION_SPLIT)
  {
    let subsize = bsize.subsize(partition).unwrap();
    cw.bc.update_partition_context(tile_bo, subsize, bsize);
  }
}

/// Codes square blocks again as their search left them.
fn encode_again<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w_pre_cdef: &mut W, w_post_cdef: &mut W,
  blocks: &[CodedBlock],
) {
  for &CodedBlock { bo, bsize, partition, ref modes } in blocks {
    if bsize >= BlockSize::BLOCK_8X8 {
      let w: &mut W = if cw.bc.cdef_coded { w_post_cdef } else { w_pre_cdef };
      cw.write_partition(w, bo, partition, bsize);
    }
    if partition.is_extended() {
      ts.partition = partition;
    }
    for mode in modes {
      encode_block_with_modes(
        fi,
        ts,
        cw,
        w_pre_cdef,
        w_post_cdef,
        mode.bsize,
        mode.bo,
        mode,
      );
    }
    ts.partition = PartitionType::PARTITION_NONE;
    update_partition_context(cw, bsize, bo, partition);
  }
}

/// The cost of the block at `tile_bo` in the extended partition `shape`, and
/// how each part is coded. The cost is infinite once it reaches `limit`, and
/// the parts that are left are then missing. `first` is what is known of the
/// first part. With `bounded`, a part is given up once it alone does.
fn search_extended_partition<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w_pre_cdef: &mut W, w_post_cdef: &mut W,
  shape: PartitionType, bsize: BlockSize, tile_bo: TileBlockOffset,
  limit: f64, bounded: bool, mut first: Option<PartitionParameters>,
) -> (f64, ArrayVec<PartitionParameters, 4>) {
  let w: &mut W = if cw.bc.cdef_coded { w_post_cdef } else { w_pre_cdef };
  let tell = w.tell_frac();
  cw.write_partition(w, tile_bo, shape, bsize);
  let mut cost =
    compute_rd_cost(fi, w.tell_frac() - tell, ScaledDistortion::zero());

  let mut modes = ArrayVec::new();
  let mut parts = shape.parts(tile_bo, bsize);
  parts.retain(|(bo, _)| bo.0.x < ts.mi_width && bo.0.y < ts.mi_height);
  ts.partition = shape;
  for (i, &(bo, size)) in parts.iter().enumerate() {
    let left = if bounded { limit - cost } else { f64::MAX };
    if left <= 0. {
      cost = f64::INFINITY;
      break;
    }
    let mode = first
      .take()
      .unwrap_or_else(|| rdo_mode_decision(fi, ts, cw, size, bo, left));
    if bounded && mode.rd_cost >= left {
      #[cfg(test)]
      BLOCKS_GIVEN_UP.set(BLOCKS_GIVEN_UP.get() + 1);
      cost = f64::INFINITY;
      break;
    }
    cost += mode.rd_cost;
    modes.push(mode);
    if cost >= limit {
      cost = f64::INFINITY;
      break;
    }
    // The next part is predicted from this one.
    if i + 1 < parts.len() {
      encode_block_with_modes(
        fi,
        ts,
        cw,
        w_pre_cdef,
        w_post_cdef,
        size,
        bo,
        &modes[i],
      );
    }
  }
  ts.partition = PartitionType::PARTITION_NONE;
  (cost, modes)
}

/// Codes the block at `tile_bo` in the cheapest way found.
///
/// One that costs `budget` or more is of no use to the caller: it is left
/// uncoded, with an infinite cost.
fn encode_partition_bottomup<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w_pre_cdef: &mut W, w_post_cdef: &mut W,
  bsize: BlockSize, tile_bo: TileBlockOffset, budget: f64,
) -> PartitionGroupParameters {
  let mut rd_cost = f64::MAX;
  let mut best_rd = f64::MAX;
  let mut rdo_output = PartitionGroupParameters {
    rd_cost,
    part_type: PartitionType::PARTITION_INVALID,
    part_modes: ArrayVec::new(),
    whole: 0.,
    coded: Vec::new(),
    #[cfg(test)]
    extended: [0; 6],
  };

  if tile_bo.0.x >= ts.mi_width || tile_bo.0.y >= ts.mi_height {
    return rdo_output;
  }

  let quick = crate::av1::enc::quick::applies(fi, bsize);
  // libaom: use_best_rd_for_pruning
  let bounded = fi.config.speed_settings.partition.bounded_blocks
    && fi.config.speed_settings.prediction.wide_mode_search
    && !quick;
  if bounded && budget <= 0. {
    rdo_output.rd_cost = f64::INFINITY;
    return rdo_output;
  }

  let is_square = bsize.is_sqr();
  let hbs = bsize.width_mi() / 2;
  let has_cols = tile_bo.0.x + hbs < ts.mi_width;
  let has_rows = tile_bo.0.y + hbs < ts.mi_height;
  let is_straddle_x = tile_bo.0.x + bsize.width_mi() > ts.mi_width;
  let is_straddle_y = tile_bo.0.y + bsize.height_mi() > ts.mi_height;

  assert!(fi.partition_range.max <= BlockSize::BLOCK_64X64);

  let must_split =
    is_square && (bsize > fi.partition_range.max || !has_cols || !has_rows);

  let screening = fi.config.speed_settings.screening;
  let split_8x8 = screening.and_then(|s| s.split_8x8);
  let full_chroma = matches!(
    fi.sequence.chroma_sampling,
    ChromaSampling::Cs444 | ChromaSampling::Cs400
  );
  let halve_8x8 = screening.and_then(|s| s.halve_8x8).filter(|_| full_chroma);
  let halve_16x16 =
    screening.and_then(|s| s.halve_16x16).filter(|_| full_chroma);
  let min = if split_8x8.is_some() || halve_8x8.is_some() {
    BlockSize::BLOCK_4X4
  } else {
    fi.partition_range.min
  };
  let can_split = (bsize > min && is_square) || must_split;
  let shape = if quick && !must_split && can_split {
    if is_straddle_x || is_straddle_y {
      crate::av1::enc::quick::Shape::Split
    } else {
      crate::av1::enc::quick::shape(fi, ts, bsize, tile_bo)
    }
  } else {
    crate::av1::enc::quick::Shape::Open
  };
  let must_split = must_split || shape == crate::av1::enc::quick::Shape::Split;
  let mut can_split =
    can_split && shape != crate::av1::enc::quick::Shape::Whole;
  let (mut in_halves, mut in_quarters) = (false, true);

  assert!(bsize >= BlockSize::BLOCK_8X8 || !can_split);

  let mut best_partition = PartitionType::PARTITION_INVALID;

  let cw_checkpoint = cw.checkpoint(&tile_bo, fi.sequence.chroma_sampling);
  let w_pre_checkpoint = w_pre_cdef.checkpoint();
  let w_post_checkpoint = w_post_cdef.checkpoint();

  let extended = fi.config.speed_settings.partition.extended
    && can_split
    && !must_split
    && !quick
    && bsize >= BlockSize::BLOCK_16X16;
  // The quarters then come first, and are coded again if they stay the best.
  let by_costs = fi.config.speed_settings.partition.prune_by_costs
    && can_split
    && !must_split
    && !quick;
  let mut half_costs = [[0.; 2]; 2];
  let mut quarter_costs = [0.; 4];
  // How the quarters are coded, and whether that is what was coded last.
  let mut quarters = Vec::new();
  let mut quarters_stand = false;
  // What the extended partitions go by: the cost of the whole block and of its
  // halves, and the first part of each partition.
  let mut square_cost = f64::MAX;
  let mut halves = [partition_shapes::Halves::default(); 2];
  let mut first_parts: [Option<PartitionParameters>;
    PartitionType::PARTITION_HORZ_A as usize + 1] = Default::default();

  // Code the whole block
  if !must_split {
    let cost = if bsize >= BlockSize::BLOCK_8X8 && is_square && !quick {
      let w: &mut W = if cw.bc.cdef_coded { w_post_cdef } else { w_pre_cdef };
      let tell = w.tell_frac();
      cw.write_partition(w, tile_bo, PartitionType::PARTITION_NONE, bsize);
      compute_rd_cost(fi, w.tell_frac() - tell, ScaledDistortion::zero())
    } else {
      0.0
    };

    let most = if quick {
      budget
    } else if bounded {
      budget - cost
    } else {
      f64::MAX
    };
    let mode_decision = if bounded && most <= 0. {
      None
    } else {
      let mode = rdo_mode_decision(fi, ts, cw, bsize, tile_bo, most);
      let given_up = (quick || bounded) && mode.rd_cost >= most;
      #[cfg(test)]
      if given_up && bounded {
        BLOCKS_GIVEN_UP.set(BLOCKS_GIVEN_UP.get() + 1);
      }
      (!given_up).then_some(mode)
    };
    if mode_decision.is_none() && (quick || !can_split) {
      // What contains the block is cheaper whole. Nothing is coded, which
      // no rounding of the sum of the costs may hide.
      rdo_output.rd_cost = f64::INFINITY;
      return rdo_output;
    }

    if quick && bsize == BlockSize::BLOCK_8X8 && can_split {
      if let (Some(q), Some(screening)) = (&ts.quick, &screening) {
        let eob = q.luma_eob(bsize, tile_bo);
        let divide = q.may_divide(screening);
        in_halves = divide && halve_8x8.is_some_and(|most| eob > most);
        in_quarters = divide
          && match split_8x8 {
            Some(most) => eob > most,
            None => halve_8x8.is_none(),
          };
      }
      can_split = in_halves || in_quarters;
    }
    if quick && bsize == BlockSize::BLOCK_16X16 && can_split {
      in_halves = halve_16x16.is_some_and(|most| {
        ts.quick.as_ref().is_some_and(|q| q.luma_eob(bsize, tile_bo) > most)
      });
    }

    if let Some(mode_decision) = &mode_decision {
      rd_cost = mode_decision.rd_cost + cost;
      // The search of a square block adds the cost of the partition as well.
      square_cost = mode_decision.rd_cost - cost;
      rdo_output.whole = square_cost;

      best_partition = PartitionType::PARTITION_NONE;
      best_rd = rd_cost;
      rdo_output.part_modes.push(mode_decision.clone());
    }

    if let Some(mode_decision) = mode_decision.filter(|_| !can_split) {
      if best_rd >= budget {
        rdo_output.rd_cost = f64::INFINITY;
        return rdo_output;
      }
      if quick && is_square && bsize >= BlockSize::BLOCK_8X8 {
        let w: &mut W =
          if cw.bc.cdef_coded { w_post_cdef } else { w_pre_cdef };
        cw.write_partition(w, tile_bo, PartitionType::PARTITION_NONE, bsize);
      }
      encode_block_with_modes(
        fi,
        ts,
        cw,
        w_pre_cdef,
        w_post_cdef,
        bsize,
        tile_bo,
        &mode_decision,
      );
    }
  } // if !must_split

  let mut early_exit = false;

  // Test all partition types other than PARTITION_NONE by comparing their RD costs
  if can_split {
    debug_assert!(is_square);

    let mut partition_types = ArrayVec::<PartitionType, 9>::new();
    if !crate::av1::enc::quick::applies(fi, BlockSize::BLOCK_16X16)
      && (bsize
        <= fi
          .config
          .speed_settings
          .partition
          .non_square_partition_max_threshold
        || extended
        || is_straddle_x
        || is_straddle_y)
    {
      if has_cols {
        partition_types.push(PartitionType::PARTITION_HORZ);
      }
      if !(fi.sequence.chroma_sampling == ChromaSampling::Cs422) && has_rows {
        partition_types.push(PartitionType::PARTITION_VERT);
      }
    }
    if in_halves {
      partition_types.push(PartitionType::PARTITION_HORZ);
      partition_types.push(PartitionType::PARTITION_VERT);
    }
    if by_costs && in_quarters {
      partition_types.insert(0, PartitionType::PARTITION_SPLIT);
    }
    if extended {
      use PartitionType::*;
      let PlaneConfig { xdec, ydec, .. } = ts.input.planes[1].cfg;
      let shapes = [
        PARTITION_HORZ_A,
        PARTITION_HORZ_B,
        PARTITION_VERT_A,
        PARTITION_VERT_B,
        PARTITION_HORZ_4,
        PARTITION_VERT_4,
      ];
      partition_types.extend(shapes.into_iter().filter(|shape| {
        fi.sequence.chroma_sampling == ChromaSampling::Cs400
          || shape.allows_chroma(bsize, xdec, ydec)
      }));
    }
    // The split comes last: where it wins, the block is coded already.
    if in_quarters && !by_costs {
      partition_types.push(PartitionType::PARTITION_SPLIT);
    }

    let both = [PartitionType::PARTITION_HORZ, PartitionType::PARTITION_VERT]
      .iter()
      .all(|half| partition_types.contains(half));
    let source = Area::BlockStartingAt { bo: tile_bo.0 };
    // Which halves are worth dividing again, and which strips a search.
    let mut worth_dividing = None;
    let mut worth_strips = None;
    let mut whole_is_enough = false;

    for partition in partition_types {
      // (!has_rows || !has_cols) --> must_split
      debug_assert!((has_rows && has_cols) || must_split);
      // (!has_rows && has_cols) --> partition != PartitionType::PARTITION_VERT
      debug_assert!(
        has_rows || !has_cols || (partition != PartitionType::PARTITION_VERT)
      );
      // (has_rows && !has_cols) --> partition != PartitionType::PARTITION_HORZ
      debug_assert!(
        !has_rows || has_cols || (partition != PartitionType::PARTITION_HORZ)
      );
      // (!has_rows && !has_cols) --> partition == PartitionType::PARTITION_SPLIT
      debug_assert!(
        has_rows || has_cols || (partition == PartitionType::PARTITION_SPLIT)
      );

      if whole_is_enough {
        break;
      }
      let [horizontal, vertical] = &halves;
      if partition.is_extended()
        && partition_shapes::skips(
          partition,
          square_cost,
          horizontal,
          vertical,
        )
      {
        continue;
      }
      if by_costs && partition.is_extended() {
        let costs = PartCosts {
          partition: if best_partition == PartitionType::PARTITION_INVALID {
            PartitionType::PARTITION_NONE
          } else {
            best_partition
          },
          best: best_rd.min(budget),
          halves: half_costs,
          quarters: quarter_costs,
        };
        let source = ts.input_tile.planes[0].subregion(source);
        let depth = fi.sequence.bit_depth;
        let worth = if partition < PartitionType::PARTITION_HORZ_4 {
          let first = PartitionType::PARTITION_HORZ_A as usize;
          worth_dividing.get_or_insert_with(|| {
            partition_prune::halves_to_divide(
              &costs, bsize, &source, depth, both,
            )
          })[partition as usize - first]
        } else {
          let first = PartitionType::PARTITION_HORZ_4 as usize;
          worth_strips.get_or_insert_with(|| {
            let least = fi.partition_range.min;
            let shorter = fi.width.min(fi.height);
            partition_prune::strips_to_search(
              &costs, bsize, &source, depth, both, least, shorter,
            )
          })[partition as usize - first]
        };
        if !worth {
          continue;
        }
      }

      cw.rollback(&cw_checkpoint);
      w_pre_cdef.rollback(&w_pre_checkpoint);
      w_post_cdef.rollback(&w_post_checkpoint);
      quarters_stand = false;

      if partition.is_extended() {
        let first = partition_shapes::same_first_part(partition)
          .and_then(|same| first_parts[same as usize].clone());
        let (cost, modes) = search_extended_partition(
          fi,
          ts,
          cw,
          w_pre_cdef,
          w_post_cdef,
          partition,
          bsize,
          tile_bo,
          best_rd.min(budget),
          bounded,
          first,
        );
        if partition == PartitionType::PARTITION_HORZ_A {
          first_parts[partition as usize] = modes.first().cloned();
        }
        if cost < best_rd {
          best_rd = cost;
          best_partition = partition;
          rdo_output.part_modes = modes;
          #[cfg(test)]
          {
            rdo_output.extended = [0; 6];
          }
        }
        continue;
      }

      let subsize = bsize.subsize(partition).unwrap();
      let hbsw = subsize.width_mi(); // Half the block size width in blocks
      let hbsh = subsize.height_mi(); // Half the block size height in blocks
      let mut child_modes = ArrayVec::<PartitionParameters, 4>::new();
      rd_cost = 0.0;

      if bsize >= BlockSize::BLOCK_8X8 {
        let w: &mut W =
          if cw.bc.cdef_coded { w_post_cdef } else { w_pre_cdef };
        let tell = w.tell_frac();
        cw.write_partition(w, tile_bo, partition, bsize);
        rd_cost =
          compute_rd_cost(fi, w.tell_frac() - tell, ScaledDistortion::zero());
      }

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
      #[cfg(test)]
      let mut divided = [0; 6];

      early_exit = false;
      // If either of horz or vert partition types is being tested,
      // two partitioned rectangles, defined in 'partitions', of the current block
      // is passed to encode_partition_bottomup()
      for (i, offset) in partitions.into_iter().enumerate() {
        if offset.0.x >= ts.mi_width || offset.0.y >= ts.mi_height {
          continue;
        }
        // A child that takes the partition past the best is one too many.
        let left = if must_split && !bounded {
          f64::MAX
        } else {
          best_rd.min(budget) - rd_cost
        };
        let mut child_rdo_output = encode_partition_bottomup(
          fi,
          ts,
          cw,
          w_pre_cdef,
          w_post_cdef,
          subsize,
          offset,
          left,
        );
        let cost = child_rdo_output.rd_cost;
        assert!(cost >= 0.0);
        #[cfg(test)]
        for (sum, n) in divided.iter_mut().zip(child_rdo_output.extended) {
          *sum += n;
        }

        if extended && partition != PartitionType::PARTITION_SPLIT {
          let along = usize::from(partition != PartitionType::PARTITION_HORZ);
          let halves = &mut halves[along];
          if bounded && cost == f64::INFINITY {
            // It costs this at least.
            halves.cost += left.max(0.);
          } else {
            let mode = &child_rdo_output.part_modes[0];
            halves.cost += mode.rd_cost;
            halves.empty[halves.searched] = mode.skip || !mode.has_coeff;
            half_costs[along][halves.searched] = mode.rd_cost;
            first_parts[partition as usize]
              .get_or_insert_with(|| mode.clone());
          }
          halves.searched += 1;
        }
        if by_costs && partition == PartitionType::PARTITION_SPLIT {
          quarter_costs[i] = child_rdo_output.whole;
        }
        if partition == PartitionType::PARTITION_SPLIT {
          quarters.append(&mut child_rdo_output.coded);
        }

        if cost != f64::MAX {
          rd_cost += cost;
          if (!must_split || bounded)
            && (rd_cost >= best_rd || rd_cost >= budget)
          {
            assert!(cost != f64::MAX);
            early_exit = true;
            whole_is_enough = by_costs
              && partition == PartitionType::PARTITION_SPLIT
              && best_partition == PartitionType::PARTITION_NONE
              && partition_prune::whole_is_enough(i);
            break;
          } else if partition != PartitionType::PARTITION_SPLIT {
            child_modes.push(child_rdo_output.part_modes[0].clone());
          }
        }
      }

      if !early_exit && rd_cost < best_rd {
        best_rd = rd_cost;
        best_partition = partition;
        #[cfg(test)]
        {
          rdo_output.extended = divided;
        }
        if partition != PartitionType::PARTITION_SPLIT {
          assert!(!child_modes.is_empty());
          rdo_output.part_modes = child_modes;
        } else {
          quarters_stand = true;
        }
      }
    }

    debug_assert!(
      early_exit
        || bounded
        || best_partition != PartitionType::PARTITION_INVALID
    );

    if best_rd >= budget && (!must_split || bounded) {
      rdo_output.rd_cost = f64::INFINITY;
      return rdo_output;
    }

    // If the best partition is not PARTITION_SPLIT, recode it
    if best_partition != PartitionType::PARTITION_SPLIT {
      assert!(!rdo_output.part_modes.is_empty());
      cw.rollback(&cw_checkpoint);
      w_pre_cdef.rollback(&w_pre_checkpoint);
      w_post_cdef.rollback(&w_post_checkpoint);

      assert!(best_partition != PartitionType::PARTITION_NONE || !must_split);
      let subsize = bsize.subsize(best_partition).unwrap();
      if extended {
        ts.kept.forget_parts(bsize);
      }

      if bsize >= BlockSize::BLOCK_8X8 {
        let w: &mut W =
          if cw.bc.cdef_coded { w_post_cdef } else { w_pre_cdef };
        cw.write_partition(w, tile_bo, best_partition, bsize);
      }
      if best_partition.is_extended() {
        ts.partition = best_partition;
      }
      for mode in rdo_output.part_modes.clone() {
        assert!(subsize == mode.bsize || best_partition.is_extended());

        // FIXME: redundant block re-encode
        encode_block_with_modes(
          fi,
          ts,
          cw,
          w_pre_cdef,
          w_post_cdef,
          mode.bsize,
          mode.bo,
          &mode,
        );
      }
      ts.partition = PartitionType::PARTITION_NONE;
    } else if !quarters_stand {
      cw.rollback(&cw_checkpoint);
      w_pre_cdef.rollback(&w_pre_checkpoint);
      w_post_cdef.rollback(&w_post_checkpoint);
      if extended {
        ts.kept.forget_parts(bsize);
      }
      let w: &mut W = if cw.bc.cdef_coded { w_post_cdef } else { w_pre_cdef };
      cw.write_partition(w, tile_bo, best_partition, bsize);
      encode_again(fi, ts, cw, w_pre_cdef, w_post_cdef, &quarters);
    }
  } // if can_split {

  assert!(best_partition != PartitionType::PARTITION_INVALID);

  #[cfg(test)]
  if best_partition.is_extended() {
    let first = PartitionType::PARTITION_HORZ_A as usize;
    rdo_output.extended[best_partition as usize - first] = 1;
  }
  if is_square {
    update_partition_context(cw, bsize, tile_bo, best_partition);
    if fi.config.speed_settings.partition.prune_by_costs {
      let split = best_partition == PartitionType::PARTITION_SPLIT;
      rdo_output.coded.push(CodedBlock {
        bo: tile_bo,
        bsize,
        partition: best_partition,
        modes: if split {
          ArrayVec::new()
        } else {
          rdo_output.part_modes.clone()
        },
      });
      if split {
        rdo_output.coded.append(&mut quarters);
      }
    }
  }

  rdo_output.rd_cost = best_rd;
  rdo_output.part_type = best_partition;
  #[cfg(test)]
  if bsize == BlockSize::BLOCK_64X64 {
    let mut counts = EXTENDED_PARTITIONS.get();
    for (sum, n) in counts.iter_mut().zip(rdo_output.extended) {
      *sum += n;
    }
    EXTENDED_PARTITIONS.set(counts);
  }

  if best_partition != PartitionType::PARTITION_NONE {
    rdo_output.part_modes.clear();
  }
  rdo_output
}

/// The working buffers of a tile that is being coded.
///
/// A thread hands them on to its next tile. Freed and allocated once a tile,
/// they would be left behind wherever the allocator last put them.
struct TileBuffers<T: Pixel> {
  coded_block_info: MiTileState,
  /// The blocks, where nothing reads those of the whole frame.
  blocks: FrameBlocks,
  kept: KeptBlocks<T>,
  coeff_costs: Option<Box<CoeffCosts>>,
  w_pre_cdef: WriterBase<WriterRecorder>,
  w_post_cdef: WriterBase<WriterRecorder>,
  /// Where the superblocks of the tile name their filters, when those are not
  /// known yet.
  places: Option<Vec<FilterPlace>>,
  /// What the bytes of a tile are collected in, with their carries.
  stream: Vec<u16>,
  /// The reconstruction, where the frame has none.
  rec: Option<TileFrame<T>>,
}

impl<T: Pixel> Default for TileBuffers<T> {
  fn default() -> Self {
    TileBuffers {
      coded_block_info: MiTileState::new(0, 0),
      blocks: FrameBlocks::new(0, 0),
      kept: KeptBlocks::default(),
      coeff_costs: None,
      // Room for a busy superblock. What a plain one leaves unused of it is
      // not touched, where growing to it would leave the smaller buffers
      // behind.
      w_pre_cdef: WriterRecorder::with_capacity(1 << 14),
      w_post_cdef: WriterRecorder::with_capacity(1 << 14),
      places: None,
      stream: Vec::with_capacity(1 << 16),
      rec: None,
    }
  }
}

/// The buffers that no tile is using. There are never more of them than tiles
/// were coded at once.
struct BufferPool<T: Pixel>(Mutex<Vec<TileBuffers<T>>>);

impl<T: Pixel> BufferPool<T> {
  const fn new() -> Self {
    BufferPool(Mutex::new(Vec::new()))
  }

  fn take(&self) -> TileBuffers<T> {
    self.0.lock().unwrap().pop().unwrap_or_default()
  }

  fn give_back(&self, buffers: TileBuffers<T>) {
    self.0.lock().unwrap().push(buffers);
  }
}

/// Codes one tile, and returns its bytes and its edges. `tb` are its blocks
/// when those of the frame are kept. `keeps_input` is whether the source is
/// there for the seams between the tiles.
fn code_tile<T: Pixel>(
  fi: &FrameInvariants<T>, pool: &BufferPool<T>, ts: TileStateMut<'_, T>,
  tb: Option<TileBlocksMut<'_>>, keeps_input: bool,
) -> (Vec<u8>, Option<TileEdges<T>>) {
  let mut cdf = CDFContext::new(fi.base_q_idx);
  let mut buffers = pool.take();
  let mut own_rec = buffers.rec.take();
  let mut own_blocks =
    mem::replace(&mut buffers.blocks, FrameBlocks::new(0, 0));
  let w = WriterEncoder::with_buffer(mem::take(&mut buffers.stream));
  let one_tile = fi.sequence.tiling.tile_count() == 1;
  let restore_rec = fi.config.reconstruction && !one_tile;
  let (mut w, edges) = if let Some(mut tb) = tb {
    let mut ts = ts;
    encode_tile(
      fi,
      &mut ts,
      &mut buffers,
      &mut cdf,
      &mut tb,
      w,
      restore_rec,
      keeps_input,
    )
  } else {
    // As long as the reconstruction it gets.
    let mut ts = ts;
    let planes = ts.input.planes.each_ref().map(|p| &p.cfg);
    let rect = ts.superblock_rect();
    let rec = TileFrame::reusing(own_rec.take(), planes, rect);
    ts.rec = own_rec.insert(rec).as_tile_mut();
    own_blocks.reset(ts.mi_width, ts.mi_height);
    encode_tile(
      fi,
      &mut ts,
      &mut buffers,
      &mut cdf,
      &mut own_blocks.as_tile_blocks_mut(),
      w,
      restore_rec,
      keeps_input,
    )
  };
  let tile = w.done();
  buffers.rec = own_rec;
  buffers.blocks = own_blocks;
  buffers.stream = w.into_buffer();
  pool.give_back(buffers);
  (tile, edges)
}

/// Which filters a superblock names.
enum NamedFilter {
  Cdef,
  /// Those of the restoration units that start in it.
  Restoration,
}

/// Where a superblock names filters: before the token at `at` of its tile.
struct FilterPlace {
  at: usize,
  sbo: SuperBlockOffset,
  filter: NamedFilter,
}

/// A tile that is written once the filters of the frame are known.
struct RecordedTile {
  tokens: WriterBase<WriterRecorder>,
  places: Vec<FilterPlace>,
}

impl RecordedTile {
  /// The bytes of the tile.
  fn write(
    self, cdef: Option<&CdefTable>, restoration: Option<&FrameRestoration>,
  ) -> Vec<u8> {
    let Self { tokens, places } = self;
    let mut w = WriterEncoder::with_buffer(Vec::new());
    let mut from = 0;
    let mut coder = RestorationCoder::new();
    for FilterPlace { at, sbo, filter } in places {
      tokens.replay_part(from..at, &mut w);
      match filter {
        // Without a search the frame has one pair of strengths, and no
        // superblock names it.
        NamedFilter::Cdef => {
          if let Some(cdef) = cdef {
            w.literal(cdef.bits, cdef.index(sbo).into());
          }
        }
        NamedFilter::Restoration => {
          if let Some(restoration) = restoration {
            restoration.write_superblock(&mut coder, &mut w, sbo);
          }
        }
      }
      from = at;
    }
    tokens.replay_part(from.., &mut w);
    w.done()
  }
}

/// Codes one tile as [`code_tile`] does, but only records what it writes. Its
/// reconstruction is not filtered.
fn record_tile<T: Pixel>(
  fi: &FrameInvariants<T>, pool: &BufferPool<T>, ctx: TileContextMut<'_, T>,
) -> (RecordedTile, Option<TileEdges<T>>) {
  let TileContextMut { mut ts, mut tb } = ctx;
  let mut cdf = CDFContext::new(fi.base_q_idx);
  let mut buffers = pool.take();
  buffers.places = Some(Vec::new());
  let w = WriterRecorder::with_capacity(0);
  let (tokens, edges) =
    encode_tile(fi, &mut ts, &mut buffers, &mut cdf, &mut tb, w, true, true);
  let places = buffers.places.take().unwrap_or_default();
  pool.give_back(buffers);
  (RecordedTile { tokens, places }, edges)
}

/// A frame whose tiles are coded one by one, each from a picture that holds
/// its samples. Nothing of the frame is there but what the tiles left.
pub(crate) struct TileCoder<T: Pixel> {
  fi: FrameInvariants<T>,
  segmentation: SegmentationState,
  pool: BufferPool<T>,
  coded: Mutex<CodedTiles<T>>,
}

/// What the tiles of a frame that are coded so far have left.
struct CodedTiles<T: Pixel> {
  bytes: TileBytes,
  tallies: DeblockTallies,
  seams: Seams<T>,
}

impl<T: Pixel> TileCoder<T> {
  /// Whether a tile is coded from its own samples and written at once, so
  /// that this can code the frame.
  pub fn applies(fi: &FrameInvariants<T>) -> bool {
    !fi.keeps_frame()
  }

  /// `fi` has its quantizers.
  pub fn new(fi: FrameInvariants<T>) -> Self {
    assert!(Self::applies(&fi));
    let mut segmentation = SegmentationState::default();
    if fi.enable_segmentation {
      let mut fs = Self::state(&fi, segmentation, Picture::empty());
      segmentation_optimize(&fi, &mut fs);
      segmentation = fs.segmentation;
    }
    let coded = Mutex::new(CodedTiles {
      bytes: TileBytes::new(),
      tallies: DeblockTallies::NONE,
      seams: Seams::new(&fi.sequence.tiling),
    });
    Self { fi, segmentation, pool: BufferPool::new(), coded }
  }

  fn state(
    fi: &FrameInvariants<T>, segmentation: SegmentationState,
    input: Picture<T>,
  ) -> FrameState<T> {
    FrameState { segmentation, ..FrameState::with_picture(fi, input) }
  }

  pub fn invariants(&self) -> &FrameInvariants<T> {
    &self.fi
  }

  pub fn tiling(&self) -> &TilingInfo {
    &self.fi.sequence.tiling
  }

  /// Codes the tile at `index` in raster order.
  pub fn code(&self, index: usize, input: Picture<T>) {
    let mut fs = Self::state(&self.fi, self.segmentation, input);
    let ts = self.tiling().tile_state_mut(&mut fs, index);
    let (bytes, edges) = code_tile(&self.fi, &self.pool, ts, None, false);
    let mut coded = self.coded.lock().unwrap();
    coded.bytes.add(index, bytes);
    let Some((tallies, borders)) = edges else { return };
    coded.tallies.add(&tallies);
    let seams = coded.seams.add(index, borders);
    drop(coded);
    // The sides of the tile and of those next to it go with their seam.
    let mut tallies = DeblockTallies::NONE;
    seams.for_each(|seam| seam.tally(&self.fi, None, &mut tallies));
    self.coded.lock().unwrap().tallies.add(&tallies);
  }

  /// The temporal unit, once every tile is coded.
  pub fn finish(self) -> Vec<u8> {
    let Self { fi, segmentation, pool, coded } = self;
    drop(pool);
    let CodedTiles { bytes, tallies, .. } = coded.into_inner().unwrap();
    let planes =
      if fi.sequence.chroma_sampling == ChromaSampling::Cs400 { 1 } else { 3 };
    let mut fs = Self::state(&fi, segmentation, Picture::empty());
    fs.deblock.levels =
      quantizer_deblock_levels(&fi).unwrap_or_else(|| tallies.levels(planes));
    fs.deblock.sharpness = fi.deblock_sharpness();
    bytes.finish(&fi, &mut fs)
  }
}

/// The tiles of a frame in the buffer that becomes its temporal unit. Each is
/// added when it is there, and the headers once all are.
struct TileBytes {
  /// Room for the headers, and then the tiles in raster order, each behind room
  /// for its size.
  data: Vec<u8>,
  lens: Vec<usize>,
  /// Tiles that wait for one before them.
  early: BTreeMap<usize, Vec<u8>>,
}

impl TileBytes {
  /// More than the headers of a frame without metadata take. What is left of it
  /// is room for the caller to put a header of its own before them.
  const HEADERS: usize = 1024;
  /// The most bytes the size of a tile takes.
  const SIZE: usize = 4;

  fn new() -> Self {
    let data = vec![0; Self::HEADERS];
    Self { data, lens: Vec::new(), early: BTreeMap::new() }
  }

  /// Takes the tile at `index` in raster order. They may come in any order.
  fn add(&mut self, index: usize, tile: Vec<u8>) {
    self.early.insert(index, tile);
    while let Some(tile) = self.early.remove(&self.lens.len()) {
      self.data.extend_from_slice(&[0; Self::SIZE]);
      self.data.extend_from_slice(&tile);
      self.lens.push(tile.len());
    }
  }

  fn finish<T: Pixel>(
    self, fi: &FrameInvariants<T>, fs: &mut FrameState<T>,
  ) -> Vec<u8> {
    let Self { mut data, lens, early } = self;
    assert!(early.is_empty() && lens.len() == fi.sequence.tiling.tile_count());
    let headers = frame_headers(fi, fs, &lens, &[]);
    assert!(headers.len() <= Self::HEADERS);
    data[..headers.len()].copy_from_slice(&headers);

    // Every tile moves toward the start, or stays where it is.
    let (mut from, mut to) = (Self::HEADERS, headers.len());
    for (i, &len) in lens.iter().enumerate() {
      let size = tile_size(&lens, i, fs.max_tile_size_bytes);
      from += Self::SIZE;
      let size = size.as_ref().map_or(&[][..], |(bytes, n)| &bytes[..*n]);
      data[to..to + size.len()].copy_from_slice(size);
      to += size.len();
      data.copy_within(from..from + len, to);
      from += len;
      to += len;
    }
    data.truncate(to);
    data
  }
}

/// Codes the tiles of the frame, and returns the bytes of each.
fn encode_tiles<T: Pixel>(
  fi: &FrameInvariants<T>, fs: &mut FrameState<T>,
) -> Vec<Vec<u8>> {
  let planes =
    if fi.sequence.chroma_sampling == ChromaSampling::Cs400 { 1 } else { 3 };
  let ti = fi.sequence.tiling;
  // One tile decides the deblocking of the frame, so it can leave its
  // reconstruction deblocked.
  let one_tile = ti.tile_count() == 1;
  let records_tiles = fi.records_tiles();
  let keep_rec = fi.keeps_frame();
  // Only the filters of the whole frame read its blocks. Without them a tile
  // has its own, for as long as it is coded.
  let mut blocks = if keep_rec {
    FrameBlocks::new(fi.w_in_b, fi.h_in_b)
  } else {
    FrameBlocks::new(0, 0)
  };
  let pool = BufferPool::new();
  let mut recorded = Vec::new();
  let (mut tiles, tile_edges): (Vec<_>, Vec<_>) = if records_tiles {
    let tiles = ti.tile_iter_mut(fs, &mut blocks).collect::<Vec<_>>();
    let record = |ctx| record_tile(fi, &pool, ctx);
    let edges;
    (recorded, edges) = if fi.config.serial {
      tiles.into_iter().map(record).unzip()
    } else {
      tiles.into_par_iter().map(record).unzip()
    };
    (Vec::new(), edges)
  } else if keep_rec {
    let tiles = ti.tile_iter_mut(fs, &mut blocks).collect::<Vec<_>>();
    let code = |ctx: TileContextMut<'_, T>| {
      code_tile(fi, &pool, ctx.ts, Some(ctx.tb), true)
    };
    if fi.config.serial {
      tiles.into_iter().map(code).unzip()
    } else {
      tiles.into_par_iter().map(code).unzip()
    }
  } else {
    let tiles = ti.tile_states_mut(fs);
    let code = |ts| code_tile(fi, &pool, ts, None, true);
    if fi.config.serial {
      tiles.into_iter().map(code).unzip()
    } else {
      tiles.into_par_iter().map(code).unzip()
    }
  };
  drop(pool);

  /* Frame deblocking operates over a single large tile wrapping the
   * frame rather than the frame itself so that deblocking is
   * available inside RDO when needed */
  /* TODO: Don't apply if lossless */
  let levels = quantizer_deblock_levels(fi).unwrap_or_else(|| {
    tally_tiles(fi, tile_edges, &fs.input.as_tile()).levels(planes)
  });
  fs.deblock.levels = levels;
  fs.deblock.sharpness = fi.deblock_sharpness();

  // Unless the filters after it are searched, the loop filters only finish the
  // reconstruction, and the bytes do not depend on it.
  let filtered = one_tile && !records_tiles;
  if keep_rec && !filtered && (levels[0] != 0 || levels[1] != 0) {
    fs.apply_tile_state_mut(|ts| {
      let rec = &mut ts.rec;
      deblock_filter_frame(
        ts.deblock,
        rec,
        &blocks.as_tile_blocks(),
        fi.width,
        fi.height,
        fi.sequence.bit_depth,
        planes,
      );
    });
  }

  if fi.searches_cdef() {
    let cdef = cdef_search::search(fi, &fs.rec, &fs.input.as_tile(), &blocks);
    #[cfg(test)]
    if cdef.bits > 0 {
      NAMED_CDEF_STRENGTHS.set(NAMED_CDEF_STRENGTHS.get() + 1);
    }
    fs.searched_cdef = Some(cdef);
  }

  let restores = fi.sequence.enable_restoration;
  if fi.config.reconstruction || restores {
    // Both CDEF and the restoration read the deblocked frame.
    let deblocked_frame =
      (fi.sequence.enable_cdef || restores).then(|| (*fs.rec).clone());
    if let Some(deblocked_frame) = &deblocked_frame {
      if fi.sequence.enable_cdef {
        let table = fs
          .searched_cdef
          .clone()
          .unwrap_or_else(|| CdefTable::of_quantizer(fi));
        /* TODO: Don't apply if lossless */
        fs.apply_tile_state_mut(|ts| {
          let rec = &mut ts.rec;
          let tb = blocks.as_tile_blocks();
          cdef_filter_tile(fi, deblocked_frame, &tb, &table, rec);
        });
      }
      if restores {
        let source = fs.input.as_tile();
        let restoration =
          lrf_search::search(fi, deblocked_frame, &fs.rec, &source);
        #[cfg(test)]
        {
          let [wiener, guided] = RESTORED_UNITS.get();
          let [more_wiener, more_guided] = restoration.filtered_units();
          RESTORED_UNITS.set([wiener + more_wiener, guided + more_guided]);
        }
        if fi.config.reconstruction && restoration.is_used() {
          let rec = Arc::make_mut(&mut fs.rec);
          restoration.apply(deblocked_frame, rec, fi.sequence.bit_depth);
        }
        fs.restoration = Some(restoration);
      }
    }
  }

  if records_tiles {
    let (cdef, restoration) =
      (fs.searched_cdef.as_ref(), fs.restoration.as_ref());
    let write = |tile: RecordedTile| tile.write(cdef, restoration);
    tiles = if fi.config.serial {
      recorded.into_iter().map(write).collect()
    } else {
      recorded.into_par_iter().map(write).collect()
    };
  }

  tiles
}

/// The tallies of a frame from those of its tiles, whose edges are counted
/// inside them. `input` is the source, unless the borders have it.
fn tally_tiles<T: Pixel>(
  fi: &FrameInvariants<T>, edges: Vec<Option<TileEdges<T>>>,
  input: &Tile<'_, T>,
) -> DeblockTallies {
  let mut tallies = DeblockTallies::NONE;
  let mut seams = Seams::new(&fi.sequence.tiling);
  for (index, (tile, borders)) in edges.into_iter().flatten().enumerate() {
    tallies.add(&tile);
    for seam in seams.add(index, borders) {
      seam.tally(fi, Some(input), &mut tallies);
    }
  }
  tallies
}

/// The size that is written before the tile at `index` in raster order, which
/// the last has not, and how many of the bytes are.
fn tile_size(
  lens: &[usize], index: usize, max_tile_size_bytes: u32,
) -> Option<([u8; 4], usize)> {
  // <https://aomediacodec.github.io/av1-spec/#general-tile-group-obu-syntax>
  let is_last = index + 1 == lens.len();
  let size = u32::try_from(lens[index] - 1).unwrap();
  (!is_last).then(|| (size.to_le_bytes(), max_tile_size_bytes as usize))
}

/// The deblocking tallies of the edges inside a tile, and what the edges it
/// shares with other tiles need.
type TileEdges<T> = (DeblockTallies, TileBorders<T>);

/// Codes one tile, and returns the writer and, where the levels of the frame
/// depend on it, the tile's edges.
///
/// The tile's reconstruction ends up deblocked with the levels that suit the
/// tile, or as it was before the filter when `restore_rec` is set or nothing
/// reads the filtered one. Without `keeps_input` the edges come with the source
/// beside them.
fn encode_tile<'a, T: Pixel, W: Writer + StorageBackend>(
  fi: &FrameInvariants<T>, ts: &'a mut TileStateMut<'_, T>,
  buffers: &mut TileBuffers<T>, fc: &'a mut CDFContext,
  blocks: &'a mut TileBlocksMut<'a>, mut w: W, restore_rec: bool,
  keeps_input: bool,
) -> (W, Option<TileEdges<T>>) {
  // Tiles that wait for a thread hold no working buffers.
  ts.coded_block_info =
    mem::replace(&mut buffers.coded_block_info, MiTileState::new(0, 0));
  ts.coded_block_info.reset(ts.mi_width, ts.mi_height);
  ts.kept = mem::take(&mut buffers.kept);
  ts.kept.forget();
  let TileBuffers { w_pre_cdef, w_post_cdef, places, .. } = buffers;
  let mut tokens = 0;
  let planes =
    if fi.sequence.chroma_sampling == ChromaSampling::Cs400 { 1 } else { 3 };

  let mut bc = BlockContext::new(blocks);
  bc.current_qidx = fi.base_q_idx;
  if fi.config.palette {
    bc.enable_palettes();
  }
  let mut cw = ContextWriter::new(fc, bc);
  cw.coeff_costs = buffers.coeff_costs.take();
  // main loop
  for sby in 0..ts.sb_height {
    cw.bc.reset_left_contexts(planes);

    for sbx in 0..ts.sb_width {
      cw.fc_log.clear();
      if fi.config.speed_settings.transform.coeff_rate_tables {
        cw.refresh_coeff_costs();
      }

      let tile_sbo = TileSuperBlockOffset(SuperBlockOffset { x: sbx, y: sby });
      let tile_bo = tile_sbo.block_offset(0, 0);
      cw.bc.cdef_coded = false;
      cw.bc.delta_q_due = fi.delta_q.is_some();

      // Encode SuperBlock
      if let Some(settings) = fi.config.speed_settings.direct {
        encode_superblock(fi, ts, &mut cw, &mut w, settings, tile_bo);
      } else {
        encode_partition_bottomup(
          fi,
          ts,
          &mut cw,
          w_pre_cdef,
          w_post_cdef,
          BlockSize::BLOCK_64X64,
          tile_bo,
          f64::MAX,
        );
        if let Some(places) = places {
          let sbo = ts.to_frame_super_block_offset(tile_sbo).0;
          let filter = NamedFilter::Restoration;
          places.push(FilterPlace { at: tokens, sbo, filter });
          if cw.bc.cdef_coded {
            let at = tokens + w_pre_cdef.tokens();
            places.push(FilterPlace { at, sbo, filter: NamedFilter::Cdef });
          }
          tokens += w_pre_cdef.tokens() + w_post_cdef.tokens();
        }
        w_pre_cdef.replay_to(&mut w);
        w_post_cdef.replay_to(&mut w);
        w_pre_cdef.clear();
        w_post_cdef.clear();
      }
    }
  }

  cw.fc_log.clear();
  buffers.coeff_costs = cw.coeff_costs.take();
  buffers.coded_block_info =
    mem::replace(&mut ts.coded_block_info, MiTileState::new(0, 0));
  buffers.kept = mem::take(&mut ts.kept);

  // Solve deblocking for just this tile
  /* TODO: Don't apply if lossless */
  let (deblock_levels, edges) = match quantizer_deblock_levels(fi) {
    Some(levels) => (levels, None),
    None => {
      let rec = ts.rec.as_const();
      let tallies =
        tally_edges(fi, &rec, &ts.input_tile, &cw.bc.blocks.as_const());
      let blocks = cw.bc.blocks.as_const();
      let source = (!keeps_input).then_some(&ts.input_tile);
      let ti = &fi.sequence.tiling;
      let SuperBlockOffset { x, y } = ts.sbo.0;
      let index = y / ti.tile_height_sb * ti.cols + x / ti.tile_width_sb;
      let borders = TileBorders::new(ti, index, &rec, source, &blocks, planes);
      (tallies.levels(planes), Some((tallies, borders)))
    }
  };

  // Only the finished reconstruction reads the deblocked tile, and the caller
  // filters what `restore_rec` hands back.
  let deblock = fi.config.reconstruction && !restore_rec;

  if deblock && (deblock_levels[0] != 0 || deblock_levels[1] != 0) {
    // copy ts.deblock because we need to set some of our own values here
    let mut deblock_copy = *ts.deblock;
    deblock_copy.levels = deblock_levels;
    deblock_copy.sharpness = fi.deblock_sharpness();

    // The planes stay on this thread: one that waits for others would start
    // another tile beside this one.
    for (pli, plane) in ts.rec.planes[..planes].iter_mut().enumerate() {
      deblock_plane(
        &deblock_copy,
        plane,
        pli,
        &cw.bc.blocks.as_const(),
        fi.width,
        fi.height,
        fi.sequence.bit_depth,
        fi.cpu_feature_level,
      );
    }
  }

  (w, edges)
}

/// Encodes the frame, and returns its temporal unit.
///
/// # Panics
///
/// - If the frame packets cannot be written
pub fn encode_frame<T: Pixel>(
  fi: &FrameInvariants<T>, fs: &mut FrameState<T>, t35_metadata: &[T35],
) -> Vec<u8> {
  if fi.enable_segmentation {
    fs.segmentation = SegmentationState::default();
    segmentation_optimize(fi, fs);
  }
  let tiles = encode_tiles(fi, fs);
  write_frame(fi, fs, tiles, t35_metadata)
}

/// The temporal unit of a frame whose tiles are coded. Each is freed once it is
/// written.
fn write_frame<T: Pixel>(
  fi: &FrameInvariants<T>, fs: &mut FrameState<T>, tiles: Vec<Vec<u8>>,
  t35_metadata: &[T35],
) -> Vec<u8> {
  let lens: Vec<_> = tiles.iter().map(Vec::len).collect();
  let mut packet = frame_headers(fi, fs, &lens, t35_metadata);
  let sizes = (tiles.len() - 1) * fs.max_tile_size_bytes as usize;
  packet.reserve_exact(sizes + lens.iter().sum::<usize>());
  for (i, tile) in tiles.into_iter().enumerate() {
    if let Some((size, n)) = tile_size(&lens, i, fs.max_tile_size_bytes) {
      packet.extend_from_slice(&size[..n]);
    }
    packet.extend_from_slice(&tile);
  }
  packet
}

/// All of the temporal unit that comes before the tiles, which have these
/// lengths, and before the size of the first.
fn frame_headers<T: Pixel>(
  fi: &FrameInvariants<T>, fs: &mut FrameState<T>, lens: &[usize],
  t35_metadata: &[T35],
) -> Vec<u8> {
  let mut packet = TEMPORAL_DELIMITER.to_vec();
  let max_len = *lens.iter().max().unwrap();
  let max_tile_size_bytes = ILog::ilog(max_len).div_ceil(8) as u32;
  debug_assert!(max_tile_size_bytes > 0 && max_tile_size_bytes <= 4);
  fs.max_tile_size_bytes = max_tile_size_bytes;
  // With several tiles, a byte whose first bit says that this has all of them.
  let several = lens.len() > 1;
  let sizes = (lens.len() - 1) * max_tile_size_bytes as usize;
  let tile_group_len =
    usize::from(several) + sizes + lens.iter().sum::<usize>();

  write_key_frame_obus(&mut packet, fi).unwrap();

  for t35 in t35_metadata {
    let mut t35_buf = Vec::new();
    let mut t35_bw = BitWriter::endian(&mut t35_buf, BigEndian);
    t35_bw.write_t35_metadata_obu(t35).unwrap();
    packet.write_all(&t35_buf).unwrap();
    t35_buf.clear();
  }

  let mut buf1 = Vec::new();
  let mut buf2 = Vec::new();
  {
    let mut bw2 = BitWriter::endian(&mut buf2, BigEndian);
    bw2.write_frame_header_obu(fi, fs).unwrap();
  }

  {
    let mut bw1 = BitWriter::endian(&mut buf1, BigEndian);
    bw1.write_obu_header(ObuType::OBU_FRAME).unwrap();
  }
  packet.write_all(&buf1).unwrap();
  buf1.clear();

  {
    let mut bw1 = BitWriter::endian(&mut buf1, BigEndian);
    bw1.write_uleb128((buf2.len() + tile_group_len) as u64).unwrap();
  }
  packet.write_all(&buf1).unwrap();
  buf1.clear();

  packet.write_all(&buf2).unwrap();
  buf2.clear();

  if several {
    packet.push(0);
  }
  packet
}
