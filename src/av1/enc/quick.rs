// Copyright (c) 2026, The avif-turbo contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! The screened search for the prediction of a block.
//!
//! Every mode, angle and chroma-from-luma scale is ranked by what its
//! residual transforms to (SATD) and what its syntax costs; only the few that
//! rank first are transformed, quantized and weighed. Luma is decided before
//! chroma. The coefficients and samples of the choice are kept, so that
//! coding the block afterwards only writes them.

use arrayvec::ArrayVec;
use std::mem::MaybeUninit;

use crate::av1::enc::api::{ChromaSampling, ScreeningSettings};
use crate::av1::enc::context::*;
use crate::av1::enc::dist::get_satd;
use crate::av1::enc::ec::{Writer, WriterCounter, OD_BITRES};
use crate::av1::enc::encoder::{
  diff, encode_block_pre_cdef, get_qidx, write_block_modes, FrameInvariants,
};
use crate::av1::enc::frame::*;
use crate::av1::enc::key_frame_lambda;
use crate::av1::enc::partition::*;
use crate::av1::enc::predict::{
  luma_ac, IntraEdgeFilterParameters, IntraParam, PredictionMode,
  RAV1E_INTRA_MODES,
};
use crate::av1::enc::quantize::{
  coeff_error, dequantize, dequantize_with_matrix, quant_matrix,
  QuantizationContext,
};
use crate::av1::enc::rdo::{
  block_weight, spatiotemporal_scale, DistortionScale, PartitionParameters,
};
use crate::av1::enc::segmentation::pick_segment;
use crate::av1::enc::svt::noise_norm::{raise_one_level, Steps};
use crate::av1::enc::svt::sharp_levels::keeps_nearest;
use crate::av1::enc::tiling::*;
use crate::av1::enc::transform::{
  forward_transform, inverse_transform_add, TxSize, TxType, TxTypes,
};
use crate::av1::enc::util::{
  slice_assume_init_mut, Aligned, CastFromPrimitive, Pixel,
};

/// How much of its SATD a bit is worth when candidates are ranked, against
/// the square root of lambda.
pub(crate) const RANK_BIT_WEIGHT: f32 = 0.8;

/// A directional mode is turned only when it ranks within this factor of the
/// best mode.
const TURN_WINDOW: f32 = 1.25;

const MAX_AREA: usize = 32 * 32;

/// How much more a block may cost while its levels are only rounded than in
/// the end.
pub(crate) const ROUNDED_EXCESS: f64 = 1.06;

/// Every luma mode, and four angles more for each of the eight that have one.
const MAX_RANKED: usize = INTRA_MODES + 8 * 4;

/// The most luma modes that are weighed.
const MAX_LUMA_TRIES: usize = 8;

/// The transform types besides the DCT that the best of them is weighed with.
const MORE_TRANSFORMS: usize = 7;

/// A transform block as it was weighed.
struct Unit<T: Pixel> {
  qcoeffs: Aligned<[T::Coeff; MAX_AREA]>,
  samples: Aligned<[T; MAX_AREA]>,
  eob: u16,
}

// SAFETY: samples and coefficients are plain integers; the traits only do not
// say so of the coefficients.
unsafe impl<T: Pixel> Send for Unit<T> {}

impl<T: Pixel> Unit<T> {
  fn new() -> Box<Self> {
    Box::new(Unit {
      qcoeffs: Aligned::new([T::Coeff::cast_from(0); MAX_AREA]),
      samples: Aligned::new([T::cast_from(0); MAX_AREA]),
      eob: 0,
    })
  }
}

/// One of the transform blocks of a luma block that has several.
#[derive(Copy, Clone)]
struct Part {
  eob: u16,
  tx_type: TxType,
}

/// The most transform blocks that the luma of a block is divided into.
const MAX_PARTS: usize = 4;

/// The choice made last for a block of one size.
struct Slot<T: Pixel> {
  bo: Option<TileBlockOffset>,
  mode: PredictionMode,
  /// The transform blocks of luma, where there are several. Their
  /// coefficients follow each other in the first unit, whose samples are
  /// those of the whole block, and whose end is the sum of theirs.
  parts: [Part; MAX_PARTS],
  units: [Box<Unit<T>>; 3],
}

/// What the search keeps between the choice for a block and its coding.
pub(crate) struct QuickState<T: Pixel> {
  slots: [Slot<T>; SLOTS],
  spare: [Box<Unit<T>>; 2],
  /// What the luma of the last block costs in several transform blocks, as
  /// a share of what it costs in one. Zero where that was not tried.
  divided_cost: f64,
}

impl<T: Pixel> std::fmt::Debug for QuickState<T> {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.write_str("QuickState")
  }
}

impl<T: Pixel> QuickState<T> {
  pub fn new() -> Box<Self> {
    let slot = || Slot {
      mode: PredictionMode::DC_PRED,
      bo: None,
      parts: [Part { eob: 0, tx_type: TxType::DCT_DCT }; MAX_PARTS],
      units: [Unit::new(), Unit::new(), Unit::new()],
    };
    Box::new(QuickState {
      slots: std::array::from_fn(|_| slot()),
      spare: [Unit::new(), Unit::new()],
      divided_cost: 0.,
    })
  }

  /// How many luma coefficients, in scan order, the choice made last for a
  /// block of this size has.
  pub fn luma_eob(&self, bsize: BlockSize, bo: TileBlockOffset) -> u16 {
    slot_of(bsize, bo).map_or(0, |i| self.slots[i].units[0].eob)
  }

  /// Whether the block that a choice was made for last may be worth dividing.
  pub fn may_divide(&self, screening: &ScreeningSettings) -> bool {
    self.divided_cost <= f64::from(screening.divide_within)
  }

  /// Forgets the choice for a block.
  pub fn forget(&mut self, bsize: BlockSize, bo: TileBlockOffset) {
    if let Some(i) = slot_of(bsize, bo) {
      self.slots[i].bo = None;
    }
  }
}

/// How many choices are kept.
const SLOTS: usize = 12;

/// Where the choice for a block is kept. Both halves of a block are chosen
/// before either is coded, so each has its own place.
fn slot_of(bsize: BlockSize, bo: TileBlockOffset) -> Option<usize> {
  match bsize {
    BlockSize::BLOCK_8X4 => Some(4 + (bo.0.y & 1)),
    BlockSize::BLOCK_4X8 => Some(6 + (bo.0.x & 1)),
    BlockSize::BLOCK_16X8 => Some(8 + (bo.0.y >> 1 & 1)),
    BlockSize::BLOCK_8X16 => Some(10 + (bo.0.x >> 1 & 1)),
    BlockSize::BLOCK_4X4 => Some(3),
    BlockSize::BLOCK_8X8 => Some(0),
    BlockSize::BLOCK_16X16 => Some(1),
    BlockSize::BLOCK_32X32 => Some(2),
    _ => None,
  }
}

/// Whether the screened search decides blocks of this size.
pub(crate) fn applies<T: Pixel>(
  fi: &FrameInvariants<T>, bsize: BlockSize,
) -> bool {
  let s = &fi.config.speed_settings;
  s.screening.is_some()
    && slot_of(bsize, TileBlockOffset::default()).is_some()
    && (bsize >= BlockSize::BLOCK_8X8
      || matches!(
        fi.sequence.chroma_sampling,
        ChromaSampling::Cs444 | ChromaSampling::Cs400
      ))
    && s.transform.coeff_rate_tables
    && !s.transform.rdo_tx_decision
    && !fi.use_tx_domain_distortion
}

#[derive(Copy, Clone)]
struct Candidate {
  cost: f32,
  mode: PredictionMode,
  delta: i8,
  cfl: CFLParams,
}

/// Block, plane and transform of the unit being tried.
#[derive(Copy, Clone)]
pub(crate) struct Place {
  pub bo: TileBlockOffset,
  pub bsize: BlockSize,
  pub plane: usize,
  pub tx_size: TxSize,
  pub xdec: usize,
  pub ydec: usize,
}

impl Place {
  const fn area(&self) -> Area {
    Area::BlockRect {
      bo: self.bo.0,
      width: self.tx_size.width(),
      height: self.tx_size.height(),
    }
  }
}

fn edge_filter<T: Pixel>(
  ts: &TileStateMut<'_, T>, at: &Place, mode: PredictionMode,
) -> Option<IntraEdgeFilterParameters> {
  mode.is_directional().then(|| {
    IntraEdgeFilterParameters::new(
      at.plane,
      ts.above_block_info(at.bo, at.xdec, at.ydec),
      ts.left_block_info(at.bo, at.xdec, at.ydec),
    )
  })
}

/// The edge of a unit, which is read once for all that is tried on its block.
fn edge_of<'a, T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>,
  edges: &'a mut BlockEdges<T>, at: &Place, mode: Option<PredictionMode>,
  param: IntraParam,
) -> IntraEdge<'a, T> {
  let rec = ts.rec.planes[at.plane].as_const();
  let po = at.bo.plane_offset(rec.plane_cfg);
  let depth = fi.sequence.bit_depth;
  edges.get(
    at.plane,
    &rec,
    at.bo,
    at.bsize,
    po,
    at.tx_size,
    depth,
    mode,
    param,
    ts.partition.goes_by_columns(),
  )
}

fn predict<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>, at: &Place,
  mode: PredictionMode, param: IntraParam, ac: &[i16],
  filter: Option<IntraEdgeFilterParameters>, edge: &IntraEdge<'_, T>,
) {
  let tile_rect = ts.tile_rect().decimated(at.xdec, at.ydec);
  mode.predict_intra(
    tile_rect,
    &mut ts.rec.planes[at.plane].subregion_mut(at.area()),
    at.tx_size,
    fi.sequence.bit_depth,
    ac,
    param,
    filter,
    edge,
    fi.cpu_feature_level,
  );
}

fn satd<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, at: &Place,
) -> u32 {
  get_satd(
    &ts.input_tile.planes[at.plane].subregion(at.area()),
    &ts.rec.planes[at.plane].subregion(at.area()),
    at.tx_size.width(),
    at.tx_size.height(),
    fi.sequence.bit_depth,
    fi.cpu_feature_level,
  )
}

/// The matrix that leaves every step as it is.
static FLAT_MATRIX: [u8; MAX_AREA] = [32; MAX_AREA];

/// Quantizes a transform block of the full search, and chooses each level
/// between two as `TransformSpeedSettings::level_choice` says, or takes the
/// nearest where `TransformSpeedSettings::sharp_levels` does. Then raises one
/// of luma where `TransformSpeedSettings::noise_norm` asks for it. `block_bo`
/// is where the block is in the frame. Gives the end of the transform block,
/// and the rate of the levels where that is known.
pub(crate) fn choose_levels<T: Pixel>(
  fi: &FrameInvariants<T>, qc: &QuantizationContext, cw: &ContextWriter,
  at: &Place, block_bo: PlaneBlockOffset, coeffs: &[T::Coeff],
  qcoeffs: &mut [T::Coeff], tx_type: TxType, qidx: u8, matrix: Option<&[u8]>,
) -> (u16, Option<LevelRate>) {
  // The error of luma counts by the activity of the block, and that of chroma
  // does not, as in the distortion the search compares.
  let of_block = if at.plane == 0 {
    spatiotemporal_scale(fi, block_bo, at.bsize)
  } else {
    block_weight(fi, block_bo)
  };
  let scale = root(of_block) * root(fi.dist_scale[at.plane]);
  let settings = &fi.config.speed_settings.transform;
  let weights = matrix.unwrap_or(&FLAT_MATRIX);
  let sharp =
    settings.sharp_levels && keeps_nearest(at.plane, fi.delta_q.is_some());
  let (eob, rate) = if sharp {
    let mut magnitudes = [MaybeUninit::uninit(); MAX_AREA];
    let cpu = fi.cpu_feature_level;
    let (eob, _) = qc.round_with_matrix(
      coeffs,
      qcoeffs,
      &mut magnitudes,
      at.tx_size,
      tx_type,
      weights,
      cpu,
    );
    (eob, None)
  } else {
    let choice = if fi.config.speed_settings.key_frame_lambda {
      key_frame_lambda::level_weight(
        at.plane,
        fi.config.tune == crate::av1::enc::Tune::Psychovisual,
      )
    } else {
      settings.level_choice
    };
    weigh_levels(
      fi, qc, cw, at, coeffs, qcoeffs, tx_type, qidx, scale, weights, choice,
    )
  };
  if at.plane != 0 || tx_type == TxType::IDTX {
    return (eob, rate);
  }
  let depth = fi.sequence.bit_depth;
  let steps = Steps {
    dc: crate::av1::enc::quantize::dc_q(qidx, fi.dc_delta_q[0], depth).get(),
    ac: crate::av1::enc::quantize::ac_q(qidx, fi.ac_delta_q[0], depth).get(),
    matrix,
  };
  let strength = settings.noise_norm;
  let raised = raise_one_level(
    coeffs, qcoeffs, eob, at.tx_size, tx_type, &steps, strength,
  );
  raised.map_or((eob, rate), |eob| (eob, None))
}

/// Quantizes with a matrix, and chooses each level between two. A bit counts
/// `choice` times lambda against the error. Gives the end of the block, and
/// the rate of the levels where that is known.
fn weigh_levels<T: Pixel>(
  fi: &FrameInvariants<T>, qc: &QuantizationContext, cw: &ContextWriter,
  at: &Place, coeffs: &[T::Coeff], qcoeffs: &mut [T::Coeff], tx_type: TxType,
  qidx: u8, scale: f32, matrix: &[u8], choice: f32,
) -> (u16, Option<LevelRate>) {
  let tx_size = at.tx_size;
  let mut magnitudes = [MaybeUninit::uninit(); MAX_AREA];
  // The nearest levels, to choose from
  let (eob, magnitudes) = qc.round_with_matrix(
    coeffs,
    qcoeffs,
    &mut magnitudes,
    tx_size,
    tx_type,
    matrix,
    fi.cpu_feature_level,
  );
  if eob == 0 {
    return (0, None);
  }
  let depth = fi.sequence.bit_depth;
  let ac = f32::from(
    crate::av1::enc::quantize::ac_q(qidx, fi.ac_delta_q[at.plane], depth)
      .get(),
  );
  let dc = f32::from(
    crate::av1::enc::quantize::dc_q(qidx, fi.dc_delta_q[at.plane], depth)
      .get(),
  );
  let bit = choice * fi.lambda as f32 * 64. / (scale * scale * ac * ac * 512.);
  cw.optimize_levels(
    qcoeffs,
    magnitudes,
    eob,
    at.plane,
    at.bo,
    tx_size,
    tx_type,
    at.bsize.subsampled_size(at.xdec, at.ydec).unwrap(),
    at.xdec,
    at.ydec,
    bit,
    (dc / ac).powi(2),
    fi.cpu_feature_level,
  )
}

/// Puts the prediction of one unit where it will be reconstructed.
fn predict_unit<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  edges: &mut BlockEdges<T>, at: &Place, mode: PredictionMode,
  param: IntraParam, ac: &[i16],
) {
  let edge = edge_of(fi, ts, edges, at, Some(mode), param);
  let filter = edge_filter(ts, at, mode);
  predict(fi, ts, at, mode, param, ac, filter, &edge);
}

/// What the prediction that is in place leaves of the source.
fn take_residual<T: Pixel>(
  ts: &TileStateMut<'_, T>, at: &Place, residual: &mut [i16; MAX_AREA],
) {
  let residual = &mut residual[..at.tx_size.area()];
  // SAFETY: a `MaybeUninit` is laid out as what it holds, and `diff` only
  // writes values.
  let residual = unsafe {
    std::slice::from_raw_parts_mut(
      residual.as_mut_ptr().cast::<MaybeUninit<i16>>(),
      residual.len(),
    )
  };
  diff(
    residual,
    &ts.input_tile.planes[at.plane].subregion(at.area()),
    &ts.rec.planes[at.plane].subregion(at.area()),
  );
}

/// Transforms and quantizes the residual of one unit, counts its bits, and
/// gives its error, weighted by the square of `scale`. Nothing is
/// reconstructed.
///
/// With `least`, the least sum of the coefficients so far, a transform that
/// is outside the window of the settings is given up with an endless error.
fn weigh_unit<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w: &mut impl Writer, at: &Place,
  mode: PredictionMode, residual: &[i16; MAX_AREA], tx_type: TxType, qidx: u8,
  scale: f32, choose_levels: bool, unit: &mut Unit<T>,
  least: Option<&mut f32>,
) -> f64 {
  let tx_size = at.tx_size;
  let area = tx_size.area();
  let coded = av1_get_coded_tx_size(tx_size).area();
  let residual = &residual[..area];
  let mut coeffs =
    Aligned::<[MaybeUninit<T::Coeff>; MAX_AREA]>::uninit_array();
  let mut rcoeffs =
    Aligned::<[MaybeUninit<T::Coeff>; MAX_AREA]>::uninit_array();
  let coeffs = &mut coeffs.data[..area];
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
  let screening = fi.config.speed_settings.screening.unwrap_or_default();
  if let (Some(least), Some(window)) = (least, screening.transform_window) {
    let sizes = coeffs[..coded].iter().map(|&c| i32::cast_from(c).abs());
    let sum = sizes.sum::<i32>() as f32;
    if sum > *least * window {
      return f64::INFINITY;
    }
    *least = least.min(sum);
  }
  let qcoeffs = &mut unit.qcoeffs.data[..coded];
  qcoeffs.fill(T::Coeff::cast_from(0));
  let matrix = matrix_of(fi, at, tx_type);
  let cpu = fi.cpu_feature_level;
  let mut rate = None;
  let eob = match matrix {
    Some(m) if choose_levels => {
      let eob;
      let choice = screening.level_choice;
      (eob, rate) = weigh_levels(
        fi, &ts.qc, cw, at, coeffs, qcoeffs, tx_type, qidx, scale, m, choice,
      );
      eob
    }
    Some(m) => {
      ts.qc.quantize_with_matrix(coeffs, qcoeffs, tx_size, tx_type, m, cpu)
    }
    None => ts.qc.quantize(coeffs, qcoeffs, tx_size, tx_type, cpu),
  };
  unit.eob = eob;

  cw.count_priced_levels(
    w,
    at.plane,
    at.bo,
    qcoeffs,
    eob,
    rate,
    mode,
    tx_size,
    tx_type,
    at.bsize.subsampled_size(at.xdec, at.ydec).unwrap(),
    at.xdec,
    at.ydec,
    fi.use_reduced_tx_set,
    tx_size.width(),
    tx_size.height(),
    fi.cpu_feature_level,
  );

  let error = if eob == 0 {
    coeff_error(&coeffs[..coded], None, matrix, cpu)
  } else {
    let rcoeffs = &mut rcoeffs.data[..coded];
    let rcoeffs = dequantize_unit(fi, at, qidx, qcoeffs, eob, matrix, rcoeffs);
    coeff_error(&coeffs[..coded], Some(rcoeffs), matrix, cpu)
  };
  let shift = 2 * (3 - crate::av1::enc::quantize::get_log_tx_scale(tx_size));
  f64::from(error) / f64::from(1u32 << shift) * f64::from(scale * scale)
}

fn matrix_of<T: Pixel>(
  fi: &FrameInvariants<T>, at: &Place, tx_type: TxType,
) -> Option<&'static [u8]> {
  quant_matrix(fi.qm_levels[at.plane], at.plane != 0, at.tx_size)
    .filter(|_| tx_type < TxType::IDTX)
}

fn dequantize_unit<'a, T: Pixel>(
  fi: &FrameInvariants<T>, at: &Place, qidx: u8, qcoeffs: &[T::Coeff],
  eob: u16, matrix: Option<&[u8]>, rcoeffs: &'a mut [MaybeUninit<T::Coeff>],
) -> &'a mut [T::Coeff] {
  let depth = fi.sequence.bit_depth;
  let (dc, ac) = (fi.dc_delta_q[at.plane], fi.ac_delta_q[at.plane]);
  let cpu = fi.cpu_feature_level;
  match matrix {
    Some(m) => dequantize_with_matrix(
      qidx, qcoeffs, rcoeffs, at.tx_size, depth, dc, ac, m, cpu,
    ),
    None => {
      dequantize(qidx, qcoeffs, eob, rcoeffs, at.tx_size, depth, dc, ac, cpu)
    }
  }
  // SAFETY: both initialize every coefficient.
  unsafe { slice_assume_init_mut(rcoeffs) }
}

/// Adds the residual a unit codes to its prediction, which is in place.
fn reconstruct_unit<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>, at: &Place,
  tx_type: TxType, qidx: u8, unit: &Unit<T>,
) {
  if unit.eob == 0 {
    return;
  }
  let coded = av1_get_coded_tx_size(at.tx_size).area();
  let mut rcoeffs =
    Aligned::<[MaybeUninit<T::Coeff>; MAX_AREA]>::uninit_array();
  let rcoeffs = dequantize_unit(
    fi,
    at,
    qidx,
    &unit.qcoeffs.data[..coded],
    unit.eob,
    matrix_of(fi, at, tx_type),
    &mut rcoeffs.data[..coded],
  );
  inverse_transform_add(
    rcoeffs,
    &mut ts.rec.planes[at.plane].subregion_mut(at.area()),
    unit.eob,
    at.tx_size,
    tx_type,
    fi.sequence.bit_depth,
    fi.cpu_feature_level,
  );
}

fn keep_samples<T: Pixel>(
  ts: &TileStateMut<'_, T>, at: &Place, unit: &mut Unit<T>,
) {
  let region = ts.rec.planes[at.plane].subregion(at.area());
  let w = at.tx_size.width();
  for (to, from) in unit.samples.data[..at.tx_size.area()]
    .chunks_exact_mut(w)
    .zip(region.rows_iter())
  {
    to.copy_from_slice(&from[..w]);
  }
}

fn put_samples<T: Pixel>(
  ts: &mut TileStateMut<'_, T>, at: &Place, unit: &Unit<T>,
) {
  let mut region = ts.rec.planes[at.plane].subregion_mut(at.area());
  let w = at.tx_size.width();
  for (from, to) in unit.samples.data[..at.tx_size.area()]
    .chunks_exact(w)
    .zip(region.rows_iter_mut())
  {
    to[..w].copy_from_slice(from);
  }
}

/// The scale that takes the AC of the reconstructed luma nearest to the
/// source of a chroma plane, which `ts.rec` holds the DC prediction of.
fn fit_alpha<T: Pixel>(
  ts: &TileStateMut<'_, T>, at: &Place, ac: &[i16], energy: i64,
) -> i16 {
  if energy == 0 {
    return 0;
  }
  let src = ts.input_tile.planes[at.plane].subregion(at.area());
  let dc = i32::cast_from(ts.rec.planes[at.plane].subregion(at.area())[0][0]);
  let w = at.tx_size.width();
  let mut dot = 0i64;
  for (ac, src) in ac.chunks_exact(w).zip(src.rows_iter()) {
    // A sum of 32 bits does not hold a row at 12 bits a sample.
    dot += ac
      .iter()
      .zip(&src[..w])
      .map(|(&a, &s)| i64::from(i32::from(a) * (i32::cast_from(s) - dc)))
      .sum::<i64>();
  }
  // The prediction is `dc + alpha * ac / 64`.
  let alpha = (dot * 64) as f32 / energy as f32;
  alpha.round().clamp(-16., 16.) as i16
}

/// The squares of what the errors of the reconstructed samples have above
/// `spared`.
fn excess_error<T: Pixel>(
  ts: &TileStateMut<'_, T>, at: &Place, spared: f32,
) -> f32 {
  let src = ts.input_tile.planes[at.plane].subregion(at.area());
  let rec = ts.rec.planes[at.plane].subregion(at.area());
  let (width, height) = (at.tx_size.width(), at.tx_size.height());
  let mut sum = 0.;
  for (src, rec) in src.rows_iter().zip(rec.rows_iter()).take(height) {
    for (&s, &r) in src[..width].iter().zip(&rec[..width]) {
      let error = (i32::cast_from(s) - i32::cast_from(r)).abs();
      sum += (error as f32 - spared).max(0.).powi(2);
    }
  }
  sum
}

/// `compute_rd_cost` of an error that `weigh_unit` gave.
fn weighted_cost<T: Pixel>(
  fi: &FrameInvariants<T>, rate: u32, error: f64,
) -> f64 {
  fi.lambda.mul_add(f64::from(rate) / f64::from(1 << OD_BITRES), error)
}

const fn eighths(cost: u32) -> u32 {
  (cost + (1 << (8 - OD_BITRES))) >> (9 - OD_BITRES)
}

pub(crate) fn root(scale: DistortionScale) -> f32 {
  (scale.0 as f32 * (1. / 16384.)).sqrt()
}

/// Decides how to predict a block, and keeps its coefficients and samples.
///
/// As `rdo_mode_decision`: when nothing costs less than `budget`, the cost
/// returned is not below it.
pub(crate) fn decide<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, tile_bo: TileBlockOffset,
  budget: f64,
) -> PartitionParameters {
  let mut state = ts.quick.take().unwrap_or_else(QuickState::new);
  let checkpoint = cw.checkpoint(&tile_bo, fi.sequence.chroma_sampling);
  let best =
    decide_with(fi, ts, cw, bsize, tile_bo, budget, &mut state, &checkpoint);
  cw.rollback(&checkpoint);
  ts.quick = Some(state);
  best
}

fn decide_with<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, tile_bo: TileBlockOffset,
  budget: f64, state: &mut QuickState<T>,
  checkpoint: &ContextWriterCheckpoint,
) -> PartitionParameters {
  let screening = fi.config.speed_settings.screening.unwrap_or_default();
  // The mode of the 8x8 block that a 4x4 block is part of.
  let parent = state.slots[0].mode;
  let slot = &mut state.slots[slot_of(bsize, tile_bo).unwrap()];
  let spare = &mut state.spare;
  state.divided_cost = 0.;
  slot.bo = None;
  let mut best =
    PartitionParameters { rd_cost: budget, ..PartitionParameters::default() };
  let choose = screening.level_choice > 0. && fi.config.quant_matrices;
  // Choosing the levels takes something off the cost of rounded ones.
  let loose = if choose { budget * ROUNDED_EXCESS } else { budget };

  let sidx = pick_segment(fi, ts, cw, tile_bo, bsize);
  cw.bc.blocks.set_segmentation_idx(tile_bo, bsize, sidx);
  cw.bc.set_palette(tile_bo, bsize, &best.palette);
  cw.bc.filter_intra = None;
  let qidx = get_qidx(fi, ts, cw, tile_bo);

  let frame_bo = ts.to_frame_block_offset(tile_bo);
  let per_bit = RANK_BIT_WEIGHT * (fi.lambda as f32).sqrt() / 512.;

  // What every choice costs alike.
  let w = &mut WriterCounter::new();
  if bsize.is_sqr() && bsize >= BlockSize::BLOCK_8X8 {
    cw.write_partition(w, tile_bo, PartitionType::PARTITION_NONE, bsize);
  }
  encode_block_pre_cdef(&fi.sequence, ts, cw, w, bsize, tile_bo, false);
  let mut common = w.tell_frac();
  cw.rollback(checkpoint);

  // Luma: rank.
  let tx_size = max_txsize_rect_lookup[bsize as usize];
  // The same for a block with several transform blocks.
  let mut common_in_parts = common;
  if fi.tx_mode_select && bsize > BlockSize::BLOCK_4X4 {
    let mut size_bits = |tx_size| {
      let w = &mut WriterCounter::new();
      let none = w.tell_frac();
      cw.write_tx_size_intra(w, tile_bo, bsize, tx_size);
      cw.rollback(checkpoint);
      w.tell_frac() - none
    };
    common += size_bits(tx_size);
    common_in_parts += size_bits(sub_tx_size_map[tx_size as usize]);
  }
  let at = Place { bo: tile_bo, bsize, plane: 0, tx_size, xdec: 0, ydec: 0 };
  let mode_cost: [u32; INTRA_MODES] = {
    let cdf = cw.get_cdf_intra_mode_kf(tile_bo);
    std::array::from_fn(|m| symbol_cost(cdf, m))
  };
  let scale =
    root(spatiotemporal_scale(fi, frame_bo, bsize)) * root(fi.dist_scale[0]);
  let mut edges = BlockEdges::default();
  let mut ranked = ArrayVec::<Candidate, MAX_RANKED>::new();
  {
    let edge = edge_of(fi, ts, &mut edges, &at, None, IntraParam::None);
    let filter = edge_filter(ts, &at, PredictionMode::V_PRED);
    let mut rank = |ts: &mut TileStateMut<'_, T>,
                    cw: &ContextWriter,
                    mode: PredictionMode,
                    delta: i8| {
      predict(
        fi,
        ts,
        &at,
        mode,
        IntraParam::AngleDelta(delta),
        &[0; 2],
        filter.filter(|_| mode.is_directional()),
        &edge,
      );
      let mut bits = mode_cost[mode as usize];
      if mode.is_directional() {
        bits += angle_cost(cw, bsize, mode, delta);
      }
      let cost = satd(fi, ts, &at) as f32 * scale + bits as f32 * per_bit;
      ranked.push(Candidate { cost, mode, delta, cfl: CFLParams::default() });
      cost
    };
    let mut least = f32::MAX;
    let mut turned = ArrayVec::<(f32, PredictionMode), 8>::new();
    for &mode in RAV1E_INTRA_MODES {
      if screening.few_4x4_modes
        && bsize == BlockSize::BLOCK_4X4
        && !matches!(
          mode,
          PredictionMode::DC_PRED
            | PredictionMode::V_PRED
            | PredictionMode::H_PRED
            | PredictionMode::PAETH_PRED
            | PredictionMode::SMOOTH_PRED
        )
        && mode != parent
      {
        continue;
      }
      let cost = rank(ts, cw, mode, 0);
      least = least.min(cost);
      if mode.is_directional() {
        turned.push((cost, mode));
      }
    }
    turned.sort_by(|a, b| a.0.total_cmp(&b.0));
    for &(cost, mode) in turned.iter().take(if bsize < BlockSize::BLOCK_8X8 {
      0
    } else {
      screening.turned_modes
    }) {
      if cost > least * TURN_WINDOW {
        break;
      }
      let mut at_best = (cost, 0i8);
      for step in [2i8, 1] {
        let from = at_best.1;
        for delta in [from - step, from + step] {
          let c = rank(ts, cw, mode, delta);
          if c < at_best.0 {
            at_best = (c, delta);
          }
        }
      }
    }
  }
  ranked.sort_unstable_by(|a, b| a.cost.total_cmp(&b.cost));

  // Luma: weigh.
  ts.qc.update(
    qidx,
    tx_size,
    fi.sequence.bit_depth,
    fi.dc_delta_q[0],
    fi.ac_delta_q[0],
  );
  let mut luma: Option<(f64, u32, f64)> = None;
  let mut limit = loose;
  let mut residual = Aligned::new([0i16; MAX_AREA]);
  // The mode whose prediction is in place, and whose residual is at hand.
  let mut in_place = None;
  let mut more = false;
  let mut least = f32::INFINITY;
  let tries = ranked
    .iter()
    .take(screening.luma_modes.clamp(1, MAX_LUMA_TRIES))
    .filter(|c| c.cost <= ranked[0].cost * screening.luma_window)
    .map(|c| (*c, TxType::DCT_DCT));
  let mut tries: ArrayVec<_, { MAX_LUMA_TRIES + 1 + MORE_TRANSFORMS }> =
    tries.collect();
  // DC prediction takes one coefficient from the source, and a source that
  // was a JPEG has few in the 8x8 blocks of its own grid. The rank, from
  // another transform, does not see that.
  let is_dc = |c: &Candidate| c.mode == PredictionMode::DC_PRED;
  if !tries.iter().any(|(c, _)| is_dc(c)) {
    let dc = ranked.iter().find(|c| is_dc(c));
    tries.extend(dc.map(|c| (*c, TxType::DCT_DCT)));
  }
  let mut i = 0;
  while i < tries.len() {
    let (c, tx_type) = tries[i];
    i += 1;
    let mut rate = common + eighths(mode_cost[c.mode as usize]);
    if c.mode.is_directional() {
      rate += eighths(angle_cost(cw, bsize, c.mode, c.delta));
    }
    if in_place != Some((c.mode, c.delta)) {
      predict_unit(
        fi,
        ts,
        &mut edges,
        &at,
        c.mode,
        IntraParam::AngleDelta(c.delta),
        &[],
      );
      take_residual(ts, &at, &mut residual.data);
      in_place = Some((c.mode, c.delta));
    }
    let w = &mut WriterCounter::new();
    let none = w.tell_frac();
    let mut distortion = weigh_unit(
      fi,
      ts,
      cw,
      w,
      &at,
      c.mode,
      &residual.data,
      tx_type,
      qidx,
      scale,
      false,
      &mut spare[0],
      Some(&mut least),
    );
    rate += w.tell_frac() - none;
    cw.rollback(checkpoint);
    let mut rd = weighted_cost(fi, rate, distortion);
    if rd < limit && screening.excess_weight > 0. {
      reconstruct_unit(fi, ts, &at, tx_type, qidx, &spare[0]);
      in_place = None;
      let step = f32::from(
        crate::av1::enc::quantize::ac_q(
          qidx,
          fi.ac_delta_q[0],
          fi.sequence.bit_depth,
        )
        .get(),
      ) / 8.;
      distortion += f64::from(
        excess_error(ts, &at, step * screening.spared_error)
          * screening.excess_weight
          * scale
          * scale,
      );
      rd = weighted_cost(fi, rate, distortion);
    }
    if rd < limit {
      std::mem::swap(&mut spare[0], &mut slot.units[0]);
      limit = rd;
      luma = Some((rd, rate, distortion));
      best.pred_mode_luma = c.mode;
      best.angle_delta.y = c.delta;
      best.tx_types = TxTypes::uniform(tx_type);
    }
    if i == tries.len()
      && !more
      && bsize != BlockSize::BLOCK_32X32
      && luma.is_some()
    {
      more = true;
      let c = Candidate {
        mode: best.pred_mode_luma,
        delta: best.angle_delta.y,
        ..c
      };
      let natural = uv_intra_mode_to_tx_type_context(best.pred_mode_luma);
      let enough = f32::from(slot.units[0].eob)
        >= screening.min_coefficients * tx_size.area() as f32;
      let straight =
        enough && !fi.use_reduced_tx_set && bsize <= BlockSize::BLOCK_8X8;
      let every = screening.every_transform && enough;
      for (wanted, tx) in [
        (true, natural),
        (every, TxType::ADST_ADST),
        (every, TxType::ADST_DCT),
        (every, TxType::DCT_ADST),
        (every, TxType::IDTX),
        (straight, TxType::V_DCT),
        (straight, TxType::H_DCT),
      ] {
        if wanted && tx != TxType::DCT_DCT && !tries.iter().any(|t| t.1 == tx)
        {
          tries.push((c, tx));
        }
      }
    }
  }
  let Some((_, mut luma_rate, mut luma_distortion)) = luma else {
    return best;
  };
  if choose && slot.units[0].eob != 0 {
    let (mode, delta) = (best.pred_mode_luma, best.angle_delta.y);
    if in_place != Some((mode, delta)) {
      predict_unit(
        fi,
        ts,
        &mut edges,
        &at,
        mode,
        IntraParam::AngleDelta(delta),
        &[],
      );
      take_residual(ts, &at, &mut residual.data);
      in_place = Some((mode, delta));
    }
    luma_rate = common + eighths(mode_cost[mode as usize]);
    if mode.is_directional() {
      luma_rate += eighths(angle_cost(cw, bsize, mode, delta));
    }
    let w = &mut WriterCounter::new();
    let none = w.tell_frac();
    luma_distortion = weigh_unit(
      fi,
      ts,
      cw,
      w,
      &at,
      mode,
      &residual.data,
      best.tx_types.first(),
      qidx,
      scale,
      true,
      &mut slot.units[0],
      None,
    );
    luma_rate += w.tell_frac() - none;
    cw.rollback(checkpoint);
    limit = weighted_cost(fi, luma_rate, luma_distortion);
  }
  // Parts are predicted from what is coded of those before them.
  let in_parts = fi.tx_mode_select
    && matches!(tx_size.area(), 32..=256)
    && screening.split_transforms.is_some_and(|most| {
      usize::from(slot.units[0].eob) * 64 > usize::from(most) * tx_size.area()
    });
  if limit >= if in_parts { loose } else { budget } {
    return best;
  }
  best.tx_size = tx_size;
  best.sidx = sidx;
  best.has_coeff = slot.units[0].eob != 0;
  if in_place != Some((best.pred_mode_luma, best.angle_delta.y)) {
    let param = IntraParam::AngleDelta(best.angle_delta.y);
    predict_unit(fi, ts, &mut edges, &at, best.pred_mode_luma, param, &[]);
  }
  reconstruct_unit(fi, ts, &at, best.tx_types.first(), qidx, &slot.units[0]);
  keep_samples(ts, &at, &mut slot.units[0]);

  if in_parts {
    let (mode, delta) = (best.pred_mode_luma, best.angle_delta.y);
    let mut rate = common_in_parts + eighths(mode_cost[mode as usize]);
    if mode.is_directional() {
      rate += eighths(angle_cost(cw, bsize, mode, delta));
    }
    let part_size = sub_tx_size_map[tx_size as usize];
    // Past the cost of the whole, the parts only tell whether to divide.
    let within = f64::from(screening.divide_within);
    let excess = if bsize == BlockSize::BLOCK_8X8 && within.is_finite() {
      within.max(1.)
    } else {
      1.
    };
    let weighed = weigh_parts(
      fi,
      ts,
      cw,
      &best,
      Place { tx_size: part_size, ..at },
      qidx,
      scale,
      choose,
      rate,
      limit * excess,
      spare,
      &mut slot.parts,
    );
    cw.rollback(checkpoint);
    let cost = weighed.map_or(f64::INFINITY, |(rate, distortion)| {
      weighted_cost(fi, rate, distortion)
    });
    state.divided_cost = cost / limit;
    let weighed = weighed.filter(|_| cost < limit);
    if let Some((rate, distortion)) = weighed {
      luma_rate = rate;
      luma_distortion = distortion;
      limit = weighted_cost(fi, rate, distortion);
      std::mem::swap(&mut spare[0], &mut slot.units[0]);
      best.tx_size = part_size;
      best.has_coeff = slot.units[0].eob != 0;
      keep_samples(ts, &at, &mut slot.units[0]);
    } else {
      put_samples(ts, &at, &slot.units[0]);
    }
    if limit >= budget {
      return best;
    }
  }

  if fi.sequence.chroma_sampling == ChromaSampling::Cs400 {
    best.rd_cost = limit;
    finish(cw, &mut best, slot, tile_bo, bsize);
    return best;
  }

  // Chroma: rank.
  let PlaneConfig { xdec, ydec, .. } = ts.input.planes[1].cfg;
  let uv_tx_size = bsize.largest_chroma_tx_size(xdec, ydec);
  let place = |plane| Place {
    bo: tile_bo,
    bsize,
    plane,
    tx_size: uv_tx_size,
    xdec,
    ydec,
  };
  let mut ac_buf = Aligned::<[MaybeUninit<i16>; MAX_AREA]>::uninit_array();
  let ac = &*luma_ac(&mut ac_buf.data, ts, tile_bo, bsize, tx_size, fi);
  let energy: i64 =
    ac.iter().map(|&a| i64::from(i32::from(a) * i32::from(a))).sum();
  let luma_mode = best.pred_mode_luma;
  let uv_cost = |cw: &ContextWriter, m: PredictionMode| {
    if bsize.cfl_allowed() {
      symbol_cost(&cw.fc.uv_mode_cfl_cdf[luma_mode as usize], m as usize)
    } else {
      symbol_cost(&cw.fc.uv_mode_cdf[luma_mode as usize], m as usize)
    }
  };
  let mut chroma = ArrayVec::<Candidate, 8>::new();
  let push = |chroma: &mut ArrayVec<Candidate, 8>, mode, delta| {
    if !chroma.iter().any(|c| c.mode == mode) {
      let cfl = CFLParams::default();
      chroma.push(Candidate { cost: 0., mode, delta, cfl });
    }
  };
  push(&mut chroma, PredictionMode::DC_PRED, 0);
  push(&mut chroma, luma_mode, best.angle_delta.y);
  if screening.more_chroma_modes {
    push(&mut chroma, PredictionMode::SMOOTH_PRED, 0);
    push(&mut chroma, PredictionMode::PAETH_PRED, 0);
    push(&mut chroma, PredictionMode::V_PRED, 0);
    push(&mut chroma, PredictionMode::H_PRED, 0);
  }
  let mut alphas = [0i16; 2];
  let mut cfl_cost = 0.;
  for p in 1..3 {
    let at = place(p);
    let scale = root(block_weight(fi, frame_bo)) * root(fi.dist_scale[p]);
    let edge = edge_of(fi, ts, &mut edges, &at, None, IntraParam::None);
    let filter = edge_filter(ts, &at, PredictionMode::V_PRED);
    for c in &mut chroma {
      predict(
        fi,
        ts,
        &at,
        c.mode,
        IntraParam::AngleDelta(c.delta),
        &[0; 2],
        filter.filter(|_| c.mode.is_directional()),
        &edge,
      );
      let s = satd(fi, ts, &at) as f32 * scale;
      c.cost += s;
      if c.mode == PredictionMode::DC_PRED && bsize.cfl_allowed() {
        // The first of them.
        let alpha = fit_alpha(ts, &at, ac, energy);
        alphas[p - 1] = alpha;
        if alpha == 0 {
          cfl_cost += s;
        } else {
          predict(
            fi,
            ts,
            &at,
            PredictionMode::UV_CFL_PRED,
            IntraParam::Alpha(alpha),
            ac,
            None,
            &edge,
          );
          cfl_cost += satd(fi, ts, &at) as f32 * scale;
        }
      }
    }
  }
  for c in &mut chroma {
    let mut bits = uv_cost(cw, c.mode);
    if c.mode.is_directional() {
      bits += angle_cost(cw, bsize, c.mode, c.delta);
    }
    c.cost += bits as f32 * per_bit;
  }
  if alphas != [0; 2] {
    let cfl = CFLParams::from_alpha(alphas[0], alphas[1]);
    let mode = PredictionMode::UV_CFL_PRED;
    let bits = uv_cost(cw, mode) + cfl_cost_of(cw, cfl);
    let cost = cfl_cost + bits as f32 * per_bit;
    chroma.push(Candidate { cost, mode, delta: 0, cfl });
  }
  chroma.sort_unstable_by(|a, b| a.cost.total_cmp(&b.cost));

  // Chroma: weigh.
  let mut limit = loose;
  let luma_coeff = best.has_coeff;
  let mut in_place = None;
  let param_of = |c: &Candidate, p: usize| {
    if c.mode.is_cfl() {
      (IntraParam::Alpha(c.cfl.alpha(p - 1)), ac)
    } else {
      (IntraParam::AngleDelta(c.delta), [].as_slice())
    }
  };
  let tx_type_of = |mode| {
    if uv_tx_size.width() >= 32 || uv_tx_size.height() >= 32 {
      TxType::DCT_DCT
    } else {
      uv_intra_mode_to_tx_type_context(mode)
    }
  };
  let mut chosen = None;
  let window = chroma[0].cost * screening.chroma_window;
  let tried = chroma.iter().take(screening.chroma_modes.max(1));
  for (i, c) in tried.take_while(|c| c.cost <= window).enumerate() {
    let mut bits = uv_cost(cw, c.mode);
    if c.mode.is_directional() {
      bits += angle_cost(cw, bsize, c.mode, c.delta);
    }
    if c.mode.is_cfl() {
      bits += cfl_cost_of(cw, c.cfl);
    }
    let mut rate = luma_rate + eighths(bits);
    let tx_type = tx_type_of(c.mode);
    let w = &mut WriterCounter::new();
    let none = w.tell_frac();
    let mut distortion = luma_distortion;
    in_place = Some(i);
    for p in 1..3 {
      ts.qc.update(
        qidx,
        uv_tx_size,
        fi.sequence.bit_depth,
        fi.dc_delta_q[p],
        fi.ac_delta_q[p],
      );
      let (param, ac) = param_of(c, p);
      predict_unit(fi, ts, &mut edges, &place(p), c.mode, param, ac);
      take_residual(ts, &place(p), &mut residual.data);
      distortion += weigh_unit(
        fi,
        ts,
        cw,
        w,
        &place(p),
        c.mode,
        &residual.data,
        tx_type,
        qidx,
        root(block_weight(fi, frame_bo)) * root(fi.dist_scale[p]),
        false,
        &mut spare[p - 1],
        None,
      );
    }
    rate += w.tell_frac() - none;
    cw.rollback(checkpoint);
    let rd = weighted_cost(fi, rate, distortion);
    if rd < limit {
      limit = rd;
      chosen = Some(i);
      for p in 1..3 {
        std::mem::swap(&mut spare[p - 1], &mut slot.units[p]);
      }
      best.pred_mode_chroma = c.mode;
      best.angle_delta.uv = c.delta;
      best.pred_cfl_params = c.cfl;
      best.has_coeff =
        luma_coeff || slot.units[1].eob != 0 || slot.units[2].eob != 0;
    }
  }
  if let Some(i) = chosen {
    let c = &chroma[i];
    if choose && (slot.units[1].eob != 0 || slot.units[2].eob != 0) {
      let mut bits = uv_cost(cw, c.mode);
      if c.mode.is_directional() {
        bits += angle_cost(cw, bsize, c.mode, c.delta);
      }
      if c.mode.is_cfl() {
        bits += cfl_cost_of(cw, c.cfl);
      }
      let mut rate = luma_rate + eighths(bits);
      let mut distortion = luma_distortion;
      let w = &mut WriterCounter::new();
      let none = w.tell_frac();
      for p in 1..3 {
        ts.qc.update(
          qidx,
          uv_tx_size,
          fi.sequence.bit_depth,
          fi.dc_delta_q[p],
          fi.ac_delta_q[p],
        );
        if in_place != chosen {
          let (param, ac) = param_of(c, p);
          predict_unit(fi, ts, &mut edges, &place(p), c.mode, param, ac);
        }
        take_residual(ts, &place(p), &mut residual.data);
        distortion += weigh_unit(
          fi,
          ts,
          cw,
          w,
          &place(p),
          c.mode,
          &residual.data,
          tx_type_of(c.mode),
          qidx,
          root(block_weight(fi, frame_bo)) * root(fi.dist_scale[p]),
          true,
          &mut slot.units[p],
          None,
        );
      }
      rate += w.tell_frac() - none;
      cw.rollback(checkpoint);
      in_place = chosen;
      limit = weighted_cost(fi, rate, distortion);
      best.has_coeff =
        luma_coeff || slot.units[1].eob != 0 || slot.units[2].eob != 0;
    }
    if limit >= budget {
      return best;
    }
    for p in 1..3 {
      let at = place(p);
      if in_place != chosen {
        let (param, ac) = param_of(c, p);
        predict_unit(fi, ts, &mut edges, &at, c.mode, param, ac);
      }
      let unit = &mut slot.units[p];
      reconstruct_unit(fi, ts, &at, tx_type_of(c.mode), qidx, unit);
      keep_samples(ts, &at, unit);
    }
    best.rd_cost = limit;
    finish(cw, &mut best, slot, tile_bo, bsize);
  }
  best
}

/// The place of each transform block of the luma of a block, in the order they
/// are coded in, with its column and row.
fn parts_of(
  bo: TileBlockOffset, bsize: BlockSize, tx_size: TxSize,
) -> impl Iterator<Item = (TileBlockOffset, usize, usize)> {
  let columns = bsize.width() / tx_size.width();
  let rows = bsize.height() / tx_size.height();
  (0..rows * columns).map(move |i| {
    let (x, y) = (i % columns, i / columns);
    let bo = TileBlockOffset(BlockOffset {
      x: bo.0.x + x * tx_size.width_mi(),
      y: bo.0.y + y * tx_size.height_mi(),
    });
    (bo, x, y)
  })
}

/// Weighs the luma of the block at `at` in the mode of `best`, in transform
/// blocks of the size at `at`. Each is predicted from those before it, and has
/// the best transform type for itself, of the DCT, the one that goes with the
/// mode and that of the whole block.
///
/// Puts the coefficients into the first of `units`, and leaves the samples in
/// the reconstruction. Gives the rate, with `rate` for what comes before the
/// coefficients, and the error, unless the cost reaches `limit`. The caller
/// rolls `cw` back.
fn weigh_parts<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, best: &PartitionParameters, at: Place, qidx: u8,
  scale: f32, choose_levels: bool, mut rate: u32, limit: f64,
  units: &mut [Box<Unit<T>>; 2], parts: &mut [Part; MAX_PARTS],
) -> Option<(u32, f64)> {
  let [all, unit] = units;
  let Place { bo, bsize, tx_size, .. } = at;
  let area = tx_size.area();
  let mode = best.pred_mode_luma;
  let param = IntraParam::AngleDelta(best.angle_delta.y);
  let depth = fi.sequence.bit_depth;
  ts.qc.update(qidx, tx_size, depth, fi.dc_delta_q[0], fi.ac_delta_q[0]);
  let filter = edge_filter(ts, &at, mode);
  let mut types = ArrayVec::<TxType, 3>::new();
  let natural = uv_intra_mode_to_tx_type_context(mode);
  for tx_type in [TxType::DCT_DCT, natural, best.tx_types.first()] {
    if !types.contains(&tx_type) {
      types.push(tx_type);
    }
  }
  let mut distortion = 0.;
  let mut residual = Aligned::new([0i16; MAX_AREA]);
  all.eob = 0;
  for (i, (part_bo, x, y)) in parts_of(bo, bsize, tx_size).enumerate() {
    let at = Place { bo: part_bo, ..at };
    let mut edge_buf = Aligned::uninit_array();
    let rec = ts.rec.planes[0].as_const();
    let edge = get_intra_edges(
      &mut edge_buf,
      &rec,
      bo,
      x,
      y,
      bsize,
      part_bo.plane_offset(rec.plane_cfg),
      tx_size,
      depth,
      Some(mode),
      param,
      ts.partition.goes_by_columns(),
    );
    predict(fi, ts, &at, mode, param, &[], filter, &edge);
    take_residual(ts, &at, &mut residual.data);
    let before = cw.checkpoint(&bo, fi.sequence.chroma_sampling);
    let mut weigh = |cw: &mut ContextWriter, tx_type, choose_levels| {
      let w = &mut WriterCounter::new();
      let none = w.tell_frac();
      let error = weigh_unit(
        fi,
        ts,
        cw,
        w,
        &at,
        mode,
        &residual.data,
        tx_type,
        qidx,
        scale,
        choose_levels,
        unit,
        None,
      );
      (w.tell_frac() - none, error)
    };
    let mut least = (f64::INFINITY, TxType::DCT_DCT);
    for &tx_type in &types {
      let (bits, error) = weigh(cw, tx_type, false);
      cw.rollback(&before);
      let cost = weighted_cost(fi, bits, error);
      if cost < least.0 {
        least = (cost, tx_type);
      }
    }
    let tx_type = least.1;
    let (bits, error) = weigh(cw, tx_type, choose_levels);
    rate += bits;
    distortion += error;
    if weighted_cost(fi, rate, distortion) >= limit {
      return None;
    }
    all.qcoeffs.data[i * area..][..area]
      .copy_from_slice(&unit.qcoeffs.data[..area]);
    all.eob += unit.eob;
    parts[i] = Part { eob: unit.eob, tx_type };
    reconstruct_unit(fi, ts, &at, tx_type, qidx, unit);
  }
  Some((rate, distortion))
}

fn finish<T: Pixel>(
  cw: &mut ContextWriter, best: &mut PartitionParameters, slot: &mut Slot<T>,
  tile_bo: TileBlockOffset, bsize: BlockSize,
) {
  best.bo = tile_bo;
  best.bsize = bsize;
  slot.bo = Some(tile_bo);
  slot.mode = best.pred_mode_luma;
  cw.bc.blocks.set_mode(tile_bo, bsize, best.pred_mode_luma);
}

fn angle_cost(
  cw: &ContextWriter, bsize: BlockSize, mode: PredictionMode, delta: i8,
) -> u32 {
  // Smaller blocks code no angle.
  if bsize < BlockSize::BLOCK_8X8 {
    return 0;
  }
  symbol_cost(
    &cw.fc.angle_delta_cdf[mode as usize - PredictionMode::V_PRED as usize],
    (delta + 3) as usize,
  )
}

fn cfl_cost_of(cw: &ContextWriter, cfl: CFLParams) -> u32 {
  let mut bits = symbol_cost(&cw.fc.cfl_sign_cdf, cfl.joint_sign() as usize);
  for uv in 0..2 {
    if cfl.sign[uv] != CFLSign::CFL_SIGN_ZERO {
      bits += symbol_cost(
        &cw.fc.cfl_alpha_cdf[cfl.context(uv)],
        cfl.index(uv) as usize,
      );
    }
  }
  bits
}

/// Codes a block as `decide` left it. Returns false, with nothing done, when
/// the choice is not at hand.
pub(crate) fn code<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w_pre_cdef: &mut W, w_post_cdef: &mut W,
  bsize: BlockSize, tile_bo: TileBlockOffset, mode: &PartitionParameters,
) -> bool {
  let Some(index) = slot_of(bsize, tile_bo) else {
    return false;
  };
  let Some(state) = ts.quick.take() else {
    return false;
  };
  let slot = &state.slots[index];
  if slot.bo != Some(tile_bo) {
    ts.quick = Some(state);
    return false;
  }
  cw.bc.blocks.set_segmentation_idx(tile_bo, bsize, mode.sidx);
  cw.bc.set_palette(tile_bo, bsize, &mode.palette);
  cw.bc.filter_intra = None;
  let skip = !mode.has_coeff;
  let w = if cw.bc.cdef_coded { &mut *w_post_cdef } else { &mut *w_pre_cdef };
  let cdef_coded =
    encode_block_pre_cdef(&fi.sequence, ts, cw, w, bsize, tile_bo, skip);
  let w = if cdef_coded { w_post_cdef } else { w_pre_cdef };
  write_block_modes(
    fi,
    ts,
    cw,
    w,
    mode.pred_mode_luma,
    mode.pred_mode_chroma,
    mode.angle_delta,
    bsize,
    tile_bo,
    skip,
    mode.pred_cfl_params,
    mode.tx_size,
  );
  let mono = fi.sequence.chroma_sampling == ChromaSampling::Cs400;
  let PlaneConfig { xdec, ydec, .. } = ts.input.planes[1].cfg;
  for plane in 0..if mono { 1 } else { 3 } {
    let (xdec, ydec) = if plane == 0 { (0, 0) } else { (xdec, ydec) };
    let (tx_size, pred) = if plane == 0 {
      (mode.tx_size, mode.pred_mode_luma)
    } else {
      (bsize.largest_chroma_tx_size(xdec, ydec), mode.pred_mode_chroma)
    };
    let tx_type = if plane == 0 {
      mode.tx_types.first()
    } else if tx_size.width() >= 32 || tx_size.height() >= 32 {
      TxType::DCT_DCT
    } else {
      uv_intra_mode_to_tx_type_context(pred)
    };
    // The samples of a block are kept whole.
    let whole = if plane == 0 {
      max_txsize_rect_lookup[bsize as usize]
    } else {
      tx_size
    };
    let at = Place { bo: tile_bo, bsize, plane, tx_size: whole, xdec, ydec };
    let unit = &slot.units[plane];
    put_samples(ts, &at, unit);
    if skip {
      continue;
    }
    let one = [Part { eob: unit.eob, tx_type }];
    let parts = if tx_size == whole { &one[..] } else { &slot.parts };
    let area = av1_get_coded_tx_size(tx_size).area();
    let places = parts_of(tile_bo, bsize, tx_size);
    for ((part, qcoeffs), (bo, ..)) in
      parts.iter().zip(unit.qcoeffs.data.chunks_exact(area)).zip(places)
    {
      cw.write_coeffs_lv_map(
        w,
        plane,
        bo,
        qcoeffs,
        part.eob,
        pred,
        tx_size,
        part.tx_type,
        bsize.subsampled_size(xdec, ydec).unwrap(),
        xdec,
        ydec,
        fi.use_reduced_tx_set,
        tx_size.width(),
        tx_size.height(),
        fi.cpu_feature_level,
      );
    }
  }
  ts.quick = Some(state);
  true
}

/// How a block is to be divided, as far as its source tells.
#[derive(Copy, Clone, PartialEq, Eq)]
pub(crate) enum Shape {
  Whole,
  Split,
  Open,
}

/// Looks at the variance of the source in blocks of 8x8. A flat block stays
/// whole, and one with flat and busy parts is split; the rest is searched.
pub(crate) fn shape<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, bsize: BlockSize,
  tile_bo: TileBlockOffset,
) -> Shape {
  let Some(screening) = &fi.config.speed_settings.screening else {
    return Shape::Open;
  };
  if bsize < BlockSize::BLOCK_16X16 {
    return Shape::Open;
  }
  let n = bsize.width() / 8;
  let src =
    ts.input_tile.planes[0].subregion(Area::BlockStartingAt { bo: tile_bo.0 });
  let (mut most, mut least) = (0u32, u32::MAX);
  for y in 0..n {
    for x in 0..n {
      let v =
        crate::av1::enc::activity::variance_8x8(&src.subregion(Area::Rect {
          x: 8 * x as isize,
          y: 8 * y as isize,
          width: 8,
          height: 8,
        }));
      most = most.max(v);
      least = least.min(v);
    }
  }
  // The step of the quantizer in samples, squared, over a block of 64.
  let step = f32::from(
    crate::av1::enc::quantize::ac_q(fi.base_q_idx, 0, fi.sequence.bit_depth)
      .get(),
  ) / 8.;
  let unit = step * step * 64.;
  if bsize == BlockSize::BLOCK_32X32 {
    return if most as f32 <= screening.flat_32x32 * unit {
      Shape::Whole
    } else {
      Shape::Split
    };
  }
  if most as f32 <= screening.flat_16x16 * unit {
    return Shape::Whole;
  }
  if most as f32 > (least as f32 + unit) * screening.contrast {
    return Shape::Split;
  }
  Shape::Open
}
