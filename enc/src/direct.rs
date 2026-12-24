// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Blocks decided without coding any candidate.
//!
//! The blocks of a superblock are laid out from the source alone: each size
//! is predicted from the source's own samples, and what the Hadamard
//! transform leaves of the difference stands for the cost. The modes of each
//! block are then picked the same way against the reconstruction, and the
//! block is coded once.

use crate::api::DirectSettings;
use crate::context::*;
use crate::cpu_features::CpuFeatureLevel;
use crate::ec::*;
use crate::encoder::*;
use crate::frame::*;
use crate::kept::KeptBlock;
use crate::partition::*;
use crate::predict::{
  pred_cfl_ac, AngleDelta, IntraEdgeFilterParameters, IntraParam,
  PredictionMode, RAV1E_INTRA_MODES,
};
use crate::rdo::*;
use crate::segmentation::select_segment;
use crate::tiling::*;
use crate::transform::{TxSize, TxType};
use crate::util::*;
use arrayvec::ArrayVec;
use std::mem::MaybeUninit;

/// The modes that lay blocks out.
const LAYOUT_MODES: [PredictionMode; 4] = [
  PredictionMode::DC_PRED,
  PredictionMode::V_PRED,
  PredictionMode::H_PRED,
  PredictionMode::SMOOTH_PRED,
];

/// What `get_intra_edges` is asked for where no mode reads past the ends of
/// the two sides, nor the corner between them.
const BOTH_SIDES: Option<PredictionMode> = Some(PredictionMode::SMOOTH_PRED);

/// The bits a block takes for more than its coefficients, as far as the
/// layout is concerned.
const BLOCK_BITS: f32 = 10.0;

/// Which blocks of a superblock are split, for each size from 8x8 up, with a
/// bit for each 8x8 that a block starts at. A block says so whether or not
/// the one around it is split.
#[derive(Clone, Copy, Default)]
struct Layout {
  split: [u64; 4],
  /// The blocks that would cost about the same the other way.
  close: [u64; 4],
}

/// The size's place in a [`Layout`], and the block's bit.
fn slot(bsize: BlockSize, bo: TileBlockOffset) -> (usize, u64) {
  let bit = (bo.0.y % 16 / 2) * 8 + bo.0.x % 16 / 2;
  (bsize.width_log2() - 3, 1 << bit)
}

/// What the symbols of a superblock are written to. They are kept apart
/// before and after the place of the CDEF index when that is decided later.
pub(crate) struct Output<'a, W> {
  pub(crate) before: &'a mut W,
  pub(crate) after: Option<&'a mut W>,
}

impl<W: Writer> Output<'_, W> {
  fn at(&mut self, cdef_coded: bool) -> &mut W {
    match &mut self.after {
      Some(after) if cdef_coded => after,
      _ => self.before,
    }
  }

  fn tell_frac(&mut self) -> u32 {
    let after = self.after.as_mut().map_or(0, |w| w.tell_frac());
    self.before.tell_frac() + after
  }

  fn checkpoint(&mut self) -> (WriterCheckpoint, Option<WriterCheckpoint>) {
    let after = self.after.as_mut().map(|w| w.checkpoint());
    (self.before.checkpoint(), after)
  }

  fn rollback(&mut self, to: &(WriterCheckpoint, Option<WriterCheckpoint>)) {
    self.before.rollback(&to.0);
    if let (Some(after), Some(to)) = (&mut self.after, &to.1) {
      after.rollback(to);
    }
  }
}

/// The modes that are always looked at.
const COARSE: [PredictionMode; 5] = [
  PredictionMode::DC_PRED,
  PredictionMode::V_PRED,
  PredictionMode::H_PRED,
  PredictionMode::SMOOTH_PRED,
  PredictionMode::PAETH_PRED,
];

/// The modes that are like the best of [`COARSE`].
const fn finer(mode: PredictionMode) -> &'static [PredictionMode] {
  use PredictionMode::*;
  match mode {
    V_PRED => &[D67_PRED, D113_PRED, SMOOTH_V_PRED],
    H_PRED => &[D203_PRED, D157_PRED, SMOOTH_H_PRED],
    SMOOTH_PRED => &[SMOOTH_V_PRED, SMOOTH_H_PRED, D45_PRED],
    PAETH_PRED => &[D135_PRED, D113_PRED, D157_PRED],
    _ => &[D45_PRED, D135_PRED],
  }
}

fn child(bo: TileBlockOffset, bsize: BlockSize, i: usize) -> TileBlockOffset {
  let half = bsize.width_mi() / 2;
  TileBlockOffset(BlockOffset {
    x: bo.0.x + (i & 1) * half,
    y: bo.0.y + (i >> 1) * half,
  })
}

/// What a bit costs in units of the transformed difference: distortion is
/// its square, so the square root of the multiplier.
fn bit_cost<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, bo: TileBlockOffset,
  bsize: BlockSize,
) -> f32 {
  let scale = spatiotemporal_scale(fi, ts.to_frame_block_offset(bo), bsize);
  let scale = scale.0 as f64 / DistortionScale::default().0 as f64;
  (fi.lambda / scale.max(1e-6)).sqrt() as f32
}

/// One plane of a block whose modes are compared.
struct Trials<'a, T: Pixel> {
  source: PlaneRegion<'a, T>,
  rec: PlaneRegionMut<'a, T>,
  tile_rect: TileRect,
  tx_size: TxSize,
  bit_depth: usize,
  cpu: CpuFeatureLevel,
}

impl<'a, T: Pixel> Trials<'a, T> {
  fn new(
    fi: &FrameInvariants<T>, ts: &'a mut TileStateMut<'_, T>, plane: usize,
    bo: TileBlockOffset, tx_size: TxSize,
  ) -> Self {
    let PlaneConfig { xdec, ydec, .. } = ts.input.planes[plane].cfg;
    let tile_rect = ts.tile_rect().decimated(xdec, ydec);
    let area = Area::BlockStartingAt { bo: bo.0 };
    Trials {
      source: ts.input_tile.planes[plane].subregion(area),
      rec: ts.rec.planes[plane].subregion_mut(area),
      tile_rect,
      tx_size,
      bit_depth: fi.sequence.bit_depth,
      cpu: fi.cpu_feature_level,
    }
  }

  /// The transformed difference that `mode` leaves of the block.
  fn difference(
    &mut self, edge: &IntraEdge<'_, T>, mode: PredictionMode,
    param: IntraParam, ac: &[i16], ief: IntraEdgeFilterParameters,
  ) -> u32 {
    mode.predict_intra(
      self.tile_rect,
      &mut self.rec,
      self.tx_size,
      self.bit_depth,
      ac,
      param,
      mode.is_directional().then_some(ief),
      edge,
      self.cpu,
    );
    crate::dist::get_satd(
      &self.source,
      &self.rec.as_const(),
      self.tx_size.width(),
      self.tx_size.height(),
      self.bit_depth,
      self.cpu,
    )
  }
}

/// The sum of the products of `ac`, the luma part of a chroma block, with
/// itself, and with what `source` differs from `mean` by, or 0 without one.
fn products<T: Pixel>(
  ac: &[i16], width: usize, bit_depth: usize,
  source: Option<(&PlaneRegion<'_, T>, u16)>,
) -> i64 {
  // Up to 10 bits, a row of 32 products of 14 bit magnitudes is within the
  // 32 bits that the vector instructions multiply and add in.
  fn row(ac: &[i16], other: impl Iterator<Item = i16>, narrow: bool) -> i64 {
    let pairs =
      ac.iter().zip(other).map(|(&a, b)| i32::from(a) * i32::from(b));
    if narrow {
      i64::from(pairs.sum::<i32>())
    } else {
      pairs.map(i64::from).sum()
    }
  }
  debug_assert!(width <= 32);
  let narrow = bit_depth <= 10;
  let rows = ac.chunks_exact(width);
  match source {
    None => rows.map(|ac| row(ac, ac.iter().copied(), narrow)).sum(),
    Some((source, mean)) => rows
      .zip(source.rows_iter())
      .map(|(ac, source)| {
        let mean = mean as i16;
        let source = source[..width].iter();
        row(ac, source.map(|&s| i16::cast_from(s) - mean), narrow)
      })
      .sum(),
  }
}

/// Lays out the block at `bo` and returns its cost.
fn lay_out<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  settings: DirectSettings, bsize: BlockSize, bo: TileBlockOffset,
  layout: &mut Layout,
) -> f32 {
  if bo.0.x >= ts.mi_width || bo.0.y >= ts.mi_height {
    return 0.0;
  }
  let inside = bo.0.x + bsize.width_mi() <= ts.mi_width
    && bo.0.y + bsize.height_mi() <= ts.mi_height;
  let bit = bit_cost(fi, ts, bo, bsize);
  let mut whole = f32::INFINITY;
  let smallest = bsize == BlockSize::BLOCK_8X8
    || (inside && bsize <= fi.partition_range.min);
  let (level, here) = slot(bsize, bo);
  if smallest || (inside && bsize <= fi.partition_range.max) {
    let tx_size = max_txsize_rect_lookup[bsize as usize];
    let mut edge_buf = Aligned::uninit_array();
    let source = &ts.input_tile.planes[0];
    let edge = get_intra_edges(
      &mut edge_buf,
      source,
      bo,
      0,
      0,
      bsize,
      bo.plane_offset(source.plane_cfg),
      tx_size,
      fi.sequence.bit_depth,
      BOTH_SIDES,
      IntraParam::None,
    );
    let ief = IntraEdgeFilterParameters::new(0, None, None);
    let mut trials = Trials::new(fi, ts, 0, bo, tx_size);
    let mut best = u32::MAX;
    for &mode in &LAYOUT_MODES {
      let param = IntraParam::None;
      best = best.min(trials.difference(&edge, mode, param, &[], ief));
    }
    let area = (bsize.width() * bsize.height()) as f32;
    whole = best as f32 + bit * BLOCK_BITS;
    // So little is left that no layout does better.
    if smallest
      || (best as f32) < area * bit * f32::from(settings.flat) / 1000.0
    {
      return whole;
    }
  }
  let mut split = 0.0;
  let half = bsize.subsize(PartitionType::PARTITION_SPLIT).unwrap();
  let near = if bsize <= BlockSize::BLOCK_16X16 {
    1.0 + f32::from(settings.close_layouts) / 100.0
  } else {
    1.0
  };
  for i in 0..4 {
    split += lay_out(fi, ts, settings, half, child(bo, bsize, i), layout);
    if split >= whole * near {
      return whole;
    }
  }
  if whole.is_finite() && whole < split * near {
    layout.close[level] |= here;
  }
  if split < whole {
    layout.split[level] |= here;
    split
  } else {
    whole
  }
}

/// What is settled of a superblock while it is coded.
struct Plan {
  settings: DirectSettings,
  layout: Layout,
  /// How the blocks of 8x8 and of 16x16 were coded, in the places of
  /// [`Layout`]. A block is only ever coded after the same blocks, so one that
  /// is coded again is coded the same.
  coded: [[Option<Coded>; 64]; 2],
}

/// Codes the superblock at `bo`.
pub(crate) fn encode_superblock<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w: &mut Output<'_, W>, settings: DirectSettings,
  bo: TileBlockOffset,
) {
  let mut layout = Layout::default();
  let bsize = BlockSize::BLOCK_64X64;
  lay_out(fi, ts, settings, bsize, bo, &mut layout);
  let mut plan = Plan { settings, layout, coded: [[None; 64]; 2] };
  // Most blocks are coded once, and their symbols need not be kept.
  let held = cw.fc_log.hold(false);
  encode_partition(fi, ts, cw, w, bsize, bo, &mut plan, false);
  cw.fc_log.hold(held);
}

/// The cost of what was coded at `bo` since `tell`.
fn coded_cost<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, w: &mut Output<'_, W>,
  bsize: BlockSize, bo: TileBlockOffset, tell: u32,
) -> f64 {
  let mut distortion = compute_luma_distortion(fi, ts, bsize, bo);
  if fi.sequence.chroma_sampling != ChromaSampling::Cs400 {
    distortion += compute_chroma_distortion(fi, ts, bsize, bo, 1);
    distortion += compute_chroma_distortion(fi, ts, bsize, bo, 2);
  }
  compute_rd_cost(fi, w.tell_frac() - tell, distortion)
}

/// Codes what `code` writes for one of two choices: `likely`, unless the
/// other costs less, which it returns.
///
/// `code` is told whether what it codes may have to be coded again.
fn code_cheaper<T: Pixel, W: Writer, C: Copy>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w: &mut Output<'_, W>, bsize: BlockSize,
  bo: TileBlockOffset, [likely, other]: [C; 2],
  mut code: impl FnMut(
    &mut TileStateMut<'_, T>,
    &mut ContextWriter,
    &mut Output<'_, W>,
    C,
    bool,
  ),
) -> bool {
  let held = cw.fc_log.hold(true);
  let start =
    (cw.checkpoint(&bo, fi.sequence.chroma_sampling), w.checkpoint());
  let tell = w.tell_frac();
  code(ts, cw, w, other, true);
  let cost = coded_cost(fi, ts, w, bsize, bo, tell);
  cw.rollback(&start.0);
  w.rollback(&start.1);
  code(ts, cw, w, likely, false);
  let other_is_cheaper = cost < coded_cost(fi, ts, w, bsize, bo, tell);
  if other_is_cheaper {
    cw.rollback(&start.0);
    w.rollback(&start.1);
  }
  cw.fc_log.hold(held);
  if other_is_cheaper {
    code(ts, cw, w, other, false);
  }
  other_is_cheaper
}

/// Codes the block at `bo` as it is laid out. `again` says that it may be
/// coded again.
#[allow(clippy::too_many_arguments)]
fn encode_partition<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w: &mut Output<'_, W>, bsize: BlockSize,
  bo: TileBlockOffset, plan: &mut Plan, again: bool,
) {
  if bo.0.x >= ts.mi_width || bo.0.y >= ts.mi_height {
    return;
  }
  let (level, here) = slot(bsize, bo);
  let split = plan.layout.split[level] & here != 0;
  if plan.layout.close[level] & here != 0 {
    let choices = [split, !split];
    code_cheaper(
      fi,
      ts,
      cw,
      w,
      bsize,
      bo,
      choices,
      |ts, cw, w, split, more| {
        encode_partition_as(
          fi,
          ts,
          cw,
          w,
          bsize,
          bo,
          plan,
          split,
          again || more,
        )
      },
    );
  } else {
    encode_partition_as(fi, ts, cw, w, bsize, bo, plan, split, again);
  }
}

#[allow(clippy::too_many_arguments)]
fn encode_partition_as<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w: &mut Output<'_, W>, bsize: BlockSize,
  bo: TileBlockOffset, plan: &mut Plan, split: bool, again: bool,
) {
  let partition = if split {
    PartitionType::PARTITION_SPLIT
  } else {
    PartitionType::PARTITION_NONE
  };
  let cdef_coded = cw.bc.cdef_coded;
  cw.write_partition(w.at(cdef_coded), bo, partition, bsize);
  let subsize = bsize.subsize(partition).unwrap();
  if split {
    for i in 0..4 {
      let child = child(bo, bsize, i);
      encode_partition(fi, ts, cw, w, subsize, child, plan, again);
    }
  } else {
    encode_block(fi, ts, cw, w, bsize, bo, plan, again);
    cw.bc.update_partition_context(bo, subsize, bsize);
  }
}

/// The modes of luma and of chroma, each with its angle delta.
#[derive(Clone, Copy)]
struct Modes {
  luma: (PredictionMode, i8),
  chroma: (PredictionMode, i8),
  cfl: CFLParams,
}

/// How a block was coded.
#[derive(Clone, Copy)]
struct Coded {
  modes: Modes,
  skip: bool,
}

#[allow(clippy::too_many_arguments)]
fn encode_block<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w: &mut Output<'_, W>, bsize: BlockSize,
  bo: TileBlockOffset, plan: &mut Plan, again: bool,
) {
  let (level, here) = slot(bsize, bo);
  let mut known =
    plan.coded.get_mut(level).map(|c| &mut c[here.trailing_zeros() as usize]);
  if let Some(Some(coded)) = known {
    code_block_again(fi, ts, cw, w, bsize, bo, *coded);
    return;
  }

  let bit = bit_cost(fi, ts, bo, bsize);
  let PlaneConfig { xdec, ydec, .. } = ts.input.planes[1].cfg;
  let with_chroma = |ts: &mut TileStateMut<'_, T>, luma| {
    let (chroma, cfl) = if fi.sequence.chroma_sampling == ChromaSampling::Cs400
    {
      (luma, CFLParams::default())
    } else {
      pick_chroma(fi, ts, bsize, bo, xdec, ydec, luma, bit)
    };
    Modes { luma, chroma, cfl }
  };
  let (best, second) = pick_luma(fi, ts, cw, plan.settings, bsize, bo, bit);
  let best = with_chroma(ts, best);
  let coded = if let Some(second) = second {
    let second = with_chroma(ts, second);
    let mut coded = [None; 2];
    let second_is_cheaper = code_cheaper(
      fi,
      ts,
      cw,
      w,
      bsize,
      bo,
      [(best, 0), (second, 1)],
      |ts, cw, w, (modes, which), more| {
        if let Some(coded) = coded[which] {
          code_block_again(fi, ts, cw, w, bsize, bo, coded);
          return;
        }
        coded[which] =
          Some(code_block(fi, ts, cw, w, bsize, bo, modes, again || more));
        if more {
          ts.kept.keep_recorded(bo, bsize);
        }
      },
    );
    if again && !second_is_cheaper {
      ts.kept.keep_recorded(bo, bsize);
    }
    coded[usize::from(second_is_cheaper)]
  } else {
    let coded = code_block(fi, ts, cw, w, bsize, bo, best, again);
    if again {
      ts.kept.keep_recorded(bo, bsize);
    }
    Some(coded)
  };
  if let Some(known) = &mut known {
    **known = coded;
  }
}

/// Codes a block, and records it if it may be coded again.
#[allow(clippy::too_many_arguments)]
fn code_block<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w: &mut Output<'_, W>, bsize: BlockSize,
  bo: TileBlockOffset, modes: Modes, again: bool,
) -> Coded {
  cw.fc_log.keep();
  let start =
    (cw.checkpoint(&bo, fi.sequence.chroma_sampling), w.checkpoint());
  let mut record = again.then(|| ts.kept.spare());
  let has_coeff = code_block_as(
    fi,
    ts,
    cw,
    w,
    bsize,
    bo,
    modes,
    false,
    None,
    record.as_deref_mut(),
  );
  if let Some(record) = record {
    ts.kept.recorded(record);
  }
  if !has_coeff {
    // Nothing was left to code, which has a shorter way to say.
    cw.rollback(&start.0);
    w.rollback(&start.1);
    cw.fc_log.settle();
    code_block_as(fi, ts, cw, w, bsize, bo, modes, true, None, None);
  }
  Coded { modes, skip: !has_coeff }
}

/// Codes a block as before, from what was kept of it.
fn code_block_again<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w: &mut Output<'_, W>, bsize: BlockSize,
  bo: TileBlockOffset, coded: Coded,
) {
  let Coded { modes, skip } = coded;
  let kept = ts.kept.take(bo, bsize);
  code_block_as(fi, ts, cw, w, bsize, bo, modes, skip, kept.as_deref(), None);
  ts.kept.put(bo, bsize, kept);
}

/// Returns whether the block has coefficients.
#[allow(clippy::too_many_arguments)]
fn code_block_as<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w: &mut Output<'_, W>, bsize: BlockSize,
  bo: TileBlockOffset, modes: Modes, skip: bool, kept: Option<&KeptBlock<T>>,
  record: Option<&mut KeptBlock<T>>,
) -> bool {
  let sidx = *select_segment(fi, ts, bo, bsize, false).start();
  cw.bc.blocks.set_segmentation_idx(bo, bsize, sidx);
  let coded = cw.bc.cdef_coded;
  let coded =
    encode_block_pre_cdef(&fi.sequence, ts, cw, w.at(coded), bsize, bo, skip);
  let decision = PartitionParameters {
    bo,
    bsize,
    pred_mode_luma: modes.luma.0,
    pred_mode_chroma: modes.chroma.0,
    pred_cfl_params: modes.cfl,
    angle_delta: AngleDelta { y: modes.luma.1, uv: modes.chroma.1 },
    sidx,
    ..Default::default()
  };
  encode_block_post_cdef(
    fi,
    ts,
    cw,
    w.at(coded),
    &decision,
    bsize,
    bo,
    skip,
    max_txsize_rect_lookup[bsize as usize],
    TxType::DCT_DCT,
    kept,
    record,
  )
}

fn pick_luma<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>, cw: &ContextWriter,
  settings: DirectSettings, bsize: BlockSize, bo: TileBlockOffset, bit: f32,
) -> ((PredictionMode, i8), Option<(PredictionMode, i8)>) {
  let probs = cdf_to_pdf(cw.get_cdf_intra_mode_kf(bo));
  let total: f32 = probs.iter().map(|&p| f32::from(p)).sum();
  let tx_size = max_txsize_rect_lookup[bsize as usize];
  let mut edge_buf = Aligned::uninit_array();
  let rec = ts.rec.planes[0].as_const();
  let edge = get_intra_edges(
    &mut edge_buf,
    &rec,
    bo,
    0,
    0,
    bsize,
    bo.plane_offset(rec.plane_cfg),
    tx_size,
    fi.sequence.bit_depth,
    None,
    IntraParam::None,
  );
  let ief = IntraEdgeFilterParameters::new(
    0,
    ts.above_block_info(bo, 0, 0),
    ts.left_block_info(bo, 0, 0),
  );
  let mut trials = Trials::new(fi, ts, 0, bo, tx_size);
  let mut cost = |mode: PredictionMode, delta| {
    let param = IntraParam::AngleDelta(delta);
    let left = trials.difference(&edge, mode, param, &[], ief);
    let bits = (total / f32::from(probs[mode as usize].max(1))).log2();
    left as f32 + bit * bits
  };
  let mut best = (f32::INFINITY, (PredictionMode::DC_PRED, 0_i8));
  let mut second = best;
  let mut consider = |cost: f32, mode: PredictionMode, delta: i8| {
    if cost < best.0 {
      if mode != best.1 .0 {
        second = best;
      }
      best = (cost, (mode, delta));
    } else if cost < second.0 && mode != best.1 .0 {
      second = (cost, (mode, delta));
    }
    best
  };
  let mut found = (f32::INFINITY, (PredictionMode::DC_PRED, 0));
  let modes: &[_] =
    if settings.fewer_modes { &COARSE } else { RAV1E_INTRA_MODES };
  for &mode in modes {
    let cost = cost(mode, 0);
    found = consider(cost, mode, 0);
  }
  if settings.fewer_modes {
    for &mode in finer(found.1 .0) {
      let cost = cost(mode, 0);
      found = consider(cost, mode, 0);
    }
  }
  if found.1 .0.is_directional() {
    for at in [2, 1] {
      let (mode, center) = found.1;
      for delta in [center - at, center + at] {
        let cost = cost(mode, delta);
        found = consider(cost, mode, delta);
      }
    }
  }
  let near = 1.0 + f32::from(settings.close_modes) / 100.0;
  (best.1, (second.0 < best.0 * near).then_some(second.1))
}

#[allow(clippy::too_many_arguments)]
fn pick_chroma<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>, bsize: BlockSize,
  bo: TileBlockOffset, xdec: usize, ydec: usize, luma: (PredictionMode, i8),
  bit: f32,
) -> ((PredictionMode, i8), CFLParams) {
  let tx_size = bsize.largest_chroma_tx_size(xdec, ydec);
  let uv_bsize = bsize.subsampled_size(xdec, ydec).unwrap();
  let area = Area::BlockStartingAt { bo: bo.0 };
  let bit_depth = fi.sequence.bit_depth;

  let mut ac = Aligned::<[MaybeUninit<i16>; 32 * 32]>::uninit_array();
  let use_cfl = bsize.cfl_allowed() && uv_bsize == tx_size.block_size();
  let ac: &[i16] = if use_cfl {
    let ac = &mut ac.data[..uv_bsize.area()];
    let source = ts.input_tile.planes[0].subregion(area);
    (match (xdec, ydec) {
      (0, 0) => pred_cfl_ac::<T, 0, 0>,
      (1, 0) => pred_cfl_ac::<T, 1, 0>,
      (_, _) => pred_cfl_ac::<T, 1, 1>,
    })(ac, &source, uv_bsize, 0, 0, fi.cpu_feature_level);
    // SAFETY: `pred_cfl_ac` fills as many values as the block has.
    unsafe { slice_assume_init_mut(ac) }
  } else {
    &[]
  };
  let energy = products::<T>(ac, uv_bsize.width(), bit_depth, None);

  let sides =
    if luma.0.is_directional() || luma.0 == PredictionMode::PAETH_PRED {
      None
    } else {
      BOTH_SIDES
    };

  let mut alphas = [0_i16; 2];
  // Luma's mode, no mode, and luma itself.
  let mut costs = [bit * 1.0, bit * 3.0, bit * 6.0];
  for p in 1..3 {
    let mut edge_buf = Aligned::uninit_array();
    let rec = ts.rec.planes[p].as_const();
    let edge = get_intra_edges(
      &mut edge_buf,
      &rec,
      bo,
      0,
      0,
      bsize,
      bo.plane_offset(rec.plane_cfg),
      tx_size,
      bit_depth,
      sides,
      IntraParam::None,
    );
    let ief = IntraEdgeFilterParameters::new(
      p,
      ts.above_block_info(bo, xdec, ydec),
      ts.left_block_info(bo, xdec, ydec),
    );
    let mut trials = Trials::new(fi, ts, p, bo, tx_size);
    if luma.0 != PredictionMode::DC_PRED {
      let param = IntraParam::AngleDelta(luma.1);
      costs[0] += trials.difference(&edge, luma.0, param, &[], ief) as f32;
    }
    let dc = PredictionMode::DC_PRED;
    let param = IntraParam::None;
    costs[1] += trials.difference(&edge, dc, param, &[], ief) as f32;
    if energy > 0 {
      // The least squares fit of what DC leaves to the shape of luma.
      let mean = u16::cast_from(trials.rec[0][0]);
      let source = Some((&trials.source, mean));
      let fit = products(ac, uv_bsize.width(), bit_depth, source);
      let alpha = (fit as f64 * 64.0 / energy as f64).round();
      alphas[p - 1] = alpha.clamp(-16.0, 16.0) as i16;
      let param = IntraParam::Alpha(alphas[p - 1]);
      let mode = PredictionMode::UV_CFL_PRED;
      costs[2] += trials.difference(&edge, mode, param, ac, ief) as f32;
    }
  }
  if luma.0 == PredictionMode::DC_PRED {
    costs[0] = f32::INFINITY;
  }
  let mut picks = ArrayVec::<_, 3>::new();
  picks.push((costs[1], (PredictionMode::DC_PRED, 0)));
  picks.push((costs[0], luma));
  if alphas != [0; 2] {
    picks.push((costs[2], (PredictionMode::UV_CFL_PRED, 0)));
  }
  let best = picks
    .into_iter()
    .min_by(|a, b| a.0.total_cmp(&b.0))
    .map_or((PredictionMode::DC_PRED, 0), |best| best.1);
  let cfl = if best.0.is_cfl() {
    CFLParams::from_alpha(alphas[0], alphas[1])
  } else {
    CFLParams::default()
  };
  (best, cfl)
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::frame::{AsRegion, Plane};

  /// The sums are those of 64 bit products, at the ends of the range too.
  fn sums_are_exact<T: Pixel>(bit_depth: usize) {
    let top = (1_i32 << bit_depth) - 1;
    for width in [4, 8, 16, 32] {
      for case in 0..3 {
        let sample = |x: usize, y: usize| match case {
          0 => (x + y) as i32 % 2 * top,
          1 => (x * 37 + y * 101) as i32 & top,
          _ => top,
        };
        let mut plane = Plane::<T>::new(width, 32, 0, 0, 0, 0);
        for (y, row) in plane.as_region_mut().rows_iter_mut().enumerate() {
          for (x, s) in row.iter_mut().enumerate() {
            *s = T::cast_from(sample(x, y));
          }
        }
        let ac: Vec<i16> = (0..width * 32)
          .map(|i| 8 * sample(i % width, i / width) - 8 * (top * (case % 2)))
          .map(|ac| ac as i16)
          .collect();
        for mean in [0, top / 2, top] {
          let fit: i64 = (0..ac.len())
            .map(|i| (i64::from(ac[i]), sample(i % width, i / width) - mean))
            .map(|(ac, d)| ac * i64::from(d))
            .sum();
          let source = plane.as_region();
          let source = Some((&source, mean as u16));
          assert_eq!(fit, products(&ac, width, bit_depth, source));
        }
        let energy: i64 = ac.iter().map(|&a| i64::from(a).pow(2)).sum();
        assert_eq!(energy, products::<T>(&ac, width, bit_depth, None));
      }
    }
  }

  #[test]
  fn chroma_sums_are_exact() {
    sums_are_exact::<u8>(8);
    sums_are_exact::<u16>(10);
    sums_are_exact::<u16>(12);
  }
}
