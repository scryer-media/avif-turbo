// SPDX-License-Identifier: BSD-3-Clause-Clear
//
// Derived from SVT-AV1-HDR at 22f52ae62
// (https://github.com/juliobbv-p/svt-av1-hdr):
//
// - `Source/Lib/Codec/product_coding_loop.c`: `tx_type_search`, and the loop
//   over transform blocks in `perform_tx_partitioning`.
//   Copyright(c) 2019 Intel Corporation
//   Copyright (c) 2016, Alliance for Open Media. All rights reserved
// - `Source/Lib/Codec/definitions.h`: the order of `tx_type_group`.
//   Copyright(c) 2019 Intel Corporation
//   Copyright (c) 2016, Alliance for Open Media. All rights reserved
//
// The Rust form follows that of scryer-rav1e at a52a5280, `src/tx_search.rs`.
// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// Changes made here:
// - Written in Rust, for intra blocks, whose sets hold seven types.
// - Each type is coded and measured by the encoder's own transform block coder.
//   The types share one prediction, and the levels and samples of the best one
//   are put back to be kept.
// - The sums of coefficients are compared by `SatdPrune`, with its threshold,
//   and a type is not left out for the rate of its name alone.
// - A block is given up by its rate; the caller weighs its error.
// - The types may be those of `SearchedTypes`, and a block may be given up by
//   its `Budget`.
// - A directional prediction may be turned by a delta.

//! Chooses a transform type for each transform block of a block.

use crate::av1::enc::context::*;
use crate::av1::enc::ec::{Writer, WriterBase, WriterCounter};
use crate::av1::enc::encoder::{
  write_luma_tx_block, FirstResidual, FrameInvariants, TrialLimit,
};
use crate::av1::enc::kept::CodedPlanes;
use crate::av1::enc::partition::BlockSize;
use crate::av1::enc::predict::PredictionMode;
use crate::av1::enc::rdo::{
  compute_luma_distortion, compute_rd_cost, rate_limit, RDOType,
  ScaledDistortion,
};
use crate::av1::enc::tiling::TileStateMut;
use crate::av1::enc::transform::{TxSize, TxType, TxTypes};
use crate::av1::enc::tx_prune::SatdPrune;
use crate::av1::enc::tx_type_prune::{Budget, SearchedTypes};
use crate::av1::enc::util::Pixel;
use std::mem;

/// The types there are for intra blocks, in the order they are tried.
const ORDER: [TxType; 7] = [
  TxType::DCT_DCT,
  TxType::V_DCT,
  TxType::H_DCT,
  TxType::ADST_ADST,
  TxType::ADST_DCT,
  TxType::DCT_ADST,
  TxType::IDTX,
];

/// The types of the transform blocks of `tx_size` in a block, what they cost
/// to write, and whether any has coefficients. The block is then in the
/// reconstruction, and `record` has its levels. `None` once the rate alone
/// costs `bound`, or the block does where `bound_tx_blocks` is on. The caller
/// rolls `cw` back.
pub(crate) fn search<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, mode: PredictionMode, angle_delta: i8,
  bsize: BlockSize, tile_bo: TileBlockOffset, tx_size: TxSize, bound: f64,
  mut record: Option<&mut CodedPlanes<T>>,
) -> Option<(TxTypes, u32, bool)> {
  let tx_set = get_tx_set(tx_size, fi.use_reduced_tx_set);
  let across = bsize.width_mi() / tx_size.width_mi();
  let down = bsize.height_mi() / tx_size.height_mi();
  let mut types = TxTypes::uniform(TxType::DCT_DCT);
  let mut block_has_coeff = false;

  let wr = &mut WriterCounter::new();
  let start = wr.tell_frac();
  let end = rate_limit(fi, bound, ScaledDistortion::zero());
  let end = end.saturating_add(start);
  let settings = &fi.config.speed_settings.transform;
  let searched = if settings.reduced_intra_types {
    SearchedTypes::reduced(tx_set, mode, cw.bc.filter_intra)
  } else {
    SearchedTypes::ALL
  };
  let without_dct = !searched.contains(TxType::DCT_DCT);
  let mut budget = settings.bound_tx_blocks.then(|| Budget::new(bound));
  // The type that is tried, and the best of the transform block.
  let (mut trial, mut kept) = (CodedPlanes::default(), CodedPlanes::default());
  let key = (mode, angle_delta, cw.bc.filter_intra, 0);

  for index in 0..across * down {
    let at = (index % across, index / across);
    let tx_bo = TileBlockOffset(BlockOffset {
      x: tile_bo.0.x + at.0 * tx_size.width_mi(),
      y: tile_bo.0.y + at.1 * tx_size.height_mi(),
    });
    if tx_bo.0.x >= ts.mi_width || tx_bo.0.y >= ts.mi_height {
      continue;
    }
    let code = |ts: &mut TileStateMut<'_, T>,
                cw: &mut ContextWriter,
                wr: &mut WriterBase<WriterCounter>,
                tx_type,
                limit: &mut TrialLimit<T>| {
      let (has_coeff, _) = write_luma_tx_block(
        fi,
        ts,
        cw,
        wr,
        mode,
        angle_delta,
        tile_bo,
        bsize,
        tx_size,
        tx_type,
        at,
        false,
        RDOType::PixelDistRealRate,
        true,
        limit,
      );
      has_coeff
    };

    let before = cw.checkpoint(&tx_bo, fi.sequence.chroma_sampling);
    let prune = fi.config.speed_settings.transform.prune_tx_search;
    let mut prune = prune.then(SatdPrune::new);
    let mut best = (f64::MAX, TxType::DCT_DCT);
    let mut residual = FirstResidual::of(at);
    for tx_type in ORDER {
      if av1_tx_used[tx_set as usize][tx_type as usize] == 0
        || !searched.contains(tx_type)
      {
        continue;
      }
      let counter = &mut WriterCounter::new();
      let tell = counter.tell_frac();
      let rate = rate_limit(fi, best.0, ScaledDistortion::zero());
      let mut limit = TrialLimit::rate(rate.saturating_add(tell));
      limit.prune = prune.take();
      limit.first = Some(&mut residual);
      limit.record = Some(trial.begin());
      if let Some(prune) = &mut limit.prune {
        prune.next_type();
      }
      let has_coeff = code(ts, cw, counter, tx_type, &mut limit);
      cw.rollback(&before);
      prune = limit.prune.take();
      // Without coefficients no type is written, and it is DCT_DCT. Where
      // that is not searched, the first such type stands for it.
      let stands_for_dct =
        tx_type == TxType::DCT_DCT || (without_dct && best.0 == f64::MAX);
      if limit.exceeded || (!has_coeff && !stands_for_dct) {
        continue;
      }
      let distortion =
        compute_luma_distortion(fi, ts, tx_size.block_size(), tx_bo);
      let rd = compute_rd_cost(fi, counter.tell_frac() - tell, distortion);
      if rd < best.0 {
        best = (rd, tx_type);
        trial.finish(key, &ts.rec, 0..1, tx_bo, tx_size.block_size());
        mem::swap(&mut trial, &mut kept);
      }
      if budget.as_ref().is_some_and(|budget| budget.is_hopeless(best.0)) {
        return None;
      }
    }
    if budget.as_mut().is_some_and(|budget| budget.spend(best.0)) {
      return None;
    }

    let mut limit = TrialLimit::rate(end);
    limit.record = record.as_deref_mut();
    // Nothing around the transform block has changed since its trials.
    if best.0 < f64::MAX {
      kept.restore(&mut ts.rec, 0..1, tx_bo, tx_size.block_size());
      limit.known = Some(kept.levels());
    }
    block_has_coeff |= code(ts, cw, wr, best.1, &mut limit);
    if limit.exceeded {
      return None;
    }
    types.set(index, best.1);
  }
  Some((types, wr.tell_frac() - start, block_has_coeff))
}
