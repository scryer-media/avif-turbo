// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.
//
// Ported from libaom at commit ff56526e29ed6ce585eae92e0987090bcff33d36, under
// the same licenses, from:
//   av1/encoder/cost.c
//   av1/encoder/cost.h
//   av1/encoder/rd.c
//   av1/encoder/txb_rdopt.c
//   av1/encoder/txb_rdopt_utils.h
// Copyright (c) 2016-2017, Alliance for Open Media. All rights reserved.
//
// Changed here: written in Rust over this encoder's CDFs, levels and scan
// orders; intra transform types only.

//! Coefficient rates summed from cost tables, in place of coding every symbol
//! of a block that is only being weighed.

use super::*;
use crate::cpu_features::CpuFeatureLevel;
use crate::ec::OD_BITRES;
use crate::predict::PredictionMode;
use arrayvec::ArrayVec;
use std::mem::MaybeUninit;

/// Fractional bits used for coefficient decisions, as in AV1_PROB_COST_SHIFT.
const COEFF_RATE_BITS: u8 = 9;

// libaom: av1_cost_symbol, av1_prob_cost (1/512 bit).
const PROB_COST: [u16; 128] = [
  512, 506, 501, 495, 489, 484, 478, 473, 467, 462, 456, 451, 446, 441, 435,
  430, 425, 420, 415, 410, 405, 400, 395, 390, 385, 380, 375, 371, 366, 361,
  356, 352, 347, 343, 338, 333, 329, 324, 320, 316, 311, 307, 302, 298, 294,
  289, 285, 281, 277, 273, 268, 264, 260, 256, 252, 248, 244, 240, 236, 232,
  228, 224, 220, 216, 212, 209, 205, 201, 197, 194, 190, 186, 182, 179, 175,
  171, 168, 164, 161, 157, 153, 150, 146, 143, 139, 136, 132, 129, 125, 122,
  119, 115, 112, 109, 105, 102, 99, 95, 92, 89, 86, 82, 79, 76, 73, 70, 66,
  63, 60, 57, 54, 51, 48, 45, 42, 38, 35, 32, 29, 26, 23, 20, 18, 15, 12, 9,
  6, 3,
];

/// What a symbol costs, in 1/512 bit.
pub(crate) fn symbol_cost(cdf: &[u16], symbol: usize) -> u32 {
  // libaom: av1_cost_tokens_from_cdf. rav1e stores its adaptation counter in
  // the last entry; the last symbol ends at zero.
  let hi = if symbol == 0 { 32768 } else { cdf[symbol - 1] };
  let lo = if symbol + 1 == cdf.len() { 0 } else { cdf[symbol] };
  probability_cost(u32::from(hi - lo))
}

/// libaom: av1_cost_symbol_clamped, after the EC_MIN_PROB clamp of
/// av1_cost_tokens_from_cdf.
#[inline]
fn probability_cost(probability: u32) -> u32 {
  let probability = probability.clamp(4, 32767);
  let shift = 14 - probability.ilog2();
  let normalized = (((probability << shift) + 64) >> 7).min(255);
  u32::from(PROB_COST[normalized as usize - 128]) + (shift << COEFF_RATE_BITS)
}

/// libaom: av1_cost_tokens_from_cdf
fn cdf_costs<const N: usize>(cdf: &[u16; N]) -> [u32; N] {
  std::array::from_fn(|s| symbol_cost(cdf, s))
}

/// libaom: av1_fill_coeff_costs, lps_cost. Entry `i` prices base range `i`,
/// the last entry the full range before the Golomb suffix.
fn lps_costs(cdf: &[u16; BR_CDF_SIZE]) -> [u32; COEFF_BASE_RANGE + 1] {
  let br_rate = cdf_costs(cdf);
  let mut lps = [0; COEFF_BASE_RANGE + 1];
  let mut prev_cost = 0;
  for i in (0..COEFF_BASE_RANGE).step_by(BR_CDF_SIZE - 1) {
    for j in 0..BR_CDF_SIZE - 1 {
      lps[i + j] = prev_cost + br_rate[j];
    }
    prev_cost += br_rate[BR_CDF_SIZE - 1];
  }
  lps[COEFF_BASE_RANGE] = prev_cost;
  lps
}

/// libaom: get_golomb_cost
fn golomb_cost(level: usize) -> u32 {
  if level >= 1 + NUM_BASE_LEVELS + COEFF_BASE_RANGE {
    let r = level - COEFF_BASE_RANGE - NUM_BASE_LEVELS;
    (2 * r.ilog2() + 1) << COEFF_RATE_BITS
  } else {
    0
  }
}

/// libaom: get_br_cost
fn br_cost(level: usize, lps: &[u32; COEFF_BASE_RANGE + 1]) -> u32 {
  if level < 1 + NUM_BASE_LEVELS + COEFF_BASE_RANGE {
    lps[level - 1 - NUM_BASE_LEVELS]
  } else {
    lps[COEFF_BASE_RANGE] + golomb_cost(level)
  }
}

/// Where the entries of `level_costs` keep `min(level, 3)`. The costs of a
/// whole block, at most 1023 times 16 bits' worth, stay below it.
const LEVEL_SHIFT: u32 = 24;
const _: () = assert!(
  (MAX_CODED_TX_SQUARE as u32) * (16 << COEFF_RATE_BITS) <= 1 << LEVEL_SHIFT
);

/// The costs of the levels zero, one, two and above, each with the sign bit
/// that a level other than zero takes and with the level itself on top.
fn level_costs(cdf: &[u16; 4]) -> [u32; 4] {
  let costs = cdf_costs(cdf);
  std::array::from_fn(|level| {
    let sign = if level == 0 { 0 } else { 1 << COEFF_RATE_BITS };
    costs[level] + sign + ((level as u32) << LEVEL_SHIFT)
  })
}

/// What `level_costs` says a level costs, without its sign.
const fn level_cost(costs: &[u32; 4], level: usize) -> u32 {
  let sign = if level == 0 { 0 } else { 1 << COEFF_RATE_BITS };
  (costs[level] & ((1 << LEVEL_SHIFT) - 1)) - sign
}

/// Turns the contexts of a block into indices into its costs: four times the
/// context plus `min(level, 3)`. `H` is the height of the coded block.
#[inline(always)]
fn level_indices<const H: usize>(contexts: &mut [u8], levels: &[u8]) {
  for (contexts, levels) in
    contexts.chunks_exact_mut(H).zip(levels.chunks_exact(H + TX_PAD_HOR))
  {
    for (context, &level) in contexts.iter_mut().zip(&levels[..H]) {
      *context = (*context << 2) | level.min(3);
    }
  }
}

/// The pads before the rows and the columns of `LevelSums`.
const SUMS_PAD: usize = 4;

/// The most entries `LevelSums` takes.
const MAX_LEVEL_SUMS: usize = (32 + SUMS_PAD) * (32 + SUMS_PAD) + SUMS_PAD;

/// For each coefficient of a block that is gone through from its end, the sums
/// over the levels after it that its contexts depend on: that of `get_nz_mag`
/// in the low byte, and that of `get_br_ctx`, with levels up to 15, in the
/// high one. The latter is at most 45, and any sum from 11 on gives the same
/// context.
///
/// A level goes to the five coefficients that depend on it when it is known,
/// so that a zero costs nothing.
struct LevelSums<'a> {
  sums: &'a mut [u16],
  bhl: usize,
  /// How far before a level the coefficients are that take it for both sums,
  /// and those that take it for the first only.
  both: [usize; 3],
  first: [usize; 2],
}

impl<'a> LevelSums<'a> {
  fn new(
    buf: &'a mut [MaybeUninit<u16>; MAX_LEVEL_SUMS], coded: TxSize,
    tx_class: TxClass,
  ) -> Self {
    // Coefficients are transposed from how they work in the spec.
    let stride = coded.height() + SUMS_PAD;
    let len = (coded.width() + SUMS_PAD) * stride + SUMS_PAD;
    let (both, first) = match tx_class {
      TX_CLASS_2D => ([1, stride, stride + 1], [2, 2 * stride]),
      TX_CLASS_HORIZ => ([1, stride, 2 * stride], [3 * stride, 4 * stride]),
      TX_CLASS_VERT => ([1, stride, 2], [3, 4]),
    };
    let sums = init_slice_repeat_mut(&mut buf[..len], 0);
    Self { sums, bhl: coded.height_log2(), both, first }
  }

  /// Where the sums of a coefficient are. Everything a level reaches before
  /// the first row or column lies in the pads.
  #[inline(always)]
  const fn index(&self, pos: usize) -> usize {
    let stride = (1 << self.bhl) + SUMS_PAD;
    SUMS_PAD * stride + SUMS_PAD + pos + (pos >> self.bhl) * SUMS_PAD
  }

  /// The sums of a coefficient.
  ///
  /// # Safety
  ///
  /// `pos` is less than the area of the coded block.
  #[inline(always)]
  unsafe fn at(&self, pos: usize) -> (usize, usize) {
    let at = self.index(pos);
    debug_assert!(at < self.sums.len());
    // SAFETY: `new` made room for the pads and every coefficient of the block,
    // and `pos` is one of them.
    let sums = unsafe { *self.sums.get_unchecked(at) };
    (usize::from(sums & 0xff), usize::from(sums >> 8))
  }

  #[inline(always)]
  const fn shares(level: usize) -> (u16, u16) {
    let base = if level < 3 { level } else { 3 };
    let range = if level < 15 { level } else { 15 };
    ((base | (range << 8)) as u16, base as u16)
  }

  #[inline(always)]
  fn add(&mut self, pos: usize, level: usize) {
    let (at, (both, first)) = (self.index(pos), Self::shares(level));
    for back in self.both {
      self.sums[at - back] += both;
    }
    for back in self.first {
      self.sums[at - back] += first;
    }
  }

  /// Takes back what `add` did.
  fn remove(&mut self, pos: usize, level: usize) {
    let (at, (both, first)) = (self.index(pos), Self::shares(level));
    for back in self.both {
      self.sums[at - back] -= both;
    }
    for back in self.first {
      self.sums[at - back] -= first;
    }
  }
}

/// libaom: CoeffCosts, LV_MAP_COEFF_COST, and the transform type costs of
/// ModeCosts. Filled from the CDFs once per superblock, as libaom does at
/// INTERNAL_COST_UPD_SB.
pub(crate) struct CoeffCosts {
  txb_skip: [[[u32; 2]; TXB_SKIP_CONTEXTS]; TxSize::TX_SIZES],
  // [plane][class][eob_multi_size]
  eob: [[[[u32; 11]; 7]; 2]; PLANE_TYPES],
  eob_extra: [[[[u32; 2]; EOB_COEF_CONTEXTS]; PLANE_TYPES]; TxSize::TX_SIZES],
  base_eob:
    [[[[u32; 3]; SIG_COEF_CONTEXTS_EOB]; PLANE_TYPES]; TxSize::TX_SIZES],
  // `level_costs` of each context, with rows that no context reaches so that
  // every byte is an index.
  base: [[[[u32; 4]; 64]; PLANE_TYPES]; TxSize::TX_SIZES],
  lps: [[[[u32; COEFF_BASE_RANGE + 1]; LEVEL_CONTEXTS]; PLANE_TYPES];
    TxSize::TX_SIZES],
  dc_sign: [[[u32; 2]; DC_SIGN_CONTEXTS]; PLANE_TYPES],
  // Transform type costs are kept by symbol. av1_tx_ind gives the symbol of
  // a type, as the inverse map does when libaom fills them by type.
  intra_tx_1: [[[u32; 7]; INTRA_MODES]; TX_SIZE_SQR_CONTEXTS],
  intra_tx_2: [[[u32; 5]; INTRA_MODES]; TX_SIZE_SQR_CONTEXTS],
  /// The CDFs that the costs are from.
  priced: CDFContext,
}

/// Prices the CDFs that are not those `priced`, or all of them.
fn price_rows<const N: usize, R>(
  costs: &mut [R], priced: &mut [[u16; N]], cdfs: &[[u16; N]], all: bool,
  price: impl Fn(&[u16; N]) -> R,
) {
  for ((costs, priced), cdf) in costs.iter_mut().zip(priced).zip(cdfs) {
    if all || priced != cdf {
      *priced = *cdf;
      *costs = price(cdf);
    }
  }
}

impl CoeffCosts {
  fn new(fc: &CDFContext) -> Self {
    let mut costs = Self {
      txb_skip: Default::default(),
      eob: Default::default(),
      eob_extra: Default::default(),
      base_eob: Default::default(),
      base: [[[[0; 4]; 64]; PLANE_TYPES]; TxSize::TX_SIZES],
      lps: [[[[0; COEFF_BASE_RANGE + 1]; LEVEL_CONTEXTS]; PLANE_TYPES];
        TxSize::TX_SIZES],
      dc_sign: Default::default(),
      intra_tx_1: Default::default(),
      intra_tx_2: Default::default(),
      priced: *fc,
    };
    costs.price(fc, true);
    costs
  }

  /// Fills the tables from `fc`. Without `all`, the rows whose CDF is the one
  /// they are from stay.
  ///
  /// libaom: av1_fill_coeff_costs, and the transform type part of
  /// av1_fill_mode_rates.
  fn price(&mut self, fc: &CDFContext, all: bool) {
    fn eob_row<const N: usize>(cdf: &[u16; N]) -> [u32; 11] {
      let costs = cdf_costs(cdf);
      std::array::from_fn(|i| costs.get(i).copied().unwrap_or(0))
    }
    let seen = &mut self.priced;
    price_rows(
      self.txb_skip.as_flattened_mut(),
      seen.txb_skip_cdf.as_flattened_mut(),
      fc.txb_skip_cdf.as_flattened(),
      all,
      cdf_costs,
    );
    for (p, eob) in self.eob.iter_mut().enumerate() {
      for (c, eob) in eob.iter_mut().enumerate() {
        let [eob16, eob32, eob64, eob128, eob256, eob512, eob1024] = eob;
        macro_rules! price {
          ($($row:ident: $cdf:ident),*) => {
            $(price_rows(
              std::slice::from_mut($row),
              std::slice::from_mut(&mut seen.$cdf[p][c]),
              std::slice::from_ref(&fc.$cdf[p][c]),
              all,
              eob_row,
            );)*
          };
        }
        price!(
          eob16: eob_flag_cdf16,
          eob32: eob_flag_cdf32,
          eob64: eob_flag_cdf64,
          eob128: eob_flag_cdf128,
          eob256: eob_flag_cdf256,
          eob512: eob_flag_cdf512,
          eob1024: eob_flag_cdf1024
        );
      }
    }
    price_rows(
      self.eob_extra.as_flattened_mut().as_flattened_mut(),
      seen.eob_extra_cdf.as_flattened_mut().as_flattened_mut(),
      fc.eob_extra_cdf.as_flattened().as_flattened(),
      all,
      cdf_costs,
    );
    price_rows(
      self.base_eob.as_flattened_mut().as_flattened_mut(),
      seen.coeff_base_eob_cdf.as_flattened_mut().as_flattened_mut(),
      fc.coeff_base_eob_cdf.as_flattened().as_flattened(),
      all,
      cdf_costs,
    );
    for ((costs, seen), cdfs) in (self.base.as_flattened_mut().iter_mut())
      .zip(seen.coeff_base_cdf.as_flattened_mut())
      .zip(fc.coeff_base_cdf.as_flattened())
    {
      price_rows(costs, seen, cdfs, all, level_costs);
    }
    // Sizes above 32x32 share the 32x32 range costs.
    const SHARED: usize = TxSize::TX_32X32 as usize;
    let (sizes, above) = self.lps.split_at_mut(SHARED + 1);
    price_rows(
      sizes.as_flattened_mut().as_flattened_mut(),
      seen.coeff_br_cdf[..=SHARED].as_flattened_mut().as_flattened_mut(),
      fc.coeff_br_cdf[..=SHARED].as_flattened().as_flattened(),
      all,
      lps_costs,
    );
    above.fill(sizes[SHARED]);
    price_rows(
      self.dc_sign.as_flattened_mut(),
      seen.dc_sign_cdf.as_flattened_mut(),
      fc.dc_sign_cdf.as_flattened(),
      all,
      cdf_costs,
    );
    price_rows(
      self.intra_tx_1.as_flattened_mut(),
      seen.intra_tx_1_cdf.as_flattened_mut(),
      fc.intra_tx_1_cdf.as_flattened(),
      all,
      cdf_costs,
    );
    price_rows(
      self.intra_tx_2.as_flattened_mut(),
      seen.intra_tx_2_cdf.as_flattened_mut(),
      fc.intra_tx_2_cdf.as_flattened(),
      all,
      cdf_costs,
    );
  }

  /// libaom: get_tx_type_cost, for luma. The type is priced whenever
  /// `write_tx_type` codes it.
  fn tx_type_cost(
    &self, tx_size: TxSize, tx_type: TxType, pred_mode: PredictionMode,
    use_reduced_tx_set: bool,
  ) -> u32 {
    let tx_set = get_tx_set(tx_size, use_reduced_tx_set);
    if num_tx_set[tx_set as usize] <= 1 {
      return 0;
    }
    let square = tx_size.sqr() as usize;
    let s = av1_tx_ind[tx_set as usize][tx_type as usize];
    if get_tx_set_index(tx_size, use_reduced_tx_set) == 1 {
      self.intra_tx_1[square][pred_mode as usize][s]
    } else {
      self.intra_tx_2[square][pred_mode as usize][s]
    }
  }

  /// libaom: get_eob_cost
  #[inline]
  fn eob_cost(
    &self, eob: u16, tx_size: TxSize, tx_class: TxClass, txs_ctx: usize,
    plane_type: usize,
  ) -> u32 {
    let row = &self.eob[plane_type][usize::from(tx_class != TX_CLASS_2D)]
      [eob_multi_size(tx_size)];
    let eob = u32::from(eob);
    if eob < 3 {
      return row[eob as usize - 1];
    }
    let d = eob - 1;
    let k = d.ilog2();
    let bit = (d >> (k - 1)) & 1;
    row[k as usize + 1]
      + self.eob_extra[txs_ctx][plane_type][k as usize - 1][bit as usize]
      + ((k - 1) << COEFF_RATE_BITS)
  }
}

/// What `CoeffCosts` says the levels of a block cost.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LevelRate {
  /// The end of block, the levels and the signs, in 1/512 bit.
  cost: u32,
  /// The sum of the magnitudes, exact while it is below 127.
  sum: u32,
}

impl ContextWriter<'_> {
  /// libaom: av1_fill_coeff_costs and av1_fill_mode_rates at
  /// INTERNAL_COST_UPD_SB, from the CDFs as they stand at the start of the
  /// superblock.
  pub(crate) fn refresh_coeff_costs(&mut self) {
    match &mut self.coeff_costs {
      Some(costs) => costs.price(self.fc, false),
      None => self.coeff_costs = Some(Box::new(CoeffCosts::new(self.fc))),
    }
  }

  /// Price a transform block from the superblock's tables in place of
  /// writing it. Adds the rate to `w` and updates the neighbour contexts as
  /// `write_coeffs_lv_map` would, without coding symbols or adapting CDFs.
  /// Returns `None`, with nothing done, before the first refresh.
  pub(crate) fn count_coeffs_lv_map<T: Coefficient, W: Writer>(
    &mut self, w: &mut W, plane: usize, bo: TileBlockOffset, qcoeffs: &[T],
    eob: u16, pred_mode: PredictionMode, tx_size: TxSize, tx_type: TxType,
    plane_bsize: BlockSize, xdec: usize, ydec: usize,
    use_reduced_tx_set: bool, frame_clipped_txw: usize,
    frame_clipped_txh: usize, cpu: CpuFeatureLevel,
  ) -> Option<bool> {
    self.count_priced_levels(
      w,
      plane,
      bo,
      qcoeffs,
      eob,
      None,
      pred_mode,
      tx_size,
      tx_type,
      plane_bsize,
      xdec,
      ydec,
      use_reduced_tx_set,
      frame_clipped_txw,
      frame_clipped_txh,
      cpu,
    )
  }

  /// `count_coeffs_lv_map` for levels whose rate may be `known`.
  pub(crate) fn count_priced_levels<T: Coefficient, W: Writer>(
    &mut self, w: &mut W, plane: usize, bo: TileBlockOffset, qcoeffs: &[T],
    eob: u16, known: Option<LevelRate>, pred_mode: PredictionMode,
    tx_size: TxSize, tx_type: TxType, plane_bsize: BlockSize, xdec: usize,
    ydec: usize, use_reduced_tx_set: bool, frame_clipped_txw: usize,
    frame_clipped_txh: usize, cpu: CpuFeatureLevel,
  ) -> Option<bool> {
    let costs = self.coeff_costs.as_deref()?;
    let txb_ctx = self.bc.get_txb_ctx(
      plane_bsize,
      tx_size,
      plane,
      bo,
      xdec,
      ydec,
      frame_clipped_txw,
      frame_clipped_txh,
    );
    let txs_ctx = Self::get_txsize_entropy_ctx(tx_size);
    let mut cost =
      costs.txb_skip[txs_ctx][txb_ctx.txb_skip_ctx][usize::from(eob == 0)];
    let mut cul_level = 0;
    if eob != 0 {
      if plane == 0 {
        cost +=
          costs.tx_type_cost(tx_size, tx_type, pred_mode, use_reduced_tx_set);
      }
      let price = || {
        self.coeffs_cost(
          costs,
          qcoeffs,
          eob,
          tx_size,
          tx_type,
          txs_ctx,
          usize::from(plane != 0),
          txb_ctx.dc_sign_ctx,
          cpu,
        )
      };
      debug_assert!(known.is_none_or(|known| known == price()));
      let rate = known.unwrap_or_else(price);
      cost += rate.cost;
      cul_level = rate.sum.min(COEFF_CONTEXT_MASK as u32);
      BlockContext::set_dc_sign(&mut cul_level, i32::cast_from(qcoeffs[0]));
    }
    // The counter keeps 1/8 bit (OD_BITRES); round the 1/512 sum once.
    const SHIFT: u8 = COEFF_RATE_BITS - OD_BITRES;
    w.add_bits_frac((cost + (1 << (SHIFT - 1))) >> SHIFT);
    self.bc.set_coeff_context(plane, bo, tx_size, xdec, ydec, cul_level as u8);
    Some(eob != 0)
  }

  /// Lowers levels, or ends the block earlier, where the bits saved are worth
  /// more than the error added. `magnitudes` are the coefficients over their
  /// steps, `bit` what 1/512 bit is worth in squared steps, and `dc_weight`
  /// the square of the DC step over that of the AC step. The levels from `eob`
  /// on are zero.
  ///
  /// Returns the new end, and the rate of the levels up to it where it is not
  /// zero: what `coeffs_cost` gives for them.
  ///
  /// libaom: av1_optimize_txb, in one form for all levels.
  pub(crate) fn optimize_levels<T: Coefficient>(
    &self, qcoeffs: &mut [T], magnitudes: &[f32], eob: u16, plane: usize,
    bo: TileBlockOffset, tx_size: TxSize, tx_type: TxType,
    plane_bsize: BlockSize, xdec: usize, ydec: usize, bit: f32,
    dc_weight: f32, _cpu: CpuFeatureLevel,
  ) -> (u16, Option<LevelRate>) {
    let Some(costs) = self.coeff_costs.as_deref() else {
      return (eob, None);
    };
    let txb_ctx = self.bc.get_txb_ctx(
      plane_bsize,
      tx_size,
      plane,
      bo,
      xdec,
      ydec,
      tx_size.width(),
      tx_size.height(),
    );
    // The loop over the coefficients is compiled for each class.
    macro_rules! choose {
      ($class:expr) => {
        Self::choose_levels(
          costs, qcoeffs, magnitudes, eob, plane, tx_size, tx_type, $class,
          &txb_ctx, bit, dc_weight,
        )
      };
    }
    match tx_type_to_class[tx_type as usize] {
      TX_CLASS_2D => choose!(TX_CLASS_2D),
      TX_CLASS_HORIZ => choose!(TX_CLASS_HORIZ),
      TX_CLASS_VERT => choose!(TX_CLASS_VERT),
    }
  }

  /// `optimize_levels` for a transform type of the class `tx_class`.
  #[inline(always)]
  fn choose_levels<T: Coefficient>(
    costs: &CoeffCosts, qcoeffs: &mut [T], magnitudes: &[f32], eob: u16,
    plane: usize, tx_size: TxSize, tx_type: TxType, tx_class: TxClass,
    txb_ctx: &TXB_CTX, bit: f32, dc_weight: f32,
  ) -> (u16, Option<LevelRate>) {
    let plane_type = usize::from(plane != 0);
    let txs_ctx = Self::get_txsize_entropy_ctx(tx_size);
    let scan = &av1_scan_orders[tx_size as usize][tx_type as usize].scan
      [..usize::from(eob)];
    let coded = av1_get_coded_tx_size(tx_size);
    let (height, area) = (coded.height(), coded.area());
    let bhl = Self::get_txb_bhl(tx_size);
    let (qcoeffs, magnitudes) = (&mut qcoeffs[..area], &magnitudes[..area]);
    let mut sums_buf = [MaybeUninit::uninit(); MAX_LEVEL_SUMS];
    let mut sums = LevelSums::new(&mut sums_buf, coded, tx_class);
    let nz_offsets = &av1_nz_map_ctx_offset[tx_size as usize];
    // Contexts are below 64.
    let base = |ctx: usize| &costs.base[txs_ctx][plane_type][ctx % 64];
    let base_eob = &costs.base_eob[txs_ctx][plane_type];
    let lps = &costs.lps[txs_ctx][plane_type];

    let mut new_eob = eob;
    let mut kept = ArrayVec::<(usize, usize), 4>::new();
    let mut open = true;
    // What the coefficients from here to the end cost, against none at all.
    let mut total = f32::MAX;
    // The same without the error, and exact. There is none before some
    // coefficient is the last one.
    let mut rate = LevelRate { cost: 0, sum: 0 };
    let mut ended = false;
    for (si, &pos) in scan.iter().enumerate().rev() {
      let pos = usize::from(pos);
      // Scan orders hold no other position, but `at` depends on it.
      assert!(pos < area);
      let (col, row) = (pos >> bhl, pos & (height - 1));
      // SAFETY: `pos` was checked, and `sums` was made for the coded block,
      // whose area it is below.
      let (nz, br) = unsafe { sums.at(pos) };
      let nz = ((nz + 1) >> 1).min(4);
      // As in `get_nz_map_ctx_from_stats`.
      let ctx = match tx_class {
        TX_CLASS_2D if pos == 0 => 0,
        TX_CLASS_2D => nz + nz_offsets[row.min(4)][col.min(4)] as usize,
        TX_CLASS_HORIZ => nz + nz_map_ctx_offset_1d[col % 32],
        TX_CLASS_VERT => nz + nz_map_ctx_offset_1d[row % 32],
      };
      let coeff = i32::cast_from(qcoeffs[pos]);
      if coeff == 0 {
        // As `level_cost` for zero
        let cost = base(ctx)[0];
        total += bit * cost as f32;
        rate.cost += cost;
        continue;
      }
      let level = coeff.unsigned_abs() as usize;
      let first = si + 1 == scan.len();
      let sign = if si == 0 {
        costs.dc_sign[plane_type][txb_ctx.dc_sign_ctx][usize::from(coeff < 0)]
      } else {
        1 << COEFF_RATE_BITS
      };
      let x = magnitudes[pos];
      let weight = if pos == 0 { dc_weight } else { 1. };
      // The error against that of a zero.
      let error = |l: usize| weight * l as f32 * (l as f32 - 2. * x);
      let tail = |l: usize, ctx: usize| {
        if l > NUM_BASE_LEVELS {
          br_cost(l, &lps[ctx])
        } else {
          0
        }
      };
      // As in `get_br_ctx`.
      let near = match tx_class {
        TX_CLASS_2D => row < 2 && col < 2,
        TX_CLASS_HORIZ => col == 0,
        TX_CLASS_VERT => row == 0,
      };
      let mut best = (f32::MAX, level, 0);
      if !first {
        let br_ctx = if level > NUM_BASE_LEVELS {
          ((br + 1) >> 1).min(6)
            + match () {
              _ if pos == 0 => 0,
              _ if near => 7,
              _ => 14,
            }
        } else {
          0
        };
        for l in [level, level - 1] {
          let rate = level_cost(base(ctx), l.min(3))
            + if l == 0 { 0 } else { sign + tail(l, br_ctx) };
          let cost = total + bit * rate as f32 + error(l);
          if cost < best.0 {
            best = (cost, l, rate);
          }
        }
      }
      let mut ends = false;
      if first || open {
        let ctx = Self::eob_ctx(area, si);
        let end = costs.eob_cost(
          si as u16 + 1,
          tx_size,
          tx_class,
          txs_ctx,
          plane_type,
        );
        let br_ctx = match () {
          _ if pos == 0 => 0,
          _ if col < 2 && row < 2 => 7,
          _ => 14,
        };
        for l in [level, level - 1] {
          if l == 0 {
            break;
          }
          let rate =
            end + base_eob[ctx][l.min(3) - 1] + sign + tail(l, br_ctx);
          let cost = bit * rate as f32 + error(l);
          if cost < best.0 {
            best = (cost, l, rate);
            ends = true;
          }
        }
      }
      if ends {
        for (pos, level) in kept.drain(..) {
          qcoeffs[pos] = T::cast_from(0);
          sums.remove(pos, level);
        }
        new_eob = si as u16 + 1;
        ended = true;
        rate = LevelRate { cost: 0, sum: 0 };
        if tx_class != TX_CLASS_2D && best.1 > NUM_BASE_LEVELS && pos != 0 {
          // The choice above took the context of the class for two
          // dimensions. The rate is that of the right one.
          let guessed = if col < 2 && row < 2 { 7 } else { 14 };
          let right = if near { 7 } else { 14 };
          best.2 = best.2 - tail(best.1, guessed) + tail(best.1, right);
        }
      }
      total = best.0;
      rate.cost += best.2;
      rate.sum = rate.sum.saturating_add(best.1 as u32);
      let chosen = best.1;
      if chosen != level {
        let l = chosen as i32;
        qcoeffs[pos] = T::cast_from(if coeff < 0 { -l } else { l });
      }
      if chosen != 0 {
        sums.add(pos, chosen);
        if open {
          open = kept.try_push((pos, chosen)).is_ok();
        }
      }
    }
    let skip = &costs.txb_skip[txs_ctx][txb_ctx.txb_skip_ctx];
    if open && total + bit * skip[0] as f32 > bit * skip[1] as f32 {
      for (pos, _) in kept {
        qcoeffs[pos] = T::cast_from(0);
      }
      return (0, None);
    }
    (new_eob, ended.then_some(rate))
  }

  /// libaom: the end of block, level and sign costs of av1_cost_coeffs_txb.
  /// `eob` is not zero.
  fn coeffs_cost<T: Coefficient>(
    &self, costs: &CoeffCosts, qcoeffs: &[T], eob: u16, tx_size: TxSize,
    tx_type: TxType, txs_ctx: usize, plane_type: usize, dc_sign_ctx: usize,
    cpu: CpuFeatureLevel,
  ) -> LevelRate {
    let tx_class = tx_type_to_class[tx_type as usize];
    let base_eob = &costs.base_eob[txs_ctx][plane_type];
    let lps = &costs.lps[txs_ctx][plane_type];
    let dc_sign = &costs.dc_sign[plane_type][dc_sign_ctx];
    let magnitude = |pos: usize| i32::cast_from(qcoeffs[pos]).unsigned_abs();
    let dc_negative = usize::from(i32::cast_from(qcoeffs[0]) < 0);
    let mut cost = costs.eob_cost(eob, tx_size, tx_class, txs_ctx, plane_type);

    if eob == 1 {
      // Every neighbour is zero, and so is each context.
      let level = magnitude(0) as usize;
      cost += base_eob[0][level.clamp(1, 3) - 1] + dc_sign[dc_negative];
      if level > NUM_BASE_LEVELS {
        cost += br_cost(level, &lps[0]);
      }
      return LevelRate { cost, sum: level as u32 };
    }

    let scan = &av1_scan_orders[tx_size as usize][tx_type as usize].scan
      [..usize::from(eob)];
    let coded = av1_get_coded_tx_size(tx_size);
    let height = coded.height();
    let mut levels_buf = [MaybeUninit::uninit(); TX_PAD_2D];
    let levels = Self::zeroed_levels(&mut levels_buf, tx_size);
    self.txb_init_levels(qcoeffs, height, levels, height + TX_PAD_HOR, cpu);
    let mut indices =
      Aligned::<[MaybeUninit<u8>; MAX_CODED_TX_SQUARE]>::uninit_array();
    let indices = init_slice_repeat_mut(&mut indices.data[..coded.area()], 0);
    Self::nz_map_contexts_raster(
      levels, scan, tx_size, tx_class, indices, cpu,
    );
    match height {
      4 => level_indices::<4>(indices, levels),
      8 => level_indices::<8>(indices, levels),
      16 => level_indices::<16>(indices, levels),
      _ => level_indices::<32>(indices, levels),
    }

    // Costs below `LEVEL_SHIFT`, levels capped at three above it.
    let base: &[u32; 256] = costs.base[txs_ctx][plane_type]
      .as_flattened()
      .try_into()
      .expect("64 rows of four");
    let mut total = 0u64;
    // The positions of the levels above two, in scan order.
    let mut large = [MaybeUninit::<u16>::uninit(); MAX_CODED_TX_SQUARE];
    let mut n = 0;
    let (&last, others) = scan.split_last().expect("eob is not zero");
    for &pos in others {
      let index = indices[usize::from(pos)];
      total += u64::from(base[usize::from(index)]);
      large[n % MAX_CODED_TX_SQUARE].write(pos);
      n += usize::from(index & 3 == 3);
    }
    let last_level = magnitude(usize::from(last)) as usize;
    // The last coefficient of a block is never zero.
    let last_ctx = Self::eob_ctx(coded.area(), others.len());
    cost += base_eob[last_ctx][last_level.clamp(1, 3) - 1];
    cost += 1 << COEFF_RATE_BITS;
    large[n % MAX_CODED_TX_SQUARE].write(last);
    n += usize::from(last_level > NUM_BASE_LEVELS);

    let mut sum = (total >> LEVEL_SHIFT) as u32 + last_level.min(3) as u32;
    cost += (total & ((1 << LEVEL_SHIFT) - 1)) as u32;
    if magnitude(0) != 0 {
      cost = cost + dc_sign[dc_negative] - (1 << COEFF_RATE_BITS);
    }

    let bhl = Self::get_txb_bhl(tx_size);
    for pos in &large[..n] {
      // SAFETY: each step of `n` followed a write to the element before it.
      let pos = usize::from(unsafe { pos.assume_init() });
      let level = magnitude(pos);
      let ctx = Self::get_br_ctx(levels, pos, bhl, tx_class);
      cost += br_cost(level as usize, &lps[ctx]);
      sum = sum.saturating_add(level - 3);
    }
    LevelRate { cost, sum }
  }
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::ec::{update_cdf, WriterCounter, WriterEncoder, WriterRecorder};
  use rand::{Rng, SeedableRng};
  use rand_chacha::ChaChaRng;
  use std::{assert_eq, assert_ne};

  const TX_TYPE_LIST: [TxType; TX_TYPES] = [
    TxType::DCT_DCT,
    TxType::ADST_DCT,
    TxType::DCT_ADST,
    TxType::ADST_ADST,
    TxType::FLIPADST_DCT,
    TxType::DCT_FLIPADST,
    TxType::FLIPADST_FLIPADST,
    TxType::ADST_FLIPADST,
    TxType::FLIPADST_ADST,
    TxType::IDTX,
    TxType::V_DCT,
    TxType::H_DCT,
    TxType::V_ADST,
    TxType::H_ADST,
    TxType::V_FLIPADST,
    TxType::H_FLIPADST,
  ];

  const INTRA_MODE_LIST: [PredictionMode; INTRA_MODES] = [
    PredictionMode::DC_PRED,
    PredictionMode::V_PRED,
    PredictionMode::H_PRED,
    PredictionMode::D45_PRED,
    PredictionMode::D135_PRED,
    PredictionMode::D113_PRED,
    PredictionMode::D157_PRED,
    PredictionMode::D203_PRED,
    PredictionMode::D67_PRED,
    PredictionMode::SMOOTH_PRED,
    PredictionMode::SMOOTH_V_PRED,
    PredictionMode::SMOOTH_H_PRED,
    PredictionMode::PAETH_PRED,
  ];

  /// The costs that `level_costs` was given, out of its entries.
  fn base_costs(entries: [u32; 4]) -> [u32; 4] {
    std::array::from_fn(|level| {
      let sign = if level == 0 { 0 } else { 512 };
      entries[level] - sign - ((level as u32) << LEVEL_SHIFT)
    })
  }

  // libaom: golomb_bits_cost
  const GOLOMB_BITS_COST: [u32; 32] = [
    0,
    512,
    512 * 3,
    512 * 3,
    512 * 5,
    512 * 5,
    512 * 5,
    512 * 5,
    512 * 7,
    512 * 7,
    512 * 7,
    512 * 7,
    512 * 7,
    512 * 7,
    512 * 7,
    512 * 7,
    512 * 9,
    512 * 9,
    512 * 9,
    512 * 9,
    512 * 9,
    512 * 9,
    512 * 9,
    512 * 9,
    512 * 9,
    512 * 9,
    512 * 9,
    512 * 9,
    512 * 9,
    512 * 9,
    512 * 9,
    512 * 9,
  ];

  /// libaom: av1_cost_symbol_clamped, with its 129-entry av1_prob_cost.
  fn aom_cost_symbol(p15: u32) -> u32 {
    assert!(0 < p15 && p15 < 32768);
    let shift = 14 - p15.ilog2();
    let prob_idx = (((p15 << shift) - 16320) >> 7) as usize;
    let prob_cost = if prob_idx == 128 { 3 } else { PROB_COST[prob_idx] };
    u32::from(prob_cost) + (shift << 9)
  }

  /// libaom: av1_cost_tokens_from_cdf. libaom ends a CDF with zero where
  /// rav1e keeps its adaptation counter.
  fn aom_cost_tokens(cdf: &[u16]) -> Vec<u32> {
    let mut icdf = cdf.to_vec();
    *icdf.last_mut().unwrap() = 0;
    let mut costs = Vec::new();
    let mut prev_icdf = 32768u32;
    for cur_icdf in icdf.into_iter().map(u32::from) {
      let p15 = (prev_icdf - cur_icdf).clamp(4, 32767);
      prev_icdf = cur_icdf;
      costs.push(aom_cost_symbol(p15));
      if cur_icdf == 0 {
        break;
      }
    }
    costs
  }

  /// libaom: av1_fill_coeff_costs, lps_cost.
  fn aom_lps_cost(cdf: &[u16]) -> Vec<u32> {
    let br_rate = aom_cost_tokens(cdf);
    let mut lps = vec![0; COEFF_BASE_RANGE + 1];
    let mut prev_cost = 0;
    let mut i = 0;
    while i < COEFF_BASE_RANGE {
      let mut j = 0;
      while j < BR_CDF_SIZE - 1 {
        lps[i + j] = prev_cost + br_rate[j];
        j += 1;
      }
      prev_cost += br_rate[j];
      i += BR_CDF_SIZE - 1;
    }
    lps[i] = prev_cost;
    lps
  }

  /// libaom: get_tx_type_cost, which fills costs by type through
  /// av1_ext_tx_inv; the type's coded symbol is av1_tx_ind.
  fn aom_tx_type_cost(
    fc: &CDFContext, tx: TxSize, ty: TxType, mode: PredictionMode,
    reduced: bool,
  ) -> u32 {
    let set = get_tx_set(tx, reduced);
    if num_tx_set[set as usize] <= 1 {
      return 0;
    }
    let sq = tx.sqr() as usize;
    let costs = if get_tx_set_index(tx, reduced) == 1 {
      aom_cost_tokens(&fc.intra_tx_1_cdf[sq][mode as usize])
    } else {
      aom_cost_tokens(&fc.intra_tx_2_cdf[sq][mode as usize])
    };
    costs[av1_tx_ind[set as usize][ty as usize]]
  }

  /// libaom: get_eob_cost, as written there.
  fn aom_eob_cost(row: &[u32; 11], extra: &[[u32; 2]], eob: u32) -> u32 {
    if eob < 3 {
      return row[eob as usize - 1];
    }
    let d = eob - 1;
    let k = 31 - d.leading_zeros();
    let bit = (d >> (k - 1)) & 1;
    row[k as usize + 1] + extra[k as usize - 1][bit as usize] + (k - 1) * 512
  }

  fn adapt<const N: usize>(cdf: &mut [u16; N], rng: &mut ChaChaRng) {
    // Some rows run to one symbol, as long runs of one value do.
    let skewed = rng.random_ratio(1, 4);
    let s = rng.random_range(0..N as u32);
    for _ in 0..rng.random_range(1..300) {
      update_cdf(cdf, if skewed { s } else { rng.random_range(0..N as u32) });
    }
  }

  fn adapt_coeff_cdfs(fc: &mut CDFContext, rng: &mut ChaChaRng) {
    fc.txb_skip_cdf.iter_mut().flatten().for_each(|c| adapt(c, rng));
    fc.eob_extra_cdf
      .iter_mut()
      .flatten()
      .flatten()
      .for_each(|c| adapt(c, rng));
    fc.coeff_base_eob_cdf
      .iter_mut()
      .flatten()
      .flatten()
      .for_each(|c| adapt(c, rng));
    fc.coeff_base_cdf
      .iter_mut()
      .flatten()
      .flatten()
      .for_each(|c| adapt(c, rng));
    fc.coeff_br_cdf.iter_mut().flatten().flatten().for_each(|c| adapt(c, rng));
    fc.dc_sign_cdf.iter_mut().flatten().for_each(|c| adapt(c, rng));
    fc.eob_flag_cdf16.iter_mut().flatten().for_each(|c| adapt(c, rng));
    fc.eob_flag_cdf32.iter_mut().flatten().for_each(|c| adapt(c, rng));
    fc.eob_flag_cdf64.iter_mut().flatten().for_each(|c| adapt(c, rng));
    fc.eob_flag_cdf128.iter_mut().flatten().for_each(|c| adapt(c, rng));
    fc.eob_flag_cdf256.iter_mut().flatten().for_each(|c| adapt(c, rng));
    fc.eob_flag_cdf512.iter_mut().flatten().for_each(|c| adapt(c, rng));
    fc.eob_flag_cdf1024.iter_mut().flatten().for_each(|c| adapt(c, rng));
    fc.intra_tx_1_cdf.iter_mut().flatten().for_each(|c| adapt(c, rng));
    fc.intra_tx_2_cdf.iter_mut().flatten().for_each(|c| adapt(c, rng));
  }

  /// Fresh CDFs of every quantizer context, then the same CDFs adapted.
  fn cdf_sets() -> Vec<CDFContext> {
    let mut rng = ChaChaRng::from_seed([7; 32]);
    let fresh: Vec<_> =
      [0, 60, 100, 200].into_iter().map(CDFContext::new).collect();
    let mut sets = fresh.clone();
    for mut fc in fresh {
      adapt_coeff_cdfs(&mut fc, &mut rng);
      sets.push(fc);
    }
    sets
  }

  fn all_tx_sizes() -> Vec<TxSize> {
    let mut sizes = Vec::new();
    for w in [4, 8, 16, 32, 64] {
      for h in [4, 8, 16, 32, 64] {
        if h <= w * 4 && w <= h * 4 {
          sizes.push(TxSize::by_dims(w, h));
        }
      }
    }
    assert_eq!(sizes.len(), TxSize::TX_SIZES_ALL);
    sizes
  }

  #[test]
  fn coeff_costs_symbol_cost() {
    // Hand-worked from av1_cost_symbol_clamped: shift, prob_idx, entry.
    for (p15, cost) in [
      (1, 512 + 12 * 512),
      (4, 512 + 12 * 512),
      (10000, 366 + 512),
      (16384, 512),
      (24576, 212),
      (32767, 3),
      (32768, 3),
    ] {
      assert_eq!(probability_cost(p15), cost, "p15={p15}");
    }
    for p15 in 1..=32768 {
      assert_eq!(probability_cost(p15), aom_cost_symbol(p15.clamp(4, 32767)));
    }
  }

  #[test]
  fn coeff_costs_golomb_and_range() {
    let lps: [u32; COEFF_BASE_RANGE + 1] =
      std::array::from_fn(|i| 1000 * (i as u32 + 1));
    for level in 0..15 {
      assert_eq!(golomb_cost(level), 0);
    }
    for level in 3..15 {
      assert_eq!(br_cost(level, &lps), lps[level - 3]);
    }
    for r in 1..32 {
      assert_eq!(golomb_cost(r + 14), GOLOMB_BITS_COST[r], "r={r}");
      assert_eq!(br_cost(r + 14, &lps), lps[12] + GOLOMB_BITS_COST[r]);
    }
    // Past the table: 2 * length - 1 literal bits for length = msb + 1.
    for (level, bits) in
      [(46, 11), (77, 11), (78, 13), (1 << 20, 39), ((1 << 20) + 14, 41)]
    {
      assert_eq!(golomb_cost(level), bits << 9, "level={level}");
      assert_eq!(br_cost(level, &lps), lps[12] + (bits << 9));
    }
    // lps rows step through BR_CDF_SIZE - 1 symbols per continuation.
    let cdf = [24000u16, 12000, 4000, 0];
    let [b0, b1, b2, b3] = cdf_costs(&cdf);
    assert_eq!(
      lps_costs(&cdf),
      [
        b0,
        b1,
        b2,
        b3 + b0,
        b3 + b1,
        b3 + b2,
        2 * b3 + b0,
        2 * b3 + b1,
        2 * b3 + b2,
        3 * b3 + b0,
        3 * b3 + b1,
        3 * b3 + b2,
        4 * b3
      ]
    );
  }

  #[test]
  fn coeff_costs_follow_fill_coeff_costs() {
    // Filled anew for each set, and then taken from one set to the next.
    let mut kept: Option<CoeffCosts> = None;
    let sets = || cdf_sets().into_iter();
    for (fc, again) in
      sets().map(|fc| (fc, false)).chain(sets().map(|fc| (fc, true)))
    {
      let costs = if again {
        let kept = kept.as_mut().unwrap();
        kept.price(&fc, false);
        &*kept
      } else {
        &*kept.insert(CoeffCosts::new(&fc))
      };
      for txs in 0..TxSize::TX_SIZES {
        for ctx in 0..TXB_SKIP_CONTEXTS {
          assert_eq!(
            costs.txb_skip[txs][ctx].to_vec(),
            aom_cost_tokens(&fc.txb_skip_cdf[txs][ctx])
          );
        }
        for p in 0..PLANE_TYPES {
          for ctx in 0..EOB_COEF_CONTEXTS {
            assert_eq!(
              costs.eob_extra[txs][p][ctx].to_vec(),
              aom_cost_tokens(&fc.eob_extra_cdf[txs][p][ctx])
            );
          }
          for ctx in 0..SIG_COEF_CONTEXTS_EOB {
            assert_eq!(
              costs.base_eob[txs][p][ctx].to_vec(),
              aom_cost_tokens(&fc.coeff_base_eob_cdf[txs][p][ctx])
            );
          }
          for ctx in 0..SIG_COEF_CONTEXTS {
            assert_eq!(
              base_costs(costs.base[txs][p][ctx]).to_vec(),
              aom_cost_tokens(&fc.coeff_base_cdf[txs][p][ctx])
            );
            assert_eq!(
              [0, 1, 2, 3].map(|l| level_cost(&costs.base[txs][p][ctx], l)),
              base_costs(costs.base[txs][p][ctx])
            );
          }
          for ctx in 0..LEVEL_CONTEXTS {
            // Above 32x32 libaom copies the 32x32 row.
            let br = &fc.coeff_br_cdf[txs.min(3)][p][ctx];
            assert_eq!(costs.lps[txs][p][ctx].to_vec(), aom_lps_cost(br));
          }
        }
      }
      for p in 0..PLANE_TYPES {
        for ctx in 0..DC_SIGN_CONTEXTS {
          assert_eq!(
            costs.dc_sign[p][ctx].to_vec(),
            aom_cost_tokens(&fc.dc_sign_cdf[p][ctx])
          );
        }
        for class in 0..2 {
          let flags: [&[u16]; 7] = [
            &fc.eob_flag_cdf16[p][class],
            &fc.eob_flag_cdf32[p][class],
            &fc.eob_flag_cdf64[p][class],
            &fc.eob_flag_cdf128[p][class],
            &fc.eob_flag_cdf256[p][class],
            &fc.eob_flag_cdf512[p][class],
            &fc.eob_flag_cdf1024[p][class],
          ];
          for (size, cdf) in flags.into_iter().enumerate() {
            let row = costs.eob[p][class][size];
            assert_eq!(row[..cdf.len()].to_vec(), aom_cost_tokens(cdf));
            assert!(row[cdf.len()..].iter().all(|&c| c == 0));
          }
        }
      }
      for tx in all_tx_sizes() {
        for reduced in [false, true] {
          for mode in INTRA_MODE_LIST {
            let set = get_tx_set(tx, reduced);
            for ty in TX_TYPE_LIST {
              if av1_tx_used[set as usize][ty as usize] == 0 {
                continue;
              }
              assert_eq!(
                costs.tx_type_cost(tx, ty, mode, reduced),
                aom_tx_type_cost(&fc, tx, ty, mode, reduced),
                "{tx:?} {ty:?} {mode:?} reduced={reduced}"
              );
            }
          }
        }
      }
    }
  }

  #[test]
  fn coeff_costs_hand_worked_blocks() {
    let mut fc = CDFContext::new(117);
    adapt_coeff_cdfs(&mut fc, &mut ChaChaRng::from_seed([5; 32]));
    let fc_copy = fc;
    let mut frame = FrameBlocks::new(4, 4);
    let mut blocks = frame.as_tile_blocks_mut();
    let mut cw = ContextWriter::new(&mut fc, BlockContext::new(&mut blocks));
    cw.refresh_coeff_costs();
    let bo = TileBlockOffset(BlockOffset { x: 0, y: 0 });
    let tx = TxSize::TX_4X4;
    let ty = TxType::DCT_DCT;
    let mode = PredictionMode::DC_PRED;
    // With zero neighbours, luma at its block size uses skip and DC sign
    // context 0.
    let tx_cost = aom_tx_type_cost(cw.fc, tx, ty, mode, false);
    let scan = av1_scan_orders[tx as usize][ty as usize].scan;
    let mut price = |q: &[i16; 16], eob: u16| {
      let start = cw.bc.checkpoint(&bo, ChromaSampling::Cs420);
      let mut counter = WriterCounter::new();
      let before = counter.tell_frac();
      let coded = cw.count_coeffs_lv_map(
        &mut counter,
        0,
        bo,
        q,
        eob,
        mode,
        tx,
        ty,
        BLOCK_4X4,
        0,
        0,
        false,
        4,
        4,
        CpuFeatureLevel::default(),
      );
      assert_eq!(coded, Some(eob != 0));
      cw.bc.rollback(&start);
      counter.tell_frac() - before
    };
    let eighths = |cost: u32| (cost + 32) >> 6;
    let c = CoeffCosts::new(&fc_copy);
    let head = c.txb_skip[0][0][0] + tx_cost;
    let lps = &c.lps[0][0];

    let q = [0i16; 16];
    assert_eq!(price(&q, 0), eighths(c.txb_skip[0][0][1]));

    // libaom: av1_cost_coeffs_txb, eob == 1.
    let mut q = [0i16; 16];
    q[0] = -1;
    assert_eq!(
      price(&q, 1),
      eighths(
        head + c.eob[0][0][0][0] + c.base_eob[0][0][0][0] + c.dc_sign[0][0][1]
      )
    );
    q[0] = 20;
    assert_eq!(
      price(&q, 1),
      eighths(
        head
          + c.eob[0][0][0][0]
          + c.base_eob[0][0][0][2]
          + lps[0][12]
          + GOLOMB_BITS_COST[6]
          + c.dc_sign[0][0][0]
      )
    );

    // libaom: av1_cost_coeffs_txb, eob == 2 in 2D: the last coefficient
    // uses base context 1 and range context 7, DC base context 0 and range
    // context min((level1 + 1) >> 1, 6).
    let mut q = [0i16; 16];
    q[usize::from(scan[1])] = 4;
    q[0] = -5;
    assert_eq!(
      price(&q, 2),
      eighths(
        head
          + c.eob[0][0][0][1]
          + c.base_eob[0][0][1][2]
          + 512
          + lps[7][1]
          + base_costs(c.base[0][0][0])[3]
          + c.dc_sign[0][0][1]
          + lps[2][2]
      )
    );
    q[0] = 0;
    q[usize::from(scan[1])] = -1;
    assert_eq!(
      price(&q, 2),
      eighths(
        head
          + c.eob[0][0][0][1]
          + c.base_eob[0][0][1][0]
          + 512
          + base_costs(c.base[0][0][0])[0]
      )
    );
  }

  /// libaom: av1_cost_coeffs_txb in its general form, with levels and
  /// contexts derived as the writer derives them.
  fn aom_txb_cost<T: Coefficient>(
    cw: &ContextWriter, costs: &CoeffCosts, plane: usize, bo: TileBlockOffset,
    q: &[T], eob: u16, mode: PredictionMode, tx: TxSize, ty: TxType,
    bsize: BlockSize, dec: usize, reduced: bool, clipped: (usize, usize),
  ) -> u32 {
    let txs = ContextWriter::get_txsize_entropy_ctx(tx);
    let ctx =
      cw.bc.get_txb_ctx(bsize, tx, plane, bo, dec, dec, clipped.0, clipped.1);
    if eob == 0 {
      return costs.txb_skip[txs][ctx.txb_skip_ctx][1];
    }
    let p = usize::from(plane != 0);
    let class = tx_type_to_class[ty as usize];
    let mut cost = costs.txb_skip[txs][ctx.txb_skip_ctx][0];
    if plane == 0 {
      cost += aom_tx_type_cost(cw.fc, tx, ty, mode, reduced);
    }
    cost += aom_eob_cost(
      &costs.eob[p][usize::from(class != TX_CLASS_2D)][eob_multi_size(tx)],
      &costs.eob_extra[txs][p],
      u32::from(eob),
    );
    let height = av1_get_coded_tx_size(tx).height();
    let area = av1_get_coded_tx_size(tx).area();
    let mut buf = [0u8; TX_PAD_2D];
    let levels = &mut buf[TX_PAD_TOP * (height + TX_PAD_HOR)..];
    ContextWriter::txb_init_levels_scalar(
      q,
      height,
      levels,
      height + TX_PAD_HOR,
    );
    let scan =
      &av1_scan_orders[tx as usize][ty as usize].scan[..usize::from(eob)];
    let bhl = ContextWriter::get_txb_bhl(tx);
    for (c, &pos) in scan.iter().enumerate() {
      let pos = usize::from(pos);
      let v = i32::cast_from(q[pos]);
      let level = v.unsigned_abs() as usize;
      let last = c + 1 == scan.len();
      let coeff_ctx = ContextWriter::get_nz_map_ctx(
        levels, pos, bhl, area, c, last, tx, class,
      );
      cost += if last {
        costs.base_eob[txs][p][coeff_ctx][level.min(3) - 1]
      } else {
        base_costs(costs.base[txs][p][coeff_ctx])[level.min(3)]
      };
      if level != 0 {
        cost += if c == 0 {
          costs.dc_sign[p][ctx.dc_sign_ctx][usize::from(v < 0)]
        } else {
          512
        };
        if level > NUM_BASE_LEVELS {
          let br = ContextWriter::get_br_ctx(levels, pos, bhl, class);
          let lps = &costs.lps[txs][p][br];
          cost += if level < 15 {
            lps[level - 3]
          } else {
            let r = (level - 14) as u32;
            lps[12]
              + if r < 32 {
                GOLOMB_BITS_COST[r as usize]
              } else {
                (2 * (31 - r.leading_zeros() + 1) - 1) << 9
              }
          };
        }
      }
    }
    cost
  }

  /// Price and count random blocks of every size, type, class and plane,
  /// next to a writer coding the same blocks, from fresh and adapted CDFs.
  fn compare_blocks<T: Coefficient>(depth: usize) {
    for (set, start) in cdf_sets().into_iter().enumerate() {
      let mut rng = ChaChaRng::from_seed([(depth + set) as u8; 32]);
      let mut frame_c = FrameBlocks::new(32, 32);
      let mut blocks_c = frame_c.as_tile_blocks_mut();
      let mut fc_c = start;
      let mut cw =
        ContextWriter::new(&mut fc_c, BlockContext::new(&mut blocks_c));
      cw.refresh_coeff_costs();
      let mut frame_w = FrameBlocks::new(32, 32);
      let mut blocks_w = frame_w.as_tile_blocks_mut();
      let mut fc_w = start;
      let mut cw_w =
        ContextWriter::new(&mut fc_w, BlockContext::new(&mut blocks_w));
      let mut writer = WriterCounter::new();
      let bo = TileBlockOffset(BlockOffset { x: 0, y: 0 });
      for tx in all_tx_sizes() {
        let area = av1_get_coded_tx_size(tx).area();
        let (w, h) = (tx.width(), tx.height());
        for mode in [PredictionMode::V_PRED, PredictionMode::PAETH_PRED] {
          for reduced in [false, true] {
            let tx_set = get_tx_set(tx, reduced);
            for ty in TX_TYPE_LIST {
              if av1_tx_used[tx_set as usize][ty as usize] == 0 {
                continue;
              }
              let scan = av1_scan_orders[tx as usize][ty as usize].scan;
              for plane in 0..3 {
                let dec = usize::from(plane != 0);
                let bsize =
                  if plane == 1 { tx.block_size() } else { BLOCK_64X64 };
                let clipped =
                  (w.saturating_sub(4).max(4), h.saturating_sub(4).max(4));
                for eob in [0, 1, 2, 3, rng.random_range(4..=area), area] {
                  let mut q = vec![T::cast_from(0); area];
                  for (si, &pos) in scan[..eob].iter().enumerate() {
                    let mag = if si + 1 != eob && rng.random_ratio(1, 3) {
                      0
                    } else if rng.random_ratio(1, 10) {
                      rng.random_range(15..(1 << (depth - 2)))
                    } else {
                      rng.random_range(1..=15)
                    };
                    q[usize::from(pos)] =
                      T::cast_from(if rng.random() { mag } else { -mag });
                  }
                  let eob = eob as u16;
                  let label =
                    format!("depth={depth} set={set} plane={plane} {tx:?} {ty:?} {mode:?} eob={eob}");
                  let expected = aom_txb_cost(
                    &cw,
                    cw.coeff_costs.as_deref().unwrap(),
                    plane,
                    bo,
                    &q,
                    eob,
                    mode,
                    tx,
                    ty,
                    bsize,
                    dec,
                    reduced,
                    clipped,
                  );
                  let mut counter = WriterCounter::new();
                  let before = counter.tell_frac();
                  let counted = cw.count_coeffs_lv_map(
                    &mut counter,
                    plane,
                    bo,
                    &q,
                    eob,
                    mode,
                    tx,
                    ty,
                    bsize,
                    dec,
                    dec,
                    reduced,
                    clipped.0,
                    clipped.1,
                    CpuFeatureLevel::default(),
                  );
                  assert_eq!(
                    counter.tell_frac() - before,
                    (expected + 32) >> 6,
                    "{label}"
                  );
                  let written = cw_w.write_coeffs_lv_map(
                    &mut writer,
                    plane,
                    bo,
                    &q,
                    eob,
                    mode,
                    tx,
                    ty,
                    bsize,
                    dec,
                    dec,
                    reduced,
                    clipped.0,
                    clipped.1,
                    CpuFeatureLevel::default(),
                  );
                  assert_eq!(counted, Some(written), "{label}");
                  for &cpu in CpuFeatureLevel::all() {
                    if cpu > CpuFeatureLevel::default() || eob == 0 {
                      break;
                    }
                    let price = |cpu| {
                      let costs = cw.coeff_costs.as_deref().unwrap();
                      let txs = ContextWriter::get_txsize_entropy_ctx(tx);
                      cw.coeffs_cost(costs, &q, eob, tx, ty, txs, dec, 0, cpu)
                    };
                    assert_eq!(
                      price(cpu),
                      price(CpuFeatureLevel::RUST),
                      "{cpu:?} {label}"
                    );
                  }
                  assert_eq!(
                    cw.bc.above_coeff_context, cw_w.bc.above_coeff_context,
                    "{label}"
                  );
                  assert_eq!(
                    cw.bc.left_coeff_context, cw_w.bc.left_coeff_context,
                    "{label}"
                  );
                }
              }
            }
          }
        }
      }
      // Counting codes no symbol, so no coefficient CDF moved.
      assert_eq!(cw.fc.txb_skip_cdf, start.txb_skip_cdf);
      assert_eq!(cw.fc.eob_flag_cdf16, start.eob_flag_cdf16);
      assert_eq!(cw.fc.eob_flag_cdf1024, start.eob_flag_cdf1024);
      assert_eq!(cw.fc.eob_extra_cdf, start.eob_extra_cdf);
      assert_eq!(cw.fc.coeff_base_eob_cdf, start.coeff_base_eob_cdf);
      assert_eq!(cw.fc.coeff_base_cdf, start.coeff_base_cdf);
      assert_eq!(cw.fc.coeff_br_cdf, start.coeff_br_cdf);
      assert_eq!(cw.fc.dc_sign_cdf, start.dc_sign_cdf);
      assert_eq!(cw.fc.intra_tx_1_cdf, start.intra_tx_1_cdf);
      assert_ne!(cw_w.fc.coeff_base_cdf, start.coeff_base_cdf);
    }
  }

  #[test]
  fn coeff_costs_price_blocks_as_cost_coeffs_txb() {
    compare_blocks::<i16>(8);
    compare_blocks::<i32>(10);
  }

  #[test]
  fn coeff_costs_only_counters_count() {
    assert!(WriterCounter::new().counts_only());
    assert!(!WriterRecorder::new().counts_only());
    assert!(!WriterEncoder::new().counts_only());
  }

  impl ContextWriter<'_> {
    /// `optimize_levels` with the contexts from `get_nz_map_ctx` and
    /// `get_br_ctx`.
    fn optimize_levels_by_gathering<T: Coefficient>(
      &self, qcoeffs: &mut [T], magnitudes: &[f32], eob: u16, plane: usize,
      bo: TileBlockOffset, tx_size: TxSize, tx_type: TxType,
      plane_bsize: BlockSize, xdec: usize, ydec: usize, bit: f32,
      dc_weight: f32, cpu: CpuFeatureLevel,
    ) -> u16 {
      let Some(costs) = self.coeff_costs.as_deref() else {
        return eob;
      };
      let txb_ctx = self.bc.get_txb_ctx(
        plane_bsize,
        tx_size,
        plane,
        bo,
        xdec,
        ydec,
        tx_size.width(),
        tx_size.height(),
      );
      let plane_type = usize::from(plane != 0);
      let txs_ctx = Self::get_txsize_entropy_ctx(tx_size);
      let tx_class = tx_type_to_class[tx_type as usize];
      let scan = &av1_scan_orders[tx_size as usize][tx_type as usize].scan
        [..usize::from(eob)];
      let coded = av1_get_coded_tx_size(tx_size);
      let (height, area) = (coded.height(), coded.area());
      let mut levels_buf = [MaybeUninit::uninit(); TX_PAD_2D];
      let levels = Self::zeroed_levels(&mut levels_buf, tx_size);
      self.txb_init_levels(qcoeffs, height, levels, height + TX_PAD_HOR, cpu);
      let bhl = Self::get_txb_bhl(tx_size);
      let base = &costs.base[txs_ctx][plane_type];
      let base_cost =
        |ctx: usize, level: usize| level_cost(&base[ctx], level.min(3));
      let base_eob = &costs.base_eob[txs_ctx][plane_type];
      let lps = &costs.lps[txs_ctx][plane_type];

      let mut new_eob = eob;
      let mut kept = ArrayVec::<usize, 4>::new();
      let mut open = true;
      // What the coefficients from here to the end cost, against none at all.
      let mut total = f32::MAX;
      for (si, &pos) in scan.iter().enumerate().rev() {
        let pos = usize::from(pos);
        let coeff = i32::cast_from(qcoeffs[pos]);
        let level = coeff.unsigned_abs() as usize;
        let first = si + 1 == scan.len();
        let ctx = if first {
          0
        } else {
          Self::get_nz_map_ctx(
            levels, pos, bhl, area, si, false, tx_size, tx_class,
          )
        };
        if level == 0 {
          total += bit * base_cost(ctx, 0) as f32;
          continue;
        }
        let sign = if si == 0 {
          costs.dc_sign[plane_type][txb_ctx.dc_sign_ctx]
            [usize::from(coeff < 0)]
        } else {
          1 << COEFF_RATE_BITS
        };
        let x = magnitudes[pos];
        let weight = if pos == 0 { dc_weight } else { 1. };
        // The error against that of a zero.
        let error = |l: usize| weight * l as f32 * (l as f32 - 2. * x);
        let tail = |l: usize, ctx: usize| {
          if l > NUM_BASE_LEVELS {
            br_cost(l, &lps[ctx])
          } else {
            0
          }
        };
        let br_ctx = if level > NUM_BASE_LEVELS {
          Self::get_br_ctx(levels, pos, bhl, tx_class)
        } else {
          0
        };
        let mut best = (f32::MAX, level);
        if !first {
          for l in [level, level - 1] {
            let rate = base_cost(ctx, l)
              + if l == 0 { 0 } else { sign + tail(l, br_ctx) };
            let cost = total + bit * rate as f32 + error(l);
            if cost < best.0 {
              best = (cost, l);
            }
          }
        }
        let mut ends = false;
        if first || open {
          let ctx = Self::get_nz_map_ctx(
            levels, pos, bhl, area, si, true, tx_size, tx_class,
          );
          let end = costs.eob_cost(
            si as u16 + 1,
            tx_size,
            tx_class,
            txs_ctx,
            plane_type,
          );
          let br_ctx = match () {
            _ if pos == 0 => 0,
            _ if (pos >> bhl) < 2 && pos & (height - 1) < 2 => 7,
            _ => 14,
          };
          for l in [level, level - 1] {
            if l == 0 {
              break;
            }
            let rate =
              end + base_eob[ctx][l.min(3) - 1] + sign + tail(l, br_ctx);
            let cost = bit * rate as f32 + error(l);
            if cost < best.0 {
              best = (cost, l);
              ends = true;
            }
          }
        }
        if ends {
          for pos in kept.drain(..) {
            qcoeffs[pos] = T::cast_from(0);
            levels[pos + ((pos >> bhl) << TX_PAD_HOR_LOG2)] = 0;
          }
          new_eob = si as u16 + 1;
        }
        total = best.0;
        if best.1 != level {
          let l = best.1 as i32;
          qcoeffs[pos] = T::cast_from(if coeff < 0 { -l } else { l });
          levels[pos + ((pos >> bhl) << TX_PAD_HOR_LOG2)] = l.min(127) as u8;
        }
        if best.1 != 0 && open {
          open = kept.try_push(pos).is_ok();
        }
      }
      let skip = &costs.txb_skip[txs_ctx][txb_ctx.txb_skip_ctx];
      if open && total + bit * skip[0] as f32 > bit * skip[1] as f32 {
        for pos in kept {
          qcoeffs[pos] = T::cast_from(0);
        }
        return 0;
      }
      new_eob
    }
  }

  #[test]
  fn level_sums_give_the_contexts_of_the_levels() {
    let sizes = (0..TxSize::TX_SIZES_ALL).map(|i| {
      // SAFETY: `TxSize` is a fieldless `u8` enum with `TX_SIZES_ALL`
      // variants.
      unsafe { std::mem::transmute::<u8, TxSize>(i as u8) }
    });
    let sizes: Vec<TxSize> = sizes.collect();
    let mut rng = ChaChaRng::from_seed([11; 32]);
    let (mut changed, mut ended, mut skipped) = (0, 0, 0);
    for start in cdf_sets() {
      let mut frame = FrameBlocks::new(32, 32);
      let mut blocks = frame.as_tile_blocks_mut();
      let mut fc = start;
      let mut cw = ContextWriter::new(&mut fc, BlockContext::new(&mut blocks));
      cw.refresh_coeff_costs();
      let bo = TileBlockOffset(BlockOffset { x: 0, y: 0 });
      for (&tx, &ty) in
        sizes.iter().flat_map(|tx| TX_TYPE_LIST.iter().map(move |ty| (tx, ty)))
      {
        if !crate::transform::valid_av1_transform(tx, ty) {
          continue;
        }
        let area = av1_get_coded_tx_size(tx).area();
        let scan = av1_scan_orders[tx as usize][ty as usize].scan;
        for round in 0..48 {
          let end = match round % 3 {
            0 => rng.random_range(1..=area.min(12)),
            1 => rng.random_range(1..=area),
            _ => area,
          };
          let most = [0.6f32, 1.6, 4., 20., 300.][round % 5];
          let mut q = vec![0i16; area];
          let mut magnitudes = vec![0f32; area];
          for (si, &pos) in scan[..end].iter().enumerate() {
            let pos = usize::from(pos);
            let mut x = rng.random_range(0. ..most);
            if si + 1 == end {
              x += 0.5;
            }
            magnitudes[pos] = x;
            let level = (x + 0.5) as i16;
            q[pos] = if rng.random() { level } else { -level };
          }
          let bit = [1e-6f32, 3e-4, 1e-3, 3e-3][round / 5 % 4];
          let plane = round % 2;
          let mut expected = q.clone();
          let eob = cw.optimize_levels_by_gathering(
            &mut expected,
            &magnitudes,
            end as u16,
            plane,
            bo,
            tx,
            ty,
            tx.block_size(),
            0,
            0,
            bit,
            0.8,
            CpuFeatureLevel::default(),
          );
          let before = q.clone();
          let ours = cw.optimize_levels(
            &mut q,
            &magnitudes,
            end as u16,
            plane,
            bo,
            tx,
            ty,
            tx.block_size(),
            0,
            0,
            bit,
            0.8,
            CpuFeatureLevel::default(),
          );
          let (ours, rate) = ours;
          assert_eq!((ours, &q), (eob, &expected), "{tx:?} {ty:?} {round}");
          if ours != 0 {
            let counted = cw.coeffs_cost(
              cw.coeff_costs.as_deref().unwrap(),
              &q,
              ours,
              tx,
              ty,
              ContextWriter::get_txsize_entropy_ctx(tx),
              usize::from(plane != 0),
              0,
              CpuFeatureLevel::default(),
            );
            assert_eq!(rate, Some(counted), "{tx:?} {ty:?} {round}");
          }
          changed += usize::from(q != before);
          ended += usize::from(ours != 0 && usize::from(ours) < end);
          skipped += usize::from(ours == 0);
        }
      }
    }
    assert!(changed > 100 && ended > 100 && skipped > 100);
  }

  /// No level may change when a bit is worth so little that all the bits of
  /// a block are worth less than one step of error, and all of them go when
  /// a bit is worth more than any error.
  #[test]
  fn levels_are_chosen_by_the_worth_of_a_bit() {
    for start in cdf_sets() {
      let mut rng = ChaChaRng::from_seed([9; 32]);
      let mut frame = FrameBlocks::new(32, 32);
      let mut blocks = frame.as_tile_blocks_mut();
      let mut fc = start;
      let mut cw = ContextWriter::new(&mut fc, BlockContext::new(&mut blocks));
      cw.refresh_coeff_costs();
      let bo = TileBlockOffset(BlockOffset { x: 0, y: 0 });
      let ty = TxType::DCT_DCT;
      for tx in
        [TxSize::TX_4X4, TxSize::TX_8X8, TxSize::TX_16X16, TxSize::TX_32X32]
      {
        let area = tx.area();
        let scan = av1_scan_orders[tx as usize][ty as usize].scan;
        let mut q = vec![0i16; area];
        for &pos in scan {
          q[usize::from(pos)] = rng.random_range(-4..=4);
        }
        q[usize::from(scan[area - 1])] = 1;
        let magnitudes: Vec<f32> =
          q.iter().map(|&q| f32::from(q.unsigned_abs())).collect();
        let choose = |bit: f32| {
          let mut chosen = q.clone();
          let eob = cw.optimize_levels(
            &mut chosen,
            &magnitudes,
            area as u16,
            0,
            bo,
            tx,
            ty,
            tx.block_size(),
            0,
            0,
            bit,
            1.,
            CpuFeatureLevel::default(),
          );
          (chosen, eob.0)
        };
        assert_eq!(choose(1e-7), (q.clone(), area as u16), "{tx:?}");
        let (few, eob) = choose(10.);
        assert!(few.iter().filter(|&&q| q != 0).count() <= 1, "{tx:?}");
        assert!(usize::from(eob) < area, "{tx:?}");
      }
    }
  }

  #[test]
  fn coeff_costs_refresh_follows_cdfs() {
    let mut frame = FrameBlocks::new(4, 4);
    let mut blocks = frame.as_tile_blocks_mut();
    let mut fc = CDFContext::new(100);
    let mut cw = ContextWriter::new(&mut fc, BlockContext::new(&mut blocks));
    cw.refresh_coeff_costs();
    let before = cw.coeff_costs.as_deref().unwrap().base[0][0][1];
    for _ in 0..20 {
      update_cdf(&mut cw.fc.coeff_base_cdf[0][0][1], 0);
    }
    // Tables hold until the next superblock refresh.
    assert_eq!(cw.coeff_costs.as_deref().unwrap().base[0][0][1], before);
    cw.refresh_coeff_costs();
    let after = cw.coeff_costs.as_deref().unwrap().base[0][0][1];
    assert_ne!(after, before);
    assert_eq!(
      base_costs(after).to_vec(),
      aom_cost_tokens(&cw.fc.coeff_base_cdf[0][0][1])
    );
  }
}
