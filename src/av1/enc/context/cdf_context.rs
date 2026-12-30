// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use super::*;
use crate::av1::enc::predict::FilterIntraMode;
use std::marker::PhantomData;

pub const CDF_LEN_MAX: usize = 16;

#[derive(Clone)]
pub struct CDFContextCheckpoint {
  small: usize,
  large: usize,
  #[cfg(debug_assertions)]
  left_out: usize,
}

/// Fields are ordered by CDF length. `CDFContextLog` always saves and restores
/// a fixed number of elements from the start of a CDF, so a shorter one reaches
/// into the fields after it, and the last field has to be of the full length.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct CDFContext {
  pub dc_sign_cdf: [[[u16; 2]; DC_SIGN_CONTEXTS]; PLANE_TYPES],
  pub eob_extra_cdf:
    [[[[u16; 2]; EOB_COEF_CONTEXTS]; PLANE_TYPES]; TxSize::TX_SIZES],
  pub filter_intra_cdfs: [[u16; 2]; BlockSize::BLOCK_SIZES_ALL],
  pub palette_uv_mode_cdfs: [[u16; 2]; PALETTE_UV_MODE_CONTEXTS],
  pub palette_y_mode_cdfs:
    [[[u16; 2]; PALETTE_Y_MODE_CONTEXTS]; PALETTE_BSIZE_CTXS],
  pub skip_cdfs: [[u16; 2]; SKIP_CONTEXTS],
  pub txb_skip_cdf: [[[u16; 2]; TXB_SKIP_CONTEXTS]; TxSize::TX_SIZES],
  pub tx_size_8x8_cdf: [[u16; MAX_TX_DEPTH]; TX_SIZE_CONTEXTS],
  pub palette_color_2_cdf:
    [[[u16; 2]; PALETTE_COLOR_INDEX_CONTEXTS]; PLANE_TYPES],

  pub coeff_base_eob_cdf:
    [[[[u16; 3]; SIG_COEF_CONTEXTS_EOB]; PLANE_TYPES]; TxSize::TX_SIZES],
  pub tx_size_cdf: [[[u16; MAX_TX_DEPTH + 1]; TX_SIZE_CONTEXTS]; BIG_TX_CATS],
  pub palette_color_3_cdf:
    [[[u16; 3]; PALETTE_COLOR_INDEX_CONTEXTS]; PLANE_TYPES],

  pub coeff_base_cdf:
    [[[[u16; 4]; SIG_COEF_CONTEXTS]; PLANE_TYPES]; TxSize::TX_SIZES],
  pub coeff_br_cdf:
    [[[[u16; BR_CDF_SIZE]; LEVEL_CONTEXTS]; PLANE_TYPES]; TxSize::TX_SIZES],
  pub delta_q_cdf: [u16; DELTA_Q_SMALL as usize + 1],
  pub partition_w8_cdf: [[u16; 4]; PARTITION_TYPES],
  pub palette_color_4_cdf:
    [[[u16; 4]; PALETTE_COLOR_INDEX_CONTEXTS]; PLANE_TYPES],

  pub filter_intra_mode_cdf: [u16; FilterIntraMode::ALL.len()],
  pub eob_flag_cdf16: [[[u16; 5]; 2]; PLANE_TYPES],
  pub intra_tx_2_cdf: [[[u16; 5]; INTRA_MODES]; TX_SIZE_SQR_CONTEXTS],
  pub palette_color_5_cdf:
    [[[u16; 5]; PALETTE_COLOR_INDEX_CONTEXTS]; PLANE_TYPES],

  pub eob_flag_cdf32: [[[u16; 6]; 2]; PLANE_TYPES],
  pub palette_color_6_cdf:
    [[[u16; 6]; PALETTE_COLOR_INDEX_CONTEXTS]; PLANE_TYPES],

  pub angle_delta_cdf: [[u16; 2 * MAX_ANGLE_DELTA + 1]; DIRECTIONAL_MODES],
  pub eob_flag_cdf64: [[[u16; 7]; 2]; PLANE_TYPES],
  pub intra_tx_1_cdf: [[[u16; 7]; INTRA_MODES]; TX_SIZE_SQR_CONTEXTS],
  pub palette_color_7_cdf:
    [[[u16; 7]; PALETTE_COLOR_INDEX_CONTEXTS]; PLANE_TYPES],
  pub palette_size_cdf:
    [[[u16; PALETTE_SIZES]; PALETTE_BSIZE_CTXS]; PLANE_TYPES],

  pub cfl_sign_cdf: [u16; CFL_JOINT_SIGNS],
  pub eob_flag_cdf128: [[[u16; 8]; 2]; PLANE_TYPES],
  pub palette_color_8_cdf:
    [[[u16; 8]; PALETTE_COLOR_INDEX_CONTEXTS]; PLANE_TYPES],
  pub spatial_segmentation_cdfs: [[u16; 8]; 3],

  pub eob_flag_cdf256: [[[u16; 9]; 2]; PLANE_TYPES],

  pub eob_flag_cdf512: [[[u16; 10]; 2]; PLANE_TYPES],
  pub partition_cdf: [[u16; EXT_PARTITION_TYPES]; 3 * PARTITION_TYPES],

  pub eob_flag_cdf1024: [[[u16; 11]; 2]; PLANE_TYPES],

  pub kf_y_cdf: [[[u16; INTRA_MODES]; KF_MODE_CONTEXTS]; KF_MODE_CONTEXTS],
  pub uv_mode_cdf: [[u16; INTRA_MODES]; INTRA_MODES],

  pub uv_mode_cfl_cdf: [[u16; UV_INTRA_MODES]; INTRA_MODES],

  pub cfl_alpha_cdf: [[u16; CFL_ALPHABET_SIZE]; CFL_ALPHA_CONTEXTS],
}

// Every 16 element copy that starts at a CDF ends inside the context.
const _: () = assert!(
  CFL_ALPHABET_SIZE == CDF_LEN_MAX
    && mem::offset_of!(CDFContext, cfl_alpha_cdf)
      + mem::size_of::<[[u16; CFL_ALPHABET_SIZE]; CFL_ALPHA_CONTEXTS]>()
      == mem::size_of::<CDFContext>()
);

#[derive(Clone, Copy)]
pub struct CDFOffset<const CDF_LEN: usize> {
  offset: usize,
  phantom: PhantomData<[u16; CDF_LEN]>,
}

impl CDFContext {
  pub fn new(quantizer: u8) -> CDFContext {
    let qctx = match quantizer {
      0..=20 => 0,
      21..=60 => 1,
      61..=120 => 2,
      _ => 3,
    };
    CDFContext {
      delta_q_cdf: default_delta_q_cdf,
      partition_w8_cdf: default_partition_w8_cdf,
      partition_cdf: default_partition_cdf,
      kf_y_cdf: default_kf_y_mode_cdf,
      uv_mode_cdf: default_uv_mode_cdf,
      uv_mode_cfl_cdf: default_uv_mode_cfl_cdf,
      cfl_sign_cdf: default_cfl_sign_cdf,
      cfl_alpha_cdf: default_cfl_alpha_cdf,
      intra_tx_2_cdf: default_intra_tx_2_cdf,
      intra_tx_1_cdf: default_intra_tx_1_cdf,
      tx_size_8x8_cdf: default_tx_size_8x8_cdf,
      tx_size_cdf: default_tx_size_cdf,
      skip_cdfs: default_skip_cdfs,
      angle_delta_cdf: default_angle_delta_cdf,
      filter_intra_cdfs: default_filter_intra_cdfs,
      filter_intra_mode_cdf: default_filter_intra_mode_cdf,
      palette_y_mode_cdfs: default_palette_y_mode_cdfs,
      palette_uv_mode_cdfs: default_palette_uv_mode_cdfs,
      palette_size_cdf: default_palette_size_cdf,
      palette_color_2_cdf: default_palette_color_2_cdf,
      palette_color_3_cdf: default_palette_color_3_cdf,
      palette_color_4_cdf: default_palette_color_4_cdf,
      palette_color_5_cdf: default_palette_color_5_cdf,
      palette_color_6_cdf: default_palette_color_6_cdf,
      palette_color_7_cdf: default_palette_color_7_cdf,
      palette_color_8_cdf: default_palette_color_8_cdf,
      spatial_segmentation_cdfs: default_spatial_pred_seg_tree_cdf,

      // lv_map
      txb_skip_cdf: av1_default_txb_skip_cdfs[qctx],
      dc_sign_cdf: av1_default_dc_sign_cdfs[qctx],
      eob_extra_cdf: av1_default_eob_extra_cdfs[qctx],

      eob_flag_cdf16: av1_default_eob_multi16_cdfs[qctx],
      eob_flag_cdf32: av1_default_eob_multi32_cdfs[qctx],
      eob_flag_cdf64: av1_default_eob_multi64_cdfs[qctx],
      eob_flag_cdf128: av1_default_eob_multi128_cdfs[qctx],
      eob_flag_cdf256: av1_default_eob_multi256_cdfs[qctx],
      eob_flag_cdf512: av1_default_eob_multi512_cdfs[qctx],
      eob_flag_cdf1024: av1_default_eob_multi1024_cdfs[qctx],

      coeff_base_eob_cdf: av1_default_coeff_base_eob_multi_cdfs[qctx],
      coeff_base_cdf: av1_default_coeff_base_multi_cdfs[qctx],
      coeff_br_cdf: av1_default_coeff_lps_multi_cdfs[qctx],
    }
  }

  pub fn reset_counts(&mut self) {
    macro_rules! reset_1d {
      ($field:expr) => {
        let r = $field.last_mut().unwrap();
        *r = 0;
      };
    }
    macro_rules! reset_2d {
      ($field:expr) => {
        for x in $field.iter_mut() {
          reset_1d!(x);
        }
      };
    }
    macro_rules! reset_3d {
      ($field:expr) => {
        for x in $field.iter_mut() {
          reset_2d!(x);
        }
      };
    }
    macro_rules! reset_4d {
      ($field:expr) => {
        for x in $field.iter_mut() {
          reset_3d!(x);
        }
      };
    }

    reset_1d!(self.delta_q_cdf);
    reset_2d!(self.partition_w8_cdf);
    reset_2d!(self.partition_cdf);

    reset_3d!(self.kf_y_cdf);

    reset_2d!(self.uv_mode_cdf);
    reset_2d!(self.uv_mode_cfl_cdf);
    reset_1d!(self.cfl_sign_cdf);
    reset_2d!(self.cfl_alpha_cdf);

    reset_3d!(self.intra_tx_2_cdf);
    reset_3d!(self.intra_tx_1_cdf);

    reset_2d!(self.tx_size_8x8_cdf);
    reset_3d!(self.tx_size_cdf);

    reset_2d!(self.skip_cdfs);
    reset_2d!(self.angle_delta_cdf);
    reset_2d!(self.filter_intra_cdfs);
    reset_1d!(self.filter_intra_mode_cdf);
    reset_3d!(self.palette_y_mode_cdfs);
    reset_2d!(self.palette_uv_mode_cdfs);
    reset_3d!(self.palette_size_cdf);
    reset_3d!(self.palette_color_2_cdf);
    reset_3d!(self.palette_color_3_cdf);
    reset_3d!(self.palette_color_4_cdf);
    reset_3d!(self.palette_color_5_cdf);
    reset_3d!(self.palette_color_6_cdf);
    reset_3d!(self.palette_color_7_cdf);
    reset_3d!(self.palette_color_8_cdf);
    reset_2d!(self.spatial_segmentation_cdfs);

    // lv_map
    reset_3d!(self.txb_skip_cdf);
    reset_3d!(self.dc_sign_cdf);
    reset_4d!(self.eob_extra_cdf);

    reset_3d!(self.eob_flag_cdf16);
    reset_3d!(self.eob_flag_cdf32);
    reset_3d!(self.eob_flag_cdf64);
    reset_3d!(self.eob_flag_cdf128);
    reset_3d!(self.eob_flag_cdf256);
    reset_3d!(self.eob_flag_cdf512);
    reset_3d!(self.eob_flag_cdf1024);

    reset_4d!(self.coeff_base_eob_cdf);
    reset_4d!(self.coeff_base_cdf);
    reset_4d!(self.coeff_br_cdf);
  }

  /// # Panics
  ///
  /// - If any of the CDF arrays are uninitialized.
  ///   This should never happen and indicates a development error.
  pub fn offset<const CDF_LEN: usize>(
    &self, cdf: *const [u16; CDF_LEN],
  ) -> CDFOffset<CDF_LEN> {
    CDFOffset {
      offset: cdf as usize - self as *const _ as usize,
      phantom: PhantomData,
    }
  }
}

impl fmt::Debug for CDFContext {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(f, "CDFContext contains too many numbers to print :-(")
  }
}

macro_rules! symbol_with_update {
  ($self:ident, $w:ident, $s:expr, $cdf:expr) => {
    let cdf = $self.fc.offset($cdf);
    $w.symbol_with_update($s, cdf, &mut $self.fc_log, &mut $self.fc);
  };
}

#[derive(Clone)]
pub struct ContextWriterCheckpoint {
  pub fc: CDFContextCheckpoint,
  pub bc: BlockContextCheckpoint,
}

struct CDFContextLogPartition<const CDF_LEN_MAX_PLUS_1: usize> {
  pub data: Vec<[u16; CDF_LEN_MAX_PLUS_1]>,
}

impl<const CDF_LEN_MAX_PLUS_1: usize>
  CDFContextLogPartition<CDF_LEN_MAX_PLUS_1>
{
  fn new(capacity: usize) -> Self {
    Self { data: Vec::with_capacity(capacity) }
  }
  #[inline(always)]
  fn push<const CDF_LEN: usize>(
    &mut self, fc: &mut CDFContext, cdf: CDFOffset<CDF_LEN>,
  ) -> &mut [u16; CDF_LEN] {
    debug_assert!(CDF_LEN < CDF_LEN_MAX_PLUS_1);
    debug_assert!(cdf.offset <= u16::MAX.into());
    // SAFETY: Maintain an invariant of non-zero spare capacity, so that
    // branching may be deferred until writes are issued. Benchmarks indicate
    // this is faster than first testing capacity and possibly reallocating.
    unsafe {
      let len = self.data.len();
      let new_len = len + 1;
      let capacity = self.data.capacity();
      debug_assert!(new_len <= capacity);
      let dst = self.data.as_mut_ptr().add(len) as *mut u16;
      let base = fc as *mut _ as *mut u8;
      let src = base.add(cdf.offset) as *const u16;
      dst.copy_from_nonoverlapping(src, CDF_LEN_MAX_PLUS_1 - 1);
      *dst.add(CDF_LEN_MAX_PLUS_1 - 1) = cdf.offset as u16;
      self.data.set_len(new_len);
      if CDF_LEN_MAX_PLUS_1 > capacity.wrapping_sub(new_len) {
        self.data.reserve(CDF_LEN_MAX_PLUS_1);
      }
      let cdf = base.add(cdf.offset) as *mut [u16; CDF_LEN];
      &mut *cdf
    }
  }
  #[inline(always)]
  fn rollback(&mut self, fc: &mut CDFContext, checkpoint: usize) {
    let base = fc as *mut _ as *mut u8;
    let mut len = self.data.len();
    // SAFETY: We use unchecked pointers here for performance.
    // Since we know the length, we can ensure not to go OOB.
    unsafe {
      let mut src = self.data.as_mut_ptr().add(len);
      while len > checkpoint {
        len -= 1;
        src = src.sub(1);
        let src = src as *mut u16;
        let offset = *src.add(CDF_LEN_MAX_PLUS_1 - 1) as usize;
        let dst = base.add(offset) as *mut u16;
        dst.copy_from_nonoverlapping(src, CDF_LEN_MAX_PLUS_1 - 1);
      }
      self.data.set_len(len);
    }
  }
}

const CDF_LEN_SMALL: usize = 4;

/// The log of a superblock. It has room for a busy one at the slower speeds,
/// grows if that is not enough and keeps its size for the superblocks after it.
///
/// Nothing needs to go in while what is coded is certain to stay. The encoder
/// says so with [`Self::hold`], [`Self::keep`] and [`Self::settle`]; without
/// them everything is kept.
pub struct CDFContextLog {
  small: CDFContextLogPartition<{ CDF_LEN_SMALL + 1 }>,
  large: CDFContextLogPartition<{ CDF_LEN_MAX + 1 }>,
  /// Whether the next symbol goes in.
  keeps: bool,
  /// Whether all symbols go in, whatever is settled.
  held: bool,
  /// How many symbols did not go in.
  #[cfg(debug_assertions)]
  left_out: usize,
}

impl Default for CDFContextLog {
  fn default() -> Self {
    Self {
      small: CDFContextLogPartition::new(1 << 14),
      large: CDFContextLogPartition::new(1 << 11),
      keeps: true,
      held: true,
      #[cfg(debug_assertions)]
      left_out: 0,
    }
  }
}

impl CDFContextLog {
  fn checkpoint(&self) -> CDFContextCheckpoint {
    CDFContextCheckpoint {
      small: self.small.data.len(),
      large: self.large.data.len(),
      #[cfg(debug_assertions)]
      left_out: self.left_out,
    }
  }
  /// Says whether everything from here on may be taken back, and returns what
  /// was said before.
  pub fn hold(&mut self, held: bool) -> bool {
    self.keeps = held;
    std::mem::replace(&mut self.held, held)
  }
  /// What follows may be taken back, up to the next `settle`.
  pub fn keep(&mut self) {
    self.keeps = true;
  }
  /// What was coded since `keep` stays, unless the log is held.
  #[inline(always)]
  pub fn settle(&mut self) {
    self.keeps = self.held;
  }
  #[inline(always)]
  pub(crate) const fn keeps(&self) -> bool {
    self.keeps
  }
  /// The CDF, for a symbol that stays.
  #[inline(always)]
  pub(crate) fn pass<'a, const CDF_LEN: usize>(
    &mut self, fc: &'a mut CDFContext, cdf: CDFOffset<CDF_LEN>,
  ) -> &'a mut [u16; CDF_LEN] {
    debug_assert!(!self.keeps);
    #[cfg(debug_assertions)]
    {
      self.left_out += 1;
    }
    let base = fc as *mut _ as *mut u8;
    // SAFETY: `CDFContext::offset` made the offset from a CDF of this length
    // within a `CDFContext`, which `fc` is.
    unsafe { &mut *base.add(cdf.offset).cast::<[u16; CDF_LEN]>() }
  }
  #[inline(always)]
  pub fn push<const CDF_LEN: usize>(
    &mut self, fc: &mut CDFContext, cdf: CDFOffset<CDF_LEN>,
  ) -> &mut [u16; CDF_LEN] {
    if CDF_LEN <= CDF_LEN_SMALL {
      self.small.push(fc, cdf)
    } else {
      self.large.push(fc, cdf)
    }
  }
  #[inline(always)]
  pub fn rollback(
    &mut self, fc: &mut CDFContext, checkpoint: &CDFContextCheckpoint,
  ) {
    // Symbols that were let through cannot be taken back.
    #[cfg(debug_assertions)]
    assert!(self.left_out == checkpoint.left_out);
    self.small.rollback(fc, checkpoint.small);
    self.large.rollback(fc, checkpoint.large);
  }
  pub fn clear(&mut self) {
    self.small.data.clear();
    self.large.data.clear();
  }
}

pub struct ContextWriter<'a> {
  pub bc: BlockContext<'a>,
  pub fc: &'a mut CDFContext,
  pub fc_log: CDFContextLog,
  /// Coefficient rate tables, refreshed from `fc` once per superblock when
  /// `coeff_rate_tables` is set.
  pub(crate) coeff_costs: Option<Box<CoeffCosts>>,
}

impl<'a> ContextWriter<'a> {
  pub fn new(fc: &'a mut CDFContext, bc: BlockContext<'a>) -> Self {
    ContextWriter {
      bc,
      fc,
      fc_log: CDFContextLog::default(),
      coeff_costs: None,
    }
  }

  pub const fn cdf_element_prob(cdf: &[u16], element: usize) -> u16 {
    (if element > 0 { cdf[element - 1] } else { 32768 })
      - (if element + 1 < cdf.len() { cdf[element] } else { 0 })
  }

  pub fn checkpoint(
    &self, tile_bo: &TileBlockOffset, chroma_sampling: ChromaSampling,
  ) -> ContextWriterCheckpoint {
    ContextWriterCheckpoint {
      fc: self.fc_log.checkpoint(),
      bc: self.bc.checkpoint(tile_bo, chroma_sampling),
    }
  }

  pub fn rollback(&mut self, checkpoint: &ContextWriterCheckpoint) {
    self.fc_log.rollback(self.fc, &checkpoint.fc);
    self.bc.rollback(&checkpoint.bc);
  }
}
