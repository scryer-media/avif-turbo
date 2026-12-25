// Copyright (c) 2017-2023, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

#![allow(non_upper_case_globals)]
#![allow(non_camel_case_types)]

use crate::av1::enc::color::ChromaSampling;
use crate::av1::enc::ec::Writer;
use crate::av1::enc::entropymode::*;
use crate::av1::enc::frame::*;
use crate::av1::enc::partition::BlockSize::*;
use crate::av1::enc::partition::*;
use crate::av1::enc::scan_order::*;
use crate::av1::enc::tiling::*;
use crate::av1::enc::token_cdfs::*;
use crate::av1::enc::transform::TxSize::*;

use crate::av1::enc::transform::*;
use crate::av1::enc::util::*;

use arrayvec::*;
use std::default::Default;
use std::ops::{Add, Index, IndexMut};
use std::{cmp, fmt, mem};

pub const MAX_LOOP_FILTER: usize = 63;

static num_pels_log2_lookup: [u8; BlockSize::BLOCK_SIZES_ALL] =
  [4, 5, 5, 6, 7, 7, 8, 9, 9, 10, 11, 11, 12, 13, 13, 14, 6, 6, 8, 8, 10, 10];

#[macro_use]
mod cdf_context;
pub use cdf_context::*;

mod partition_unit;
pub use partition_unit::*;

mod superblock_unit;
pub use superblock_unit::*;

mod coeff_rate;
pub(crate) use coeff_rate::{symbol_cost, CoeffCosts, LevelRate};

mod transform_unit;
pub use transform_unit::TxClass::*;
pub use transform_unit::*;

mod block_unit;
pub use block_unit::*;

#[inline]
pub const fn av1_get_coded_tx_size(tx_size: TxSize) -> TxSize {
  match tx_size {
    TX_64X64 | TX_64X32 | TX_32X64 => TX_32X32,
    TX_16X64 => TX_16X32,
    TX_64X16 => TX_32X16,
    _ => tx_size,
  }
}

/// The table of end of block positions a transform size uses. Transforms with
/// a 64-point side code only their first 32 rows or columns.
const fn eob_multi_size(tx_size: TxSize) -> usize {
  av1_get_coded_tx_size(tx_size).area_log2() - 4
}

pub fn log_in_base_2(n: u32) -> u8 {
  31 - cmp::min(31, n.leading_zeros() as u8)
}
