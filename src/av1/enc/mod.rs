// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! An encoder for still pictures in the [AV1] format, such as the ones an AVIF
//! file holds. It is the intra frame part of the rav1e video encoder.
//!
//! ## Features
//!
//! * One key frame per picture, coded with the reduced still picture header
//! * 64x64 superblocks
//! * 4x4 to 64x64 RDO-selected square and 2:1/1:2 rectangular blocks
//! * DC, H, V, Paeth, smooth, chroma from luma and directional prediction modes
//! * DCT, (FLIP-)ADST and identity transforms (up to 64x64, 16x16 and 32x32
//!   respectively)
//! * 8-, 10- and 12-bit depth color
//! * 4:0:0, 4:2:0, 4:2:2 and 4:4:4 chroma sampling
//! * Tiles, encoded in parallel
//! * Variable speed settings
//!
//! ## Usage
//!
//! Encoding is done through the [`Context`] struct. The example on
//! [`Context::receive_packet`] shows how to create a [`Context`], send a frame
//! into it and receive the packet of encoded data.
//!
//! [AV1]: https://aomediacodec.github.io/av1-spec/av1-spec.pdf
//! [`Context`]: struct.Context.html
//! [`Context::receive_packet`]: struct.Context.html#method.receive_packet

#![warn(
  clippy::doc_link_with_quotes,
  clippy::missing_errors_doc,
  clippy::missing_panics_doc,
  clippy::missing_safety_doc
)]
// What the code imported from rav1e does not keep to.
#![allow(
  clippy::collapsible_if,
  clippy::comparison_chain,
  clippy::drop_non_drop,
  clippy::empty_line_after_outer_attr,
  clippy::enum_variant_names,
  clippy::field_reassign_with_default,
  clippy::items_after_test_module,
  clippy::legacy_numeric_constants,
  clippy::manual_is_multiple_of,
  clippy::manual_range_contains,
  clippy::manual_repeat_n,
  clippy::needless_borrow,
  clippy::needless_range_loop,
  clippy::precedence,
  clippy::too_many_arguments,
  clippy::unnecessary_cast,
  clippy::unnecessary_lazy_evaluations,
  clippy::upper_case_acronyms,
  clippy::useless_vec
)]
#![allow(missing_abi)]
#![allow(unused_unsafe)]
#![allow(unsafe_op_in_unsafe_fn)]

pub use crate::av1::enc::api::color;
pub use crate::av1::enc::api::{
  Config, Context, EncoderConfig, EncoderStatus, InvalidConfig, Packet,
};
use crate::av1::enc::encoder::*;
pub use crate::av1::enc::frame::Frame;
pub use crate::av1::enc::util::{CastFromPrimitive, Pixel, PixelType};

#[macro_use]
mod transform;
#[macro_use]
mod cpu_features;

mod activity;
pub(crate) mod asm;
mod chroma_rank;
mod direct;
mod dist;
mod ec;
mod partition;
mod partition_models;
mod partition_prune;
mod predict;
mod quantize;
mod quick;
mod rdo;
mod rdo_tables;
#[macro_use]
mod util;
mod cdef;
mod cfl_search;
#[doc(hidden)]
pub mod context;
mod deblock;
mod delta_q;
mod encoder;
mod entropymode;
mod hog_prune;
mod level_prune;
mod levels;
mod lrf;
mod lrf_search;
mod mode_search;
mod model_prune;
mod palette;
mod rate;
mod recon_intra;
mod scan_order;
mod segmentation;
mod svt;
#[doc(hidden)]
pub mod tiling;
mod token_cdfs;
mod tx_prune;
mod tx_type_prune;

mod api;
mod frame;
mod header;
mod kept;
mod key_frame_lambda;

#[cfg(test)]
pub(crate) use lrf::RestorationType;
#[cfg(test)]
pub(crate) use lrf_search::{FORCED_RESTORATION, PLANES_BY_STATS};

#[cfg(test)]
pub(crate) use cfl_search::MOVED_FACTORS;
#[cfg(test)]
pub(crate) use chroma_rank::CHROMA_BY_RANK;
#[cfg(test)]
pub(crate) use encoder::{
  BLOCKS_GIVEN_UP, EXTENDED_PARTITIONS, FILTERED_BLOCKS, MIXED_TRANSFORMS,
  NAMED_CDEF_STRENGTHS, RESTORED_UNITS,
};
#[cfg(test)]
pub(crate) use hog_prune::MODES_RULED_OUT;
#[cfg(test)]
pub(crate) use level_prune::PLAIN_LEVELS;
#[cfg(test)]
pub(crate) use mode_search::{CHROMA_OF_ITS_OWN, WIDE_CHOICES};
#[cfg(test)]
pub(crate) use model_prune::PREDICTIONS_RULED_OUT;
#[cfg(test)]
pub(crate) use partition_prune::PARTITIONS_RULED_OUT;
#[cfg(test)]
pub(crate) use rdo::ANGLE_TRANSFORMS;
#[cfg(test)]
pub(crate) use tx_type_prune::TRANSFORMS_RULED_OUT;

/// Commonly used types and traits.
pub mod prelude {
  pub use crate::av1::enc::activity::Texture;
  pub use crate::av1::enc::api::*;
  pub use crate::av1::enc::encoder::{Sequence, Tune};
  pub use crate::av1::enc::frame::{
    Frame, FrameParameters, InterleavedFrame, Plane, PlaneConfig,
  };
  pub use crate::av1::enc::partition::BlockSize;
  pub use crate::av1::enc::predict::PredictionMode;
  pub use crate::av1::enc::transform::TxType;
  pub use crate::av1::enc::util::{CastFromPrimitive, Pixel, PixelType};
}

/// Basic data structures
pub mod data {
  pub use crate::av1::enc::api::{
    ChromaticityPoint, EncoderStatus, Packet, Rational,
  };
  pub use crate::av1::enc::frame::{Frame, FrameParameters};
  pub use crate::av1::enc::util::{CastFromPrimitive, Pixel, PixelType};
}

/// Encoder configuration and settings
pub mod config {
  pub use crate::av1::enc::activity::Texture;
  pub use crate::av1::enc::api::config::{
    GrainTableSegment, NoiseGenArgs, TransferFunction, NUM_UV_COEFFS,
    NUM_UV_POINTS, NUM_Y_COEFFS, NUM_Y_POINTS,
  };
  pub use crate::av1::enc::api::{
    Config, DirectSettings, EncoderConfig, InvalidConfig,
    PredictionModesSetting, QuantizerFit, ScreeningSettings, SpeedSettings,
  };
  pub use crate::av1::enc::cpu_features::CpuFeatureLevel;
}
