// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Decisions tuned for how a picture looks, derived from SVT-AV1-HDR.
//!
//! Each file here says what it came from and is BSD-3-Clause-Clear. Code
//! written for this crate stays out of them, and theirs stays in them.

pub(crate) mod ac_bias;
pub(crate) mod cdef_search;
pub(crate) mod chroma_offsets;
pub(crate) mod lambda_weight;
pub(crate) mod loop_sharpness;
pub(crate) mod noise_norm;
pub(crate) mod partition_shapes;
pub(crate) mod sharp_levels;
pub(crate) mod transform_types;
pub(crate) mod variance_boost;
