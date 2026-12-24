// Copyright (c) 2018-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.
#![deny(missing_docs)]

use crate::activity::ActivityMask;
use crate::api::{
  EncoderConfig, EncoderStatus, FrameType, Opaque, Packet, T35,
};
use crate::color::ChromaSampling;
use crate::encoder::*;
use crate::frame::*;
use crate::rate::QuantizerParameters;
use crate::util::Pixel;
use std::sync::Arc;

/// The picture waiting to be encoded, with the parameters sent along with it.
struct PendingFrame<T: Pixel> {
  frame: Arc<Frame<T>>,
  opaque: Option<Opaque>,
  t35_metadata: Box<[T35]>,
}

/// Encodes the one frame of a still picture.
pub(crate) struct ContextInner<T: Pixel> {
  /// Number of frames received, at most one.
  pub(crate) frame_count: u64,
  /// Number of frames to encode, known once the encoder is flushed.
  pub(crate) limit: Option<u64>,
  pub(crate) config: Arc<EncoderConfig>,
  seq: Arc<Sequence>,
  pending: Option<PendingFrame<T>>,
}

impl<T: Pixel> ContextInner<T> {
  pub fn new(enc: &EncoderConfig) -> Self {
    ContextInner {
      frame_count: 0,
      limit: None,
      config: Arc::new(enc.clone()),
      seq: Arc::new(Sequence::new(enc)),
      pending: None,
    }
  }

  fn planes(&self) -> usize {
    if self.config.chroma_sampling == ChromaSampling::Cs400 {
      1
    } else {
      3
    }
  }

  pub fn send_frame(
    &mut self, frame: Option<Arc<Frame<T>>>, params: Option<FrameParameters>,
  ) {
    let Some(mut frame) = frame else { return };

    let EncoderConfig { width, height, .. } = *self.config;
    let planes = self.planes();
    // Try to add padding
    if let Some(frame) = Arc::get_mut(&mut frame) {
      frame.pad(width, height, planes);
    }
    // Enforce that padding is added
    for (p, plane) in frame.planes[..planes].iter().enumerate() {
      assert!(
        plane.probe_padding(width, height),
        "Plane {p} was not padded before passing Frame to send_frame()."
      );
    }

    let FrameParameters { opaque, t35_metadata, .. } =
      params.unwrap_or_default();
    self.frame_count += 1;
    self.pending = Some(PendingFrame { frame, opaque, t35_metadata });
  }

  pub fn receive_packet(&mut self) -> Result<Packet<T>, EncoderStatus> {
    if self.limit.is_none() {
      return Err(EncoderStatus::NeedMoreData);
    }
    let PendingFrame { frame, opaque, t35_metadata } =
      self.pending.take().ok_or(EncoderStatus::LimitReached)?;

    let mut fi = FrameInvariants::new_key_frame(
      self.config.clone(),
      self.seq.clone(),
      t35_metadata,
    );
    let mut fs = FrameState::new_with_frame(&fi, frame);

    let coded_data = &mut fi.coded_frame_data;
    let log_isqrt_mean_scale = if self.config.tune == Tune::Psychovisual {
      coded_data.activity_mask = ActivityMask::from_plane(&fs.input.planes[0]);
      coded_data
        .activity_mask
        .fill_scales(self.seq.bit_depth, &mut coded_data.activity_scales);
      coded_data.compute_activity_scores()
    } else {
      coded_data.compute_uniform_scores()
    };

    let qps = QuantizerParameters::new(
      self.config.quantizer as u8,
      self.config.bit_depth,
      self.config.chroma_sampling,
      log_isqrt_mean_scale,
    );
    fi.set_quantizers(&qps);

    let mut data = TEMPORAL_DELIMITER.to_vec();
    data.extend(encode_frame(&mut fi, &mut fs));

    let FrameState { mut rec, input, enc_stats, .. } = fs;
    Arc::make_mut(&mut rec).pad(fi.width, fi.height, self.planes());

    Ok(Packet {
      data,
      rec: Some(rec),
      source: Some(input),
      input_frameno: 0,
      frame_type: FrameType::KEY,
      qp: fi.base_q_idx,
      enc_stats,
      opaque,
    })
  }
}
