// Copyright (c) 2018-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.
#![deny(missing_docs)]

use crate::av1::enc::activity::fill_activity_scales;
use crate::av1::enc::api::{
  EncoderConfig, EncoderStatus, Opaque, Packet, T35,
};
use crate::av1::enc::color::ChromaSampling;
use crate::av1::enc::encoder::*;
use crate::av1::enc::frame::*;
use crate::av1::enc::rate::QuantizerParameters;
use crate::av1::enc::svt::chroma_offsets::chroma_indices;
use crate::av1::enc::svt::variance_boost;
use crate::av1::enc::tiling::PlaneRegion;
use crate::av1::enc::util::Pixel;
use std::ops::Range;
use std::sync::Arc;

/// Looks at rows of luma that hold these 8x8 blocks of the frame, for what
/// its quantizers depend on.
pub(crate) fn measure_luma<T: Pixel>(
  fi: &mut FrameInvariants<T>, luma: &PlaneRegion<'_, T>, blocks: Range<usize>,
) {
  let bit_depth = fi.sequence.bit_depth;
  let data = &mut fi.coded_frame_data;
  if let Some(means) = data.block_means.get_mut(blocks.clone()) {
    variance_boost::measure(luma, bit_depth, means);
  }
  if fi.config.tune == Tune::Psychovisual {
    fill_activity_scales(
      luma,
      bit_depth,
      &mut data.activity_scales[blocks],
      fi.config.fit_quantizer.map(|_| &mut data.texture),
    );
  }
}

/// Sets the quantizers of a frame whose luma was measured.
pub(crate) fn choose_quantizers<T: Pixel>(fi: &mut FrameInvariants<T>) {
  let boosted = fi.config.speed_settings.variance_boost > 0;
  let log_isqrt_mean_scale = if boosted {
    // The superblocks are weighed by their quantizers alone.
    fi.coded_frame_data.activity_scales.fill(Default::default());
    0
  } else {
    fi.coded_frame_data.compute_distortion_scale()
  };
  let config = &fi.config;
  let mut quantizer = config.quantizer as u8;
  if let Some(fit) = config.fit_quantizer {
    quantizer = fit(quantizer, fi.coded_frame_data.texture.shares());
  }
  let mut qps = QuantizerParameters::new(
    quantizer,
    config.bit_depth,
    config.chroma_sampling,
    log_isqrt_mean_scale,
    config.shared_dc_quantizer,
  );
  if config.speed_settings.chroma_offsets
    && config.chroma_sampling != ChromaSampling::Cs400
  {
    let base = qps.ac_qi[0];
    let color = config.color_description;
    let planes = chroma_indices(base, config.chroma_sampling, color);
    qps.set_chroma(planes, config.bit_depth);
  }
  fi.set_quantizers(&qps);
  if boosted {
    fi.boost_superblocks(&mut qps);
  }
  fi.weigh_lambda();
}

/// The picture waiting to be encoded, with the parameters sent along with it.
struct PendingFrame<T: Pixel> {
  picture: Picture<T>,
  opaque: Option<Opaque>,
  t35_metadata: Box<[T35]>,
}

/// Encodes the one frame of a still picture.
pub(crate) struct ContextInner<T: Pixel> {
  /// Whether the input has ended.
  pub(crate) flushed: bool,
  pub(crate) config: Arc<EncoderConfig>,
  pub(crate) seq: Arc<Sequence>,
  pending: Option<PendingFrame<T>>,
}

impl<T: Pixel> ContextInner<T> {
  pub fn new(enc: &EncoderConfig) -> Self {
    ContextInner {
      flushed: false,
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
  ) -> Result<(), EncoderStatus> {
    let Some(mut frame) = frame else {
      self.flushed = true;
      return Ok(());
    };
    if self.flushed || self.pending.is_some() {
      return Err(EncoderStatus::EnoughData);
    }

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

    let FrameParameters { opaque, t35_metadata } = params.unwrap_or_default();
    self.pending =
      Some(PendingFrame { picture: frame.into(), opaque, t35_metadata });
    Ok(())
  }

  pub fn send_interleaved(
    &mut self, frame: InterleavedFrame<T>,
  ) -> Result<(), EncoderStatus> {
    if self.flushed || self.pending.is_some() {
      return Err(EncoderStatus::EnoughData);
    }
    let EncoderConfig { width, height, chroma_sampling, .. } = *self.config;
    assert_eq!(frame.size(), (width, height), "wrong picture size");
    assert_eq!(chroma_sampling, ChromaSampling::Cs444);
    self.pending = Some(PendingFrame {
      picture: frame.into(),
      opaque: None,
      t35_metadata: Box::default(),
    });
    Ok(())
  }

  pub fn receive_packet(&mut self) -> Result<Packet<T>, EncoderStatus> {
    if !self.flushed {
      return Err(EncoderStatus::NeedMoreData);
    }
    let PendingFrame { picture, opaque, t35_metadata } =
      self.pending.take().ok_or(EncoderStatus::LimitReached)?;

    let mut fi = FrameInvariants::new(self.config.clone(), self.seq.clone());
    let mut fs = FrameState::with_picture(&fi, picture);

    let blocks = 0..fi.coded_frame_data.activity_scales.len();
    measure_luma(&mut fi, &fs.input.as_tile().planes[0], blocks);
    choose_quantizers(&mut fi);

    let data = encode_frame(&fi, &mut fs, &t35_metadata);

    Ok(Packet {
      data,
      rec: self.config.reconstruction.then_some(fs.rec),
      qp: fi.base_q_idx,
      opaque,
    })
  }
}
