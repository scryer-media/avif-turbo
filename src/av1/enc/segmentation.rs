// Copyright (c) 2018-2023, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use crate::av1::enc::context::*;
use crate::av1::enc::partition::BlockSize;
use crate::av1::enc::rdo::spatiotemporal_scale;
use crate::av1::enc::rdo::DistortionScale;
use crate::av1::enc::tiling::TileStateMut;
use crate::av1::enc::util::Pixel;
use crate::av1::enc::FrameInvariants;
use crate::av1::enc::FrameState;

pub const MAX_SEGMENTS: usize = 8;

pub fn segmentation_optimize<T: Pixel>(
  fi: &FrameInvariants<T>, fs: &mut FrameState<T>,
) {
  assert!(fi.enable_segmentation);
  fs.segmentation.enabled = true;

  // Avoid going into lossless mode by never bringing qidx below 1.
  let offset_lower_limit = 1 - fi.base_q_idx as i16;

  segmentation_optimize_inner(fi, fs, offset_lower_limit);
}

fn segmentation_optimize_inner<T: Pixel>(
  fi: &FrameInvariants<T>, fs: &mut FrameState<T>, offset_lower_limit: i16,
) {
  use crate::av1::enc::quantize::{ac_q, select_ac_qi};
  use crate::av1::enc::util::kmeans;
  use arrayvec::ArrayVec;

  // Minimize the total distance from a small set of values to all scales.
  // Find k-means of log(spatiotemporal scale), k in 3..=8
  let c: ([_; 8], [_; 7], [_; 6], [_; 5], [_; 4], [_; 3]) = {
    let mut log2_scale_q11: Vec<_> =
      fi.coded_frame_data.block_scales().map(|s| s.blog16()).collect();
    log2_scale_q11.sort_unstable();
    let l = &log2_scale_q11;
    (kmeans(l), kmeans(l), kmeans(l), kmeans(l), kmeans(l), kmeans(l))
  };

  // Find variance in spacing between successive log(scale)
  let var = |c: &[i16]| {
    let delta = ArrayVec::<_, MAX_SEGMENTS>::from_iter(
      c.iter().skip(1).zip(c).map(|(&a, &b)| b as i64 - a as i64),
    );
    let mean = delta.iter().sum::<i64>() / delta.len() as i64;
    delta.iter().map(|&d| (d - mean).pow(2)).sum::<i64>() as u64
  };
  let variance =
    [var(&c.0), var(&c.1), var(&c.2), var(&c.3), var(&c.4), var(&c.5)];

  // Choose the k value with minimal variance in spacing
  let min_variance = *variance.iter().min().unwrap();
  let position = variance.iter().rposition(|&v| v == min_variance).unwrap();

  // For the selected centroids, derive a target quantizer:
  //   scale Q'^2 = Q^2
  // Lambda is proportional to Q^2, so scaling the distortion by `scale` is
  // the same as lowering the quantizer by its square root.
  let compute_delta = |centroids: &[i16]| {
    use crate::av1::enc::util::{bexp64, blog64};
    let log2_base_ac_q_q57 =
      blog64(ac_q(fi.base_q_idx, 0, fi.config.bit_depth).get().into());
    centroids
      .iter()
      .rev()
      // Rewrite in log form and exponentiate:
      //   scale Q'^2 = Q^2
      //           Q' = Q / sqrt(scale)
      //      log(Q') = log(Q) - 0.5 log(scale)
      .map(|&log2_scale_q11| {
        bexp64(log2_base_ac_q_q57 - ((log2_scale_q11 as i64) << (57 - 11 - 1)))
      })
      // Find the index of the nearest quantizer to the target,
      // and take the delta from the base quantizer index.
      .map(|q| {
        // Avoid going into lossless mode by never bringing qidx below 1.
        select_ac_qi(q, fi.config.bit_depth).max(1) as i16
          - fi.base_q_idx as i16
      })
      .collect::<ArrayVec<_, MAX_SEGMENTS>>()
  };

  // Compute segment deltas for best value of k
  let seg_delta = match position {
    0 => compute_delta(&c.0),
    1 => compute_delta(&c.1),
    2 => compute_delta(&c.2),
    3 => compute_delta(&c.3),
    4 => compute_delta(&c.4),
    _ => compute_delta(&c.5),
  };

  // Update the segmentation data
  fs.segmentation.max_segment = seg_delta.len() as u8 - 1;
  for (&delta, segment) in
    seg_delta.iter().zip(&mut fs.segmentation.qidx_delta)
  {
    *segment = delta.max(offset_lower_limit);
  }

  fs.segmentation.update_threshold(fi.base_q_idx, fi.config.bit_depth);
}

pub fn select_segment<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, tile_bo: TileBlockOffset,
  bsize: BlockSize, skip: bool,
) -> std::ops::RangeInclusive<u8> {
  // If skip is true or segmentation is turned off, sidx is not coded.
  if skip || !fi.enable_segmentation {
    return 0..=0;
  }

  use crate::av1::enc::api::SegmentationLevel;
  if fi.config.speed_settings.segmentation == SegmentationLevel::Full {
    return 0..=ts.segmentation.max_segment;
  }

  let frame_bo = ts.to_frame_block_offset(tile_bo);
  let scale = spatiotemporal_scale(fi, frame_bo, bsize);

  let sidx = segment_idx_from_distortion(&ts.segmentation.threshold, scale);

  if fi.config.speed_settings.segmentation == SegmentationLevel::Complex {
    return sidx..=ts.segmentation.max_segment.min(sidx.saturating_add(1));
  }

  sidx..=sidx
}

/// The segment of a block that is coded in one: the one its activity asks
/// for, or the one that its neighbours predict, which takes the fewest bits,
/// where the settings count that as near enough.
pub(crate) fn pick_segment<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, cw: &ContextWriter,
  tile_bo: TileBlockOffset, bsize: BlockSize,
) -> u8 {
  let sidx = *select_segment(fi, ts, tile_bo, bsize, false).start();
  let slack = f64::from(fi.config.speed_settings.segment_slack);
  if slack <= 1. || !fi.enable_segmentation {
    return sidx;
  }
  let predicted = cw.get_segment_pred(tile_bo, ts.segmentation.max_segment).0;
  if predicted == sidx {
    return sidx;
  }
  let scale =
    spatiotemporal_scale(fi, ts.to_frame_block_offset(tile_bo), bsize);
  if near_segment(&ts.segmentation.threshold, scale, predicted, slack) {
    predicted
  } else {
    sidx
  }
}

/// Whether a scale that is up to `slack` times as large or as small would be
/// in the segment.
fn near_segment(
  threshold: &[DistortionScale; MAX_SEGMENTS - 1], s: DistortionScale,
  segment: u8, slack: f64,
) -> bool {
  let of = |s: f64| threshold.partition_point(|&t| s < f64::from(t.0)) as u8;
  let s = f64::from(s.0);
  (of(s * slack)..=of(s / slack)).contains(&segment)
}

fn segment_idx_from_distortion(
  threshold: &[DistortionScale; MAX_SEGMENTS - 1], s: DistortionScale,
) -> u8 {
  threshold.partition_point(|&t| s.0 < t.0) as u8
}

#[cfg(test)]
mod test {
  use super::*;

  #[test]
  fn slack_reaches_the_next_segment_only_near_its_bound() {
    let mut threshold = [DistortionScale(0); MAX_SEGMENTS - 1];
    threshold[0] = DistortionScale(2000);
    threshold[1] = DistortionScale(1000);
    let near =
      |s, segment| near_segment(&threshold, DistortionScale(s), segment, 1.1);
    for (s, segments) in
      [(2500, [0].as_slice()), (2100, &[0, 1]), (1900, &[0, 1]), (1500, &[1])]
    {
      let found: Vec<_> = (0..3).filter(|&i| near(s, i)).collect();
      assert_eq!(found, segments, "{s}");
      let own = segment_idx_from_distortion(&threshold, DistortionScale(s));
      assert!(near(s, own));
    }
  }
}
