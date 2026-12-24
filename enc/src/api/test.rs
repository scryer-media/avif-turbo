// Copyright (c) 2018-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use crate::prelude::*;

use interpolate_name::interpolate_test;

const WIDTH: usize = 64;
const HEIGHT: usize = 80;

fn small_picture() -> EncoderConfig {
  EncoderConfig {
    width: WIDTH,
    height: HEIGHT,
    ..EncoderConfig::with_speed_preset(10)
  }
}

fn new_context<T: Pixel>(
  enc: EncoderConfig,
) -> Result<Context<T>, InvalidConfig> {
  Config::new().with_encoder_config(enc).with_threads(1).new_context()
}

fn flat_frame<T: Pixel>(ctx: &Context<T>, value: u16) -> Frame<T> {
  let mut frame = ctx.new_frame();
  for plane in frame.planes.iter_mut() {
    plane.data.fill(T::cast_from(value));
  }
  frame
}

#[test]
fn one_frame_gives_one_key_packet() {
  let mut ctx = new_context::<u8>(small_picture()).unwrap();
  ctx.send_frame(flat_frame(&ctx, 90)).unwrap();
  assert_eq!(ctx.receive_packet(), Err(EncoderStatus::NeedMoreData));
  ctx.flush();

  let packet = ctx.receive_packet().unwrap();
  assert_eq!(packet.input_frameno, 0);
  assert_eq!(packet.frame_type, FrameType::KEY);
  assert!(!packet.data.is_empty());
  assert_eq!(ctx.receive_packet(), Err(EncoderStatus::LimitReached));
}

#[test]
fn second_frame_is_refused() {
  let mut ctx = new_context::<u8>(small_picture()).unwrap();
  ctx.send_frame(flat_frame(&ctx, 90)).unwrap();
  let second = ctx.send_frame(flat_frame(&ctx, 20));
  assert_eq!(second, Err(EncoderStatus::EnoughData));
  ctx.flush();

  assert_eq!(ctx.receive_packet().unwrap().input_frameno, 0);
  assert_eq!(ctx.receive_packet(), Err(EncoderStatus::LimitReached));
}

#[test]
fn frame_after_flush_is_refused() {
  let mut ctx = new_context::<u8>(small_picture()).unwrap();
  ctx.flush();
  let late = ctx.send_frame(flat_frame(&ctx, 90));
  assert_eq!(late, Err(EncoderStatus::EnoughData));
  assert_eq!(ctx.receive_packet(), Err(EncoderStatus::LimitReached));
}

#[test]
fn opaque_data_comes_back_with_the_packet() {
  let mut ctx = new_context::<u8>(small_picture()).unwrap();
  let params =
    FrameParameters { opaque: Some(Opaque::new(7u32)), ..Default::default() };
  ctx.send_frame((ctx.new_frame(), params)).unwrap();
  ctx.flush();

  let opaque = ctx.receive_packet().unwrap().opaque.unwrap();
  assert_eq!(*opaque.downcast::<u32>().unwrap(), 7);
}

#[test]
fn t35_metadata_is_written() {
  let mut ctx = new_context::<u8>(small_picture()).unwrap();
  let params = FrameParameters {
    t35_metadata: Box::new([T35 {
      country_code: 0xFF,
      country_code_extension_byte: 0x00,
      data: Box::new(*b"AYAYA"),
    }]),
    ..Default::default()
  };
  ctx.send_frame((ctx.new_frame(), params)).unwrap();
  ctx.flush();

  let data = ctx.receive_packet().unwrap().data;
  assert!(data.windows(5).any(|bytes| bytes == b"AYAYA"));
}

#[test]
fn more_than_one_picture_is_rejected() {
  let enc = EncoderConfig { still_picture: false, ..small_picture() };
  let err = new_context::<u8>(enc).unwrap_err();
  assert_eq!(err, InvalidConfig::StillPictureRequired);
}

#[test]
fn target_bitrate_is_rejected() {
  let enc = EncoderConfig { bitrate: 1, ..small_picture() };
  let err = new_context::<u8>(enc).unwrap_err();
  assert_eq!(err, InvalidConfig::InvalidOptionWithStillPicture("bitrate"));
}

#[test]
fn timing_info_is_rejected() {
  let enc = EncoderConfig { enable_timing_info: true, ..small_picture() };
  let err = new_context::<u8>(enc).unwrap_err();
  let want =
    InvalidConfig::InvalidOptionWithStillPicture("enable_timing_info");
  assert_eq!(err, want);
}

#[test]
fn tile_cols_overflow() {
  let enc = EncoderConfig { tile_cols: usize::MAX, ..Default::default() };
  let err = new_context::<u8>(enc).unwrap_err();
  assert_eq!(err, InvalidConfig::InvalidTileCols(usize::MAX));
}

#[interpolate_test(zero, 0)]
#[interpolate_test(too_large, u32::MAX as usize)]
fn invalid_width(width: usize) {
  let enc = EncoderConfig { width, ..Default::default() };
  let err = new_context::<u8>(enc).unwrap_err();
  assert_eq!(err, InvalidConfig::InvalidWidth(width));
}

#[test]
fn time_base_den_divide_by_zero() {
  let enc =
    EncoderConfig { time_base: Rational::new(1, 0), ..Default::default() };
  let err = new_context::<u8>(enc).unwrap_err();
  let max = u32::MAX as u64;
  assert_eq!(err, InvalidConfig::InvalidFrameRateDen { actual: 0, max });
}
