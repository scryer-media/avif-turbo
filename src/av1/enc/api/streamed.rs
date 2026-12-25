// Copyright (c) 2026, The avif-turbo contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.
#![deny(missing_docs)]

use crate::av1::enc::activity::fill_activity_scales;
use crate::av1::enc::api::internal::choose_quantizers;
use crate::av1::enc::api::Context;
use crate::av1::enc::color::ChromaSampling;
use crate::av1::enc::encoder::{FrameInvariants, TileCoder, Tune};
use crate::av1::enc::frame::*;
use crate::av1::enc::util::Pixel;

use rayon::{ScopeFifo, ThreadPool};

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::{Arc, Condvar, Mutex};

/// Encodes a picture that is never held as a whole, but can be read twice.
///
/// The quantizer depends on all of the luma plane. So the picture is given to
/// [`survey`] once, and then by [`encode`] a row of tiles at a time. The bytes
/// are those a [`Context`] with the same configuration writes.
///
/// [`survey`]: #method.survey
/// [`encode`]: #method.encode
pub struct StreamedEncoder<T: Pixel> {
  fi: FrameInvariants<T>,
}

impl<T: Pixel> StreamedEncoder<T> {
  /// `None` when the configuration needs the whole picture: for the finished
  /// reconstruction or for the CDEF search.
  pub fn new(context: &Context<T>) -> Option<Self> {
    let inner = &context.inner;
    let fi = FrameInvariants::new(inner.config.clone(), inner.seq.clone());
    TileCoder::applies(&fi).then_some(Self { fi })
  }

  /// The rows of luma of each row of tiles, which start superblocks.
  pub fn tile_rows(
    &self,
  ) -> impl ExactSizeIterator<Item = Range<usize>> + use<T> {
    let ti = self.fi.sequence.tiling;
    let (step, height) =
      (ti.tile_height_sb << ti.sb_size_log2, self.fi.height);
    (0..ti.rows).map(move |row| row * step..height.min((row + 1) * step))
  }

  /// A frame for some rows of the picture.
  pub fn new_frame(&self, rows: usize) -> Frame<T> {
    Frame::new(self.fi.width, rows, self.fi.sequence.chroma_sampling)
  }

  /// Looks at the luma of `rows`, which start `luma`. Every row has to be
  /// looked at once before [`encode`](#method.encode).
  ///
  /// # Panics
  ///
  /// If the first row is not a multiple of 8, or the last one is neither that
  /// nor the last of the picture.
  pub fn survey(&mut self, rows: Range<usize>, luma: &mut Frame<T>) {
    let height = self.fi.height;
    assert!(rows.start % 8 == 0 && rows.start < rows.end);
    assert!(rows.end == height || (rows.end < height && rows.end % 8 == 0));
    if self.fi.config.tune != Tune::Psychovisual {
      return;
    }
    luma.planes[0].pad(self.fi.width, rows.len());
    let data = &mut self.fi.coded_frame_data;
    let width = data.w_in_imp_b;
    fill_activity_scales(
      &luma.as_tile().planes[0],
      self.fi.sequence.bit_depth,
      &mut data.activity_scales
        [rows.start / 8 * width..rows.end.div_ceil(8) * width],
      self.fi.config.fit_quantizer.map(|_| &mut data.texture),
    );
  }

  /// Encodes pictures of one size with the same tiles, such as a colour
  /// picture and its alpha, and returns the data of each.
  ///
  /// `fill` gets rows of luma that make a row of tiles, from the top down, and
  /// a frame for those rows of each picture. It is called on this thread. The
  /// tiles are coded on `pool`, or without one on the current Rayon pool, and
  /// no more rows of them are held than keep its threads busy. When the first
  /// picture is configured to be [`serial`], all tiles are coded on this
  /// thread, and one row of them is held.
  ///
  /// # Errors
  ///
  /// The first of `fill`.
  ///
  /// # Panics
  ///
  /// If the tiles of the pictures differ.
  ///
  /// [`serial`]: struct.EncoderConfig.html#structfield.serial
  pub fn encode<E>(
    encoders: Vec<Self>, pool: Option<&ThreadPool>,
    mut fill: impl FnMut(Range<usize>, &mut [&mut Frame<T>]) -> Result<(), E>,
  ) -> Result<Vec<Vec<u8>>, E> {
    let Some(first) = encoders.first() else { return Ok(Vec::new()) };
    let rows: Vec<_> = first.tile_rows().collect();
    assert!(encoders.iter().all(|e| e.tile_rows().eq(rows.iter().cloned())));
    let coders: Vec<_> = encoders
      .into_iter()
      .map(|mut encoder| {
        choose_quantizers(&mut encoder.fi);
        TileCoder::new(encoder.fi)
      })
      .collect();
    if coders[0].invariants().config.serial {
      Self::encode_serially(&coders, &rows, fill)?;
      return Ok(coders.into_iter().map(TileCoder::finish).collect());
    }
    let in_row: usize = coders.iter().map(|coder| coder.tiling().cols).sum();
    // With one more than the threads can work on, the next is ready for them.
    let threads = pool.map_or_else(
      rayon::current_num_threads,
      ThreadPool::current_num_threads,
    );
    let most =
      if threads == 1 { 1 } else { threads.div_ceil(in_row.max(1)) + 1 };

    let done = Done::default();
    let coded = scope_on(pool, |scope| {
      let mut held: VecDeque<Vec<Arc<Frame<T>>>> = VecDeque::new();
      for (row, luma_rows) in rows.iter().enumerate() {
        let mut frames = loop {
          let seen = done.count();
          let free =
            |frames: &mut Vec<_>| frames.iter_mut().all(is_only_reference);
          if let Some(at) = held.iter_mut().position(free) {
            break held.remove(at).unwrap();
          }
          if held.len() < most {
            // The first row of tiles is as high as any.
            break (coders.iter())
              .map(|coder| Arc::new(coder.new_frame(rows[0].len())))
              .collect();
          }
          // This thread may be the only one there is to code the tiles.
          if rayon::yield_now() != Some(rayon::Yield::Executed) {
            done.wait_past(seen);
          }
        };

        // No tile has them, or they would not have been free.
        let mut own: Vec<_> =
          frames.iter_mut().filter_map(Arc::get_mut).collect();
        fill(luma_rows.clone(), &mut own)?;
        for (frame, coder) in own.iter_mut().zip(&coders) {
          coder.pad(frame, luma_rows.len());
        }

        for (coder, frame) in coders.iter().zip(&frames) {
          let cols = coder.tiling().cols;
          for index in row * cols..(row + 1) * cols {
            let (done, start) = (&done, luma_rows.start);
            let frame = Arc::clone(frame);
            let height = coder.invariants().height;
            // First in, first out: a tile that is done before those to its
            // left waits for them.
            scope.spawn_fifo(move |_| {
              // Dropped after the picture, also when the coder panics.
              let _signal = Signal(done);
              coder.code(index, Picture::from_row(frame, start, height));
            });
          }
        }
        held.push_back(frames);
      }
      Ok(())
    });
    coded.map(|()| coders.into_iter().map(TileCoder::finish).collect())
  }

  /// Codes all tiles on this thread, a row of them at a time in one buffer.
  fn encode_serially<E>(
    coders: &[TileCoder<T>], rows: &[Range<usize>],
    mut fill: impl FnMut(Range<usize>, &mut [&mut Frame<T>]) -> Result<(), E>,
  ) -> Result<(), E> {
    // The first row of tiles is as high as any.
    let mut frames: Vec<_> = (coders.iter())
      .map(|coder| Arc::new(coder.new_frame(rows[0].len())))
      .collect();
    for (row, luma_rows) in rows.iter().enumerate() {
      // The tiles of the row above are done with them.
      let mut own: Vec<_> =
        frames.iter_mut().filter_map(Arc::get_mut).collect();
      fill(luma_rows.clone(), &mut own)?;
      for (frame, coder) in own.iter_mut().zip(coders) {
        coder.pad(frame, luma_rows.len());
      }
      for (coder, frame) in coders.iter().zip(&frames) {
        let cols = coder.tiling().cols;
        let height = coder.invariants().height;
        for index in row * cols..(row + 1) * cols {
          let frame = Arc::clone(frame);
          coder.code(index, Picture::from_row(frame, luma_rows.start, height));
        }
      }
    }
    Ok(())
  }
}

/// A scope whose tasks run on `pool`, or on the current one. `op` itself runs
/// on this thread.
fn scope_on<'scope, R>(
  pool: Option<&ThreadPool>, op: impl FnOnce(&ScopeFifo<'scope>) -> R,
) -> R {
  match pool {
    Some(pool) => pool.in_place_scope_fifo(op),
    None => rayon::in_place_scope_fifo(op),
  }
}

impl<T: Pixel> TileCoder<T> {
  fn new_frame(&self, rows: usize) -> Frame<T> {
    let fi = self.invariants();
    Frame::new(fi.width, rows, fi.sequence.chroma_sampling)
  }

  fn pad(&self, frame: &mut Frame<T>, rows: usize) {
    let fi = self.invariants();
    let gray = fi.sequence.chroma_sampling == ChromaSampling::Cs400;
    frame.pad(fi.width, rows, if gray { 1 } else { 3 });
  }
}

fn is_only_reference<T>(shared: &mut Arc<T>) -> bool {
  Arc::get_mut(shared).is_some()
}

/// How many tiles are done.
#[derive(Default)]
struct Done {
  tiles: Mutex<usize>,
  changed: Condvar,
}

impl Done {
  fn count(&self) -> usize {
    *self.tiles.lock().unwrap()
  }

  /// Waits until more than `seen` are done.
  fn wait_past(&self, seen: usize) {
    let tiles = self.tiles.lock().unwrap();
    drop(self.changed.wait_while(tiles, |tiles| *tiles == seen).unwrap());
  }
}

/// Counts a tile as done when it is dropped.
struct Signal<'a>(&'a Done);

impl Drop for Signal<'_> {
  fn drop(&mut self) {
    *self.0.tiles.lock().unwrap() += 1;
    self.0.changed.notify_one();
  }
}
