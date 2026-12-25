// Copyright (c) 2026, The avif-turbo contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use super::*;

use crate::av1::enc::context::{MAX_PLANES, SB_SIZE};
use std::sync::Arc;

/// Alignment of the sample rows, in samples.
const ROW_ALIGNMENT: usize = 64;

/// A 4:4:4 picture whose planes share one buffer: each row of the first plane
/// is followed by the same row of the second and of the third.
#[derive(Debug)]
pub struct InterleavedFrame<T: Pixel> {
  samples: Vec<T>,
  /// Where the first row starts.
  start: usize,
  cfg: PlaneConfig,
  width: usize,
  height: usize,
}

impl<T: Pixel> InterleavedFrame<T> {
  /// Turns the rows of a picture into planes in the memory they are in.
  ///
  /// `samples` holds `height` rows of `row_len` values. `convert` gets each
  /// of them, from the top, with the row of each plane to write, `width`
  /// samples long. The space to the right of the picture and below it is
  /// filled as [`Plane::pad`] fills it.
  ///
  /// # Errors
  ///
  /// Gives `samples` back, unchanged, when the planes do not fit in them.
  pub fn convert(
    mut samples: Vec<T>, width: usize, height: usize, row_len: usize,
    mut convert: impl FnMut(&[T], [&mut [T]; MAX_PLANES]),
  ) -> Result<Self, Vec<T>> {
    let Some((start, stride, len)) =
      Self::layout(&samples, width, height, row_len)
    else {
      return Err(samples);
    };
    let row_stride = MAX_PLANES * stride;
    let rows = height.align_power_of_two(SB_SIZE_LOG2);

    // A row is written over sources that have all been read: it ends at or
    // before the end of its own source, which `layout` has checked.
    let mut line = vec![T::cast_from(0u8); row_stride];
    for y in 0..rows {
      if y < height {
        let source = &samples[y * row_len..][..row_len];
        let (a, rest) = line.split_at_mut(stride);
        let (b, c) = rest.split_at_mut(stride);
        let [mut a, mut b, mut c] =
          [a, b, c].map(|plane| plane.split_at_mut(width));
        convert(source, [&mut *a.0, &mut *b.0, &mut *c.0]);
        for (picture, margin) in [&mut a, &mut b, &mut c] {
          margin.fill(picture[width - 1]);
        }
      }
      samples[start + y * row_stride..][..row_stride].copy_from_slice(&line);
    }

    // The planes take less than the source did. An allocator that moves the
    // samples to give the rest back may break their alignment.
    samples.truncate(len);
    #[cfg(any(
      target_vendor = "apple",
      target_os = "linux",
      target_os = "android"
    ))]
    release_spare(&mut samples);
    samples.shrink_to_fit();
    let aligned = Self::alignment_offset(&samples).unwrap_or(start);
    samples.copy_within(start..start + rows * row_stride, aligned);

    let cfg = PlaneConfig {
      stride: row_stride,
      // The rows after the last start in the spare one.
      alloc_height: rows,
      width: width.align_power_of_two(3),
      height: height.align_power_of_two(3),
      xdec: 0,
      ydec: 0,
      xpad: stride - width.align_power_of_two(3),
      ypad: rows - height.align_power_of_two(3),
      xorigin: 0,
      yorigin: 0,
    };
    Ok(Self { samples, start: aligned, cfg, width, height })
  }

  /// The first sample, the stride of one plane and the length of the buffer.
  fn layout(
    samples: &[T], width: usize, height: usize, row_len: usize,
  ) -> Option<(usize, usize, usize)> {
    if width == 0 || height == 0 || width > row_len {
      return None;
    }
    if row_len.checked_mul(height)? > samples.len() {
      return None;
    }
    let start = Self::alignment_offset(samples)?;
    let stride = width.checked_next_multiple_of(SB_SIZE)?;
    let rows = height.checked_next_multiple_of(SB_SIZE)?;
    let row_stride = stride.checked_mul(MAX_PLANES)?;
    if start.checked_add(row_stride)? > row_len {
      return None;
    }
    // Room for the start to move, and a spare row, so a vector load that
    // starts inside the last row and runs past its end stays in the buffer.
    let len = row_stride
      .checked_mul(rows)?
      .checked_add(stride)?
      .checked_add(ROW_ALIGNMENT)?;
    (len <= samples.len()).then_some((start, stride, len))
  }

  fn alignment_offset(samples: &[T]) -> Option<usize> {
    let bytes = ROW_ALIGNMENT * size_of::<T>();
    let offset = samples.as_ptr().align_offset(bytes);
    (offset < ROW_ALIGNMENT).then_some(offset)
  }

  /// Width and height of the picture.
  pub fn size(&self) -> (usize, usize) {
    (self.width, self.height)
  }

  fn plane(&self, pli: usize) -> &[T] {
    let stride = self.cfg.stride / MAX_PLANES;
    &self.samples[self.start + pli * stride..]
  }
}

/// Tells the system that what is in the memory past the end of `samples` is no
/// longer needed, where there is a way to say so of memory that stays with the
/// allocator.
///
/// To shrink the vector is not enough. The allocator of macOS leaves the
/// buffer where it is and keeps the pages of its tail. That of glibc unmaps the
/// tail of a buffer that has a mapping of its own, but a program that has freed
/// a large buffer before gets the next ones from the heap, where the tail stays
/// as free memory whose pages are still in use.
#[cfg(any(
  target_vendor = "apple",
  target_os = "linux",
  target_os = "android"
))]
fn release_spare<T: Pixel>(samples: &mut Vec<T>) {
  #[cfg(target_vendor = "apple")]
  const UNUSED: libc::c_int = libc::MADV_FREE_REUSABLE;
  #[cfg(not(target_vendor = "apple"))]
  const UNUSED: libc::c_int = libc::MADV_DONTNEED;

  // SAFETY: `sysconf` only reads a constant of the system.
  let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
  if !page.is_power_of_two() {
    return;
  }
  let spare = samples.spare_capacity_mut();
  let bytes = size_of_val(spare);
  let ptr = spare.as_mut_ptr().cast::<u8>();
  let skipped = (ptr as usize).wrapping_neg() & (page - 1);
  let len = bytes.saturating_sub(skipped) & !(page - 1);
  if len != 0 {
    // SAFETY: these are whole pages, and all of them are inside the spare
    // capacity of the vector. So they are part of one live allocation, which
    // the vector alone refers to: whatever the allocator is, it has nothing of
    // its own in there, neither its records nor other blocks. The call may
    // change what is in the pages (they read as zeros afterwards on Linux),
    // and nothing relies on that: it is uninitialized memory. The pages stay
    // mapped and writable, and the allocation stays as large as it was, so it
    // is shrunk and freed like any other. If the call fails they are as they
    // were, which makes no difference to the samples.
    unsafe {
      libc::madvise(ptr.add(skipped).cast(), len, UNUSED);
    }
  }
}

/// The picture to encode, whichever way its samples are stored.
#[derive(Debug)]
pub struct Picture<T: Pixel> {
  pub planes: [PicturePlane; MAX_PLANES],
  samples: Samples<T>,
  /// The row of luma the samples start with.
  first_row: usize,
}

/// The layout of one plane.
#[derive(Debug, Clone)]
pub struct PicturePlane {
  pub cfg: PlaneConfig,
}

#[derive(Debug)]
enum Samples<T: Pixel> {
  Planes(Arc<Frame<T>>),
  Interleaved(InterleavedFrame<T>),
}

impl<T: Pixel> Picture<T> {
  /// Rows of a picture of `height` rows from `first_row` on, which starts a
  /// superblock. No others can be read.
  pub fn from_row(
    frame: Arc<Frame<T>>, first_row: usize, height: usize,
  ) -> Self {
    let mut picture = Self { first_row, ..frame.into() };
    // The layout is that of the whole picture, by which blocks at its end are
    // told. A region is checked against the samples there are.
    let height = height.align_power_of_two(3);
    for PicturePlane { cfg } in &mut picture.planes {
      if cfg.height != 0 {
        cfg.height = height >> cfg.ydec;
        cfg.alloc_height =
          cfg.height.align_power_of_two(SB_SIZE_LOG2 - cfg.ydec) + 1;
        cfg.ypad = cfg.alloc_height - cfg.height;
      }
    }
    picture
  }

  /// A picture without samples.
  pub fn empty() -> Self {
    Arc::new(Frame::new(0, 0, ChromaSampling::Cs444)).into()
  }

  /// The samples of a rectangle.
  pub fn tile(&self, luma_rect: TileRect) -> Tile<'_, T> {
    let luma_rect = TileRect { y: luma_rect.y - self.first_row, ..luma_rect };
    let region = |pli: usize| {
      let cfg = &self.planes[pli].cfg;
      let rect = luma_rect.decimated(cfg.xdec, cfg.ydec).into();
      let samples = match &self.samples {
        Samples::Planes(frame) => &frame.planes[pli].data[..],
        Samples::Interleaved(frame) => frame.plane(pli),
      };
      PlaneRegion::from_slice(samples, cfg, rect)
    };
    Tile { planes: [region(0), region(1), region(2)] }
  }

  /// The samples of the whole picture.
  pub fn as_tile(&self) -> Tile<'_, T> {
    let PlaneConfig { width, height, .. } = self.planes[0].cfg;
    self.tile(TileRect { x: 0, y: 0, width, height })
  }
}

impl<T: Pixel> From<Arc<Frame<T>>> for Picture<T> {
  fn from(frame: Arc<Frame<T>>) -> Self {
    let planes =
      frame.planes.each_ref().map(|p| PicturePlane { cfg: p.cfg.clone() });
    Self { planes, samples: Samples::Planes(frame), first_row: 0 }
  }
}

impl<T: Pixel> From<InterleavedFrame<T>> for Picture<T> {
  fn from(frame: InterleavedFrame<T>) -> Self {
    let planes =
      std::array::from_fn(|_| PicturePlane { cfg: frame.cfg.clone() });
    Self { planes, samples: Samples::Interleaved(frame), first_row: 0 }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn source(width: usize, height: usize) -> Vec<u8> {
    (0..width * height * 4).map(|i| (i * 31 + i / 97) as u8).collect()
  }

  fn split(source: &[u8], planes: [&mut [u8]; 3]) {
    for (i, plane) in planes.into_iter().enumerate() {
      for (out, px) in plane.iter_mut().zip(source.chunks_exact(4)) {
        *out = px[i];
      }
    }
  }

  #[cfg(any(
    target_vendor = "apple",
    target_os = "linux",
    target_os = "android"
  ))]
  #[test]
  fn releasing_what_is_spare_leaves_the_samples() {
    // Lengths on both sides of a page, down to no whole page to release
    for (len, capacity) in
      [(0, 0), (0, 100_000), (1, 100), (16_384, 200_000), (70_001, 300_000)]
    {
      let mut samples = Vec::<u16>::with_capacity(capacity);
      samples.resize(capacity, 0xabcd);
      samples.truncate(len);
      release_spare(&mut samples);
      assert!(samples.capacity() >= capacity);
      assert_eq!(samples, vec![0xabcd; len]);
      samples.resize(capacity, 7);
      assert!(samples[len..].iter().all(|&sample| sample == 7));
      samples.truncate(len);
      samples.shrink_to_fit();
      assert_eq!(samples, vec![0xabcd; len]);
    }
  }

  #[test]
  fn interleaved_planes_are_those_of_a_padded_frame() {
    for (width, height) in [(300, 260), (256, 257), (449, 300), (1000, 220)] {
      let rgba = source(width, height);
      let mut frame: Frame<u8> =
        FrameAlloc::new(width, height, ChromaSampling::Cs444);
      let [a, b, c] = &mut frame.planes;
      let rows = a.rows_iter_mut().zip(b.rows_iter_mut());
      let rows = rows.zip(c.rows_iter_mut()).zip(rgba.chunks_exact(width * 4));
      for (((a, b), c), row) in rows {
        split(row, [&mut a[..width], &mut b[..width], &mut c[..width]]);
      }
      frame.pad(width, height, 3);

      let packed =
        InterleavedFrame::convert(rgba, width, height, width * 4, split)
          .unwrap();
      assert_eq!(packed.size(), (width, height));
      assert_eq!(packed.plane(0).as_ptr() as usize % ROW_ALIGNMENT, 0);
      let (frame, packed) =
        (Picture::from(Arc::new(frame)), Picture::from(packed));
      let rect = TileRect {
        x: 0,
        y: 0,
        width: width.next_multiple_of(SB_SIZE),
        height: height.next_multiple_of(SB_SIZE),
      };
      let (frame, packed) = (frame.tile(rect), packed.tile(rect));
      for (frame, packed) in frame.planes.iter().zip(&packed.planes) {
        assert!(frame.rows_iter().eq(packed.rows_iter()));
      }
    }
  }

  #[test]
  fn planes_that_do_not_fit_leave_the_source_alone() {
    for (width, height) in [(1, 1), (65, 900), (130, 400), (1000, 8)] {
      let rgba = source(width, height);
      let back = InterleavedFrame::convert(
        rgba.clone(),
        width,
        height,
        width * 4,
        |_, _| panic!("nothing to convert"),
      );
      assert_eq!(back.unwrap_err(), rgba);
    }
  }
}
