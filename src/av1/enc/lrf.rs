// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! The loop restoration filters, how a frame is divided for them, and how
//! their choice is written.
//!
//! The tables, the arithmetic of both filters and the syntax are those of
//! rav1e at `d37e52a0`: `src/lrf.rs`, `src/ec.rs` and
//! `src/context/frame_header.rs`. What is different here:
//!
//! - A stripe is filtered in cells of up to 64x64, each from a copy of its
//!   samples and of the three around it, so that the search and the
//!   reconstruction run the same code. The box sums are added up from that
//!   copy and not taken from an integral image.
//! - The rows past the last stripe repeat the last row after CDEF, also
//!   where the picture ends with the stripe.
//! - The probabilities and references of a tile are apart from those of its
//!   blocks, so that the units can be written into a tile that is recorded.

use std::ops::Range;

use crate::av1::enc::color::ChromaSampling::Cs400;
use crate::av1::enc::context::{SuperBlockOffset, SB_SIZE};
use crate::av1::enc::ec::Writer;
use crate::av1::enc::encoder::FrameInvariants;
use crate::av1::enc::frame::*;
use crate::av1::enc::util::{CastFromPrimitive, Pixel};

/// The sides a restoration unit may have.
pub(crate) const UNIT_SIZES: [usize; 3] = [256, 128, 64];

pub(crate) const WIENER_TAPS_MIN: [i8; 3] = [-5, -23, -17];
pub(crate) const WIENER_TAPS_MID: [i8; 3] = [3, -7, 15];
pub(crate) const WIENER_TAPS_MAX: [i8; 3] = [10, 8, 46];
const WIENER_BITS: usize = 7;

pub(crate) const SGRPROJ_XQD_MIN: [i8; 2] = [-96, -32];
const SGRPROJ_XQD_MID: [i8; 2] = [-32, 31];
pub(crate) const SGRPROJ_XQD_MAX: [i8; 2] = [31, 95];
const SGRPROJ_PRJ_SUBEXP_K: u8 = 4;
pub(crate) const SGRPROJ_PRJ_BITS: u8 = 7;
const SGRPROJ_PARAMS_BITS: u8 = 4;
const SGRPROJ_MTABLE_BITS: u8 = 20;
const SGRPROJ_SGR_BITS: u8 = 8;
const SGRPROJ_RECIP_BITS: u8 = 12;
pub(crate) const SGRPROJ_RST_BITS: u8 = 4;
/// The strengths of the filters with boxes of 5 and of 3, zero where the set
/// has no such filter.
pub(crate) const SGRPROJ_PARAMS_S: [[u32; 2]; 1 << SGRPROJ_PARAMS_BITS] = [
  [140, 3236],
  [112, 2158],
  [93, 1618],
  [80, 1438],
  [70, 1295],
  [58, 1177],
  [47, 1079],
  [37, 996],
  [30, 925],
  [25, 863],
  [0, 2589],
  [0, 1618],
  [0, 1177],
  [0, 925],
  [56, 0],
  [22, 0],
];

/// What the units of a plane may name, by its number in the frame header.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum RestorationType {
  #[default]
  None = 0,
  Switchable = 1,
  Wiener = 2,
  SelfGuided = 3,
}

/// The filter of one unit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum RestorationFilter {
  #[default]
  None,
  /// The outer three taps of the vertical filter and of the horizontal one.
  Wiener([[i8; 3]; 2]),
  SelfGuided {
    set: u8,
    xqd: [i8; 2],
  },
}

/// How a plane is divided into units, stripes and cells.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct UnitGrid {
  /// The size of the plane without its padding.
  pub width: usize,
  pub height: usize,
  xdec: usize,
  ydec: usize,
  /// The sides of a unit.
  pub size: usize,
  pub cols: usize,
  pub rows: usize,
}

/// A part of a stripe up to 64 samples wide, which is in one unit whatever the
/// size of those.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Cell {
  pub x: usize,
  pub y: usize,
  pub width: usize,
  pub height: usize,
  /// The row its stripe would end before if the plane did not.
  stripe_end: usize,
}

impl UnitGrid {
  pub fn new<T: Pixel>(
    fi: &FrameInvariants<T>, pli: usize, size: usize,
  ) -> Self {
    let (xdec, ydec) = if pli == 0 {
      (0, 0)
    } else {
      fi.sequence.chroma_sampling.get_decimation().unwrap_or((0, 0))
    };
    Self::of_plane((fi.width, fi.height), (xdec, ydec), size)
  }

  /// The grid of a plane of a picture whose luma has this size.
  pub fn of_plane(
    (width, height): (usize, usize), (xdec, ydec): (usize, usize), size: usize,
  ) -> Self {
    let width = (width + (1 << xdec >> 1)) >> xdec;
    let height = (height + (1 << ydec >> 1)) >> ydec;
    // The last unit is stretched when less than half of one is left.
    let units = |len: usize| ((len + size / 2) / size).max(1);
    let (cols, rows) = (units(width), units(height));
    Self { width, height, xdec, ydec, size, cols, rows }
  }

  fn stripe_height(&self) -> usize {
    64 >> self.ydec
  }

  /// How far up the stripes are moved.
  fn stripe_offset(&self) -> usize {
    8 >> self.ydec
  }

  pub fn stripes(&self) -> usize {
    (self.height + self.stripe_offset()).div_ceil(self.stripe_height())
  }

  /// How many cells are beside each other.
  pub fn cells_across(&self) -> usize {
    self.width.div_ceil(CELL)
  }

  pub fn cell(&self, stripe: usize, across: usize) -> Cell {
    let start = stripe * self.stripe_height();
    let stripe_end = start + self.stripe_height() - self.stripe_offset();
    let y = start.saturating_sub(self.stripe_offset());
    let x = across * CELL;
    Cell {
      x,
      y,
      width: (self.width - x).min(CELL),
      height: stripe_end.min(self.height) - y,
      stripe_end,
    }
  }

  /// The row of the units a stripe is in.
  pub fn row_of_stripe(&self, stripe: usize) -> usize {
    (stripe * self.stripe_height() / self.size).min(self.rows - 1)
  }

  /// The column of the units that these cells are in.
  pub fn col_of_cell(&self, across: usize) -> usize {
    (across * CELL / self.size).min(self.cols - 1)
  }

  /// The rows and the columns of the units that a superblock names.
  // <https://aomediacodec.github.io/av1-spec/#read-loop-restoration-syntax>
  fn of_superblock(
    &self, sbo: SuperBlockOffset,
  ) -> (Range<usize>, Range<usize>) {
    let starts = |sb: usize, dec: usize, count: usize| {
      let first = |sb: usize| (sb * (SB_SIZE >> dec)).div_ceil(self.size);
      first(sb).min(count)..first(sb + 1).min(count)
    };
    (starts(sbo.y, self.ydec, self.rows), starts(sbo.x, self.xdec, self.cols))
  }

  /// The units that a superblock names, by their place in raster order.
  pub fn named_by(
    &self, sbo: SuperBlockOffset,
  ) -> impl Iterator<Item = usize> + use<> {
    let (rows, cols) = self.of_superblock(sbo);
    let across = self.cols;
    rows.flat_map(move |row| cols.clone().map(move |col| row * across + col))
  }
}

/// The restoration of one plane.
#[derive(Clone, Debug, Default)]
pub(crate) struct PlaneRestoration {
  pub kind: RestorationType,
  pub grid: UnitGrid,
  /// The filters of the units in raster order, or none if the plane has none.
  pub filters: Vec<RestorationFilter>,
}

/// The restoration of a frame, with one plane or three.
#[derive(Clone, Debug, Default)]
pub(crate) struct FrameRestoration {
  pub planes: Vec<PlaneRestoration>,
}

impl FrameRestoration {
  pub fn is_used(&self) -> bool {
    self.planes.iter().any(|p| p.kind != RestorationType::None)
  }

  /// How many units have a Wiener filter and how many a self-guided one.
  #[cfg(test)]
  pub fn filtered_units(&self) -> [usize; 2] {
    let filters = || self.planes.iter().flat_map(|plane| &plane.filters);
    let wiener =
      |f: &&RestorationFilter| matches!(f, RestorationFilter::Wiener(_));
    let guided = |f: &&RestorationFilter| {
      matches!(f, RestorationFilter::SelfGuided { .. })
    };
    [filters().filter(wiener).count(), filters().filter(guided).count()]
  }

  /// Writes the units that the superblock names, which come before all else of
  /// it.
  pub fn write_superblock<W: Writer>(
    &self, coder: &mut RestorationCoder, w: &mut W, sbo: SuperBlockOffset,
  ) {
    for (pli, plane) in self.planes.iter().enumerate() {
      if plane.kind != RestorationType::None {
        for unit in plane.grid.named_by(sbo) {
          coder.write(w, pli, plane.kind, plane.filters[unit]);
        }
      }
    }
  }

  /// Filters the frame. `deblocked` is as it was before CDEF, and `rec` as
  /// CDEF left it.
  pub fn apply<T: Pixel>(
    &self, deblocked: &Frame<T>, rec: &mut Frame<T>, bit_depth: usize,
  ) {
    let mut filter = CellFilter::default();
    for (pli, plane) in self.planes.iter().enumerate() {
      if plane.kind == RestorationType::None {
        continue;
      }
      // The filters read what CDEF left also where they were before.
      let cdeffed = rec.planes[pli].clone();
      let deblocked = &deblocked.planes[pli];
      let grid = &plane.grid;
      for stripe in 0..grid.stripes() {
        for across in 0..grid.cells_across() {
          let unit =
            grid.row_of_stripe(stripe) * grid.cols + grid.col_of_cell(across);
          if plane.filters[unit] == RestorationFilter::None {
            continue;
          }
          let cell = grid.cell(stripe, across);
          let input = PaddedCell::new(deblocked, &cdeffed, grid, &cell);
          let filtered = filter.run(&input, plane.filters[unit], bit_depth);
          let origin = PlaneOffset { x: cell.x as isize, y: cell.y as isize };
          for (out, row) in rec.planes[pli]
            .mut_slice(origin)
            .rows_iter_mut()
            .zip(filtered.chunks(CELL))
            .take(cell.height)
          {
            for (out, &v) in out.iter_mut().zip(&row[..cell.width]) {
              *out = T::cast_from(i32::from(v));
            }
          }
        }
      }
    }
  }
}

/// How many planes a frame has.
pub(crate) fn plane_count<T: Pixel>(fi: &FrameInvariants<T>) -> usize {
  if fi.sequence.chroma_sampling == Cs400 {
    1
  } else {
    3
  }
}

/// What writing the units of a tile depends on: the probabilities, and the
/// last filter of each kind in each plane.
#[derive(Clone, Debug)]
pub(crate) struct RestorationCoder {
  switchable: [u16; 3],
  wiener: [u16; 2],
  self_guided: [u16; 2],
  wiener_refs: [[[i8; 3]; 2]; 3],
  self_guided_refs: [[i8; 2]; 3],
}

impl RestorationCoder {
  pub const fn new() -> Self {
    Self {
      switchable: [32768 - 9413, 32768 - 22581, 0],
      wiener: [32768 - 11570, 0],
      self_guided: [32768 - 16855, 0],
      wiener_refs: [[WIENER_TAPS_MID; 2]; 3],
      self_guided_refs: [SGRPROJ_XQD_MID; 3],
    }
  }

  // <https://aomediacodec.github.io/av1-spec/#read-loop-restoration-unit-syntax>
  pub fn write<W: Writer>(
    &mut self, w: &mut W, pli: usize, kind: RestorationType,
    filter: RestorationFilter,
  ) {
    let mut run = w.start_run();
    let symbol = match filter {
      RestorationFilter::None => 0,
      RestorationFilter::Wiener(_) => 1,
      RestorationFilter::SelfGuided { .. } => 2,
    };
    match kind {
      RestorationType::None => {
        unreachable!("a plane without restoration names no unit")
      }
      RestorationType::Switchable => {
        w.symbol_in(&mut run, symbol, &mut self.switchable);
      }
      RestorationType::Wiener => {
        assert!(symbol != 2);
        w.symbol_in(&mut run, symbol, &mut self.wiener);
      }
      RestorationType::SelfGuided => {
        assert!(symbol != 1);
        w.symbol_in(&mut run, symbol / 2, &mut self.self_guided);
      }
    }
    w.end_run(run);

    match filter {
      RestorationFilter::None => {}
      RestorationFilter::Wiener(taps) => {
        let first = usize::from(pli > 0);
        for (taps, last) in taps.iter().zip(&mut self.wiener_refs[pli]) {
          // The filters of chroma have five taps.
          assert!(first == 0 || taps[0] == 0);
          for i in first..3 {
            write_signed_subexp_with_ref(
              w,
              taps[i].into(),
              WIENER_TAPS_MIN[i].into(),
              i32::from(WIENER_TAPS_MAX[i]) + 1,
              i as u8 + 1,
              last[i].into(),
            );
            last[i] = taps[i];
          }
        }
      }
      RestorationFilter::SelfGuided { set, xqd } => {
        w.literal(SGRPROJ_PARAMS_BITS, set.into());
        let last = &mut self.self_guided_refs[pli];
        for i in 0..2 {
          if SGRPROJ_PARAMS_S[usize::from(set)][i] > 0 {
            write_signed_subexp_with_ref(
              w,
              xqd[i].into(),
              SGRPROJ_XQD_MIN[i].into(),
              i32::from(SGRPROJ_XQD_MAX[i]) + 1,
              SGRPROJ_PRJ_SUBEXP_K,
              last[i].into(),
            );
          } else {
            // What the decoder takes a weight for that is not written.
            assert!(xqd[i] == [0, SGRPROJ_XQD_MAX[1]][i]);
          }
          last[i] = xqd[i];
        }
      }
    }
  }
}

/// Writes `v` in `[0, n-1]` with parameter `k` as finite subexponential.
fn write_subexp<W: Writer>(w: &mut W, n: u32, k: u8, v: u32) {
  let mut i = 0;
  let mut mk = 0;
  loop {
    let b = if i != 0 { k + i - 1 } else { k };
    let a = 1 << b;
    if n <= mk + 3 * a {
      w.write_quniform(n - mk, v - mk);
      break;
    }
    let more = v >= mk + a;
    w.bit(more.into());
    if !more {
      w.literal(b, v - mk);
      break;
    }
    i += 1;
    mk += a;
  }
}

/// Numbers the values from the one nearest to `r` outwards.
const fn recenter(r: u32, v: u32) -> u32 {
  if v > r << 1 {
    v
  } else if v >= r {
    (v - r) << 1
  } else {
    ((r - v) << 1) - 1
  }
}

/// Writes `v` in `[low, high)` with parameter `k`, in fewer bits the nearer it
/// is to `r`.
fn write_signed_subexp_with_ref<W: Writer>(
  w: &mut W, v: i32, low: i32, high: i32, k: u8, r: i32,
) {
  assert!((low..high).contains(&v));
  let (v, n, r) = ((v - low) as u32, (high - low) as u32, (r - low) as u32);
  if (r << 1) <= n {
    write_subexp(w, n, k, recenter(r, v));
  } else {
    write_subexp(w, n, k, recenter(n - 1 - r, n - 1 - v));
  }
}

/// The most samples a cell has on each side.
pub(crate) const CELL: usize = 64;
/// How many samples around a cell the filters read.
pub(crate) const PAD: usize = 3;
/// The width of a cell with the samples around it.
pub(crate) const PADDED: usize = CELL + 2 * PAD;

/// The samples of a cell and of those around it that its filters read.
pub(crate) struct PaddedCell {
  pub width: usize,
  pub height: usize,
  /// Rows of `PADDED` samples, the first of them `PAD` above the cell.
  samples: Vec<u16>,
}

impl PaddedCell {
  // <https://aomediacodec.github.io/av1-spec/#get-source-sample-process>
  pub fn new<T: Pixel>(
    deblocked: &Plane<T>, cdeffed: &Plane<T>, grid: &UnitGrid, cell: &Cell,
  ) -> Self {
    let &Cell { x, y, width, height, stripe_end } = cell;
    let mut samples = vec![0; PADDED * (height + 2 * PAD)];
    for (i, out) in samples.chunks_mut(PADDED).enumerate() {
      let row = (y + i).saturating_sub(PAD).min(grid.height - 1);
      // Past the stripe only two rows are kept from before CDEF.
      let row = if row < y {
        deblocked.row(row.max(y - 2) as isize)
      } else if row >= stripe_end {
        deblocked.row(row.min(stripe_end + 1) as isize)
      } else {
        cdeffed.row(row as isize)
      };
      let row = &row[..grid.width];
      let left = PAD.saturating_sub(x);
      let from = (x + left) - PAD;
      let to = (x + width + PAD).min(grid.width);
      let (inside, right) = out[left..width + 2 * PAD].split_at_mut(to - from);
      for (out, &v) in inside.iter_mut().zip(&row[from..to]) {
        *out = u16::cast_from(v);
      }
      right.fill(u16::cast_from(row[grid.width - 1]));
      out[..left].fill(u16::cast_from(row[0]));
    }
    Self { width, height, samples }
  }

  /// A row with the samples around it, counted from the first above the cell.
  pub fn padded_row(&self, y: usize) -> &[u16] {
    &self.samples[y * PADDED..][..self.width + 2 * PAD]
  }

  /// A row of the cell.
  pub fn row(&self, y: usize) -> &[u16] {
    &self.padded_row(y + PAD)[PAD..][..self.width]
  }
}

/// All seven taps of a filter, from its outer three.
pub(crate) fn whole_filter(taps: [i8; 3]) -> [i32; 7] {
  let [a, b, c] = taps.map(i32::from);
  [a, b, c, (1 << WIENER_BITS) - 2 * (a + b + c), c, b, a]
}

/// `rows[0][i]` to `rows[6][i]` weighted by a filter that is the same from
/// both ends.
#[inline(always)]
fn weighted(rows: &[&[i32]; 7], taps: &[i32; 7], i: usize) -> i32 {
  taps[0] * (rows[0][i] + rows[6][i])
    + taps[1] * (rows[1][i] + rows[5][i])
    + taps[2] * (rows[2][i] + rows[4][i])
    + taps[3] * rows[3][i]
}

fn wiener_filter(
  cell: &PaddedCell, taps: [[i8; 3]; 2], bit_depth: usize, out: &mut [u16],
) {
  let round_h = if bit_depth == 12 { 5 } else { 3 };
  let round_v = if bit_depth == 12 { 9 } else { 11 };
  let offset = 1 << (bit_depth + WIENER_BITS - round_h - 1);
  let limit = (1 << (bit_depth + 1 + WIENER_BITS - round_h)) - 1;
  let [vertical, horizontal] = taps.map(whole_filter);
  let width = cell.width;

  let mut rows = vec![0i32; CELL * (cell.height + 2 * PAD)];
  let mut line = [0i32; PADDED];
  for (y, out) in rows.chunks_mut(CELL).enumerate() {
    for (wide, &v) in line.iter_mut().zip(cell.padded_row(y)) {
      *wide = v.into();
    }
    let shifted: [&[i32]; 7] = std::array::from_fn(|i| &line[i..][..width]);
    for (x, out) in out[..width].iter_mut().enumerate() {
      let sum = weighted(&shifted, &horizontal, x);
      *out = ((sum + (1 << round_h >> 1)) >> round_h)
        .clamp(-offset, limit - offset);
    }
  }

  let max = (1 << bit_depth) - 1;
  for (y, out) in out.chunks_mut(CELL).take(cell.height).enumerate() {
    let above: [&[i32]; 7] =
      std::array::from_fn(|i| &rows[(y + i) * CELL..][..width]);
    for (x, out) in out[..width].iter_mut().enumerate() {
      let sum = weighted(&above, &vertical, x);
      *out = ((sum + (1 << round_v >> 1)) >> round_v).clamp(0, max) as u16;
    }
  }
}

/// How many boxes are beside each other: one for each sample and one more on
/// each side.
const BOXES: usize = CELL + 2;

/// How much of its box each sample keeps, by how much the box varies.
const SHARES: [u32; 256] = {
  let mut shares = [0; 256];
  let mut z = 0;
  while z < 256 {
    shares[z] = match z as u32 {
      0 => 1,
      255 => 1 << SGRPROJ_SGR_BITS,
      z => ((z << SGRPROJ_SGR_BITS) + z / 2) / (z + 1),
    };
    z += 1;
  }
  shares
};

/// The sums of the samples of a cell, and of their squares, in the boxes
/// around each. Boxes of 5 come first and then those of 3, as the strengths
/// do.
#[derive(Default)]
pub(crate) struct BoxSums {
  sums: [Vec<u32>; 2],
  squares: [Vec<u32>; 2],
  shares: Vec<u32>,
  levels: Vec<u32>,
}

impl BoxSums {
  const RADIUS: [usize; 2] = [2, 1];

  /// Adds up the boxes of a cell.
  pub fn measure(&mut self, cell: &PaddedCell) {
    let boxes = BOXES * (cell.height + 2);
    self.shares.resize(boxes, 0);
    self.levels.resize(boxes, 0);
    for (i, r) in Self::RADIUS.into_iter().enumerate() {
      self.sums[i].resize(boxes, 0);
      self.squares[i].resize(boxes, 0);
      // The larger boxes are read in every other row only.
      for y in (0..cell.height + 2).step_by(r) {
        let mut columns = [(0u32, 0u32); PADDED];
        for row in y + 2 - r..=y + 2 + r {
          for (column, &v) in columns.iter_mut().zip(cell.padded_row(row)) {
            let v = u32::from(v);
            column.0 += v;
            column.1 += v * v;
          }
        }
        let sums = &mut self.sums[i][y * BOXES..][..cell.width + 2];
        let squares = &mut self.squares[i][y * BOXES..][..cell.width + 2];
        for (x, (sum, square)) in sums.iter_mut().zip(squares).enumerate() {
          (*sum, *square) = columns[x + 2 - r..=x + 2 + r]
            .iter()
            .fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        }
      }
    }
  }

  /// How far the filter with boxes of the `i`th size moves each sample of the
  /// cell that was measured, with `SGRPROJ_RST_BITS` bits behind the point.
  pub fn difference(
    &mut self, cell: &PaddedCell, i: usize, strength: u32, bit_depth: usize,
    out: &mut Vec<i32>,
  ) {
    let r = Self::RADIUS[i];
    let n = ((2 * r + 1) * (2 * r + 1)) as u32;
    let one_over_n = ((1 << SGRPROJ_RECIP_BITS) + n / 2) / n;
    let bdm8 = bit_depth - 8;
    let width = cell.width;
    for y in (0..cell.height + 2).step_by(r) {
      let sums = &self.sums[i][y * BOXES..][..width + 2];
      let squares = &self.squares[i][y * BOXES..][..width + 2];
      let shares = &mut self.shares[y * BOXES..][..width + 2];
      let levels = &mut self.levels[y * BOXES..][..width + 2];
      for x in 0..width + 2 {
        let scaled_square =
          (squares[x] + (1 << (2 * bdm8) >> 1)) >> (2 * bdm8);
        let scaled_sum = (sums[x] + (1 << bdm8 >> 1)) >> bdm8;
        let p = (scaled_square * n).saturating_sub(scaled_sum * scaled_sum);
        let z = (p * strength + (1 << SGRPROJ_MTABLE_BITS >> 1))
          >> SGRPROJ_MTABLE_BITS;
        let share = SHARES[z.min(255) as usize];
        let level = ((1 << SGRPROJ_SGR_BITS) - share) * sums[x] * one_over_n;
        shares[x] = share;
        levels[x] =
          (level + (1 << SGRPROJ_RECIP_BITS >> 1)) >> SGRPROJ_RECIP_BITS;
      }
    }

    out.resize(CELL * cell.height, 0);
    let row = |values: &[u32], y: usize| -> [u32; BOXES] {
      std::array::from_fn(|x| values[y * BOXES + x])
    };
    for (y, out) in out.chunks_mut(CELL).enumerate() {
      let samples = cell.row(y);
      // The boxes around each sample, by their weights, which add up to 32,
      // or to 16 in the rows that have larger boxes of their own.
      let (total, weights): (u8, [[u32; 2]; 3]) = match (r, y % 2) {
        (1, _) => (5, [[3, 4], [4, 4], [3, 4]]),
        (_, 0) => (5, [[5, 6], [0, 0], [5, 6]]),
        _ => (4, [[0, 0], [5, 6], [0, 0]]),
      };
      let shares = [0, 1, 2].map(|i| row(&self.shares, y + i));
      let levels = [0, 1, 2].map(|i| row(&self.levels, y + i));
      let around = |rows: &[[u32; BOXES]; 3], x: usize| {
        let mut sum = 0;
        for (row, [side, middle]) in rows.iter().zip(weights) {
          sum += side * (row[x] + row[x + 2]) + middle * row[x + 1];
        }
        sum
      };
      let shift = total + SGRPROJ_SGR_BITS - SGRPROJ_RST_BITS;
      for (x, (out, &sample)) in out.iter_mut().zip(samples).enumerate() {
        let sample = u32::from(sample);
        let v = around(&shares, x) * sample + around(&levels, x);
        let filtered = (v + (1 << shift >> 1)) >> shift;
        *out = filtered as i32 - (sample << SGRPROJ_RST_BITS) as i32;
      }
    }
  }
}

/// Filters cells, one after the other.
#[derive(Default)]
pub(crate) struct CellFilter {
  boxes: BoxSums,
  differences: [Vec<i32>; 2],
  out: Vec<u16>,
}

impl CellFilter {
  /// The cell as the filter leaves it, in rows of `CELL` samples.
  pub fn run(
    &mut self, cell: &PaddedCell, filter: RestorationFilter, bit_depth: usize,
  ) -> &[u16] {
    self.out.resize(CELL * cell.height, 0);
    match filter {
      RestorationFilter::None => {
        for (y, out) in self.out.chunks_mut(CELL).enumerate() {
          out[..cell.width].copy_from_slice(cell.row(y));
        }
      }
      RestorationFilter::Wiener(taps) => {
        wiener_filter(cell, taps, bit_depth, &mut self.out);
      }
      RestorationFilter::SelfGuided { set, xqd } => {
        self.boxes.measure(cell);
        self.self_guided(cell, set, xqd, bit_depth);
      }
    }
    &self.out
  }

  fn self_guided(
    &mut self, cell: &PaddedCell, set: u8, xqd: [i8; 2], bit_depth: usize,
  ) {
    let strengths = SGRPROJ_PARAMS_S[usize::from(set)];
    for (i, &strength) in strengths.iter().enumerate() {
      let out = &mut self.differences[i];
      if strength > 0 {
        self.boxes.difference(cell, i, strength, bit_depth, out);
      } else {
        out.clear();
        out.resize(CELL * cell.height, 0);
      }
    }
    let [w0, w1] = self_guided_weights(xqd);
    let shift = SGRPROJ_RST_BITS + SGRPROJ_PRJ_BITS;
    let max = (1 << bit_depth) - 1;
    let [larger, smaller] = &self.differences;
    let moved = larger.chunks(CELL).zip(smaller.chunks(CELL));
    for (y, (out, (larger, smaller))) in
      self.out.chunks_mut(CELL).zip(moved).enumerate()
    {
      let samples = cell.row(y).iter().zip(larger).zip(smaller);
      for (out, ((&sample, &larger), &smaller)) in out.iter_mut().zip(samples)
      {
        let v = (i32::from(sample) << shift) + w0 * larger + w1 * smaller;
        *out = ((v + (1 << shift >> 1)) >> shift).clamp(0, max) as u16;
      }
    }
  }
}

/// What the filters with boxes of 5 and of 3 weigh, of 128.
pub(crate) fn self_guided_weights(xqd: [i8; 2]) -> [i32; 2] {
  let [a, b] = xqd.map(i32::from);
  [a, (1 << SGRPROJ_PRJ_BITS) - a - b]
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::av1::enc::ec::{WriterCounter, WriterEncoder};

  /// Every unit is named by one superblock, in pictures whose sides leave the
  /// last unit longer or shorter than the others.
  #[test]
  fn superblocks_name_each_unit_once() {
    for luma in [(33, 90), (64, 64), (289, 96), (500, 415), (1000, 129)] {
      for dec in [(0, 0), (1, 0), (1, 1)] {
        for size in UNIT_SIZES {
          let grid = UnitGrid::of_plane(luma, dec, size);
          let mut named = vec![0; grid.cols * grid.rows];
          for y in 0..luma.1.div_ceil(64) {
            for x in 0..luma.0.div_ceil(64) {
              for unit in grid.named_by(SuperBlockOffset { x, y }) {
                named[unit] += 1;
              }
            }
          }
          assert!(named.iter().all(|&n| n == 1), "{luma:?} {dec:?} {size}");
        }
      }
    }
  }

  #[test]
  fn cells_cover_a_plane_in_stripes() {
    for (luma, dec) in
      [((130, 200), (0, 0)), ((131, 121), (1, 1)), ((70, 56), (1, 0))]
    {
      let grid = UnitGrid::of_plane(luma, dec, 64);
      let mut covered = vec![0; grid.width * grid.height];
      for stripe in 0..grid.stripes() {
        assert!(grid.row_of_stripe(stripe) < grid.rows);
        for across in 0..grid.cells_across() {
          let cell = grid.cell(stripe, across);
          assert!(cell.height > 0 && cell.width > 0);
          assert_eq!((cell.y + (8 >> dec.1)) % (64 >> dec.1), {
            if stripe == 0 {
              8 >> dec.1
            } else {
              0
            }
          });
          for y in cell.y..cell.y + cell.height {
            for x in cell.x..cell.x + cell.width {
              covered[y * grid.width + x] += 1;
            }
          }
        }
      }
      assert!(covered.iter().all(|&n| n == 1), "{luma:?} {dec:?}");
    }
  }

  /// A cell takes its rows from the picture before CDEF above and below its
  /// stripe, and repeats the edges of the picture.
  #[test]
  fn a_cell_has_the_samples_its_filters_read() {
    let (w, h) = (70, 125);
    let sample = |x: usize, y: usize| (y * 100 + x) as u16;
    let plane = |add: u16| {
      let samples: Vec<_> =
        (0..h).flat_map(|y| (0..w).map(move |x| sample(x, y) + add)).collect();
      Plane::from_slice(&samples, w)
    };
    let (deblocked, cdeffed) = (plane(20000), plane(0));
    let grid = UnitGrid::of_plane((w, h), (0, 0), 64);
    let load = |stripe, across| {
      let cell = grid.cell(stripe, across);
      PaddedCell::new(&deblocked, &cdeffed, &grid, &cell)
    };
    let first = load(0, 0);
    assert_eq!((first.width, first.height), (64, 56));
    assert_eq!(first.padded_row(0)[..5], [0, 0, 0, 0, 1]);
    assert_eq!(first.padded_row(58)[3], sample(0, 55));
    assert_eq!(first.padded_row(59)[3], sample(0, 56) + 20000);
    assert_eq!(first.padded_row(61)[3], sample(0, 57) + 20000);
    assert_eq!(first.padded_row(5)[69], sample(66, 2));
    let second = load(1, 1);
    assert_eq!((second.width, second.height), (6, 64));
    assert_eq!(second.padded_row(0)[0], sample(61, 54) + 20000);
    assert_eq!(second.padded_row(2)[0], sample(61, 55) + 20000);
    assert_eq!(second.row(0)[..], cdeffed.row(56)[64..70]);
    assert_eq!(second.padded_row(3)[8..], [sample(69, 56); 4]);
    let last = load(2, 0);
    assert_eq!((last.width, last.height), (64, 5));
    assert_eq!(last.padded_row(10)[3], sample(0, 124));
  }

  /// Filters keep the level of a flat cell, whatever their weights. The boxes
  /// round it, which shows in deep samples.
  #[test]
  fn flat_cells_keep_their_level() {
    for bit_depth in [8, 10, 12] {
      let level = (1u16 << bit_depth) - 3;
      let plane = Plane::from_slice(&[level; 40 * 40], 40);
      let grid = UnitGrid::of_plane((40, 40), (0, 0), 64);
      let cell = PaddedCell::new(&plane, &plane, &grid, &grid.cell(0, 0));
      let mut filter = CellFilter::default();
      let mut filters = vec![
        RestorationFilter::Wiener([WIENER_TAPS_MIN, WIENER_TAPS_MAX]),
        RestorationFilter::Wiener([[0; 3], WIENER_TAPS_MID]),
      ];
      filters.extend(
        (0..16)
          .map(|set| RestorationFilter::SelfGuided { set, xqd: [-40, 70] }),
      );
      for chosen in filters {
        let off = match chosen {
          RestorationFilter::SelfGuided { .. } if bit_depth > 8 => 3,
          _ => 0,
        };
        let out = filter.run(&cell, chosen, bit_depth);
        for row in out.chunks(CELL) {
          let near = row[..40].iter().all(|&v| v.abs_diff(level) <= off);
          assert!(near, "{chosen:?}, {bit_depth} bits: {:?}", &row[..40]);
        }
      }
    }
  }

  /// A unit costs less when it repeats the one before it.
  #[test]
  fn units_near_the_last_are_cheaper() {
    let mut coder = RestorationCoder::new();
    let mut bits = |filter| {
      let mut w = WriterCounter::new();
      let before = w.tell_frac();
      coder.write(&mut w, 0, RestorationType::Switchable, filter);
      w.tell_frac() - before
    };
    let wiener = RestorationFilter::Wiener([[-5, 8, 46], [10, -23, -17]]);
    assert!(bits(wiener) > bits(wiener));
    let guided = RestorationFilter::SelfGuided { set: 3, xqd: [31, -32] };
    assert!(bits(guided) > bits(guided));
  }

  /// Every value has a code, at both ends of each range and from any
  /// reference.
  #[test]
  fn all_taps_can_be_written() {
    let mut w = WriterEncoder::with_buffer(Vec::new());
    for i in 0..3 {
      let range = WIENER_TAPS_MIN[i].into()..i32::from(WIENER_TAPS_MAX[i]) + 1;
      for r in range.clone() {
        for v in range.clone() {
          let k = i as u8 + 1;
          write_signed_subexp_with_ref(
            &mut w,
            v,
            range.start,
            range.end,
            k,
            r,
          );
        }
      }
    }
    assert!(!w.done().is_empty());
  }
}
