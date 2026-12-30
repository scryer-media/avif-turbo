// Copyright (c) 2016, Alliance for Open Media. All rights reserved.
// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.
//
// Ported from libaom at ff56526e2, `av1/encoder/pickrst.c`:
// `av1_compute_stats_c`, `av1_compute_stats_highbd_c`, `linsolve_wiener`,
// `update_a_sep_sym`, `update_b_sep_sym`, `wiener_decompose_sep_sym`,
// `finalize_sym_filter`, `finer_search_wiener`, `search_switchable`,
// `restoration_search` and `av1_pick_filter_restoration`. The solver of the
// self-guided filter is `sgrproj_solve` in `src/lrf.rs` of rav1e at
// `d37e52a0`.
//
// Changes made here:
// - Written in Rust, for a key frame with superblocks of 64x64.
// - The statistics are exact, with the middle of the sample range taken off in
//   place of the average. The products of each distance are added up once and
//   moved from tap to tap, and those of small units make up the large ones.
// - The taps and the weights are refined by the error that the statistics
//   give, not by filtering the unit for each step. The one filter of each kind
//   that is left is measured.
// - The halves of a Wiener filter are solved 16 times over and not 4, which
//   takes no filtering either.
// - The sets of the self-guided filter are compared by the same error.
// - All sizes of a unit are tried for luma, and for the two planes of chroma
//   together, which share theirs. Units of chroma may be half those of luma
//   at 4:2:0 only.
// - The size may be chosen by the errors that the statistics give, and only the
//   units of that size filtered.

//! The choice of the loop restoration filters of a frame: for each unit none,
//! a Wiener filter or a self-guided one, by the squared error each leaves
//! against the source and the bits it takes.

use rayon::prelude::*;

use crate::av1::enc::context::SuperBlockOffset;
use crate::av1::enc::ec::{Writer, WriterCounter};
use crate::av1::enc::encoder::FrameInvariants;
use crate::av1::enc::frame::*;
use crate::av1::enc::lrf::*;
use crate::av1::enc::svt::cdef_search::rd_mult;
use crate::av1::enc::tiling::*;
use crate::av1::enc::util::{CastFromPrimitive, Pixel};

/// The taps of a filter that is not divided in two.
const TAPS: usize = 7;
const AREA: usize = TAPS * TAPS;
/// How often each half of a Wiener filter is solved for the other. One that is
/// too strong makes the other too weak, and a round takes off a third of that.
const ROUNDS: usize = 16;
/// The steps by which taps and weights are refined.
const STEPS: [i32; 3] = [4, 2, 1];

/// The place of a tap by its row and column.
const fn tap(row: usize, col: usize) -> usize {
  row * TAPS + col
}

/// What the squared error of a Wiener filter over some samples depends on.
#[derive(Clone)]
struct WienerStats {
  /// The products of the source with the sample under each tap.
  cross: [i64; AREA],
  /// The products of the samples under each two taps. Only those are added up
  /// whose first tap is not after the second.
  auto: Vec<i64>,
}

impl WienerStats {
  fn new() -> Self {
    Self { cross: [0; AREA], auto: vec![0; AREA * AREA] }
  }

  /// Adds the samples of a cell. `source` has rows of `CELL`.
  fn add(&mut self, cell: &PaddedCell, source: &[u16], bit_depth: usize) {
    // The taps add up to one, so that a level taken off both sides changes no
    // error. Products are then at most 22 bits, and those of a row 28.
    let level = 1 << (bit_depth - 1);
    let (width, height) = (cell.width, cell.height);
    let centered = |v: u16| v as i16 - level;
    let mut samples = [[0i16; PADDED]; PADDED];
    for (y, out) in samples[..height + 2 * PAD].iter_mut().enumerate() {
      for (out, &v) in out.iter_mut().zip(cell.padded_row(y)) {
        *out = centered(v);
      }
    }

    for (y, row) in source.chunks(CELL).take(height).enumerate() {
      let mut line = [0i16; CELL];
      for (out, &v) in line.iter_mut().zip(&row[..width]) {
        *out = centered(v);
      }
      for r in 0..TAPS {
        for c in 0..TAPS {
          let sum = dot(&line[..width], &samples[y + r][c..][..width]);
          self.cross[tap(r, c)] += i64::from(sum);
        }
      }
    }

    for down in 0..TAPS {
      for across in -(TAPS as isize - 1)..TAPS as isize {
        if down == 0 && across < 0 {
          continue;
        }
        // The columns of the first tap that leave the second in the filter.
        let first = (-across).max(0) as usize;
        let count = TAPS - across.unsigned_abs();
        let beside = first.wrapping_add_signed(across);
        // The products under taps at each of those columns, by row.
        let rows = height + 2 * PAD - down;
        let mut sums = [[0i32; TAPS]; PADDED];
        for (y, sums) in sums[..rows].iter_mut().enumerate() {
          let a = &samples[y][first..][..width + count - 1];
          let b = &samples[y + down][beside..][..width + count - 1];
          let mut sum = dot(&a[..width], &b[..width]);
          sums[0] = sum;
          for i in 1..count {
            let product = |i: usize| i32::from(a[i]) * i32::from(b[i]);
            sum += product(i - 1 + width) - product(i - 1);
            sums[i] = sum;
          }
        }
        for i in 0..count {
          let row = |y: usize| i64::from(sums[y][i]);
          let mut sum: i64 = (0..height).map(row).sum();
          for r in 0..TAPS - down {
            if r > 0 {
              sum += row(r - 1 + height) - row(r - 1);
            }
            let a = tap(r, first + i);
            let b = tap(r + down, beside + i);
            self.auto[a * AREA + b] += sum;
          }
        }
      }
    }
  }

  fn auto(&self, a: usize, b: usize) -> f64 {
    self.auto[a.min(b) * AREA + a.max(b)] as f64
  }

  /// What the error depends on for the taps of one direction, when those of
  /// the other are `fixed`.
  fn reduce(&self, fixed: &[f64; TAPS], vertical: bool) -> Reduced {
    let place = |solved: usize, fixed: usize| {
      if vertical {
        tap(solved, fixed)
      } else {
        tap(fixed, solved)
      }
    };
    let mut reduced = Reduced { cross: [0.; TAPS], auto: [[0.; TAPS]; TAPS] };
    for i in 0..TAPS {
      for (k, &weight) in fixed.iter().enumerate() {
        reduced.cross[i] += weight * self.cross[place(i, k)] as f64;
      }
      for j in i..TAPS {
        let mut sum = 0.;
        for (k, &a) in fixed.iter().enumerate() {
          for (l, &b) in fixed.iter().enumerate() {
            sum += a * b * self.auto(place(i, k), place(j, l));
          }
        }
        reduced.auto[i][j] = sum;
        reduced.auto[j][i] = sum;
      }
    }
    reduced
  }

  /// The squared error with these taps, less that without a filter.
  fn gain(&self, taps: [[i8; 3]; 2]) -> f64 {
    let error = |taps: [[i8; 3]; 2]| {
      let [vertical, horizontal] =
        taps.map(|half| with_middle(half.map(|tap| f64::from(tap) / 128.)));
      self.reduce(&horizontal, true).error(&vertical)
    };
    error(taps) - error([[0; 3]; 2])
  }

  /// The filter that leaves the least error, with five taps for chroma. It may
  /// still be worse than none.
  fn solve(&self, luma: bool) -> [[i8; 3]; 2] {
    let first = usize::from(!luma);
    let start = {
      let mut taps = WIENER_TAPS_MID.map(|tap| f64::from(tap) / 128.);
      taps[..first].fill(0.);
      taps
    };
    // The vertical taps and then the horizontal ones, each solved for the
    // other.
    let mut halves = [start; 2];
    for _ in 0..ROUNDS {
      for i in 0..2 {
        let reduced = self.reduce(&with_middle(halves[1 - i]), i == 0);
        if let Some(solved) = reduced.solve(first) {
          halves[i] = solved;
        }
      }
    }
    let mut taps = halves.map(|half| {
      std::array::from_fn::<_, 3, _>(|i| {
        let tap = (half[i] * 128.).round() as i32;
        tap.clamp(WIENER_TAPS_MIN[i].into(), WIENER_TAPS_MAX[i].into())
      })
    });

    let limits = std::array::from_fn(|i| {
      if i < first {
        (0, 0)
      } else {
        (WIENER_TAPS_MIN[i].into(), WIENER_TAPS_MAX[i].into())
      }
    });
    for step in STEPS {
      for i in [1, 0] {
        let fixed = with_middle(taps[1 - i].map(|tap| f64::from(tap) / 128.));
        let reduced = self.reduce(&fixed, i == 0);
        refine(&mut taps[i], &limits, step, |taps| {
          reduced.error(&with_middle(taps.map(|tap| f64::from(tap) / 128.)))
        });
      }
    }
    taps.map(|taps| taps.map(|tap| tap as i8))
  }
}

/// The products of two rows of the same length, up to `CELL`, added up.
#[inline]
fn dot(a: &[i16], b: &[i16]) -> i32 {
  a.iter().zip(b).map(|(&a, &b)| i32::from(a) * i32::from(b)).sum()
}

/// All taps of a filter that are the same from both ends and add up to one.
fn with_middle([a, b, c]: [f64; 3]) -> [f64; TAPS] {
  [a, b, c, 1. - 2. * (a + b + c), c, b, a]
}

/// What the error depends on for the taps of one direction.
struct Reduced {
  cross: [f64; TAPS],
  auto: [[f64; TAPS]; TAPS],
}

impl Reduced {
  /// The squared error, less that of the source alone.
  fn error(&self, taps: &[f64; TAPS]) -> f64 {
    let mut error = 0.;
    for ((row, cross), a) in self.auto.iter().zip(self.cross).zip(taps) {
      let sum: f64 = row.iter().zip(taps).map(|(v, b)| v * b).sum();
      error += a * (sum - 2. * cross);
    }
    error
  }

  /// The outer taps with the least error, of which those before `first` are
  /// zero, unless there is no single best.
  fn solve(&self, first: usize) -> Option<[f64; 3]> {
    // How the error changes with each outer tap when both ends have it and the
    // middle one makes up for them.
    let mixed = |row: &[f64; TAPS], i: usize| {
      row[i] + row[TAPS - 1 - i] - 2. * row[TAPS / 2]
    };
    let columns = self.auto.each_ref().map(|row| {
      let [a, b, c] = [0, 1, 2].map(|i| mixed(row, i));
      [a, b, c, row[TAPS / 2]]
    });
    let mut system = [[0.; 4]; 3];
    for i in first..3 {
      let of = |j: usize| mixed(&columns.map(|column| column[j]), i);
      for j in first..3 {
        system[i][j] = of(j);
      }
      system[i][3] = mixed(&self.cross, i) - of(3);
    }
    solve_linear(&mut system[first..], first)
  }
}

/// Solves up to three equations whose coefficients start at column `first`,
/// with their right sides in the last.
fn solve_linear(rows: &mut [[f64; 4]], first: usize) -> Option<[f64; 3]> {
  let n = rows.len();
  let scale = rows
    .iter()
    .flat_map(|row| &row[first..3])
    .fold(0., |most: f64, v| most.max(v.abs()));
  for i in 0..n {
    let pivot = (i..n)
      .max_by(|&a, &b| {
        rows[a][first + i].abs().total_cmp(&rows[b][first + i].abs())
      })
      .unwrap_or(i);
    rows.swap(i, pivot);
    let pivot = rows[i];
    if pivot[first + i].abs() <= scale * 1e-10 {
      return None;
    }
    for row in &mut rows[i + 1..] {
      let factor = row[first + i] / pivot[first + i];
      for (v, p) in row[first + i..].iter_mut().zip(&pivot[first + i..]) {
        *v -= factor * p;
      }
    }
  }
  let mut solved = [0.; 3];
  for i in (0..n).rev() {
    let row = &rows[i];
    let known: f64 = (first + i + 1..3).map(|j| row[j] * solved[j]).sum();
    solved[first + i] = (row[3] - known) / row[first + i];
  }
  Some(solved)
}

/// Moves each value by `step` for as long as that lowers the error.
fn refine<const N: usize>(
  values: &mut [i32; N], limits: &[(i32, i32); N], step: i32,
  error: impl Fn(&[i32; N]) -> f64,
) {
  let mut least = error(values);
  for i in 0..N {
    for step in [-step, step] {
      let before = values[i];
      loop {
        let mut moved = *values;
        moved[i] += step;
        if !(limits[i].0..=limits[i].1).contains(&moved[i]) {
          break;
        }
        let left = error(&moved);
        if left >= least {
          break;
        }
        (*values, least) = (moved, left);
      }
      if values[i] != before {
        break;
      }
    }
  }
}

const SETS: usize = SGRPROJ_PARAMS_S.len();

/// What the squared error of the self-guided filter depends on for one set: how
/// far its two filters move the samples, against each other and against what is
/// missing to the source.
#[derive(Clone, Copy, Default)]
struct GuidedStats {
  /// The larger boxes with themselves, both, and the smaller ones with
  /// themselves.
  auto: [i64; 3],
  cross: [i64; 2],
}

impl GuidedStats {
  fn add(&mut self, other: &Self) {
    for (sum, v) in self.auto.iter_mut().zip(other.auto) {
      *sum += v;
    }
    for (sum, v) in self.cross.iter_mut().zip(other.cross) {
      *sum += v;
    }
  }

  /// The squared error with these weights, less that without the filter, in
  /// some unit.
  fn error(&self, xqd: [i32; 2]) -> f64 {
    let one = f64::from(1 << SGRPROJ_PRJ_BITS);
    let [a, b] = [xqd[0], (1 << SGRPROJ_PRJ_BITS) - xqd[0] - xqd[1]]
      .map(|weight| f64::from(weight) / one);
    let [aa, ab, bb] = self.auto.map(|v| v as f64);
    let [ca, cb] = self.cross.map(|v| v as f64);
    a * (a * aa + 2. * (b * ab - ca)) + b * (b * bb - 2. * cb)
  }

  /// The weights of the set that leave the least error, and that error.
  fn solve(&self, set: usize) -> ([i8; 2], f64) {
    let one = f64::from(1 << SGRPROJ_PRJ_BITS);
    let [aa, ab, bb] = self.auto.map(|v| v as f64);
    let [ca, cb] = self.cross.map(|v| v as f64);
    let ratio = |a: f64, b: f64| if b == 0. { 0. } else { a / b };
    let strengths = SGRPROJ_PARAMS_S[set];
    let (larger, smaller) = match strengths {
      [0, _] => (0., ratio(cb, bb)),
      [_, 0] => (ratio(ca, aa), 0.),
      _ => {
        let det = aa * bb - ab * ab;
        (ratio(bb * ca - ab * cb, det), ratio(aa * cb - ab * ca, det))
      }
    };
    // Weights far out of range are cut off by the limits.
    let [larger, smaller] = [larger, smaller]
      .map(|weight| (weight * one).round().clamp(-1e6, 1e6) as i32);
    let mut limits: [(i32, i32); 2] = std::array::from_fn(|i| {
      (SGRPROJ_XQD_MIN[i].into(), SGRPROJ_XQD_MAX[i].into())
    });
    if strengths[0] == 0 {
      limits[0] = (0, 0);
    }
    if strengths[1] == 0 {
      // The decoder makes it up from the other weight, which ends here.
      limits[1].0 = limits[1].1;
    }
    let first = larger.clamp(limits[0].0, limits[0].1);
    let second = ((1 << SGRPROJ_PRJ_BITS) - first - smaller)
      .clamp(limits[1].0, limits[1].1);
    let mut xqd = [first, second];
    for step in STEPS {
      refine(&mut xqd, &limits, step, |&xqd| self.error(xqd));
    }
    (xqd.map(|v| v as i8), self.error(xqd))
  }
}

/// The set and the weights that leave the least error, by the statistics of
/// each set, and that error, less the one without the filter.
fn solve_guided(stats: &[GuidedStats; SETS]) -> (RestorationFilter, f64) {
  let mut best = (RestorationFilter::None, f64::INFINITY);
  for (set, stats) in stats.iter().enumerate() {
    let (xqd, error) = stats.solve(set);
    if error < best.1 {
      best = (RestorationFilter::SelfGuided { set: set as u8, xqd }, error);
    }
  }
  best.1 /= f64::from(1 << (2 * SGRPROJ_RST_BITS));
  best
}

/// Measures what the self-guided filter depends on in one cell after the other.
#[derive(Default)]
struct GuidedMeter {
  boxes: BoxSums,
  differences: [Vec<i32>; 2],
}

impl GuidedMeter {
  /// `source` has rows of `CELL`.
  fn measure(
    &mut self, cell: &PaddedCell, source: &[u16], bit_depth: usize,
  ) -> [GuidedStats; SETS] {
    self.boxes.measure(cell);
    let mut all = [GuidedStats::default(); SETS];
    for set in 0..SETS {
      let strengths = SGRPROJ_PARAMS_S[set];
      // Some sets have only the smaller boxes of another.
      if let [0, smaller] = strengths {
        let same =
          SGRPROJ_PARAMS_S[..set].iter().position(|s| s[1] == smaller);
        if let Some(same) = same {
          let GuidedStats { auto, cross } = all[same];
          all[set] =
            GuidedStats { auto: [0, 0, auto[2]], cross: [0, cross[1]] };
          continue;
        }
      }
      for (i, &strength) in strengths.iter().enumerate() {
        let out = &mut self.differences[i];
        if strength > 0 {
          self.boxes.difference(cell, i, strength, bit_depth, out);
        } else {
          out.clear();
          out.resize(CELL * cell.height, 0);
        }
      }
      let stats = &mut all[set];
      let [larger, smaller] = &self.differences;
      let moved = larger.chunks(CELL).zip(smaller.chunks(CELL));
      for (y, (source, (larger, smaller))) in
        source.chunks(CELL).zip(moved).enumerate()
      {
        let samples = cell.row(y).iter().zip(source);
        for ((&sample, &source), (&a, &b)) in
          samples.zip(larger.iter().zip(smaller))
        {
          let missing =
            (i32::from(source) - i32::from(sample)) << SGRPROJ_RST_BITS;
          let [a, b, missing] = [a, b, missing].map(i64::from);
          stats.auto[0] += a * a;
          stats.auto[1] += a * b;
          stats.auto[2] += b * b;
          stats.cross[0] += a * missing;
          stats.cross[1] += b * missing;
        }
      }
    }
    all
  }
}

/// The filters there are for a unit, each with the squared error it leaves.
#[derive(Clone, Copy, Debug, Default)]
struct UnitChoices {
  none: u64,
  wiener: (RestorationFilter, u64),
  self_guided: (RestorationFilter, u64),
}

impl UnitChoices {
  /// Those that filter, each with its error.
  fn filters(&mut self) -> [&mut (RestorationFilter, u64); 2] {
    [&mut self.wiener, &mut self.self_guided]
  }

  /// The filters that units of a plane of this type may name.
  fn of(
    &self, kind: RestorationType,
  ) -> impl Iterator<Item = (RestorationFilter, u64)> {
    let wiener =
      matches!(kind, RestorationType::Wiener | RestorationType::Switchable);
    let self_guided = matches!(
      kind,
      RestorationType::SelfGuided | RestorationType::Switchable
    );
    [
      Some((RestorationFilter::None, self.none)),
      wiener.then_some(self.wiener),
      self_guided.then_some(self.self_guided),
    ]
    .into_iter()
    .flatten()
  }
}

/// The squared error between two cells in rows of `CELL`.
fn squared_error(
  a: &[u16], b: &[u16], (width, height): (usize, usize),
) -> u64 {
  let rows = a.chunks(CELL).zip(b.chunks(CELL)).take(height);
  rows
    .map(|(a, b)| {
      let row = a[..width].iter().zip(&b[..width]);
      let sum: u32 = row.map(|(&a, &b)| u32::from(a.abs_diff(b)).pow(2)).sum();
      u64::from(sum)
    })
    .sum()
}

/// A plane before restoration, and its source.
struct PlaneInput<'a, T: Pixel> {
  deblocked: &'a Plane<T>,
  cdeffed: &'a Plane<T>,
  source: &'a PlaneRegion<'a, T>,
  luma: bool,
  bit_depth: usize,
  /// Whether the errors of the filters are those that the statistics give.
  by_stats: bool,
}

/// One cell with its source, and which unit of each size it is in.
struct CellInput {
  cell: PaddedCell,
  source: Vec<u16>,
  units: [usize; UNIT_SIZES.len()],
}

/// The samples of one unit of each size, added up.
struct UnitStats {
  wiener: WienerStats,
  guided: [GuidedStats; SETS],
}

impl<T: Pixel> PlaneInput<'_, T> {
  /// The source of a cell, in rows of `CELL`.
  fn source_of(&self, (x, y): (usize, usize), cell: &PaddedCell) -> Vec<u16> {
    let mut source = vec![0; CELL * cell.height];
    for (down, out) in source.chunks_mut(CELL).enumerate() {
      let row = &self.source[y + down][x..][..cell.width];
      for (out, &v) in out.iter_mut().zip(row) {
        *out = u16::cast_from(v);
      }
    }
    source
  }

  /// Filters a unit with what it may choose, for the errors to be exact.
  fn filter_unit(
    &self, grid: &UnitGrid, (row, col): (usize, usize),
    mut choices: UnitChoices,
  ) -> UnitChoices {
    let mut errors = [0; 2];
    let mut filter = CellFilter::default();
    for stripe in 0..grid.stripes() {
      if grid.row_of_stripe(stripe) != row {
        continue;
      }
      for across in 0..grid.cells_across() {
        if grid.col_of_cell(across) != col {
          continue;
        }
        let place = grid.cell(stripe, across);
        let cell = PaddedCell::new(self.deblocked, self.cdeffed, grid, &place);
        let source = self.source_of((place.x, place.y), &cell);
        let size = (cell.width, cell.height);
        for ((chosen, _), sum) in
          choices.filters().into_iter().zip(&mut errors)
        {
          if *chosen != RestorationFilter::None {
            let filtered = filter.run(&cell, *chosen, self.bit_depth);
            *sum += squared_error(filtered, &source, size);
          }
        }
      }
    }
    for ((chosen, error), sum) in choices.filters().into_iter().zip(errors) {
      if *chosen != RestorationFilter::None {
        *error = sum >> (2 * (self.bit_depth - 8));
      }
    }
    choices
  }

  /// The choices of the units in the unit of the largest size at this place,
  /// which each smaller one is in as a whole.
  fn measure(
    &self, grids: &[UnitGrid; UNIT_SIZES.len()], (row, col): (usize, usize),
  ) -> Vec<(usize, usize, UnitChoices)> {
    let bit_depth = self.bit_depth;
    let largest = &grids[0];
    let mut units: Vec<(usize, usize, UnitStats)> = Vec::new();
    let mut cells = Vec::new();
    let mut meter = GuidedMeter::default();
    for stripe in 0..largest.stripes() {
      if largest.row_of_stripe(stripe) != row {
        continue;
      }
      for across in 0..largest.cells_across() {
        if largest.col_of_cell(across) != col {
          continue;
        }
        let place = largest.cell(stripe, across);
        let cell =
          PaddedCell::new(self.deblocked, self.cdeffed, largest, &place);
        let source = self.source_of((place.x, place.y), &cell);
        let mut wiener = WienerStats::new();
        wiener.add(&cell, &source, bit_depth);
        let guided = meter.measure(&cell, &source, bit_depth);
        let units = std::array::from_fn(|size| {
          let grid = &grids[size];
          let unit =
            grid.row_of_stripe(stripe) * grid.cols + grid.col_of_cell(across);
          let known =
            units.iter().position(|&(s, u, _)| (s, u) == (size, unit));
          let at = known.unwrap_or_else(|| {
            let stats = UnitStats {
              wiener: WienerStats::new(),
              guided: [GuidedStats::default(); SETS],
            };
            units.push((size, unit, stats));
            units.len() - 1
          });
          let stats = &mut units[at].2;
          stats.add(&wiener, &guided);
          at
        });
        cells.push(CellInput { cell, source, units });
      }
    }

    // What the statistics say that the filters of each unit take off its error.
    let mut gains = Vec::with_capacity(units.len());
    let mut choices: Vec<_> = units
      .iter()
      .map(|(size, unit, stats)| {
        let taps = stats.wiener.solve(self.luma);
        let (guided, gain) = solve_guided(&stats.guided);
        if self.by_stats {
          gains.push([stats.wiener.gain(taps), gain]);
        }
        let choices = UnitChoices {
          none: 0,
          wiener: (RestorationFilter::Wiener(taps), 0),
          self_guided: (guided, 0),
        };
        (*size, *unit, choices)
      })
      .collect();
    let mut filter = CellFilter::default();
    for CellInput { cell, source, units } in &cells {
      let size = (cell.width, cell.height);
      let mut error = |chosen| {
        squared_error(filter.run(cell, chosen, bit_depth), source, size)
      };
      let none = error(RestorationFilter::None);
      for &unit in units {
        let choices = &mut choices[unit].2;
        choices.none += none;
        if self.by_stats {
          continue;
        }
        choices.wiener.1 += error(choices.wiener.0);
        choices.self_guided.1 += error(choices.self_guided.0);
      }
    }
    for ((_, _, choices), gains) in choices.iter_mut().zip(gains) {
      let none = choices.none;
      for (choice, gain) in choices.filters().into_iter().zip(gains) {
        *choice = if gain < 0. {
          // The conversion saturates at zero.
          (choice.0, (none as f64 + gain) as u64)
        } else {
          (RestorationFilter::None, none)
        };
      }
    }
    // Errors are compared on the scale of 8 bits.
    let shift = 2 * (bit_depth - 8);
    for (_, _, choices) in &mut choices {
      for error in
        [&mut choices.none, &mut choices.wiener.1, &mut choices.self_guided.1]
      {
        *error >>= shift;
      }
    }
    choices
  }
}

impl UnitStats {
  fn add(&mut self, wiener: &WienerStats, guided: &[GuidedStats; SETS]) {
    for (sum, v) in self.wiener.cross.iter_mut().zip(&wiener.cross) {
      *sum += v;
    }
    for (sum, v) in self.wiener.auto.iter_mut().zip(&wiener.auto) {
      *sum += v;
    }
    for (sum, stats) in self.guided.iter_mut().zip(guided) {
      sum.add(stats);
    }
  }
}

/// What this error and these bits cost, in eighths of a bit.
const fn cost(error: u64, eighths: u64, rd_mult: u64) -> u64 {
  error * 2048 * 8 + eighths * rd_mult
}

/// Chooses the filters of the units in the order they are written, `tiles`
/// being the superblocks of each tile, and returns what they cost.
fn choose_units(
  units: &[UnitChoices], grid: &UnitGrid, pli: usize, kind: RestorationType,
  tiles: &[Vec<SuperBlockOffset>], rd_mult: u64,
) -> (u64, Vec<RestorationFilter>) {
  let mut filters = vec![RestorationFilter::None; units.len()];
  let mut total = 0;
  for superblocks in tiles {
    let mut coder = RestorationCoder::new();
    for unit in superblocks.iter().flat_map(|&sbo| grid.named_by(sbo)) {
      let mut best: Option<(u64, RestorationFilter, RestorationCoder)> = None;
      for (filter, error) in units[unit].of(kind) {
        let mut after = coder.clone();
        let mut w = WriterCounter::new();
        let before = w.tell_frac();
        after.write(&mut w, pli, kind, filter);
        let bits = u64::from(w.tell_frac() - before);
        let cost = cost(error, bits, rd_mult);
        if best.as_ref().is_none_or(|(least, ..)| cost < *least) {
          best = Some((cost, filter, after));
        }
      }
      if let Some((cost, filter, after)) = best {
        total += cost;
        filters[unit] = filter;
        coder = after;
      }
    }
  }
  (total, filters)
}

/// The best restoration of a plane with units of one size, and its cost.
fn choose_plane(
  units: &[UnitChoices], grid: UnitGrid, pli: usize,
  tiles: &[Vec<SuperBlockOffset>], rd_mult: u64,
) -> (u64, PlaneRestoration) {
  let none = cost(units.iter().map(|unit| unit.none).sum(), 0, rd_mult);
  let kind = RestorationType::None;
  let mut best = (none, PlaneRestoration { kind, grid, filters: Vec::new() });
  for kind in [
    RestorationType::Wiener,
    RestorationType::SelfGuided,
    RestorationType::Switchable,
  ] {
    let (cost, filters) =
      choose_units(units, &grid, pli, kind, tiles, rd_mult);
    let used = filters.iter().any(|&f| f != RestorationFilter::None);
    if used && cost < best.0 {
      best = (cost, PlaneRestoration { kind, grid, filters });
    }
  }
  best
}

/// Chooses the restoration of a frame. `deblocked` is its reconstruction before
/// CDEF, and `cdeffed` what CDEF makes of it.
pub(crate) fn search<T: Pixel>(
  fi: &FrameInvariants<T>, deblocked: &Frame<T>, cdeffed: &Frame<T>,
  source: &Tile<'_, T>,
) -> FrameRestoration {
  #[cfg(test)]
  if let Some((kind, sizes)) = FORCED_RESTORATION.get() {
    return forced(fi, kind, sizes);
  }
  let ti = &fi.sequence.tiling;
  let across =
    |i: usize, tile: usize, all: usize| i * tile..((i + 1) * tile).min(all);
  let tiles: Vec<Vec<_>> = (0..ti.rows * ti.cols)
    .map(|i| {
      let columns = across(i % ti.cols, ti.tile_width_sb, fi.sb_width);
      across(i / ti.cols, ti.tile_height_sb, fi.sb_height)
        .flat_map(|y| columns.clone().map(move |x| SuperBlockOffset { x, y }))
        .collect()
    })
    .collect();
  let rd_mult = rd_mult(fi.base_q_idx, fi.sequence.bit_depth);

  let by_stats = fi.config.speed_settings.restoration_by_stats;
  let input_of = |pli: usize| PlaneInput {
    deblocked: &deblocked.planes[pli],
    cdeffed: &cdeffed.planes[pli],
    source: &source.planes[pli],
    luma: pli == 0,
    bit_depth: fi.sequence.bit_depth,
    by_stats,
  };

  // The best of each size, by plane, and what its units chose from.
  type Sizes<V> = [V; UNIT_SIZES.len()];
  type Best = Sizes<(u64, PlaneRestoration)>;
  let planes: Vec<(Best, Sizes<Vec<UnitChoices>>)> = (0..plane_count(fi))
    .map(|pli| {
      let input = input_of(pli);
      let grids = UNIT_SIZES.map(|size| UnitGrid::new(fi, pli, size));
      let measure = |i: usize| {
        input.measure(&grids, (i / grids[0].cols, i % grids[0].cols))
      };
      let count = grids[0].rows * grids[0].cols;
      let measured: Vec<_> = if fi.config.serial {
        (0..count).map(measure).collect()
      } else {
        (0..count).into_par_iter().map(measure).collect()
      };
      let mut units =
        grids.map(|grid| vec![UnitChoices::default(); grid.rows * grid.cols]);
      for (size, unit, choices) in measured.into_iter().flatten() {
        units[size][unit] = choices;
      }
      let best = std::array::from_fn(|size| {
        choose_plane(&units[size], grids[size], pli, &tiles, rd_mult)
      });
      (best, units)
    })
    .collect();

  // The sizes of luma and of chroma that go together.
  let halves = fi.sequence.chroma_sampling.get_decimation() == Some((1, 1));
  let sizes = (0..UNIT_SIZES.len())
    .flat_map(|luma| [(luma, luma), (luma, luma + 1)])
    .filter(|&(luma, chroma)| {
      luma == chroma || (halves && chroma < UNIT_SIZES.len())
    });
  let size_of = |pli: usize, (luma, chroma): (usize, usize)| {
    if pli == 0 {
      luma
    } else {
      chroma
    }
  };
  let best = sizes.min_by_key(|&sizes| {
    let cost =
      |(pli, (plane, _)): (usize, &(Best, _))| plane[size_of(pli, sizes)].0;
    planes.iter().enumerate().map(cost).sum::<u64>()
  });
  let best = best.unwrap_or((0, 0));
  let chosen = |(pli, (mut plane, units)): (usize, (Best, Sizes<Vec<_>>))| {
    let size = size_of(pli, best);
    let plane = std::mem::take(&mut plane[size].1);
    if !by_stats || plane.kind == RestorationType::None {
      return plane;
    }
    #[cfg(test)]
    PLANES_BY_STATS.set(PLANES_BY_STATS.get() + 1);
    // Now that the size is known its units are filtered.
    let (input, grid, units) = (input_of(pli), plane.grid, &units[size]);
    let filter = |i: usize| {
      input.filter_unit(&grid, (i / grid.cols, i % grid.cols), units[i])
    };
    let units: Vec<_> = if fi.config.serial {
      (0..units.len()).map(filter).collect()
    } else {
      (0..units.len()).into_par_iter().map(filter).collect()
    };
    choose_plane(&units, grid, pli, &tiles, rd_mult).1
  };
  FrameRestoration {
    planes: planes.into_iter().enumerate().map(chosen).collect(),
  }
}

#[cfg(test)]
thread_local! {
  /// How many planes this thread chose the unit size of by statistics, and then
  /// filtered.
  pub(crate) static PLANES_BY_STATS: std::cell::Cell<usize> =
    const { std::cell::Cell::new(0) };

  /// What this thread restores frames with in place of what a search finds:
  /// planes of this type, with units of these sizes in luma and chroma.
  pub(crate) static FORCED_RESTORATION:
    std::cell::Cell<Option<(RestorationType, [usize; 2])>> =
    const { std::cell::Cell::new(None) };
}

/// Filters from all over their range, whatever they do to the picture.
#[cfg(test)]
fn forced<T: Pixel>(
  fi: &FrameInvariants<T>, kind: RestorationType, sizes: [usize; 2],
) -> FrameRestoration {
  let mut state = 0x2545_f491_u32;
  let mut within = |low: i8, high: i8| {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    let (low, high) = (i32::from(low), i32::from(high));
    // Every fourth is an end of the range.
    let v = match state >> 8 & 7 {
      0 => low,
      1 => high,
      _ => low + (state >> 12) as i32 % (high - low + 1),
    };
    v as i8
  };
  let plane = |pli: usize| {
    let grid = UnitGrid::new(fi, pli, sizes[usize::from(pli > 0)]);
    let filters = (0..grid.rows * grid.cols).map(|_| {
      let kinds: &[_] = match kind {
        RestorationType::None => &[0],
        RestorationType::Wiener => &[0, 1, 1, 1],
        RestorationType::SelfGuided => &[0, 2, 2, 2],
        RestorationType::Switchable => &[0, 1, 1, 2, 2],
      };
      match kinds[within(0, kinds.len() as i8 - 1) as usize] {
        0 => RestorationFilter::None,
        1 => RestorationFilter::Wiener([(); 2].map(|()| {
          let mut taps = [0; 3];
          for i in usize::from(pli > 0)..3 {
            taps[i] = within(WIENER_TAPS_MIN[i], WIENER_TAPS_MAX[i]);
          }
          taps
        })),
        _ => {
          let set = within(0, SETS as i8 - 1) as u8;
          let mut xqd =
            [0, 1].map(|i| within(SGRPROJ_XQD_MIN[i], SGRPROJ_XQD_MAX[i]));
          match SGRPROJ_PARAMS_S[usize::from(set)] {
            [0, _] => xqd[0] = 0,
            [_, 0] => xqd[1] = SGRPROJ_XQD_MAX[1],
            _ => {}
          }
          RestorationFilter::SelfGuided { set, xqd }
        }
      }
    });
    let filters = filters.collect();
    PlaneRestoration { kind, grid, filters }
  };
  FrameRestoration { planes: (0..plane_count(fi)).map(plane).collect() }
}

#[cfg(test)]
mod test {
  use super::*;

  /// Noise around the middle of 10 bits.
  fn noise(count: usize) -> Vec<u16> {
    let mut state = 0x2545_f491_u32;
    let next = || {
      state ^= state << 13;
      state ^= state >> 17;
      state ^= state << 5;
      (350 + (state >> 8) % 300) as u16
    };
    std::iter::repeat_with(next).take(count).collect()
  }

  fn cells(
    plane: &Plane<u16>, size: (usize, usize),
  ) -> impl Iterator<Item = PaddedCell> + use<'_> {
    let grid = UnitGrid::of_plane(size, (0, 0), 64);
    (0..grid.stripes())
      .flat_map(move |s| (0..grid.cells_across()).map(move |a| (s, a)))
      .map(move |(s, a)| {
        PaddedCell::new(plane, plane, &grid, &grid.cell(s, a))
      })
  }

  #[test]
  fn statistics_are_the_products_under_the_taps() {
    // The second cell is narrower than the filter.
    let size = (69, 20);
    let plane = Plane::from_slice(&noise(size.0 * size.1), size.0);
    for cell in cells(&plane, size) {
      let source = noise(CELL * cell.height);
      let mut stats = WienerStats::new();
      stats.add(&cell, &source, 10);
      let centered = |v: u16| i64::from(v) - 512;
      let under = |t: usize, y: usize, x: usize| {
        centered(cell.padded_row(y + t / TAPS)[x + t % TAPS])
      };
      let places =
        || (0..cell.height).flat_map(|y| (0..cell.width).map(move |x| (y, x)));
      for a in 0..AREA {
        let cross: i64 = places()
          .map(|(y, x)| under(a, y, x) * centered(source[y * CELL + x]))
          .sum();
        assert_eq!(stats.cross[a], cross, "tap {a}");
        for b in a..AREA {
          let auto: i64 =
            places().map(|(y, x)| under(a, y, x) * under(b, y, x)).sum();
          assert_eq!(stats.auto[a * AREA + b], auto, "taps {a} and {b}");
        }
      }
    }
  }

  /// A source that is a filter of the samples gives that filter.
  #[test]
  fn the_filter_of_a_source_is_found() {
    let size = (128, 120);
    let plane = Plane::from_slice(&noise(size.0 * size.1), size.0);
    for (taps, luma) in [
      ([[3, -7, 15], [3, -7, 15]], true),
      ([[1, -9, 30], [6, 2, -4]], true),
      ([[0, 5, 21], [0, -14, 9]], false),
      ([[0; 3], [0; 3]], false),
    ] {
      let mut stats = WienerStats::new();
      let mut filter = CellFilter::default();
      for cell in cells(&plane, size) {
        let source = filter.run(&cell, RestorationFilter::Wiener(taps), 10);
        stats.add(&cell, source, 10);
      }
      assert_eq!(stats.solve(luma), taps);
    }
  }

  /// Without texture any filter is as good, and with taps out of range the
  /// nearest are taken.
  #[test]
  fn taps_stay_in_range() {
    let check = |source: Vec<u16>, samples: &[u16]| {
      let plane = Plane::from_slice(samples, 64);
      let mut stats = WienerStats::new();
      for cell in cells(&plane, (64, 56)) {
        stats.add(&cell, &source, 10);
      }
      for luma in [true, false] {
        for taps in stats.solve(luma) {
          assert!(luma || taps[0] == 0, "{taps:?}");
          for (i, tap) in taps.into_iter().enumerate() {
            assert!((WIENER_TAPS_MIN[i]..=WIENER_TAPS_MAX[i]).contains(&tap));
          }
        }
      }
    };
    check(vec![700; 64 * 56], &[400; 64 * 56]);
    let samples = noise(64 * 56);
    let mirrored = samples.iter().map(|&v| 1000 - v).collect();
    check(mirrored, &samples);
  }

  #[test]
  fn equations_are_solved_in_any_order() {
    let mut rows = [[0., 2., 1., 8.], [1., 1., 1., 6.], [2., 0., -1., -1.]];
    let solved = solve_linear(&mut rows, 0).unwrap();
    for (found, expected) in solved.into_iter().zip([0.75, 2.75, 2.5]) {
      assert!((found - expected).abs() < 1e-9, "{solved:?}");
    }
    let mut rows = [[9., 2., 1., 8.], [9., 1., 1., 5.]];
    let solved = solve_linear(&mut rows, 1).unwrap();
    for (found, expected) in solved.into_iter().zip([0., 3., 2.]) {
      assert!((found - expected).abs() < 1e-9, "{solved:?}");
    }
    let mut rows = [[1., 2., 1., 8.], [2., 4., 2., 6.], [2., 0., -1., -1.]];
    assert!(solve_linear(&mut rows, 0).is_none());
  }

  /// The set and the weights a source was made with leave no less error than
  /// those that are found.
  #[test]
  fn self_guided_weights_are_found() {
    let size = (64, 56);
    // As faint as what these filters are for.
    let faint: Vec<_> =
      noise(size.0 * size.1).into_iter().map(|v| 500 + v % 24).collect();
    let plane = Plane::from_slice(&faint, size.0);
    let cell = cells(&plane, size).next().unwrap();
    let mut filter = CellFilter::default();
    for (set, xqd) in
      [(0, [-20, 60]), (7, [31, 95]), (11, [0, 70]), (14, [-50, 95])]
    {
      let made = RestorationFilter::SelfGuided { set, xqd };
      let source = filter.run(&cell, made, 10).to_vec();
      let stats = GuidedMeter::default().measure(&cell, &source, 10);
      let (found, gain) = solve_guided(&stats);
      let left = squared_error(filter.run(&cell, found, 10), &source, size);
      let before = squared_error(
        filter.run(&cell, RestorationFilter::None, 10),
        &source,
        size,
      );
      assert!(before > 0 && left * 100 <= before, "{found:?} for {made:?}");
      let error = |filter| match filter {
        RestorationFilter::SelfGuided { set, xqd } => {
          stats[usize::from(set)].error(xqd.map(i32::from))
        }
        _ => unreachable!(),
      };
      assert!(error(found) <= error(made), "{found:?} for {made:?}");
      // The samples are rounded, which the statistics leave out. That is a
      // twelfth of a squared level for each.
      let modelled = before as f64 + gain;
      let off = (modelled - left as f64).abs();
      assert!(off <= (size.0 * size.1) as f64 / 8., "{modelled} for {left}");
    }
  }

  /// Where the source is a Wiener filter of the picture, units of each size
  /// have that filter, and it leaves nothing.
  #[test]
  fn units_of_each_size_are_measured() {
    let size = (331, 205);
    let plane = Plane::from_slice(&noise(size.0 * size.1), size.0);
    let taps = [[2, -9, 24], [4, 3, -6]];
    let made = RestorationFilter::Wiener(taps);
    let grids = UNIT_SIZES.map(|unit| UnitGrid::of_plane(size, (0, 0), unit));
    let mut samples = vec![0; size.0 * size.1];
    let mut filter = CellFilter::default();
    for stripe in 0..grids[0].stripes() {
      for across in 0..grids[0].cells_across() {
        let place = grids[0].cell(stripe, across);
        let cell = PaddedCell::new(&plane, &plane, &grids[0], &place);
        let rows = filter.run(&cell, made, 10).chunks(CELL);
        for (y, row) in rows.enumerate() {
          let at = (place.y + y) * size.0 + place.x;
          samples[at..at + cell.width].copy_from_slice(&row[..cell.width]);
        }
      }
    }
    let source = Plane::from_slice(&samples, size.0);
    let input = PlaneInput {
      deblocked: &plane,
      cdeffed: &plane,
      source: &source.as_region(),
      luma: true,
      bit_depth: 10,
      by_stats: false,
    };
    let mut found = grids.map(|grid| vec![0; grid.rows * grid.cols]);
    for row in 0..grids[0].rows {
      for col in 0..grids[0].cols {
        for (of, unit, choices) in input.measure(&grids, (row, col)) {
          found[of][unit] += 1;
          assert_eq!(choices.wiener, (made, 0), "size {of}, unit {unit}");
          assert!(choices.none > 0);
        }
      }
    }
    assert!(found.iter().flatten().all(|&n| n == 1), "{found:?}");
  }

  /// The errors that the statistics give are close to those of the filtered
  /// units, which `filter_unit` finds again.
  #[test]
  fn statistics_give_the_errors_of_the_filters() {
    let size = (331, 205);
    let count = size.0 * size.1;
    // A slope with faint noise, and a source that has less of it.
    let slope = |i: usize| 300 + (i % size.0 + i / size.0) as u16 / 2;
    let samples: Vec<_> = noise(count)
      .iter()
      .enumerate()
      .map(|(i, v)| slope(i) + v % 48)
      .collect();
    let cleaner: Vec<_> = samples
      .iter()
      .enumerate()
      .map(|(i, v)| slope(i) + (v - slope(i)) / 2 + 12)
      .collect();
    let plane = Plane::from_slice(&samples, size.0);
    let source = Plane::from_slice(&cleaner, size.0);
    let source = source.as_region();
    let of = |by_stats| PlaneInput {
      deblocked: &plane,
      cdeffed: &plane,
      source: &source,
      luma: true,
      bit_depth: 10,
      by_stats,
    };
    let grids = UNIT_SIZES.map(|unit| UnitGrid::of_plane(size, (0, 0), unit));
    let mut seen = 0;
    let mut off_by = [0; UNIT_SIZES.len()];
    for row in 0..grids[0].rows {
      for col in 0..grids[0].cols {
        let modelled = of(true).measure(&grids, (row, col));
        let filtered = of(false).measure(&grids, (row, col));
        assert_eq!(modelled.len(), filtered.len());
        for (a, b) in modelled.into_iter().zip(filtered) {
          let ((size, unit, mut a), (b_size, b_unit, mut b)) = (a, b);
          assert_eq!((size, unit, a.none), (b_size, b_unit, b.none));
          let place = (unit / grids[size].cols, unit % grids[size].cols);
          let mut again = of(true).filter_unit(&grids[size], place, a);
          for ((a, again), b) in
            a.filters().into_iter().zip(again.filters()).zip(b.filters())
          {
            assert_eq!((a.0, &again), (b.0, &b));
            let off = a.1.abs_diff(b.1);
            // Rounding is a twelfth of a squared level of 10 bits for each
            // sample, and these are on the scale of 8 bits.
            off_by[size] += off;
            seen += 1;
          }
        }
      }
    }
    assert!(seen > 2 * grids[2].rows * grids[2].cols);
    // Both filters of every unit.
    let most = 2 * count as u64 / 8 / 16;
    assert!(off_by.iter().all(|&off| off <= most), "{off_by:?} over {most}");
  }

  /// A filter is named where it saves more than its bits cost.
  #[test]
  fn units_have_the_filters_that_pay() {
    let grid = UnitGrid::of_plane((192, 64), (0, 0), 64);
    let wiener = RestorationFilter::Wiener([[4, -6, 20], [2, -8, 11]]);
    let guided = RestorationFilter::SelfGuided { set: 2, xqd: [-20, 40] };
    let unit = |none, a, b| UnitChoices {
      none,
      wiener: (wiener, a),
      self_guided: (guided, b),
    };
    let units = [unit(900, 100, 400), unit(50, 60, 70), unit(900, 500, 100)];
    let tiles = [(0..3).map(|x| SuperBlockOffset { x, y: 0 }).collect()];
    let (_, plane) = choose_plane(&units, grid, 0, &tiles, 1);
    assert_eq!(plane.kind, RestorationType::Switchable);
    assert_eq!(plane.filters, [wiener, RestorationFilter::None, guided]);
    let (cost, plane) = choose_plane(&units, grid, 0, &tiles, 1 << 24);
    assert_eq!(plane.kind, RestorationType::None);
    assert_eq!(cost, 1850 * 2048 * 8);
    // A plane whose units have one kind of filter says so.
    let units = [unit(900, 100, 400); 3];
    let (_, plane) = choose_plane(&units, grid, 0, &tiles, 1);
    assert_eq!(plane.kind, RestorationType::Wiener);
  }
}
