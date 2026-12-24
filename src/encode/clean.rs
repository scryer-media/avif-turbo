// SPDX-License-Identifier: BSD-3-Clause
//
// Derived from the `ravif` crate, version 0.13.0
// (https://github.com/kornelski/cavif-rs), `src/dirtyalpha.rs`.
//
// Copyright (c) 2020, Kornel
//
// Changes made here:
// - The clean-up runs row by row, holding three rows, instead of building two
//   whole-image copies.
// - The pixels are handed over with each call, as planes or as RGBA8, and need
//   not be all of the picture, so that a row may go once the clean-up has given
//   it. The background is found in a pass of its own.
// - The rows held are copies with their first and last pixel repeated. Sums
//   over a neighbourhood are made of sums over its columns, and rows that are
//   opaque, or transparent like those next to them, skip them.
// - The `imgref`, `rgb` and `loop9` crates are not used.

//! Smooths the colour under transparent pixels before a translucent picture
//! is encoded.

#[cfg(test)]
pub(super) mod reference;

/// Smooths the colour under transparent pixels so it costs fewer bits.
/// Each pixel that is not opaque first takes the colour of its visible
/// neighbours, weighted toward the more transparent ones (or, with none,
/// the average colour of the partly transparent pixels that border full
/// transparency), then a 3x3 box blur. A partly transparent pixel moves
/// only as far as its premultiplied value allows. Rows of the bled image are
/// built three at a time instead of as whole-image copies. Neighbourhoods are
/// 3x3 with edge pixels repeated. Alpha is never changed, so it is always read
/// from the source.
pub(super) struct Cleaner {
    height: usize,
    background: [u8; 3],
    /// The pixels around the last row of `bled`.
    near: Near,
    /// Bled rows `y - 1`, `y` and `y + 1`, clamped to the image.
    bled: [Row; 3],
    /// Sums over the three rows of each column.
    columns: Vec<[u32; 4]>,
    out: Vec<[u8; 4]>,
}

/// Some rows of a picture.
pub(super) struct Pixels<'a> {
    /// The red, green, blue and alpha samples, with the distance between the
    /// rows of each.
    pub channels: [(&'a [u8], usize); 4],
    /// The distance between the samples of a row.
    pub step: usize,
    /// The row these start with.
    pub first: usize,
}

/// A row of pixels between copies of its first and its last.
#[derive(Clone)]
struct Row {
    px: Vec<[u8; 4]>,
    alpha: Alpha,
    /// All pixels are the background.
    blank: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Alpha {
    /// All pixels are opaque.
    Opaque,
    /// All pixels are fully transparent.
    Clear,
    /// Those that are neither are among others.
    Mixed,
}

impl Row {
    fn new(width: usize) -> Self {
        Self {
            px: vec![[0; 4]; width + 2],
            alpha: Alpha::Mixed,
            blank: false,
        }
    }

    fn load(&mut self, pixels: &Pixels<'_>, y: usize) {
        let width = self.px.len() - 2;
        let row = pixels.channels.map(|(samples, stride)| {
            let row = &samples[(y - pixels.first) * stride..];
            &row[..(width - 1) * pixels.step + 1]
        });
        let step = pixels.step;
        let out = &mut self.px[1..=width];
        let (mut all, mut any) = (255, 0);
        if step == 1 {
            let [r, g, b, a] = row;
            let samples = r.iter().zip(g).zip(b).zip(a);
            for (px, (((&r, &g), &b), &a)) in out.iter_mut().zip(samples) {
                *px = [r, g, b, a];
            }
        } else {
            let samples = row.map(|row| row.chunks(step));
            let [r, g, b, a] = samples;
            for (px, (((r, g), b), a)) in out.iter_mut().zip(r.zip(g).zip(b).zip(a)) {
                *px = [r[0], g[0], b[0], a[0]];
            }
        }
        for px in out {
            all &= px[3];
            any |= px[3];
        }
        self.alpha = match (all, any) {
            (255, _) => Alpha::Opaque,
            (_, 0) => Alpha::Clear,
            _ => Alpha::Mixed,
        };
        self.repeat_ends();
    }

    fn repeat_ends(&mut self) {
        let width = self.px.len() - 2;
        self.px[0] = self.px[1];
        self.px[width + 1] = self.px[width];
    }
}

/// A row of the picture and the two next to it, clamped to the picture.
struct Near {
    rows: [Row; 3],
    height: usize,
}

impl Near {
    /// The first row, for which `pixels` has it and the second.
    fn new(pixels: &Pixels<'_>, width: usize, height: usize) -> Self {
        let mut first = Row::new(width);
        first.load(pixels, 0);
        let mut second = first.clone();
        second.load(pixels, 1.min(height - 1));
        Self {
            rows: [first.clone(), first, second],
            height,
        }
    }

    /// Goes on to row `y`, the next. Only the row below it is read.
    fn advance(&mut self, pixels: &Pixels<'_>, y: usize) {
        self.rows.rotate_left(1);
        if y + 1 < self.height {
            self.rows[2].load(pixels, y + 1);
        } else {
            let [_, row, below] = &mut self.rows;
            below.clone_from(row);
        }
    }

    fn all(&self, alpha: Alpha) -> bool {
        self.rows.iter().all(|row| row.alpha == alpha)
    }
}

/// Looks for the colour that pixels without a visible neighbour get.
#[derive(Default)]
pub(super) struct Background {
    near: Option<Near>,
    sum: [u64; 3],
    weights: u64,
}

impl Background {
    /// Takes row `y` of a picture, in order. `pixels` has the row below it, and
    /// for the first also that.
    pub fn add_row(&mut self, pixels: &Pixels<'_>, y: usize, width: usize, height: usize) {
        if let Some(near) = &mut self.near {
            near.advance(pixels, y);
        }
        let near = (self.near).get_or_insert_with(|| Near::new(pixels, width, height));
        let [above, row, below] = &near.rows;
        if row.alpha != Alpha::Mixed {
            return;
        }
        let around = above.px.windows(3).zip(row.px.windows(3));
        for ((above, row), below) in around.zip(below.px.windows(3)) {
            let px = row[1];
            if px[3] == 0 || px[3] == 255 {
                continue;
            }
            if [above, row, below].into_iter().flatten().any(|n| n[3] == 0) {
                let weight = 256 - u64::from(px[3]);
                self.weights += weight;
                for c in 0..3 {
                    self.sum[c] += u64::from(px[c]) * weight;
                }
            }
        }
    }

    /// `None` when the colour is left as it is: no partly transparent pixel
    /// touches a fully transparent one.
    pub fn color(&self) -> Option<[u8; 3]> {
        (self.weights != 0).then(|| self.sum.map(|c| (c / self.weights) as u8))
    }
}

impl Cleaner {
    /// `pixels` has the first three rows, or all there are. `background` is what
    /// [`Background`] found in all of them.
    pub fn new(pixels: &Pixels<'_>, background: [u8; 3], width: usize, height: usize) -> Self {
        let mut cleaner = Self {
            height,
            background,
            near: Near::new(pixels, width, height),
            bled: [(); 3].map(|()| Row::new(width)),
            columns: vec![[0; 4]; width + 2],
            out: vec![[0; 4]; width],
        };
        cleaner.bleed_row();
        cleaner.bled[1] = cleaner.bled[2].clone();
        cleaner.bled[0] = cleaner.bled[2].clone();
        if height > 1 {
            cleaner.near.advance(pixels, 1);
            cleaner.bleed_row();
        }
        cleaner
    }

    /// Writes the last row of `bled`: the one `near` is at, with each
    /// transparent pixel's colour bled in from its visible neighbours.
    fn bleed_row(&mut self) {
        let [r, g, b] = self.background;
        let blank = [r, g, b, 0];
        let row = &self.near.rows[1];
        let out = &mut self.bled[2];
        out.alpha = row.alpha;
        out.blank = self.near.all(Alpha::Clear);
        if row.alpha == Alpha::Opaque {
            out.px.copy_from_slice(&row.px);
            return;
        }
        if out.blank {
            out.px.fill(blank);
            return;
        }
        // Red, green and blue by weight, and the weight.
        let [above, row, below] = self.near.rows.each_ref().map(|row| &row.px);
        let rows = above.iter().zip(row).zip(below);
        for (column, ((above, row), below)) in self.columns.iter_mut().zip(rows) {
            let [above, row, below] = [above, row, below].map(|&[r, g, b, alpha]| {
                let weight = if alpha == 0 {
                    0
                } else {
                    256 - u32::from(alpha)
                };
                [
                    u32::from(r) * weight,
                    u32::from(g) * weight,
                    u32::from(b) * weight,
                    weight,
                ]
            });
            *column = std::array::from_fn(|c| above[c] + row[c] + below[c]);
        }
        let width = out.px.len() - 2;
        let columns = self.columns.windows(3);
        for ((out, &px), columns) in out.px[1..=width].iter_mut().zip(&row[1..]).zip(columns) {
            *out = px;
            if px[3] == 255 {
                continue;
            }
            let [r, g, b, weight]: [u32; 4] =
                std::array::from_fn(|c| columns[0][c] + columns[1][c] + columns[2][c]);
            if weight == 0 {
                *out = blank;
                continue;
            }
            // The numbers are below 2^20 and the quotient below 2^8, so that
            // rounding never takes it to the next whole number.
            let mean = [r, g, b].map(|c| (c as f32 / weight as f32) as u8);
            let [r, g, b] = keep_premultiplied(mean, [px[0], px[1], px[2]], px[3]);
            *out = [r, g, b, px[3]];
        }
        out.repeat_ends();
    }

    /// Row `y` of the bled image, box-blurred under transparent pixels, with
    /// its alpha. Rows are asked for in order, starting at 0. After the first,
    /// only the second below it is read from `pixels`.
    pub fn row(&mut self, pixels: &Pixels<'_>, y: usize) -> &[[u8; 4]] {
        if y > 0 {
            self.bled.rotate_left(1);
            if y + 1 < self.height {
                self.near.advance(pixels, y + 1);
                self.bleed_row();
            } else {
                let [_, row, below] = &mut self.bled;
                below.clone_from(row);
            }
        }
        let [above, row, below] = &self.bled;
        let width = self.out.len();
        self.out.copy_from_slice(&row.px[1..=width]);
        if row.alpha == Alpha::Opaque || (above.blank && row.blank && below.blank) {
            return &self.out;
        }
        let rows = above.px.iter().zip(&row.px).zip(&below.px);
        for (column, ((above, row), below)) in self.columns.iter_mut().zip(rows) {
            *column = std::array::from_fn(|c| {
                u32::from(above[c]) + u32::from(row[c]) + u32::from(below[c])
            });
        }
        for (out, columns) in self.out.iter_mut().zip(self.columns.windows(3)) {
            let px = *out;
            if px[3] == 255 {
                continue;
            }
            let mean = std::array::from_fn(|c| {
                ((columns[0][c] + columns[1][c] + columns[2][c]) / 9) as u8
            });
            let [r, g, b] = keep_premultiplied(mean, [px[0], px[1], px[2]], px[3]);
            *out = [r, g, b, px[3]];
        }
        &self.out
    }
}

/// A fully transparent pixel takes `avg`; a partly transparent one moves
/// toward it only as far as premultiplied rounding hides.
fn keep_premultiplied(avg: [u8; 3], px: [u8; 3], alpha: u8) -> [u8; 3] {
    if alpha == 0 {
        return avg;
    }
    std::array::from_fn(|c| {
        let (low, high) = premultiplied_minmax(px[c], alpha);
        avg[c].max(low).min(high)
    })
}

/// The range a colour value may take at a given alpha while it still
/// premultiplies to about the same stored value.
fn premultiplied_minmax(px: u8, alpha: u8) -> (u8, u8) {
    let alpha = u16::from(alpha);
    let rounded = u16::from(px) * alpha / 255 * 255;
    let low = ((rounded + 16) / alpha) as u8;
    let high = ((rounded + 239) / alpha) as u8;
    (low.min(px), high.max(px))
}
