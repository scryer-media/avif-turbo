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
// - The pixels are borrowed planes, handed over with each call, so that a row
//   may be overwritten once the clean-up has given it.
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
    width: usize,
    height: usize,
    background: [u8; 3],
    /// Bled rows `y - 1`, `y` and `y + 1`, clamped to the image.
    bled: [Vec<[u8; 3]>; 3],
    out: Vec<[u8; 3]>,
}

/// Red, green, blue and alpha as planes, with the distance between the rows
/// of each. They start with the first row to clean.
pub(super) struct Pixels<'a>(pub [(&'a [u8], usize); 4]);

impl Pixels<'_> {
    fn at(&self, x: usize, y: usize) -> [u8; 4] {
        self.0.map(|(plane, stride)| plane[y * stride + x])
    }
}

impl Cleaner {
    /// `None` when the colour is left as it is: no partly transparent pixel
    /// touches a fully transparent one.
    pub fn new(pixels: &Pixels<'_>, width: usize, height: usize) -> Option<Self> {
        let mut cleaner = Self {
            width,
            height,
            background: [0; 3],
            bled: [Vec::new(), Vec::new(), Vec::new()],
            out: vec![[0; 3]; width],
        };
        let mut sum = [0u64; 3];
        let mut weights = 0u64;
        for y in 0..height {
            for x in 0..width {
                let px = pixels.at(x, y);
                if px[3] == 0 || px[3] == 255 {
                    continue;
                }
                if cleaner.around(pixels, x, y).any(|n| n[3] == 0) {
                    let weight = 256 - u64::from(px[3]);
                    weights += weight;
                    for c in 0..3 {
                        sum[c] += u64::from(px[c]) * weight;
                    }
                }
            }
        }
        if weights == 0 {
            return None;
        }
        cleaner.background = sum.map(|c| (c / weights) as u8);
        let first = cleaner.bleed_row(pixels, 0);
        let second = cleaner.bleed_row(pixels, 1.min(height - 1));
        cleaner.bled = [first.clone(), first, second];
        Some(cleaner)
    }

    /// The 3x3 neighbourhood's coordinates, edges repeated.
    fn neighbours(&self, x: usize, y: usize) -> impl Iterator<Item = (usize, usize)> + use<> {
        let rows = [y.saturating_sub(1), y, (y + 1).min(self.height - 1)];
        let cols = [x.saturating_sub(1), x, (x + 1).min(self.width - 1)];
        rows.into_iter()
            .flat_map(move |row| cols.into_iter().map(move |col| (col, row)))
    }

    fn around(&self, pixels: &Pixels<'_>, x: usize, y: usize) -> impl Iterator<Item = [u8; 4]> {
        self.neighbours(x, y).map(|(col, row)| pixels.at(col, row))
    }

    /// One row with each transparent pixel's colour bled in from its
    /// visible neighbours.
    fn bleed_row(&self, pixels: &Pixels<'_>, y: usize) -> Vec<[u8; 3]> {
        (0..self.width)
            .map(|x| {
                let px = pixels.at(x, y);
                if px[3] == 255 {
                    return [px[0], px[1], px[2]];
                }
                let mut sum = [0u32; 3];
                let mut weights = 0u32;
                for n in self.around(pixels, x, y).filter(|n| n[3] != 0) {
                    let weight = 256 - u32::from(n[3]);
                    weights += weight;
                    for c in 0..3 {
                        sum[c] += u32::from(n[c]) * weight;
                    }
                }
                if weights == 0 {
                    return self.background;
                }
                keep_premultiplied(
                    sum.map(|c| (c / weights) as u8),
                    [px[0], px[1], px[2]],
                    px[3],
                )
            })
            .collect()
    }

    /// Row `y` of the bled image, box-blurred under transparent pixels.
    /// Rows are asked for in order, starting at 0. No row above `y` is read
    /// from `pixels`.
    pub fn row(&mut self, pixels: &Pixels<'_>, y: usize) -> &[[u8; 3]] {
        if y > 0 {
            self.bled.rotate_left(1);
            self.bled[2] = if y + 1 < self.height {
                self.bleed_row(pixels, y + 1)
            } else {
                self.bled[1].clone()
            };
        }
        for x in 0..self.width {
            let [.., alpha] = pixels.at(x, y);
            let mid = self.bled[1][x];
            let blurred = if alpha == 255 {
                mid
            } else {
                let cols = [x.saturating_sub(1), x, (x + 1).min(self.width - 1)];
                let mut sum = [0u16; 3];
                for row in &self.bled {
                    for &col in &cols {
                        for c in 0..3 {
                            sum[c] += u16::from(row[col][c]);
                        }
                    }
                }
                keep_premultiplied(sum.map(|c| (c / 9) as u8), mid, alpha)
            };
            self.out[x] = blurred;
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
