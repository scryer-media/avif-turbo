// SPDX-License-Identifier: BSD-3-Clause
//
// Derived from the `ravif` crate, version 0.13.0
// (https://github.com/kornelski/cavif-rs), `src/dirtyalpha.rs`.
//
// Copyright (c) 2020, Kornel
//
// Changes made here:
// - The passes work on plain arrays, without the `imgref`, `rgb` and `loop9`
//   crates.

//! The clean-up as whole-image passes, to test the row-wise one against.

use super::premultiplied_minmax;

/// The colour clean-up as whole-image passes, as RGB.
pub(in crate::encode) fn reference_clean(rgba: &[u8], w: usize, h: usize) -> Option<Vec<[u8; 3]>> {
    let at = |img: &[[u8; 4]], x: isize, y: isize| {
        let x = x.clamp(0, w as isize - 1) as usize;
        let y = y.clamp(0, h as isize - 1) as usize;
        img[y * w + x]
    };
    let nine = |img: &[[u8; 4]], x: usize, y: usize| {
        let mut out = Vec::with_capacity(9);
        for dy in -1..=1 {
            for dx in -1..=1 {
                out.push(at(img, x as isize + dx, y as isize + dy));
            }
        }
        out
    };
    let weighed = |px: [u8; 4]| -> (u32, [u32; 3]) {
        if px[3] == 0 {
            return (0, [0; 3]);
        }
        let w = 256 - u32::from(px[3]);
        (w, [0, 1, 2].map(|c| u32::from(px[c]) * w))
    };
    let src: Vec<[u8; 4]> = rgba.as_chunks::<4>().0.to_vec();
    let (mut sum, mut weights) = ([0u64; 3], 0u64);
    for y in 0..h {
        for x in 0..w {
            let px = src[y * w + x];
            if px[3] == 0 || px[3] == 255 {
                continue;
            }
            if nine(&src, x, y).iter().any(|n| n[3] == 0) {
                let (wt, s) = weighed(px);
                weights += u64::from(wt);
                for c in 0..3 {
                    sum[c] += u64::from(s[c]);
                }
            }
        }
    }
    if weights == 0 {
        return None;
    }
    let bg = sum.map(|c| (c / weights) as u8);
    let settle = |avg: [u8; 3], px: [u8; 4]| -> [u8; 4] {
        if px[3] == 0 {
            [avg[0], avg[1], avg[2], 0]
        } else {
            let [r, g, b] = [0, 1, 2].map(|c| {
                let (lo, hi) = premultiplied_minmax(px[c], px[3]);
                avg[c].max(lo).min(hi)
            });
            [r, g, b, px[3]]
        }
    };
    let mut bled = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let px = src[y * w + x];
            bled.push(if px[3] == 255 {
                px
            } else {
                let (wt, s) = nine(&src, x, y)
                    .into_iter()
                    .map(weighed)
                    .fold((0u32, [0u32; 3]), |(a, s), (b, t)| {
                        (a + b, [s[0] + t[0], s[1] + t[1], s[2] + t[2]])
                    });
                if wt == 0 {
                    [bg[0], bg[1], bg[2], 0]
                } else {
                    settle(s.map(|c| (c / wt) as u8), px)
                }
            });
        }
    }
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let px = bled[y * w + x];
            let px = if px[3] == 255 {
                px
            } else {
                let s = nine(&bled, x, y)
                    .into_iter()
                    .fold([0u16; 3], |s, n| [0, 1, 2].map(|c| s[c] + u16::from(n[c])));
                settle(s.map(|c| (c / 9) as u8), px)
            };
            out.push([px[0], px[1], px[2]]);
        }
    }
    Some(out)
}

/// The range a colour value may move to at a given alpha and still
/// premultiply to the same stored value.
#[test]
fn premultiplied_ranges_keep_the_premultiplied_value() {
    assert_eq!((100, 100), premultiplied_minmax(100, 255));
    assert_eq!((78, 100), premultiplied_minmax(100, 10));
    assert_eq!((8, 119), premultiplied_minmax(100, 2));
    assert_eq!((16, 239), premultiplied_minmax(100, 1));
    assert_eq!((15, 255), premultiplied_minmax(255, 1));
}
