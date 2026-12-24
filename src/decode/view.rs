//! Where each pixel of the shown picture lies in the decoded one, after the
//! crop, rotation and mirroring a file asks for.

use std::ops::Range;

use crate::container::Transform;

/// A whole-pixel mapping from the shown picture to the decoded one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct View {
    pub width: usize,
    pub height: usize,
    /// The decoded pixel shown at the top left.
    origin: (isize, isize),
    /// The step in the decoded picture for one pixel to the right.
    right: (isize, isize),
    /// The step for one pixel down.
    down: (isize, isize),
}

fn along(from: (isize, isize), step: (isize, isize), count: usize) -> (isize, isize) {
    let count = count as isize;
    (from.0 + step.0 * count, from.1 + step.1 * count)
}

fn back(step: (isize, isize)) -> (isize, isize) {
    (-step.0, -step.1)
}

impl View {
    /// `transforms` applied in order to a picture of `width` by `height`.
    /// Crops lie inside the picture they are applied to.
    pub fn new(width: usize, height: usize, transforms: &[Transform]) -> Self {
        let mut view = Self {
            width,
            height,
            origin: (0, 0),
            right: (1, 0),
            down: (0, 1),
        };
        for &transform in transforms {
            view.apply(transform);
        }
        view
    }

    fn apply(&mut self, transform: Transform) {
        match transform {
            Transform::Crop {
                left,
                top,
                width,
                height,
            } => {
                self.origin = along(self.origin, self.right, left as usize);
                self.origin = along(self.origin, self.down, top as usize);
                (self.width, self.height) = (width as usize, height as usize);
            }
            Transform::Rotate(rotation) => {
                for _ in 0..rotation.quarter_turns() {
                    // The right edge, read downwards, becomes the top row.
                    self.origin = along(self.origin, self.right, self.width - 1);
                    (self.right, self.down) = (self.down, back(self.right));
                    (self.width, self.height) = (self.height, self.width);
                }
            }
            Transform::FlipVertical => {
                self.origin = along(self.origin, self.down, self.height - 1);
                self.down = back(self.down);
            }
            Transform::FlipHorizontal => {
                self.origin = along(self.origin, self.right, self.width - 1);
                self.right = back(self.right);
            }
        }
    }

    /// The decoded pixel, as column and row, shown at `x`, `y`.
    pub fn source(&self, x: usize, y: usize) -> (usize, usize) {
        let at = along(along(self.origin, self.right, x), self.down, y);
        (at.0 as usize, at.1 as usize)
    }

    /// Which of the `len` decoded pixels from column `x` of row `y` are shown,
    /// the place in the shown picture, counted row by row, that the first of
    /// the `len` has or would have, and the step from each to the next.
    pub fn shown(&self, x: usize, y: usize, len: usize) -> (Range<usize>, isize, isize) {
        // The pixels `start + step * i` that are in `0..limit`.
        let inside = |start: isize, step: isize, limit: usize| {
            let (len, limit) = (len as isize, limit as isize);
            let range = match step {
                1 => -start..limit - start,
                -1 => start - limit + 1..start + 1,
                _ if (0..limit).contains(&start) => 0..len,
                _ => 0..0,
            };
            range.start.clamp(0, len) as usize..range.end.clamp(0, len) as usize
        };
        // `right` and `down` are unit steps at a right angle, so the way back
        // is a projection on each.
        let from = (x as isize - self.origin.0, y as isize - self.origin.1);
        let column = from.0 * self.right.0 + from.1 * self.right.1;
        let row = from.0 * self.down.0 + from.1 * self.down.1;
        let across = inside(column, self.right.0, self.width);
        let down = inside(row, self.down.0, self.height);
        let shown = across.start.max(down.start)..across.end.min(down.end);
        let width = self.width as isize;
        (
            shown,
            row * width + column,
            self.down.0 * width + self.right.0,
        )
    }

    /// A step right in the shown picture is a step down or up in the
    /// decoded one.
    pub fn is_sideways(&self) -> bool {
        self.right.0 == 0
    }

    /// Rows of the shown picture are whole rows of a decoded picture `width`
    /// pixels wide, from the top.
    pub fn is_whole(&self, width: usize) -> bool {
        self.width == width && self.origin == (0, 0) && self.right == (1, 0) && self.down == (0, 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::container::Rotation::{self, *};

    /// The decoded pixels of a 3x2 picture numbered row by row, as shown.
    fn shown(transforms: &[Transform]) -> Vec<Vec<usize>> {
        let view = View::new(3, 2, transforms);
        (0..view.height)
            .map(|y| {
                (0..view.width)
                    .map(|x| {
                        let (column, row) = view.source(x, y);
                        row * 3 + column
                    })
                    .collect()
            })
            .collect()
    }

    /// Every part of every decoded row finds the pixels that
    /// [`View::source`] takes from it.
    #[test]
    fn decoded_pixels_find_their_place() {
        use Transform::*;
        let crop = Crop {
            left: 1,
            top: 2,
            width: 3,
            height: 2,
        };
        let turns = (0..4).flat_map(|turns| {
            let turned = || Rotation::from_quarter_turns(turns).map(Rotate);
            let with = |before: Option<Transform>, after: Option<Transform>| {
                [before, turned(), after].into_iter().flatten().collect()
            };
            let all: [Vec<Transform>; 4] = [
                with(None, None),
                with(None, Some(FlipVertical)),
                with(Some(crop), None),
                with(Some(crop), Some(FlipHorizontal)),
            ];
            all
        });
        for transforms in turns {
            let view = View::new(5, 6, &transforms);
            for (y, x, len) in (0..6).flat_map(|y| [(y, 0, 5), (y, 0, 2), (y, 2, 3)]) {
                let mut expected = vec![None; len];
                for place in 0..view.width * view.height {
                    let from = view.source(place % view.width, place / view.width);
                    if from.1 == y && (x..x + len).contains(&from.0) {
                        expected[from.0 - x] = Some(place);
                    }
                }
                let (shown, start, step) = view.shown(x, y, len);
                let actual: Vec<_> = (0..len)
                    .map(|i| {
                        shown
                            .contains(&i)
                            .then(|| (start + step * i as isize) as usize)
                    })
                    .collect();
                assert_eq!(actual, expected, "{transforms:?}, row {y} from {x}");
            }
        }
    }

    #[test]
    fn transforms_place_each_pixel() {
        use Transform::*;
        assert_eq!(shown(&[]), [[0, 1, 2], [3, 4, 5]]);
        assert_eq!(shown(&[Rotate(Quarter)]), [[2, 5], [1, 4], [0, 3]]);
        assert_eq!(shown(&[Rotate(Half)]), [[5, 4, 3], [2, 1, 0]]);
        assert_eq!(shown(&[Rotate(ThreeQuarters)]), [[3, 0], [4, 1], [5, 2]]);
        assert_eq!(shown(&[FlipVertical]), [[3, 4, 5], [0, 1, 2]]);
        assert_eq!(shown(&[FlipHorizontal]), [[2, 1, 0], [5, 4, 3]]);
        let crop = Crop {
            left: 1,
            top: 0,
            width: 2,
            height: 2,
        };
        assert_eq!(shown(&[crop]), [[1, 2], [4, 5]]);
        assert_eq!(shown(&[crop, Rotate(Quarter)]), [[2, 5], [1, 4]]);
        assert_eq!(
            shown(&[crop, Rotate(Quarter), FlipHorizontal]),
            [[5, 2], [4, 1]]
        );
    }
}
