//! Where each pixel of the shown picture lies in the decoded one, after the
//! crop, rotation and mirroring a file asks for.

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
            Transform::Rotate(turns) => {
                for _ in 0..turns {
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

    #[test]
    fn transforms_place_each_pixel() {
        use Transform::*;
        assert_eq!(shown(&[]), [[0, 1, 2], [3, 4, 5]]);
        assert_eq!(shown(&[Rotate(1)]), [[2, 5], [1, 4], [0, 3]]);
        assert_eq!(shown(&[Rotate(2)]), [[5, 4, 3], [2, 1, 0]]);
        assert_eq!(shown(&[Rotate(3)]), [[3, 0], [4, 1], [5, 2]]);
        assert_eq!(shown(&[FlipVertical]), [[3, 4, 5], [0, 1, 2]]);
        assert_eq!(shown(&[FlipHorizontal]), [[2, 1, 0], [5, 4, 3]]);
        let crop = Crop {
            left: 1,
            top: 0,
            width: 2,
            height: 2,
        };
        assert_eq!(shown(&[crop]), [[1, 2], [4, 5]]);
        assert_eq!(shown(&[crop, Rotate(1)]), [[2, 5], [1, 4]]);
        assert_eq!(shown(&[crop, Rotate(1), FlipHorizontal]), [[5, 2], [4, 1]]);
    }
}
