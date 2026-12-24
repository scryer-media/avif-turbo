#![deny(unsafe_code)]

//! Checked borrows of the samples that assembly uses.
//!
//! The portable functions borrow the samples they use from a [`DisjointMut`],
//! which finds overlaps in debug builds. Assembly gets a pointer, so what it uses
//! is borrowed for it here. Then debug builds find threads that filter, predict or
//! read the same samples at the same time whichever functions the CPU has,
//! and not only where the portable ones run.
//!
//! Borrows are of whole rows of a block, from the first sample used to the last.
//! They say what a function may use by its definition,
//! which may be less than what the assembly loads.

use std::mem;

use crate::av1::dec::align::AlignedVec64;
use crate::av1::dec::bitdepth::BitDepth;
use crate::av1::dec::disjoint_mut::{AsMutPtr, DisjointImmutGuard, DisjointMut, DisjointMutGuard};
use crate::av1::dec::pic_or_buf::PicOrBuf;
use crate::av1::dec::picture::{Rav1dPictureDataComponentInner, Rav1dPictureDataComponentOffset};
use crate::av1::dec::strided::Strided as _;
use crate::av1::dec::with_offset::WithOffset;

/// They end when this is dropped.
#[derive(Default)]
pub struct AsmBorrows<'a> {
    picture: Borrows<'a, Rav1dPictureDataComponentInner>,
    buf: Borrows<'a, AlignedVec64<u8>>,
}

struct Borrows<'a, T: AsMutPtr> {
    read: Vec<DisjointImmutGuard<'a, T, [u8]>>,
    written: Vec<DisjointMutGuard<'a, T, [u8]>>,
}

impl<T: AsMutPtr> Default for Borrows<'_, T> {
    fn default() -> Self {
        Self {
            read: Vec::new(),
            written: Vec::new(),
        }
    }
}

impl<'a, T: AsMutPtr<Target = u8>> Borrows<'a, T> {
    /// Borrows `h` rows of `w` samples, the first of which is at `start`.
    #[track_caller]
    fn rows<BD: BitDepth>(
        &mut self,
        data: &'a DisjointMut<T>,
        start: usize,
        stride: isize,
        w: usize,
        h: usize,
        written: bool,
    ) {
        let size = mem::size_of::<BD::Pixel>();
        for y in 0..h {
            let start = start.checked_add_signed(y as isize * stride).unwrap();
            let bytes = start * size..(start + w) * size;
            if written {
                self.written.push(data.reserve_mut(bytes));
            } else {
                self.read.push(data.reserve(bytes));
            }
        }
    }
}

impl<'a> AsmBorrows<'a> {
    #[track_caller]
    pub fn read<BD: BitDepth>(
        mut self,
        at: Rav1dPictureDataComponentOffset<'a>,
        w: usize,
        h: usize,
    ) -> Self {
        let stride = at.pixel_stride::<BD>();
        self.picture
            .rows::<BD>(at.data.samples(), at.offset, stride, w, h, false);
        self
    }

    #[track_caller]
    pub fn write<BD: BitDepth>(
        mut self,
        at: Rav1dPictureDataComponentOffset<'a>,
        w: usize,
        h: usize,
    ) -> Self {
        let stride = at.pixel_stride::<BD>();
        self.picture
            .rows::<BD>(at.data.samples(), at.offset, stride, w, h, true);
        self
    }

    /// Like [`Self::read`], for rows `stride` samples apart in a buffer.
    #[track_caller]
    pub fn read_buf<BD: BitDepth>(
        mut self,
        at: WithOffset<&'a DisjointMut<AlignedVec64<u8>>>,
        stride: isize,
        w: usize,
        h: usize,
    ) -> Self {
        self.buf.rows::<BD>(at.data, at.offset, stride, w, h, false);
        self
    }

    /// Borrows rows of the picture or of a buffer, to write them if `written` is set.
    #[track_caller]
    pub fn either<BD: BitDepth>(
        mut self,
        at: WithOffset<PicOrBuf<'a, AlignedVec64<u8>>>,
        w: usize,
        h: usize,
        written: bool,
    ) -> Self {
        let stride = at.pixel_stride::<BD>();
        match at.data {
            PicOrBuf::Pic(pic) => {
                self.picture
                    .rows::<BD>(pic.samples(), at.offset, stride, w, h, written)
            }
            PicOrBuf::Buf(buf) => self
                .buf
                .rows::<BD>(buf.buf, at.offset, stride, w, h, written),
        }
        self
    }
}
