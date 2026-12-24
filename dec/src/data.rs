#![forbid(unsafe_code)]

use std::ops::{Deref, Range};
use std::sync::Arc;

#[derive(Clone)]
enum Buf<'a> {
    // The box is kept as it is: an `Arc<[u8]>` would have to copy it.
    Shared(Arc<Box<[u8]>>),
    Borrowed(&'a [u8]),
}

/// A part of a buffer of AV1 data.
///
/// The buffer is shared or borrowed, so taking a part of it, or cloning one,
/// copies no data.
#[derive(Clone)]
pub(crate) struct Data<'a> {
    buf: Buf<'a>,
    range: Range<usize>,
}

impl Data<'_> {
    /// The first `mid` bytes and the rest.
    ///
    /// # Panics
    ///
    /// If `mid` is more than the length.
    pub fn split_at(self, mid: usize) -> (Self, Self) {
        assert!(mid <= self.len());
        let mid = self.range.start + mid;
        let Self { buf, range } = self;
        (
            Self {
                buf: buf.clone(),
                range: range.start..mid,
            },
            Self {
                buf,
                range: mid..range.end,
            },
        )
    }
}

impl From<Box<[u8]>> for Data<'_> {
    fn from(buf: Box<[u8]>) -> Self {
        Self {
            range: 0..buf.len(),
            buf: Buf::Shared(Arc::new(buf)),
        }
    }
}

impl<'a> From<&'a [u8]> for Data<'a> {
    fn from(buf: &'a [u8]) -> Self {
        Self {
            range: 0..buf.len(),
            buf: Buf::Borrowed(buf),
        }
    }
}

impl Deref for Data<'_> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        let buf = match &self.buf {
            Buf::Shared(buf) => &***buf,
            Buf::Borrowed(buf) => buf,
        };
        &buf[self.range.clone()]
    }
}
