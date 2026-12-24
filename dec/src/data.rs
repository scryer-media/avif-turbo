#![forbid(unsafe_code)]

use std::ops::{Deref, Range};
use std::sync::Arc;

/// A part of a buffer of AV1 data.
///
/// The buffer is shared, so taking a part of it, or cloning one, copies no
/// data.
#[derive(Clone)]
pub(crate) struct Data {
    // The box is kept as it is: an `Arc<[u8]>` would have to copy it.
    buf: Arc<Box<[u8]>>,
    range: Range<usize>,
}

impl Data {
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
                buf: Arc::clone(&buf),
                range: range.start..mid,
            },
            Self {
                buf,
                range: mid..range.end,
            },
        )
    }
}

impl From<Box<[u8]>> for Data {
    fn from(buf: Box<[u8]>) -> Self {
        Self {
            range: 0..buf.len(),
            buf: Arc::new(buf),
        }
    }
}

impl Deref for Data {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.buf[self.range.clone()]
    }
}
