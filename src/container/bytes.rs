//! A bounds-checked view of a box's bytes.

use crate::error::{DecodeError, FourCc, Malformed, Unsupported};

/// The bytes of one box, or of the file, read front to back.
#[derive(Clone, Copy)]
pub(super) struct Bytes<'a> {
    rest: &'a [u8],
    /// The box they belong to, for the error; `None` for the file.
    within: Option<FourCc>,
}

/// One box: its type and its body, after the header.
#[derive(Clone, Copy)]
pub(super) struct RawBox<'a> {
    pub kind: FourCc,
    pub body: &'a [u8],
}

impl<'a> RawBox<'a> {
    pub fn bytes(&self) -> Bytes<'a> {
        Bytes {
            rest: self.body,
            within: Some(self.kind),
        }
    }

    /// A full box's version, flags and remaining bytes. Refuses a version
    /// above `newest`.
    pub fn versioned(&self, newest: u8) -> Result<(u8, u32, Bytes<'a>), DecodeError> {
        let mut bytes = self.bytes();
        let word = bytes.u32()?;
        let version = (word >> 24) as u8;
        if version > newest {
            return Err(Unsupported::BoxVersion {
                kind: self.kind,
                version,
            }
            .into());
        }
        Ok((version, word & 0xFF_FFFF, bytes))
    }
}

impl<'a> Bytes<'a> {
    pub fn file(data: &'a [u8]) -> Self {
        Self {
            rest: data,
            within: None,
        }
    }

    pub fn rest(&self) -> &'a [u8] {
        self.rest
    }

    pub fn is_empty(&self) -> bool {
        self.rest.is_empty()
    }

    fn truncated(&self) -> DecodeError {
        DecodeError::Truncated {
            within: self.within,
        }
    }

    pub fn take(&mut self, len: usize) -> Result<&'a [u8], DecodeError> {
        let (taken, rest) = self
            .rest
            .split_at_checked(len)
            .ok_or_else(|| self.truncated())?;
        self.rest = rest;
        Ok(taken)
    }

    pub fn array<const N: usize>(&mut self) -> Result<[u8; N], DecodeError> {
        let (taken, rest) = self
            .rest
            .split_first_chunk::<N>()
            .ok_or_else(|| self.truncated())?;
        self.rest = rest;
        Ok(*taken)
    }

    pub fn u8(&mut self) -> Result<u8, DecodeError> {
        self.array::<1>().map(|[byte]| byte)
    }

    pub fn u16(&mut self) -> Result<u16, DecodeError> {
        self.array().map(u16::from_be_bytes)
    }

    pub fn u32(&mut self) -> Result<u32, DecodeError> {
        self.array().map(u32::from_be_bytes)
    }

    pub fn u64(&mut self) -> Result<u64, DecodeError> {
        self.array().map(u64::from_be_bytes)
    }

    pub fn four_cc(&mut self) -> Result<FourCc, DecodeError> {
        self.array().map(FourCc)
    }

    /// A 32-bit number when `wide`, else a 16-bit one.
    pub fn u16_or_u32(&mut self, wide: bool) -> Result<u32, DecodeError> {
        if wide {
            self.u32()
        } else {
            self.u16().map(u32::from)
        }
    }

    /// A string up to its terminating zero, or to the end of the box when
    /// the terminator is missing.
    pub fn string(&mut self) -> &'a [u8] {
        let end = self.rest.iter().position(|&byte| byte == 0);
        let text = &self.rest[..end.unwrap_or(self.rest.len())];
        self.rest = end.map_or(&[], |end| &self.rest[end + 1..]);
        text
    }

    /// The next box, or `None` at the end. A size of zero, which means "to
    /// the end of the file", is accepted at the top level only.
    pub fn next_box(&mut self) -> Result<Option<RawBox<'a>>, DecodeError> {
        if self.is_empty() {
            return Ok(None);
        }
        let start = self.rest.len();
        let size = self.u32()?;
        let kind = self.four_cc()?;
        let size = match size {
            0 if self.within.is_none() => start as u64,
            1 => self.u64()?,
            size => u64::from(size),
        };
        let header = (start - self.rest.len()) as u64;
        let body = size.checked_sub(header).ok_or(Malformed::BoxSize(kind))?;
        let body = usize::try_from(body)
            .ok()
            .and_then(|len| self.take(len).ok())
            .ok_or(DecodeError::Truncated { within: Some(kind) })?;
        Ok(Some(RawBox { kind, body }))
    }
}
