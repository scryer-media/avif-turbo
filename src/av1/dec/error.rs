use std::collections::TryReserveError;
use std::error::Error;
use std::fmt::{self, Display, Formatter};

/// The errors returned by various `rav1d` operations.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum Rav1dError {
    /// Try again.
    ///
    /// If this is returned by [`Decoder::send_data`](crate::av1::dec::Decoder::send_data), then there
    /// are decoded frames pending that first have to be retrieved via [`Decoder::get_picture`](crate::av1::dec::Decoder::get_picture)
    /// before processing any further pending data.
    ///
    /// If this is returned by [`Decoder::get_picture`](crate::av1::dec::Decoder::get_picture), then no decoded frames are pending
    /// currently and more data needs to be sent to the decoder.
    TryAgain,

    /// Out of memory.
    ///
    /// Not enough memory is currently available for performing this operation.
    OutOfMemory,

    /// Invalid argument.
    ///
    /// One of the arguments passed to the function, including the bitstream, is invalid.
    InvalidArgument,

    /// Out of range.
    ///
    /// The frame size is larger than the limit, or not the one that was asked for.
    OutOfRange,

    /// Unsupported bitstream.
    ///
    /// The provided bitstream is not supported by `rav1d`.
    UnsupportedBitstream,

    /// The frame needs another frame.
    ///
    /// The stream holds a frame that is predicted from an earlier one,
    /// or asks to show an earlier one again.
    /// Only intra frames, which stand alone, can be decoded.
    NeedsReference,

    /// The caller of [`decode_rows`](crate::av1::dec::decode_rows) asked it to stop.
    Stopped,
}

impl Rav1dError {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Rav1dError::TryAgain => "Try again",
            Rav1dError::InvalidArgument => "Invalid argument",
            Rav1dError::OutOfMemory => "Not enough memory available",
            Rav1dError::UnsupportedBitstream => "Unsupported bitstream",
            Rav1dError::NeedsReference => "The frame needs another frame",
            Rav1dError::OutOfRange => "Out of range",
            Rav1dError::Stopped => "Stopped by the caller",
        }
    }
}

impl Display for Rav1dError {
    fn fmt(&self, fmt: &mut Formatter) -> fmt::Result {
        write!(fmt, "{}", self.as_str())
    }
}

impl Error for Rav1dError {}

impl From<TryReserveError> for Rav1dError {
    fn from(_: TryReserveError) -> Self {
        Self::OutOfMemory
    }
}

pub type Rav1dResult<T = ()> = Result<T, Rav1dError>;
