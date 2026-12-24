use std::collections::TryReserveError;
use std::error::Error;
use std::fmt::{self, Display, Formatter};

/// The errors returned by various `rav1d` operations.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum Rav1dError {
    /// Any other error.
    Other,

    /// No entity.
    ///
    /// No Sequence Header OBUs were found in the buffer.
    NoEntity,

    /// Try again.
    ///
    /// If this is returned by [`Decoder::send_data`](crate::Decoder::send_data), then there
    /// are decoded frames pending that first have to be retrieved via [`Decoder::get_picture`](crate::Decoder::get_picture)
    /// before processing any further pending data.
    ///
    /// If this is returned by [`Decoder::get_picture`](crate::Decoder::get_picture), then no decoded frames are pending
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
    /// The frame size is larger than the limit.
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
}

impl Rav1dError {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Rav1dError::TryAgain => "Try again",
            Rav1dError::InvalidArgument => "Invalid argument",
            Rav1dError::OutOfMemory => "Not enough memory available",
            Rav1dError::UnsupportedBitstream => "Unsupported bitstream",
            Rav1dError::NeedsReference => "The frame needs another frame",
            Rav1dError::Other => "Other error",
            Rav1dError::NoEntity => "No sequence header found",
            Rav1dError::OutOfRange => "Out of range",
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
