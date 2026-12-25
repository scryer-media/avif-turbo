//! What a picture's planes are called and how their samples are held, for
//! both directions.

use std::{fmt, ops::Range};

/// Which planes a picture has and how its chroma is subsampled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Layout {
    /// Luma only.
    I400,
    /// 4:2:0: chroma halved both ways, rounded up.
    I420,
    /// 4:2:2: chroma halved horizontally, rounded up.
    I422,
    /// 4:4:4: chroma at full size.
    I444,
}

impl Layout {
    /// The planes of this layout, in the order they are given and stored.
    pub fn channels(self) -> &'static [Channel] {
        match self {
            Self::I400 => &[Channel::Luma],
            Self::I420 | Self::I422 | Self::I444 => &[Channel::Luma, Channel::Cb, Channel::Cr],
        }
    }

    /// The width and height of one plane of a picture. `None` when the
    /// layout has no such plane; an alpha plane always has the picture's
    /// size.
    pub fn plane_size(self, channel: Channel, width: u32, height: u32) -> Option<(u32, u32)> {
        let (across, down) = self.shifts(channel)?;
        Some((width.div_ceil(1 << across), height.div_ceil(1 << down)))
    }

    /// The subsampling shifts of a plane, horizontal and vertical.
    pub(crate) fn shifts(self, channel: Channel) -> Option<(u32, u32)> {
        match (channel, self) {
            (Channel::Luma | Channel::Alpha, _) => Some((0, 0)),
            (Channel::Cb | Channel::Cr, Self::I400) => None,
            (Channel::Cb | Channel::Cr, Self::I420) => Some((1, 1)),
            (Channel::Cb | Channel::Cr, Self::I422) => Some((1, 0)),
            (Channel::Cb | Channel::Cr, Self::I444) => Some((0, 0)),
        }
    }
}

/// One plane of a picture. With the identity matrix the colour planes hold
/// green, blue and red, in this order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Channel {
    /// Luma, Y.
    Luma,
    /// The first chroma plane, Cb.
    Cb,
    /// The second chroma plane, Cr.
    Cr,
    /// Alpha.
    Alpha,
}

impl fmt::Display for Channel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Luma => "luma",
            Self::Cb => "Cb",
            Self::Cr => "Cr",
            Self::Alpha => "alpha",
        })
    }
}

/// Samples of one plane: `u8` for 8 bits, `u16` in native byte order for 10
/// and 12 bits, with the value in the low bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Samples<'a> {
    /// 8 bits a sample.
    U8(&'a [u8]),
    /// 10 or 12 bits a sample.
    U16(&'a [u16]),
}

impl<'a> Samples<'a> {
    /// The number of samples.
    pub fn len(self) -> usize {
        match self {
            Self::U8(samples) => samples.len(),
            Self::U16(samples) => samples.len(),
        }
    }

    /// True when there are none.
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Part of the samples; `None` when it reaches past them.
    pub(crate) fn get(self, range: Range<usize>) -> Option<Samples<'a>> {
        match self {
            Self::U8(samples) => samples.get(range).map(Self::U8),
            Self::U16(samples) => samples.get(range).map(Self::U16),
        }
    }
}

impl<'a> From<&'a [u8]> for Samples<'a> {
    fn from(samples: &'a [u8]) -> Self {
        Self::U8(samples)
    }
}

impl<'a> From<&'a [u16]> for Samples<'a> {
    fn from(samples: &'a [u16]) -> Self {
        Self::U16(samples)
    }
}

/// Samples of one plane to write, held as those of [`Samples`] are.
#[derive(Debug, PartialEq, Eq)]
pub enum SamplesMut<'a> {
    /// 8 bits a sample.
    U8(&'a mut [u8]),
    /// 10 or 12 bits a sample.
    U16(&'a mut [u16]),
}

impl<'a> SamplesMut<'a> {
    /// The number of samples.
    pub fn len(&self) -> usize {
        match self {
            Self::U8(samples) => samples.len(),
            Self::U16(samples) => samples.len(),
        }
    }

    /// True when there are none.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(crate) fn reborrow(&mut self) -> SamplesMut<'_> {
        match self {
            Self::U8(samples) => SamplesMut::U8(samples),
            Self::U16(samples) => SamplesMut::U16(samples),
        }
    }

    /// Part of the samples; `None` when it reaches past them.
    pub(crate) fn get(self, range: Range<usize>) -> Option<SamplesMut<'a>> {
        match self {
            Self::U8(samples) => samples.get_mut(range).map(Self::U8),
            Self::U16(samples) => samples.get_mut(range).map(Self::U16),
        }
    }
}
