//! The AVIF container: an ISO base media file (ISO/IEC 14496-12) whose
//! `meta` box describes image items (ISO/IEC 23008-12) holding AV1 stills.
//!
//! The reader and the writer share the box, item and property types below.
//! Both are written from the specifications.

mod bytes;
mod read;
#[cfg(test)]
pub(crate) mod tests;
mod write;

pub(crate) use read::{CodedImage, Container, Image, read};
pub use read::{Rotation, Transform};
#[cfg(test)]
pub(crate) use write::{ALPHA_ID, COLOR_ID, EXIF_ID};
pub(crate) use write::{Coded, Still, write};

use crate::error::FourCc;

/// How a picture's samples map to colour: the code points of ITU-T H.273.
///
/// The codes are kept as numbers, because a file may hold any of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Cicp {
    /// `ColourPrimaries`; 1 is BT.709 and sRGB, 2 is unspecified.
    pub primaries: u16,
    /// `TransferCharacteristics`; 13 is sRGB, 2 is unspecified.
    pub transfer: u16,
    /// `MatrixCoefficients`; 6 is BT.601, 2 is unspecified.
    pub matrix: u16,
    /// Samples use the full range of their bit depth.
    pub full_range: bool,
}

impl Cicp {
    /// sRGB in full range with the BT.601 matrix, which is what
    /// [`encode_rgba8`](crate::encode_rgba8) writes.
    pub const SRGB: Self = Self::new(1, 13, 6, true);
    /// Display P3 in full range: P3 primaries with the D65 white point, the
    /// sRGB transfer and the BT.601 matrix.
    pub const DISPLAY_P3: Self = Self::new(12, 13, 6, true);
    /// BT.2100 with the PQ transfer in full range, with the BT.2020
    /// non-constant luminance matrix.
    pub const BT2100_PQ: Self = Self::new(9, 16, 9, true);
    /// BT.2100 with the HLG transfer in full range, with the BT.2020
    /// non-constant luminance matrix.
    pub const BT2100_HLG: Self = Self::new(9, 18, 9, true);

    /// A description from its H.273 code points and range.
    pub const fn new(primaries: u16, transfer: u16, matrix: u16, full_range: bool) -> Self {
        Self {
            primaries,
            transfer,
            matrix,
            full_range,
        }
    }
}

macro_rules! codes {
    ($($name:ident = $code:literal;)*) => {
        $(pub(crate) const $name: FourCc = FourCc(*$code);)*
    };
}

// Boxes.
codes! {
    FTYP = b"ftyp";
    META = b"meta";
    MDAT = b"mdat";
    MOOV = b"moov";
    HDLR = b"hdlr";
    PITM = b"pitm";
    ILOC = b"iloc";
    IINF = b"iinf";
    INFE = b"infe";
    IREF = b"iref";
    IPRP = b"iprp";
    IPCO = b"ipco";
    IPMA = b"ipma";
    IDAT = b"idat";
}

// Brands.
codes! {
    BRAND_AVIF = b"avif";
    BRAND_AVIS = b"avis";
}

// Item types and references.
codes! {
    AV01 = b"av01";
    GRID = b"grid";
    EXIF = b"Exif";
    MIME = b"mime";
    AUXL = b"auxl";
    CDSC = b"cdsc";
    DIMG = b"dimg";
    PREM = b"prem";
}

// Item properties.
codes! {
    ISPE = b"ispe";
    AV1C = b"av1C";
    PIXI = b"pixi";
    COLR = b"colr";
    AUXC = b"auxC";
    IROT = b"irot";
    IMIR = b"imir";
    CLAP = b"clap";
    A1OP = b"a1op";
    A1LX = b"a1lx";
    LSEL = b"lsel";
}

/// The `auxC` type that marks an alpha picture, as AVIF writes it.
pub(crate) const ALPHA_URN: &[u8] = b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha";
/// The same, as HEIF files written for HEVC tools name it.
const ALPHA_URN_HEVC: &[u8] = b"urn:mpeg:hevc:2015:auxid:1";
/// The content type of an XMP item.
const XMP_CONTENT_TYPE: &[u8] = b"application/rdf+xml";

/// The TIFF block of an Exif item. Its first four bytes are the offset from
/// the byte after them to the TIFF header. `None` when no TIFF header is
/// there.
pub(crate) fn exif_tiff(item: &[u8]) -> Option<&[u8]> {
    let (offset, rest) = item.split_first_chunk::<4>()?;
    let tiff = rest.get(usize::try_from(u32::from_be_bytes(*offset)).ok()?..)?;
    (tiff.starts_with(b"II\x2A\0") || tiff.starts_with(b"MM\0\x2A")).then_some(tiff)
}
