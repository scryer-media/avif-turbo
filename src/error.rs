//! Why a picture was not encoded or decoded.

use std::fmt;

use crate::{decode::DecodeLimits, plane::Channel};

/// A four-character code: a box, item or property type.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FourCc(pub [u8; 4]);

impl fmt::Display for FourCc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0.escape_ascii())
    }
}

impl fmt::Debug for FourCc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "\"{self}\"")
    }
}

/// Why a picture was not encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum EncodeError {
    /// A side is zero or exceeds [`MAX_DIMENSION`](crate::MAX_DIMENSION), or
    /// the area exceeds [`MAX_PIXELS`](crate::MAX_PIXELS).
    Dimensions {
        /// The width asked for.
        width: u32,
        /// The height asked for.
        height: u32,
    },
    /// The buffer is not `width * height * 4` bytes.
    BufferLength {
        /// The bytes the dimensions call for.
        expected: usize,
        /// The bytes the buffer holds.
        actual: usize,
    },
    /// Rows pushed to a [`RowEncoder`](crate::RowEncoder) do not end with a
    /// whole row.
    RowLength {
        /// The bytes of one row.
        expected: usize,
        /// The bytes pushed.
        actual: usize,
    },
    /// A [`RowEncoder`](crate::RowEncoder) was pushed more rows than its
    /// picture has, or was finished before it had them all.
    RowCount {
        /// The rows of the picture.
        expected: u32,
        /// The rows there would have been after the push, or those that had
        /// come when it was finished.
        actual: u64,
    },
    /// The bit depth is not 8, 10 or 12.
    BitDepth(u8),
    /// The picture does not have the planes of its layout.
    PlaneCount {
        /// The planes the layout has.
        expected: usize,
        /// The planes given.
        actual: usize,
    },
    /// A plane holds 16-bit samples for an 8-bit picture, or 8-bit ones for
    /// a deeper picture.
    SampleType {
        /// The plane.
        plane: Channel,
    },
    /// A plane's rows are closer together than they are long.
    PlaneStride {
        /// The plane.
        plane: Channel,
        /// The samples in a row.
        width: usize,
        /// The stride given.
        stride: usize,
    },
    /// A plane ends before its last row does.
    PlaneLength {
        /// The plane.
        plane: Channel,
        /// The samples its size and stride call for, at least.
        expected: usize,
        /// The samples it holds.
        actual: usize,
    },
    /// A sample is larger than the bit depth holds.
    SampleValue {
        /// The plane it is in.
        plane: Channel,
    },
    /// AV1 has no such `ColourPrimaries` code.
    Primaries(u16),
    /// AV1 has no such `TransferCharacteristics` code.
    Transfer(u16),
    /// AV1 has no such `MatrixCoefficients` code.
    Matrix(u16),
    /// The identity matrix is only for 4:4:4.
    IdentitySubsampled,
    /// The identity matrix with BT.709 primaries and the sRGB transfer is
    /// always full range.
    SrgbLimitedRange,
    /// The speed is outside 1 to 10.
    Speed(u8),
    /// The quality is outside 1 to 100.
    Quality(u8),
    /// The encoded file would not fit the container's 32-bit offsets.
    TooLarge,
    /// There is no memory to put the file together.
    OutOfMemory,
    /// The AV1 encoder refused the configuration it was given.
    Configuration,
    /// The AV1 encoder failed while encoding.
    Encoder,
}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dimensions { width, height } => {
                write!(f, "AVIF dimensions {width}x{height} are out of range")
            }
            Self::BufferLength { expected, actual } => {
                write!(f, "RGBA buffer holds {actual} bytes, expected {expected}")
            }
            Self::RowLength { expected, actual } => {
                write!(f, "{actual} bytes are not whole rows of {expected} bytes")
            }
            Self::RowCount { expected, actual } => {
                write!(f, "{actual} rows for a picture of {expected} rows")
            }
            Self::BitDepth(depth) => write!(f, "AVIF has no bit depth of {depth}"),
            Self::PlaneCount { expected, actual } => {
                write!(f, "picture has {actual} planes, its layout has {expected}")
            }
            Self::SampleType { plane } => {
                write!(
                    f,
                    "{plane} plane has the wrong sample type for its bit depth"
                )
            }
            Self::PlaneStride {
                plane,
                width,
                stride,
            } => write!(
                f,
                "{plane} plane has a stride of {stride} for rows of {width}"
            ),
            Self::PlaneLength {
                plane,
                expected,
                actual,
            } => write!(
                f,
                "{plane} plane holds {actual} samples, expected {expected}"
            ),
            Self::SampleValue { plane } => {
                write!(f, "{plane} plane has a sample larger than its bit depth")
            }
            Self::Primaries(code) => write!(f, "AV1 has no colour primaries {code}"),
            Self::Transfer(code) => write!(f, "AV1 has no transfer characteristics {code}"),
            Self::Matrix(code) => write!(f, "AV1 has no matrix coefficients {code}"),
            Self::IdentitySubsampled => f.write_str("the identity matrix needs 4:4:4 planes"),
            Self::SrgbLimitedRange => f.write_str("sRGB planes are always full range"),
            Self::Speed(speed) => write!(f, "AVIF speed {speed} is outside 1 to 10"),
            Self::Quality(quality) => write!(f, "AVIF quality {quality} is outside 1 to 100"),
            Self::TooLarge => f.write_str("encoded AVIF exceeds 4 GiB"),
            Self::OutOfMemory => f.write_str("out of memory while writing AVIF"),
            Self::Configuration => f.write_str("AV1 encoder refused its configuration"),
            Self::Encoder => f.write_str("AV1 encoder failed"),
        }
    }
}

impl std::error::Error for EncodeError {}

/// Why a file was not decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DecodeError {
    /// The bytes do not begin with a file type box that names AVIF.
    NotAvif,
    /// A box, or a field in one, runs past the bytes that hold it.
    Truncated {
        /// The box that ends too early; `None` when it is the file itself.
        within: Option<FourCc>,
    },
    /// The container breaks a rule of its format.
    Malformed(Malformed),
    /// The file is outside what this crate reads.
    Unsupported(Unsupported),
    /// The file holds more of something than this crate reads.
    TooMany(Limit),
    /// The picture, or one tile of it, is larger than the caller allows.
    /// Nothing was decoded.
    TooLarge {
        /// The declared width.
        width: u32,
        /// The declared height.
        height: u32,
        /// What the caller allows.
        limits: DecodeLimits,
    },
    /// Decoding the picture as the caller asked could take more memory than the
    /// caller allows. Nothing was decoded. [`read`](crate::read) gives this when
    /// it is so for every [`DecodeOutput`](crate::DecodeOutput).
    TooMuchMemory {
        /// The most bytes it could take: see
        /// [`Still::memory_estimate`](crate::Still::memory_estimate).
        estimate: u64,
        /// What the caller allows.
        limits: DecodeLimits,
    },
    /// The AV1 data was not decoded.
    Av1(Av1Error),
    /// An allocation failed.
    OutOfMemory,
    /// The output buffer is not the size the picture needs. Sizes are in
    /// samples of the output: bytes for 8 bits, `u16`s for 16.
    BufferLength {
        /// The samples the picture needs.
        expected: usize,
        /// The samples the buffer holds.
        actual: usize,
    },
}

/// The rule a malformed container breaks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Malformed {
    /// A box's size is smaller than its own header.
    BoxSize(FourCc),
    /// A box that must be there is missing.
    MissingBox(FourCc),
    /// A box that may appear once appears again.
    DuplicateBox(FourCc),
    /// The item location box uses a field width other than 0, 4 or 8 bytes.
    FieldWidth(u8),
    /// An item the file refers to is not described.
    MissingItem(u32),
    /// Two entries describe one item.
    DuplicateItem(u32),
    /// An item has no data.
    EmptyItem(u32),
    /// An item's data lies outside the file, or adds up to more than the
    /// file holds, alone or with that of the tiles before it in a grid.
    ItemData(u32),
    /// An item is associated with a property that does not exist.
    PropertyIndex(u16),
    /// An item lacks a property it must have.
    MissingProperty(FourCc),
    /// An item has two of a property it may have once.
    DuplicateProperty(FourCc),
    /// A property holds a value its format does not allow.
    PropertyValue(FourCc),
    /// The grid description is not valid.
    Grid,
    /// The grid does not refer to exactly one image for each of its cells.
    GridCells,
    /// The grid's tiles do not cover its picture, or a whole row or column
    /// of them lies outside it.
    GridCoverage,
    /// The tiles of one grid differ in size, bit depth, layout or colour.
    GridTiles,
    /// The grid's tiles have an odd size that cuts through a chroma sample,
    /// so their chroma does not join into planes.
    GridChroma,
    /// The alpha picture is not the size of the colour picture.
    AlphaSize,
    /// The crop reaches outside the picture.
    Crop,
    /// The decoded picture is not the size the container declares.
    ImageSize,
    /// The AV1 bit depth is not the one the container declares.
    BitDepth,
    /// The identity matrix is used with subsampled chroma.
    IdentityMatrix,
}

/// What a file needs that this crate does not read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Unsupported {
    /// An image sequence with no still picture beside it.
    ImageSequence,
    /// A layered (progressive) picture.
    Layered,
    /// An operating point other than the first.
    OperatingPoint(u8),
    /// A property marked essential that this crate does not know.
    EssentialProperty(FourCc),
    /// An image item that is neither AV1 nor a grid of AV1 images.
    ItemType(FourCc),
    /// Item data built in a way other than from the file or the `idat` box.
    ConstructionMethod(u8),
    /// Item data in another file.
    ExternalData,
    /// An encrypted or otherwise protected item.
    ProtectedItem,
    /// A box version this crate does not know.
    BoxVersion {
        /// The box.
        kind: FourCc,
        /// Its version.
        version: u8,
    },
    /// A crop that does not fall on whole pixels.
    FractionalCrop,
    /// A colour matrix, by its H.273 `MatrixCoefficients` code, that is
    /// reserved or needs more than a matrix over each pixel's samples: among
    /// them BT.2020 constant luminance (10), the ones derived from the
    /// primaries (12, 13) and ICtCp (14).
    Matrix(u16),
    /// An AV1 feature the decoder does not implement.
    Av1,
}

/// What a file holds too many of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Limit {
    /// Items.
    Items,
    /// Item data extents, over all items.
    Extents,
    /// Item properties.
    Properties,
    /// Item references, over all items.
    References,
}

/// Why AV1 data was not decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Av1Error {
    /// The data has no sequence header, or not a valid one.
    SequenceHeader,
    /// The decoder refused the data.
    Bitstream,
    /// The data ended without a picture.
    NoPicture,
    /// The decoded planes do not cover the picture.
    Planes,
}

impl From<Malformed> for DecodeError {
    fn from(error: Malformed) -> Self {
        Self::Malformed(error)
    }
}

impl From<Unsupported> for DecodeError {
    fn from(error: Unsupported) -> Self {
        Self::Unsupported(error)
    }
}

impl From<Av1Error> for DecodeError {
    fn from(error: Av1Error) -> Self {
        Self::Av1(error)
    }
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAvif => f.write_str("not an AVIF file"),
            Self::Truncated { within: None } => f.write_str("AVIF file is cut short"),
            Self::Truncated { within: Some(kind) } => {
                write!(f, "AVIF box '{kind}' is cut short")
            }
            Self::Malformed(_) => f.write_str("malformed AVIF"),
            Self::Unsupported(_) => f.write_str("unsupported AVIF"),
            Self::TooMany(limit) => write!(f, "AVIF file holds too many {limit}"),
            Self::TooLarge {
                width,
                height,
                limits,
            } => {
                let pixels = limits.max_pixels();
                write!(
                    f,
                    "AVIF picture of {width}x{height} exceeds the limit of {pixels} pixels"
                )?;
                let sides = [
                    ("width", limits.max_width()),
                    ("height", limits.max_height()),
                ];
                for (side, most) in sides {
                    if most != u32::MAX {
                        write!(f, ", {side} {most}")?;
                    }
                }
                Ok(())
            }
            Self::TooMuchMemory { estimate, limits } => {
                let most = limits.max_memory();
                write!(
                    f,
                    "decoding the AVIF picture may take {estimate} bytes, over the limit of {most}"
                )
            }
            Self::Av1(_) => f.write_str("AV1 data not decoded"),
            Self::OutOfMemory => f.write_str("out of memory while decoding AVIF"),
            Self::BufferLength { expected, actual } => write!(
                f,
                "AVIF output buffer holds {actual} samples, the picture needs {expected}"
            ),
        }
    }
}

/// `source` gives the [`Malformed`], [`Unsupported`] or [`Av1Error`] inside,
/// which the message leaves out.
impl std::error::Error for DecodeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Malformed(error) => Some(error),
            Self::Unsupported(error) => Some(error),
            Self::Av1(error) => Some(error),
            _ => None,
        }
    }
}

impl std::error::Error for Malformed {}
impl std::error::Error for Unsupported {}
impl std::error::Error for Av1Error {}

impl fmt::Display for Malformed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BoxSize(kind) => write!(f, "box '{kind}' is smaller than its header"),
            Self::MissingBox(kind) => write!(f, "no '{kind}' box"),
            Self::DuplicateBox(kind) => write!(f, "more than one '{kind}' box"),
            Self::FieldWidth(width) => write!(f, "item location field of {width} bytes"),
            Self::MissingItem(id) => write!(f, "item {id} is not described"),
            Self::DuplicateItem(id) => write!(f, "item {id} is described twice"),
            Self::EmptyItem(id) => write!(f, "item {id} has no data"),
            Self::ItemData(id) => write!(f, "the data of item {id} is out of bounds"),
            Self::PropertyIndex(index) => write!(f, "no property {index}"),
            Self::MissingProperty(kind) => write!(f, "an image has no '{kind}' property"),
            Self::DuplicateProperty(kind) => {
                write!(f, "an image has more than one '{kind}' property")
            }
            Self::PropertyValue(kind) => write!(f, "property '{kind}' is not valid"),
            Self::Grid => f.write_str("the grid description is not valid"),
            Self::GridCells => f.write_str("the grid's cells and images do not match"),
            Self::GridCoverage => f.write_str("the grid's tiles do not fit its picture"),
            Self::GridTiles => f.write_str("the grid's tiles differ from each other"),
            Self::GridChroma => f.write_str("the grid's tiles cut through chroma samples"),
            Self::AlphaSize => f.write_str("the alpha plane does not match the image size"),
            Self::Crop => f.write_str("the crop reaches outside the picture"),
            Self::ImageSize => f.write_str("the picture is not the size declared"),
            Self::BitDepth => f.write_str("the bit depth is not the one declared"),
            Self::IdentityMatrix => f.write_str("identity matrix with subsampled chroma"),
        }
    }
}

impl fmt::Display for Unsupported {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ImageSequence => f.write_str("image sequence without a still picture"),
            Self::Layered => f.write_str("layered picture"),
            Self::OperatingPoint(index) => write!(f, "operating point {index}"),
            Self::EssentialProperty(kind) => write!(f, "essential property '{kind}'"),
            Self::ItemType(kind) => write!(f, "image item of type '{kind}'"),
            Self::ConstructionMethod(method) => write!(f, "item construction method {method}"),
            Self::ExternalData => f.write_str("item data in another file"),
            Self::ProtectedItem => f.write_str("protected item"),
            Self::BoxVersion { kind, version } => write!(f, "version {version} of box '{kind}'"),
            Self::FractionalCrop => f.write_str("crop that is not on whole pixels"),
            Self::Matrix(code) => write!(f, "colour matrix {code}"),
            Self::Av1 => f.write_str("AV1 feature"),
        }
    }
}

impl fmt::Display for Limit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Items => "items",
            Self::Extents => "extents",
            Self::Properties => "properties",
            Self::References => "references",
        })
    }
}

impl fmt::Display for Av1Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::SequenceHeader => "no valid sequence header",
            Self::Bitstream => "the bitstream is not valid",
            Self::NoPicture => "no picture",
            Self::Planes => "the planes do not cover the picture",
        })
    }
}
