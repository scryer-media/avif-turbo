//! The implementations that can be measured.
//!
//! To add one: give [`Implementation`] a
//! variant and a name, return it from [`Implementation::reference`], and call
//! it in [`run`]. Nothing outside this module changes.

mod aom;
mod avif;
mod bt601;
mod color;

use std::{borrow::Cow, fmt, ops::Range};

use dav1d_oracle::Tiles;

use avif_turbo::{AlphaOutput, DecodeError, EncodeError, EncodeOptions};
use serde::{Deserialize, Serialize};

use crate::source::Input;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Operation {
    Encode,
    Decode,
}

impl Operation {
    pub fn name(self) -> &'static str {
        match self {
            Operation::Encode => "encode",
            Operation::Decode => "decode",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        [Operation::Encode, Operation::Decode]
            .into_iter()
            .find(|operation| operation.name() == name)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Implementation {
    /// The codec of this repository.
    #[serde(rename = "avif-turbo")]
    AvifTurbo,
    /// The C decoder, with its assembly only in a `dav1d-asm` build.
    Dav1d,
    /// The C encoder, with its assembly.
    Libaom,
}

impl Implementation {
    pub fn name(self) -> &'static str {
        match self {
            Implementation::AvifTurbo => "avif-turbo",
            Implementation::Dav1d if dav1d_oracle::has_assembly() => "dav1d-asm",
            Implementation::Dav1d => "dav1d-c",
            Implementation::Libaom => "libaom",
        }
    }

    /// What this repository's codec is compared with.
    pub fn reference(operation: Operation) -> Self {
        match operation {
            Operation::Encode => Implementation::Libaom,
            Operation::Decode => Implementation::Dav1d,
        }
    }
}

/// What libaom is tuned for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Tune {
    /// Its own default, which leaves its tools for stills off.
    #[default]
    Psnr,
    Ssim,
    Iq,
    Ssimulacra2,
}

impl Tune {
    pub fn name(self) -> &'static str {
        match self {
            Tune::Psnr => "psnr",
            Tune::Ssim => "ssim",
            Tune::Iq => "iq",
            Tune::Ssimulacra2 => "ssimulacra2",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        [Tune::Psnr, Tune::Ssim, Tune::Iq, Tune::Ssimulacra2]
            .into_iter()
            .find(|tune| tune.name() == name)
    }
}

/// How this repository's encoder gets its picture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Feed {
    /// All of it, given away.
    #[default]
    Owned,
    /// All of it, lent.
    Borrowed,
    /// A few rows at a time, once.
    Rows,
    /// A few rows at a time, as often as it asks for them.
    Reread,
}

impl Feed {
    const ALL: [(&'static str, Self); 4] = [
        ("owned", Feed::Owned),
        ("borrowed", Feed::Borrowed),
        ("rows", Feed::Rows),
        ("reread", Feed::Reread),
    ];

    pub fn from_name(name: &str) -> Option<Self> {
        let named = Self::ALL.into_iter().find(|(its, _)| *its == name);
        named.map(|(_, feed)| feed)
    }

    /// Whether the picture is never there as a whole.
    pub fn by_rows(self) -> bool {
        matches!(self, Feed::Rows | Feed::Reread)
    }
}

/// How to encode. Of these, decoding takes only the threads.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Settings {
    pub threads: u16,
    /// Speed and quality of this repository's encoder.
    pub speed: u8,
    pub quality: u8,
    pub feed: Feed,
    /// Has this repository's encoder aim for the least squared error.
    #[serde(default)]
    pub for_error: bool,
    /// Speed and quality of libaom.
    pub cpu_used: u8,
    pub cq_level: u8,
    pub tune: Tune,
    /// Columns and rows of libaom's tiles, as powers of two. This repository's
    /// encoder chooses its own.
    pub tiles_log2: [u8; 2],
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            threads: 1,
            speed: 6,
            quality: 80,
            feed: Feed::default(),
            for_error: false,
            cpu_used: 6,
            cq_level: cq_level(80),
            tune: Tune::default(),
            tiles_log2: [0; 2],
        }
    }
}

/// The libaom level at the same place on its scale as a quality of 0 to 100
/// on this repository's. It is no promise that the two look alike.
pub fn cq_level(quality: u8) -> u8 {
    ((100 - u16::from(quality.min(100))) * 63 / 100) as u8
}

/// The AV1 data of an encoded image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Av1 {
    pub color: Vec<u8>,
    pub alpha: Option<Vec<u8>>,
}

impl Av1 {
    pub fn len(&self) -> usize {
        self.color.len() + self.alpha.as_ref().map_or(0, Vec::len)
    }
}

/// What an encoder wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Encoded {
    /// A whole AVIF file.
    File(Vec<u8>),
    /// AV1 data without a container.
    Av1(Av1),
}

/// The bytes of an [`Encoded`].
#[derive(Clone, Copy, Debug)]
pub struct Lengths {
    /// The AV1 data alone, which every encoder has.
    pub av1: usize,
    pub file: Option<usize>,
}

impl Encoded {
    fn av1(&self) -> Result<Cow<'_, Av1>, Error> {
        match self {
            Encoded::File(file) => avif::read(file).map(Cow::Owned).map_err(Error::Container),
            Encoded::Av1(av1) => Ok(Cow::Borrowed(av1)),
        }
    }

    pub fn lengths(&self) -> Result<Lengths, Error> {
        Ok(Lengths {
            av1: self.av1()?.len(),
            file: match self {
                Encoded::File(file) => Some(file.len()),
                Encoded::Av1(_) => None,
            },
        })
    }
}

/// An encoded image after decoding.
pub struct Rendered {
    pub image: Input,
    pub tiles: Tiles,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    /// The implementation does not do the operation.
    NotImplemented(Implementation, Operation),
    /// The container cannot be read.
    Container(avif::Error),
    /// This repository's encoder refused the input.
    Encode(EncodeError),
    /// This repository's decoder refused the input.
    Decode(DecodeError),
    /// The rows to encode could not be read.
    Input,
    /// dav1d refused the input.
    Dav1d(dav1d_oracle::Error),
    /// libaom refused the input.
    Libaom(aom_oracle::Error),
    /// The picture is not in the format this repository's encoder writes, the
    /// only one the reference turns into RGBA.
    NotConverted,
    /// The two decoders disagree on the size.
    DifferentSize,
    /// The two decoders disagree on a pixel of this row.
    DifferentPixels { row: usize },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NotImplemented(implementation, operation) => {
                write!(f, "{} does not {}", implementation.name(), operation.name())
            }
            Error::Container(error) => write!(f, "cannot read the AVIF file: {error}"),
            Error::Encode(error) => write!(f, "avif-turbo: {error}"),
            Error::Decode(error) => {
                write!(f, "avif-turbo: {error}")?;
                match std::error::Error::source(error) {
                    Some(cause) => write!(f, ": {cause}"),
                    None => Ok(()),
                }
            }
            Error::Input => f.write_str("cannot read the rows to encode"),
            Error::Dav1d(error) => write!(f, "dav1d: {error}"),
            Error::Libaom(error) => write!(f, "libaom: {error}"),
            Error::NotConverted => f.write_str(
                "the picture is not 4:4:4 full-range BT.601, all the reference converts",
            ),
            Error::DifferentSize => f.write_str("avif-turbo and dav1d decode different sizes"),
            Error::DifferentPixels { row } => {
                write!(
                    f,
                    "avif-turbo and dav1d decode different pixels in row {row}"
                )
            }
        }
    }
}

impl std::error::Error for Error {}

impl From<EncodeError> for Error {
    fn from(error: EncodeError) -> Self {
        Error::Encode(error)
    }
}

/// The result of an operation. It is held until the measurement is over, so
/// that the pixels or the file count as memory in use.
pub enum Done {
    Encoded {
        width: u32,
        height: u32,
        encoded: Encoded,
    },
    Decoded(Input),
}

impl Done {
    pub fn size(&self) -> (u32, u32) {
        match self {
            Done::Encoded { width, height, .. } => (*width, *height),
            Done::Decoded(image) => (image.width, image.height),
        }
    }

    /// What an encoder wrote.
    pub fn into_encoded(self) -> Option<Encoded> {
        match self {
            Done::Encoded { encoded, .. } => Some(encoded),
            Done::Decoded(_) => None,
        }
    }
}

/// Does an operation once.
pub fn run(
    implementation: Implementation,
    operation: Operation,
    input: Input,
    settings: &Settings,
) -> Result<Done, Error> {
    let (width, height) = (input.width, input.height);
    let done = |encoded| Done::Encoded {
        width,
        height,
        encoded,
    };
    match (implementation, operation) {
        (Implementation::AvifTurbo, Operation::Encode) => {
            encode(input, settings).map(Encoded::File).map(done)
        }
        (Implementation::Libaom, Operation::Encode) => {
            aom::encode(input.bytes, width, height, settings)
                .map(Encoded::Av1)
                .map(done)
                .map_err(Error::Libaom)
        }
        (Implementation::AvifTurbo, Operation::Decode) => {
            decode(&input.bytes, settings.threads).map(Done::Decoded)
        }
        (Implementation::Dav1d, Operation::Decode) => {
            decode_with_dav1d(&input.bytes, settings.threads).map(Done::Decoded)
        }
        (Implementation::Dav1d, Operation::Encode)
        | (Implementation::Libaom, Operation::Decode) => {
            Err(Error::NotImplemented(implementation, operation))
        }
    }
}

fn options(settings: &Settings) -> EncodeOptions<'static> {
    let tune = if settings.for_error {
        avif_turbo::Tune::Psnr
    } else {
        avif_turbo::Tune::Perception
    };
    EncodeOptions::new(settings.speed, settings.quality)
        .with_threads(settings.threads)
        .with_tune(tune)
}

/// Encodes a picture whose rows `fill` writes, given their numbers.
pub fn encode_rows(
    (width, height): (u32, u32),
    settings: &Settings,
    fill: impl FnMut(Range<u32>, &mut [u8]) -> Result<(), Error>,
) -> Result<Done, Error> {
    let options = options(settings);
    let file = match settings.feed {
        Feed::Reread => avif_turbo::encode_rgba8_reread(width, height, &options, fill)?,
        _ => avif_turbo::encode_rgba8_rows(width, height, &options, fill)?,
    };
    Ok(Done::Encoded {
        width,
        height,
        encoded: Encoded::File(file),
    })
}

fn encode(input: Input, settings: &Settings) -> Result<Vec<u8>, Error> {
    let options = options(settings);
    let (width, height) = (input.width, input.height);
    let file = match settings.feed {
        Feed::Borrowed => avif_turbo::encode_rgba8(&input.bytes[..], width, height, &options)?,
        // The pixels are given away, so that the crate can free them early.
        _ => avif_turbo::encode_rgba8(input.bytes, width, height, &options)?,
    };
    Ok(file)
}

fn decode(file: &[u8], threads: u16) -> Result<Input, Error> {
    let picture = avif_turbo::read(file, avif_turbo::MAX_PIXELS)
        .map_err(Error::Decode)?
        .with_threads(threads);
    let mut bytes = vec![0; picture.rgba_len()];
    picture
        .write_rgba8(&mut bytes, AlphaOutput::Straight)
        .map_err(Error::Decode)?;
    Ok(Input {
        width: picture.width(),
        height: picture.height(),
        bytes,
    })
}

fn decode_with_dav1d(file: &[u8], threads: u16) -> Result<Input, Error> {
    let av1 = avif::read(file).map_err(Error::Container)?;
    render_av1(&av1, threads).map(|rendered| rendered.image)
}

/// Decodes what an encoder wrote to RGBA, always with dav1d.
pub fn render(encoded: &Encoded) -> Result<Rendered, Error> {
    render_av1(encoded.av1()?.as_ref(), 1)
}

fn render_av1(av1: &Av1, threads: u16) -> Result<Rendered, Error> {
    let (picture, bytes) = color::decode(av1, threads)?;
    Ok(Rendered {
        image: Input {
            // An AV1 frame has at most 65,536 pixels on a side.
            width: picture.width() as u32,
            height: picture.height() as u32,
            bytes,
        },
        tiles: picture.tiles(),
    })
}

/// Decodes a file with both decoders and compares every pixel, for `avif-turbo` on
/// one thread and on several.
pub fn verify(file: &[u8]) -> Result<(), Error> {
    let expected = decode_with_dav1d(file, 1)?;
    for threads in [1, 2, 4, 8] {
        let image = decode(file, threads)?;
        if (image.width, image.height) != (expected.width, expected.height) {
            return Err(Error::DifferentSize);
        }
        if image.bytes != expected.bytes {
            let row_bytes = image.width as usize * 4;
            let rows = image.bytes.chunks(row_bytes);
            let row = rows
                .zip(expected.bytes.chunks(row_bytes))
                .position(|(row, expected)| row != expected);
            return Err(row.map_or(Error::DifferentSize, |row| Error::DifferentPixels { row }));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const WIDTH: u32 = 83;
    const HEIGHT: u32 = 61;

    fn input(alpha: bool) -> Input {
        let pixels = (0..HEIGHT).flat_map(|y| (0..WIDTH).map(move |x| (x, y)));
        let bytes = pixels.flat_map(|(x, y)| {
            let edge = if (x / 11 + y / 9) % 2 == 0 { 90 } else { 0 };
            let alpha = if alpha { x * 3 } else { 255 };
            [x * 2 + edge, y * 2 + edge, (x * y) % 97, alpha].map(|value| value as u8)
        });
        Input {
            width: WIDTH,
            height: HEIGHT,
            bytes: bytes.collect(),
        }
    }

    fn encode(alpha: bool) -> Encoded {
        let settings = Settings {
            speed: 9,
            ..Settings::default()
        };
        let done = run(
            Implementation::AvifTurbo,
            Operation::Encode,
            input(alpha),
            &settings,
        );
        let Ok(Done::Encoded { encoded, .. }) = done else {
            panic!("the picture encodes");
        };
        encoded
    }

    #[test]
    fn decodes_the_pixels_dav1d_decodes() {
        for alpha in [false, true] {
            let encoded = encode(alpha);
            let Encoded::File(file) = &encoded else {
                panic!("the encoder writes a file");
            };
            assert_eq!(verify(file), Ok(()));
            for implementation in [Implementation::AvifTurbo, Implementation::Dav1d] {
                let input = Input {
                    width: 0,
                    height: 0,
                    bytes: file.clone(),
                };
                let done = run(
                    implementation,
                    Operation::Decode,
                    input,
                    &Settings::default(),
                );
                let done = done.expect("the file decodes");
                assert_eq!(done.size(), (WIDTH, HEIGHT));
                assert!(done.into_encoded().is_none());
            }
        }
    }

    #[test]
    fn tells_the_av1_data_from_the_file() {
        for alpha in [false, true] {
            let encoded = encode(alpha);
            let av1 = encoded.av1().expect("the file is read").into_owned();
            assert_eq!(av1.alpha.is_some(), alpha);
            let lengths = encoded.lengths().expect("the file is read");
            assert_eq!(lengths.av1, av1.len());
            assert!(lengths.file.is_some_and(|file| file > lengths.av1));
            let lengths = Encoded::Av1(av1.clone()).lengths().expect("it is AV1 data");
            assert_eq!((lengths.av1, lengths.file), (av1.len(), None));
        }
    }

    #[test]
    fn encoders_give_back_the_picture() {
        for alpha in [false, true] {
            for implementation in [Implementation::AvifTurbo, Implementation::Libaom] {
                let settings = Settings {
                    speed: 9,
                    quality: 95,
                    cpu_used: 9,
                    cq_level: cq_level(95),
                    ..Settings::default()
                };
                let done = run(implementation, Operation::Encode, input(alpha), &settings);
                if implementation == Implementation::Libaom && !aom_oracle::BUILT {
                    let refused = done.err();
                    assert_eq!(refused, Some(Error::Libaom(aom_oracle::Error::NotBuilt)));
                    continue;
                }
                let encoded = done.expect("the picture encodes").into_encoded();
                let encoded = encoded.expect("an encoder wrote it");
                let av1 = encoded.av1().expect("it holds AV1 data");
                assert_eq!(av1.alpha.is_some(), alpha);
                let decoded = render(&encoded).expect("dav1d decodes it").image;
                assert_eq!((decoded.width, decoded.height), (WIDTH, HEIGHT));
                let source = input(alpha).bytes;
                assert_eq!(decoded.bytes.len(), source.len());
                for channel in 0..4 {
                    let values = |bytes: &[u8]| -> Vec<u8> {
                        bytes.iter().skip(channel).step_by(4).copied().collect()
                    };
                    let (decoded, source) = (values(&decoded.bytes), values(&source));
                    let difference: u64 = decoded
                        .iter()
                        .zip(&source)
                        .map(|(decoded, &source)| u64::from(decoded.abs_diff(source)))
                        .sum();
                    let mean = difference as f64 / source.len() as f64;
                    // Noise at speed 9 leaves blue up to 6.2 from the source.
                    assert!(mean < 7.0, "{implementation:?}, channel {channel}: {mean}");
                }
            }
        }
    }

    #[test]
    fn maps_the_ends_of_the_quality_scale() {
        assert_eq!(cq_level(100), 0);
        assert_eq!(cq_level(1), 62);
        assert_eq!(cq_level(0), 63);
    }

    #[test]
    fn refuses_a_broken_stream() {
        let file = avif::tests::file(&[0xFF; 40]);
        assert_eq!(
            verify(&file),
            Err(Error::Dav1d(dav1d_oracle::Error::Invalid))
        );
        assert!(decode(&file, 1).is_err());
    }
}
