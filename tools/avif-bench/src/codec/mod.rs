//! The implementations that can be measured.
//!
//! To add one, say an encoder to compare with: give [`Implementation`] a
//! variant and a name, return it from [`Implementation::reference`], and call
//! it in [`run`]. Nothing outside this module changes.

mod avif;
mod dav1fe;

use std::fmt;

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
    Dav1fe,
    /// The C decoder, without its assembly.
    Dav1d,
}

impl Implementation {
    pub fn name(self) -> &'static str {
        match self {
            Implementation::Dav1fe => "dav1fe",
            Implementation::Dav1d => "dav1d-c",
        }
    }

    /// What this repository's codec is compared with.
    pub fn reference(operation: Operation) -> Option<Self> {
        match operation {
            Operation::Encode => None,
            Operation::Decode => Some(Implementation::Dav1d),
        }
    }
}

/// How to encode and decode.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Settings {
    pub threads: u16,
    pub speed: u8,
    pub quality: u8,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            threads: 1,
            speed: 6,
            quality: 80,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    /// The implementation does not do the operation.
    NotImplemented(Implementation, Operation),
    /// The container cannot be read.
    Container(avif::Error),
    /// This repository's codec refused the input.
    Dav1fe(dav1fe::Error),
    /// dav1d refused the input.
    Dav1d(dav1d_oracle::Error),
    /// The two decoders disagree on the size, layout or bit depth.
    DifferentFormat,
    /// The two decoders disagree on a sample of this row.
    DifferentSamples { plane: usize, row: usize },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NotImplemented(implementation, operation) => {
                write!(f, "{} does not {}", implementation.name(), operation.name())
            }
            Error::Container(error) => write!(f, "cannot read the AVIF file: {error}"),
            Error::Dav1fe(error) => write!(f, "dav1fe: {error}"),
            Error::Dav1d(error) => write!(f, "dav1d: {error}"),
            Error::DifferentFormat => {
                f.write_str("dav1fe and dav1d decode different sizes or formats")
            }
            Error::DifferentSamples { plane, row } => write!(
                f,
                "dav1fe and dav1d decode different samples in plane {plane}, row {row}"
            ),
        }
    }
}

impl std::error::Error for Error {}

/// The result of an operation. It is held until the measurement is over, so
/// that the pixels or the file count as memory in use.
pub enum Done {
    Encoded {
        width: u32,
        height: u32,
        encoded: dav1fe::Encoded,
    },
    Decoded(dav1fe::Picture),
    DecodedByDav1d(dav1d_oracle::Picture),
}

impl Done {
    pub fn size(&self) -> (u32, u32) {
        match self {
            Done::Encoded { width, height, .. } => (*width, *height),
            Done::Decoded(picture) => (picture.width(), picture.height()),
            // An AV1 frame has at most 65,536 pixels on a side.
            Done::DecodedByDav1d(picture) => (picture.width() as u32, picture.height() as u32),
        }
    }

    pub fn encoded_bytes(&self) -> Option<u64> {
        match self {
            Done::Encoded { encoded, .. } => Some(encoded.len() as u64),
            Done::Decoded(_) | Done::DecodedByDav1d(_) => None,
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
    match (implementation, operation) {
        (Implementation::Dav1fe, Operation::Encode) => {
            let (width, height) = (input.width, input.height);
            let encoded =
                dav1fe::encode(input.bytes, width, height, settings).map_err(Error::Dav1fe)?;
            Ok(Done::Encoded {
                width,
                height,
                encoded,
            })
        }
        (Implementation::Dav1fe, Operation::Decode) => {
            decode(&input.bytes, settings.threads).map(Done::Decoded)
        }
        (Implementation::Dav1d, Operation::Decode) => {
            decode_with_dav1d(&input.bytes, settings.threads).map(Done::DecodedByDav1d)
        }
        (Implementation::Dav1d, Operation::Encode) => {
            Err(Error::NotImplemented(implementation, operation))
        }
    }
}

fn decode(file: &[u8], threads: u16) -> Result<dav1fe::Picture, Error> {
    let obus = avif::primary_av1(file).map_err(Error::Container)?;
    dav1fe::decode(obus, threads).map_err(Error::Dav1fe)
}

fn decode_with_dav1d(file: &[u8], threads: u16) -> Result<dav1d_oracle::Picture, Error> {
    let obus = avif::primary_av1(file).map_err(Error::Container)?;
    let options = dav1d_oracle::Options {
        threads,
        ..dav1d_oracle::Options::default()
    };
    dav1d_oracle::decode(&obus, &options).map_err(Error::Dav1d)
}

/// Decodes a file with both decoders and compares every sample.
pub fn verify(file: &[u8]) -> Result<(), Error> {
    let expected = decode_with_dav1d(file, 1)?;
    let picture = decode(file, 1)?;
    let format = (
        picture.width() as usize,
        picture.height() as usize,
        picture.layout(),
        picture.bit_depth(),
    );
    let expected_format = (
        expected.width(),
        expected.height(),
        expected.layout(),
        expected.bit_depth(),
    );
    if format != expected_format {
        return Err(Error::DifferentFormat);
    }
    for index in 0..expected.layout().planes() {
        let plane = expected.plane(index).ok_or(Error::DifferentFormat)?;
        for row in 0..plane.height() {
            let expected = plane.row(row).ok_or(Error::DifferentFormat)?;
            if picture.row(index, row, expected.len()) != Some(expected) {
                return Err(Error::DifferentSamples { plane: index, row });
            }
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

    fn encode(alpha: bool) -> dav1fe::Encoded {
        let settings = Settings {
            speed: 9,
            ..Settings::default()
        };
        let done = run(
            Implementation::Dav1fe,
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
    fn decodes_the_samples_dav1d_decodes() {
        let encoded = encode(false);
        assert!(encoded.alpha.is_none());
        let file = avif::tests::file(&encoded.color);
        assert_eq!(verify(&file), Ok(()));
        for implementation in [Implementation::Dav1fe, Implementation::Dav1d] {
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
            assert_eq!(done.encoded_bytes(), None);
        }
    }

    #[test]
    fn encodes_alpha_as_a_second_picture() {
        let encoded = encode(true);
        let alpha = encoded.alpha.as_deref().expect("the picture has alpha");
        assert_eq!(encoded.len(), encoded.color.len() + alpha.len());
        let picture = dav1d_oracle::decode(alpha, &dav1d_oracle::Options::default());
        let picture = picture.expect("the alpha decodes");
        assert_eq!(picture.layout(), dav1d_oracle::Layout::I400);
        assert_eq!(verify(&avif::tests::file(alpha)), Ok(()));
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
