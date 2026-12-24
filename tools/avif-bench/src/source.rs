//! Finds the images and reads them into what a child process starts from.

use std::{
    fs, io,
    path::{Path, PathBuf},
};

use zune_jpeg::{
    JpegDecoder,
    zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions},
};

use crate::codec::Operation;

/// The most pixels a source image may have.
const MAX_PIXELS: u64 = 1 << 28;
/// AV1 allows no larger side.
const MAX_SIDE: usize = 65_536;

/// What a child process works on.
pub struct Input {
    /// Size of the image to encode; 0 by 0 when decoding.
    pub width: u32,
    pub height: u32,
    /// RGBA with 8 bits a channel, or an AVIF file.
    pub bytes: Vec<u8>,
}

/// The images named and those under the directories named, each directory's
/// sorted by path.
pub fn files(paths: &[PathBuf], operation: Operation) -> Result<Vec<PathBuf>, String> {
    let extensions: &[&str] = match operation {
        Operation::Encode => &["jpg", "jpeg", "png"],
        Operation::Decode => &["avif"],
    };
    let mut files = Vec::new();
    for path in paths {
        if path.is_dir() {
            let start = files.len();
            collect(path, extensions, &mut files)
                .map_err(|error| format!("{}: {error}", path.display()))?;
            files[start..].sort();
        } else {
            files.push(path.clone());
        }
    }
    if files.is_empty() {
        return Err(format!("no {} files", extensions.join(", ")));
    }
    Ok(files)
}

/// Links are not followed.
fn collect(directory: &Path, extensions: &[&str], files: &mut Vec<PathBuf>) -> io::Result<()> {
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        let (path, kind) = (entry.path(), entry.file_type()?);
        let wanted = path.extension().is_some_and(|extension| {
            extensions
                .iter()
                .any(|wanted| extension.eq_ignore_ascii_case(wanted))
        });
        if kind.is_dir() {
            collect(&path, extensions, files)?;
        } else if kind.is_file() && wanted {
            files.push(path);
        }
    }
    Ok(())
}

pub fn read(path: &Path, operation: Operation) -> Result<Input, String> {
    let bytes = fs::read(path).map_err(|error| error.to_string())?;
    match operation {
        Operation::Decode => Ok(Input {
            width: 0,
            height: 0,
            bytes,
        }),
        Operation::Encode if bytes.starts_with(&[0xFF, 0xD8]) => read_jpeg(&bytes),
        Operation::Encode if bytes.starts_with(b"\x89PNG") => read_png(&bytes),
        Operation::Encode => Err("neither a JPEG nor a PNG".into()),
    }
}

fn read_jpeg(file: &[u8]) -> Result<Input, String> {
    let options = DecoderOptions::default()
        .set_max_width(MAX_SIDE)
        .set_max_height(MAX_SIDE)
        .jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(file), options);
    decoder
        .decode_headers()
        .map_err(|error| error.to_string())?;
    let (width, height) = decoder.dimensions().ok_or("no size in the JPEG")?;
    let size = checked_size(width, height)?;
    let pixels = decoder.decode().map_err(|error| error.to_string())?;
    rgba(size, &pixels, 3)
}

fn read_png(file: &[u8]) -> Result<Input, String> {
    let limits = png::Limits {
        bytes: MAX_PIXELS as usize * 4,
    };
    let mut decoder = png::Decoder::new_with_limits(file, limits);
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().map_err(|error| error.to_string())?;
    let info = reader.info();
    let size = checked_size(info.width as usize, info.height as usize)?;
    let mut pixels = vec![0; reader.output_buffer_size()];
    let frame = reader
        .next_frame(&mut pixels)
        .map_err(|error| error.to_string())?;
    pixels.truncate(frame.buffer_size());
    rgba(size, &pixels, frame.color_type.samples())
}

fn checked_size(width: usize, height: usize) -> Result<(u32, u32), String> {
    let sides = 1..=MAX_SIDE;
    if !sides.contains(&width)
        || !sides.contains(&height)
        || width as u64 * height as u64 > MAX_PIXELS
    {
        return Err(format!("{width}x{height} is out of range"));
    }
    Ok((width as u32, height as u32))
}

/// Turns grey, grey with alpha, RGB or RGBA into RGBA.
fn rgba((width, height): (u32, u32), pixels: &[u8], channels: usize) -> Result<Input, String> {
    let count = width as usize * height as usize;
    if pixels.len() != count * channels {
        return Err("the decoded image has the wrong size".into());
    }
    let mut bytes = Vec::with_capacity(count * 4);
    for pixel in pixels.chunks_exact(channels) {
        bytes.extend(match *pixel {
            [grey] => [grey, grey, grey, 255],
            [grey, alpha] => [grey, grey, grey, alpha],
            [red, green, blue] => [red, green, blue, 255],
            [red, green, blue, alpha] => [red, green, blue, alpha],
            _ => return Err(format!("{channels} channels")),
        });
    }
    Ok(Input {
        width,
        height,
        bytes,
    })
}
