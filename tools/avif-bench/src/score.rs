//! How close an encoded image looks to its source: SSIMULACRA 2, by the
//! `ssimulacra2` program that comes with libjxl.
//!
//! Every encoder's output is decoded with dav1d and turned back into RGB the
//! same way, so a score is that of the encoder alone. None of this is part of
//! a measurement.

use std::{
    env,
    ffi::OsStr,
    fs::{self, File},
    io::BufWriter,
    path::{Path, PathBuf},
    process::{self, Command},
};

use crate::{
    codec::{self, Encoded},
    source::Input,
};

pub const PROGRAM: &str = "ssimulacra2";

/// The program, and the directory its input files are written to.
pub struct Scorer {
    program: PathBuf,
    directory: PathBuf,
}

impl Scorer {
    /// `None` when there is no such program. A bare name is looked for in
    /// `PATH`.
    pub fn new(program: &Path) -> Result<Option<Self>, String> {
        let Some(program) = find(program, env::var_os("PATH").as_deref()) else {
            return Ok(None);
        };
        let directory = env::temp_dir().join(format!("avif-bench-{}", process::id()));
        // Fails when it exists, so that everything in it is this program's.
        fs::create_dir(&directory).map_err(|error| failed(&directory, &error))?;
        Ok(Some(Self { program, directory }))
    }

    /// The program with links followed, which mostly says its version.
    pub fn program(&self) -> &Path {
        &self.program
    }

    fn source_file(&self) -> PathBuf {
        self.directory.join("source.png")
    }

    fn decoded_file(&self) -> PathBuf {
        self.directory.join("decoded.png")
    }

    /// Takes the image the next scores are about.
    pub fn source(&self, input: &Input) -> Result<Source<'_>, String> {
        let (pixels, _) = input.bytes.as_chunks::<4>();
        let source = Source {
            scorer: self,
            width: input.width,
            height: input.height,
            alpha: pixels.iter().any(|pixel| pixel[3] != 255),
        };
        write_png(&self.source_file(), input, source.alpha)?;
        Ok(source)
    }
}

impl Drop for Scorer {
    fn drop(&mut self) {
        // What cannot be removed is left to the system's temporary directory.
        let _ = fs::remove_file(self.source_file());
        let _ = fs::remove_file(self.decoded_file());
        let _ = fs::remove_dir(&self.directory);
    }
}

/// A source image that has been written for the program.
pub struct Source<'a> {
    scorer: &'a Scorer,
    width: u32,
    height: u32,
    alpha: bool,
}

impl Source<'_> {
    /// 100 for the very same image, less the worse it looks; it can be
    /// negative.
    pub fn score(&self, encoded: &Encoded) -> Result<f64, String> {
        let decoded = codec::decode_encoded(encoded).map_err(|error| error.to_string())?;
        if (decoded.width, decoded.height) != (self.width, self.height) {
            return Err("the encoded image has another size than the source".into());
        }
        let file = self.scorer.decoded_file();
        write_png(&file, &decoded, self.alpha)?;
        let program = &self.scorer.program;
        let output = Command::new(program)
            .arg(self.scorer.source_file())
            .arg(&file)
            .output()
            .map_err(|error| failed(program, &error))?;
        if !output.status.success() {
            let message = String::from_utf8_lossy(&output.stderr);
            return Err(failed(program, &format!("{}: {message}", output.status)));
        }
        let score = String::from_utf8_lossy(&output.stdout);
        score
            .trim()
            .parse()
            .ok()
            .filter(|score: &f64| score.is_finite())
            .ok_or_else(|| failed(program, &"printed no score"))
    }
}

fn failed(path: &Path, error: &dyn std::fmt::Display) -> String {
    format!("{}: {error}", path.display())
}

fn find(program: &Path, path: Option<&OsStr>) -> Option<PathBuf> {
    let candidates = if program.components().count() > 1 {
        vec![program.to_owned()]
    } else {
        env::split_paths(path?)
            .map(|directory| directory.join(program))
            .collect()
    };
    candidates
        .into_iter()
        .map(|mut candidate| {
            if candidate.extension().is_none() {
                candidate.set_extension(env::consts::EXE_EXTENSION);
            }
            candidate
        })
        .find(|candidate| candidate.is_file())
        .and_then(|candidate| candidate.canonicalize().ok())
}

/// Without a colour profile, which the program takes as sRGB.
fn write_png(path: &Path, image: &Input, alpha: bool) -> Result<(), String> {
    let file = File::create(path).map_err(|error| failed(path, &error))?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), image.width, image.height);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_compression(png::Compression::Fast);
    let write = |encoder: png::Encoder<'_, _>, bytes: &[u8]| {
        let mut writer = encoder.write_header()?;
        writer.write_image_data(bytes)?;
        writer.finish()
    };
    let written = if alpha {
        encoder.set_color(png::ColorType::Rgba);
        write(encoder, &image.bytes)
    } else {
        encoder.set_color(png::ColorType::Rgb);
        let (pixels, _) = image.bytes.as_chunks::<4>();
        let bytes: Vec<u8> = pixels
            .iter()
            .flat_map(|&[red, green, blue, _]| [red, green, blue])
            .collect();
        write(encoder, &bytes)
    };
    written.map_err(|error| failed(path, &error))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_a_program_by_path_and_by_name() {
        let program = env::current_exe().expect("the test is a program");
        let directory = program.parent().expect("it is in a directory");
        let name = Path::new(program.file_name().expect("it has a name"));
        let expected = program.canonicalize().ok();
        assert_eq!(find(&program, None), expected);
        assert_eq!(find(name, Some(directory.as_os_str())), expected);
        assert_eq!(find(name, None), None);
        assert_eq!(find(&directory.join("no such program"), None), None);
    }
}
