//! How close an encoded image looks to its source: SSIMULACRA 2, by the
//! `ssimulacra2` program that comes with libjxl.
//!
//! Every encoder's output is decoded with dav1d and turned back into RGB the
//! same way, so a score is that of the encoder alone. None of this is part of
//! a measurement.
//!
//! The scores of the program in libjxl 0.11.2 jump where the shorter side of
//! an image falls under 113 samples, and again under 57: the same loss takes
//! up to twice as much off at 112 samples as at 113, and an encoder that wins
//! on one side of the jump can lose on the other. An image with such a side is
//! therefore scored [`laid_out`] with mirrored copies of itself.

use std::{
    env,
    ffi::OsStr,
    fs,
    io::BufWriter,
    path::{Path, PathBuf},
    process::{self, Command},
};

use crate::{private, source::Input};

pub const PROGRAM: &str = "ssimulacra2";

/// The shortest side whose scores are like those of larger images.
const SHORTEST_SIDE: u32 = 113;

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
        private::create_directory(&directory).map_err(|error| failed(&directory, &error))?;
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
            copies: copies(input.width, input.height),
            alpha: pixels.iter().any(|pixel| pixel[3] != 255),
        };
        source.write(&self.source_file(), input)?;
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
    /// How often the image is repeated along each axis before it is scored.
    copies: [u32; 2],
    alpha: bool,
}

impl Source<'_> {
    /// The copies across and down of an image that is scored tiled.
    pub fn tiled(&self) -> Option<[u32; 2]> {
        (self.copies != [1; 2]).then_some(self.copies)
    }

    fn write(&self, path: &Path, image: &Input) -> Result<(), String> {
        if self.tiled().is_some() {
            write_png(path, &laid_out(image, self.copies), self.alpha)
        } else {
            write_png(path, image, self.alpha)
        }
    }

    /// 100 for the very same image, less the worse it looks; it can be
    /// negative.
    pub fn score(&self, decoded: &Input) -> Result<f64, String> {
        if (decoded.width, decoded.height) != (self.width, self.height) {
            return Err("the encoded image has another size than the source".into());
        }
        let file = self.scorer.decoded_file();
        self.write(&file, decoded)?;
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

/// What is printed of an image that is scored tiled.
pub fn tiled_note(file: &Path, [across, down]: [u32; 2]) -> String {
    format!(
        "scored as {across}x{down} mirrored copies: {}",
        file.display()
    )
}

/// How often an image is repeated along each axis for both sides to reach
/// [`SHORTEST_SIDE`].
fn copies(width: u32, height: u32) -> [u32; 2] {
    [width, height].map(|side| SHORTEST_SIDE.div_ceil(side.max(1)))
}

/// The image so many times across and down, every other copy mirrored, so that
/// it has no edge where two copies meet.
fn laid_out(image: &Input, [across, down]: [u32; 2]) -> Input {
    let row_bytes = image.width as usize * 4;
    let rows: Vec<&[u8]> = image.bytes.chunks_exact(row_bytes).collect();
    let mut bytes = Vec::with_capacity(image.bytes.len() * across as usize * down as usize);
    for y in 0..down {
        for i in 0..rows.len() {
            let row = rows[if y % 2 == 0 { i } else { rows.len() - 1 - i }];
            let (pixels, _) = row.as_chunks::<4>();
            for x in 0..across {
                if x % 2 == 0 {
                    bytes.extend_from_slice(row);
                } else {
                    bytes.extend(pixels.iter().rev().flatten());
                }
            }
        }
    }
    Input {
        width: image.width * across,
        height: image.height * down,
        bytes,
    }
}

/// The peak signal to noise ratio of red, green and blue together, in dB.
/// 100 for the very same image.
pub fn psnr(source: &Input, decoded: &Input) -> f64 {
    let (a, b) = (
        source.bytes.as_chunks::<4>().0,
        decoded.bytes.as_chunks::<4>().0,
    );
    let total: u64 = a
        .iter()
        .zip(b)
        .flat_map(|(a, b)| (0..3).map(|i| u64::from(a[i].abs_diff(b[i])).pow(2)))
        .sum();
    if total == 0 {
        return 100.0;
    }
    let mean = total as f64 / (a.len() * 3) as f64;
    10.0 * (255.0 * 255.0 / mean).log10()
}

/// The mean structural similarity of luma, from 8x8 windows every 4 samples.
///
/// Z. Wang, A. C. Bovik, H. R. Sheikh and E. P. Simoncelli, "Image quality
/// assessment: from error visibility to structural similarity", 2004.
pub fn ssim(source: &Input, decoded: &Input) -> f64 {
    const SIDE: usize = 8;
    const C1: f64 = (0.01 * 255.0) * (0.01 * 255.0);
    const C2: f64 = (0.03 * 255.0) * (0.03 * 255.0);
    let luma = |image: &Input| -> Vec<f64> {
        let (pixels, _) = image.bytes.as_chunks::<4>();
        pixels
            .iter()
            .map(|&[r, g, b, _]| 0.299 * f64::from(r) + 0.587 * f64::from(g) + 0.114 * f64::from(b))
            .collect()
    };
    let (a, b) = (luma(source), luma(decoded));
    let (width, height) = (source.width as usize, source.height as usize);
    let (w, h) = (width.min(SIDE), height.min(SIDE));
    let count = (w * h) as f64;
    let (mut total, mut windows) = (0.0, 0_u64);
    for y in (0..=height - h).step_by(4) {
        for x in (0..=width - w).step_by(4) {
            let [mut sa, mut sb, mut aa, mut bb, mut ab] = [0.0; 5];
            for row in y..y + h {
                let row = row * width + x;
                for (&a, &b) in a[row..row + w].iter().zip(&b[row..row + w]) {
                    sa += a;
                    sb += b;
                    aa += a * a;
                    bb += b * b;
                    ab += a * b;
                }
            }
            let (ma, mb) = (sa / count, sb / count);
            let (va, vb) = (aa / count - ma * ma, bb / count - mb * mb);
            let covariance = ab / count - ma * mb;
            total += (2.0 * ma * mb + C1) * (2.0 * covariance + C2)
                / ((ma * ma + mb * mb + C1) * (va + vb + C2));
            windows += 1;
        }
    }
    total / windows as f64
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

/// Without a colour profile, which the program takes as sRGB. Replaces the image
/// that was scored before.
fn write_png(path: &Path, image: &Input, alpha: bool) -> Result<(), String> {
    let file = private::replace_file(path).map_err(|error| failed(path, &error))?;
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
    fn measures_a_known_error() {
        let image = |offset: u8| Input {
            width: 16,
            height: 12,
            bytes: (0..16 * 12)
                .flat_map(|i| [100 + i as u8 % 50 + offset, 90, 80, 255])
                .collect(),
        };
        let source = image(0);
        assert_eq!(psnr(&source, &source), 100.0);
        assert!((ssim(&source, &source) - 1.0).abs() < 1e-9);
        // An error of 3 in one of three channels: a mean square of 3.
        let expected = 10.0 * (255.0 * 255.0 / 3.0_f64).log10();
        assert!((psnr(&source, &image(3)) - expected).abs() < 1e-9);
        let similarity = ssim(&source, &image(3));
        assert!(similarity < 1.0 && similarity > 0.99);
    }

    #[test]
    fn repeats_images_with_a_short_side() {
        for (width, height, expected) in [
            (113, 113, [1, 1]),
            (2000, 3000, [1, 1]),
            (112, 168, [2, 1]),
            (70, 105, [2, 2]),
            (300, 40, [1, 3]),
            (1, 1, [113, 113]),
        ] {
            assert_eq!(copies(width, height), expected, "{width}x{height}");
        }
    }

    #[test]
    fn mirrors_every_other_copy() {
        let image = |width, height, gray: &[u8]| Input {
            width,
            height,
            bytes: gray.iter().flat_map(|&g| [g, g + 100, 7, 255]).collect(),
        };
        let small = image(2, 2, &[1, 2, 3, 4]);
        let expected = [
            1, 2, 2, 1, 1, 2, //
            3, 4, 4, 3, 3, 4, //
            3, 4, 4, 3, 3, 4, //
            1, 2, 2, 1, 1, 2,
        ];
        let tiled = laid_out(&small, [3, 2]);
        let expected = image(6, 4, &expected);
        assert_eq!((tiled.width, tiled.height), (6, 4));
        assert_eq!(tiled.bytes, expected.bytes);
        assert_eq!(laid_out(&small, [1, 1]).bytes, small.bytes);
    }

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
