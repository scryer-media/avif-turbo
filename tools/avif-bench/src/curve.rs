//! Encodes images at a ladder of qualities, so that encoders can be compared
//! over a range of sizes and not at one point.

use std::{
    fmt,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

use crate::{
    child::{self, Request},
    codec::{self, Implementation, Operation, Settings},
    report,
    score::{self, Scorer},
    source,
};

/// The qualities stills are commonly written at.
const QUALITIES: [u8; 6] = [60, 70, 75, 80, 85, 90];

#[derive(Debug)]
pub struct Options {
    encoder: Implementation,
    threads: u16,
    speed: u8,
    levels: Vec<u8>,
    /// The program that scores.
    ssimulacra2: PathBuf,
    json: PathBuf,
    paths: Vec<PathBuf>,
}

impl Options {
    pub fn parse(args: Vec<String>) -> Result<Self, String> {
        let mut args = args.into_iter();
        let (mut threads, mut speed, mut levels) = (1, 6, QUALITIES.to_vec());
        let mut ssimulacra2 = PathBuf::from(score::PROGRAM);
        let mut json = None;
        let mut paths = Vec::new();
        while let Some(arg) = args.next() {
            if !arg.starts_with('-') {
                paths.push(arg.into());
                continue;
            }
            let mut value = || args.next().ok_or_else(|| format!("{arg} takes a value"));
            match arg.as_str() {
                "--threads" => threads = number(&arg, &value()?, 1, 256)?,
                "--speed" => speed = number(&arg, &value()?, 1, 10)?,
                "--levels" => {
                    levels = value()?
                        .split(',')
                        .map(|level| number(&arg, level, 1, 100))
                        .collect::<Result<_, _>>()?;
                }
                "--ssimulacra2" => ssimulacra2 = value()?.into(),
                "--json" => json = Some(value()?.into()),
                _ => return Err(format!("unknown option {arg}")),
            }
        }
        if paths.is_empty() {
            return Err("no image given".into());
        }
        Ok(Self {
            encoder: Implementation::Dav1fe,
            threads,
            speed,
            levels,
            ssimulacra2,
            json: json.ok_or("--json says where the curves go")?,
            paths,
        })
    }

    fn settings(&self, level: u8) -> Settings {
        Settings {
            threads: self.threads,
            speed: self.speed,
            quality: level,
            ..Settings::default()
        }
    }
}

fn number<T>(name: &str, value: &str, low: T, high: T) -> Result<T, String>
where
    T: std::str::FromStr + PartialOrd + fmt::Display,
{
    let number = value.parse().ok();
    number
        .filter(|number| (&low..=&high).contains(&number))
        .ok_or_else(|| format!("{name} takes {low} to {high}"))
}

/// What a sweep writes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Document {
    pub encoder: Implementation,
    pub threads: u16,
    /// On the encoder's own scale.
    pub speed: u8,
    pub debug_build: bool,
    pub os: String,
    pub arch: String,
    /// The program that gave the scores.
    pub ssimulacra2: PathBuf,
    pub images: Vec<Curve>,
}

impl Document {
    /// What was measured, in a line.
    pub fn describe(&self) -> String {
        format!(
            "{} at speed {}, threads: {}",
            self.encoder.name(),
            self.speed,
            self.threads
        )
    }
}

/// What an image came to at each quality.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Curve {
    pub file: String,
    pub width: u32,
    pub height: u32,
    pub points: Vec<Point>,
}

impl Curve {
    /// The name of the file without its directory, by which runs are matched.
    pub fn name(&self) -> &str {
        let name = Path::new(&self.file).file_name();
        name.and_then(|name| name.to_str()).unwrap_or(&self.file)
    }
}

/// One encode.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Point {
    /// The quality on the encoder's own scale.
    pub level: u8,
    /// Bytes of AV1 data, which is what is compared: not every encoder here
    /// writes a container.
    pub av1_bytes: u64,
    /// Bytes of the AVIF file, from an encoder that writes one.
    pub file_bytes: Option<u64>,
    /// Bits of AV1 data for each pixel.
    pub bits_per_pixel: f64,
    /// SSIMULACRA 2 against the source.
    pub score: f64,
    pub cpu_ms: Option<f64>,
    pub peak_mb: Option<f64>,
    /// Columns and rows of tiles, as powers of two.
    pub tiles_log2: [i32; 2],
}

/// Encodes every image at every level. `false` when one of them failed.
pub fn run(options: &Options) -> Result<bool, String> {
    let files = source::files(&options.paths, Operation::Encode)?;
    // A sweep is long, so that its results can be written is checked first.
    report::check_outside(&options.json)?;
    let scorer = Scorer::new(&options.ssimulacra2)?
        .ok_or_else(|| format!("there is no program {}", options.ssimulacra2.display()))?;

    println!(
        "{:>5} {:>9} {:>7} {:>8} {:>9} {:>8} {:>5}  image",
        "level", "AV1 kB", "bpp", "SSIMU2", "CPU ms", "peak MB", "tiles"
    );
    let mut images = Vec::new();
    let mut complete = true;
    for file in &files {
        match sweep(options, &scorer, file) {
            Ok(curve) => images.push(curve),
            Err(error) => {
                eprintln!("avif-bench: {}: {error}", file.display());
                complete = false;
            }
        }
    }
    let document = Document {
        encoder: options.encoder,
        threads: options.threads,
        speed: options.speed,
        debug_build: cfg!(debug_assertions),
        os: std::env::consts::OS.into(),
        arch: std::env::consts::ARCH.into(),
        ssimulacra2: scorer.program().into(),
        images,
    };
    report::write_document(&options.json, &document)?;
    Ok(complete)
}

fn sweep(options: &Options, scorer: &Scorer, file: &Path) -> Result<Curve, String> {
    let input = source::read(file, Operation::Encode)?;
    let source = scorer.source(&input)?;
    let mut points = Vec::with_capacity(options.levels.len());
    for &level in &options.levels {
        let request = Request {
            operation: Operation::Encode,
            implementation: options.encoder,
            settings: options.settings(level),
        };
        let (sample, encoded) = child::run(&request, &input)?;
        let encoded = encoded.ok_or("no encoded image")?;
        let rendered = codec::render(&encoded).map_err(|error| error.to_string())?;
        let av1_bytes = sample.av1_bytes.ok_or("no size")?;
        let pixels = f64::from(sample.width) * f64::from(sample.height);
        let millionths = |value: Option<u64>| value.map(|value| value as f64 / 1e6);
        let point = Point {
            level,
            av1_bytes,
            file_bytes: sample.file_bytes,
            bits_per_pixel: av1_bytes as f64 * 8.0 / pixels,
            score: source.score(&rendered.image)?,
            cpu_ms: millionths(sample.cpu_ns),
            peak_mb: millionths(sample.peak_bytes),
            tiles_log2: [rendered.tiles.columns_log2, rendered.tiles.rows_log2],
        };
        print(&point, file);
        points.push(point);
    }
    Ok(Curve {
        file: file.display().to_string(),
        width: input.width,
        height: input.height,
        points,
    })
}

fn print(point: &Point, file: &Path) {
    let cell = |value: Option<f64>| value.map_or("-".into(), |value| format!("{value:.1}"));
    let [columns, rows] = point.tiles_log2.map(|log2| 1_u64 << log2.clamp(0, 6));
    println!(
        "{:>5} {:>9.2} {:>7.3} {:>8.2} {:>9} {:>8} {:>5}  {}",
        point.level,
        point.av1_bytes as f64 / 1e3,
        point.bits_per_pixel,
        point.score,
        cell(point.cpu_ms),
        cell(point.peak_mb),
        format!("{columns}x{rows}"),
        file.display()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(line: &str) -> Result<Options, String> {
        Options::parse(line.split(' ').map(String::from).collect())
    }

    #[test]
    fn reads_the_ladder() {
        let levels = |line: &str| parse(line).map(|options| options.levels);
        assert_eq!(levels("--json o a.png"), Ok(QUALITIES.to_vec()));
        assert_eq!(
            levels("--levels 50,60,70,95 --json o a.png"),
            Ok(vec![50, 60, 70, 95])
        );
        for wrong in ["", "50,", "0,50", "50,101", "x"] {
            assert!(levels(&format!("--levels {wrong} --json o a.png")).is_err());
        }
        assert!(levels("a.png").is_err());
        assert!(levels("--json o").is_err());
        assert!(levels("--json o --quality 50 a.png").is_err());
    }

    #[test]
    fn gives_the_level_to_the_encoder() {
        let options = parse("--speed 4 --threads 2 --json o a.png").expect("options");
        let settings = options.settings(70);
        assert_eq!(
            (settings.speed, settings.threads, settings.quality),
            (4, 2, 70)
        );
    }
}
