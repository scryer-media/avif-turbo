//! Encodes images at a ladder of qualities, so that encoders can be compared
//! over a range of sizes and not at one point.

use std::{
    fmt,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

use crate::{
    child::{self, Request},
    codec::{self, Implementation, Operation, Settings, Tune},
    delta, options, report,
    score::{self, Scorer},
    source,
};

/// The qualities stills are commonly written at.
const QUALITIES: [u8; 6] = [60, 70, 75, 80, 85, 90];
/// The levels of libaom that score about as [`QUALITIES`] do, best first.
const CQ_LEVELS: [u8; 6] = [13, 18, 22, 26, 30, 34];

/// Where the number of tiles comes from.
#[derive(Debug, PartialEq)]
enum Tiles {
    /// The encoder chooses.
    Own,
    /// Columns and rows as powers of two, for every image.
    Fixed([u8; 2]),
    /// What each image had in this earlier run.
    Of(PathBuf),
}

#[derive(Debug)]
pub struct Options {
    encoder: Implementation,
    threads: u16,
    speed: u8,
    levels: Vec<u8>,
    tiles: Tiles,
    /// Of libaom.
    tune: Tune,
    /// Of this repository's encoder.
    for_error: bool,
    /// The program that scores.
    ssimulacra2: PathBuf,
    json: PathBuf,
    paths: Vec<PathBuf>,
}

impl Options {
    pub fn parse(args: Vec<String>) -> Result<Self, String> {
        let mut args = args.into_iter();
        let mut encoder = Implementation::AvifTurbo;
        // What they may be depends on the encoder, which can come later.
        let (mut speed, mut levels) = (String::from("6"), None);
        let (mut threads, mut tiles) = (1, Tiles::Own);
        let (mut tune, mut for_error) = (None, false);
        let mut ssimulacra2 = PathBuf::from(score::PROGRAM);
        let mut json = None;
        let mut paths = Vec::new();
        while let Some(arg) = args.next() {
            if !arg.starts_with('-') {
                paths.push(arg.into());
                continue;
            }
            if arg == "--for-error" {
                for_error = true;
                continue;
            }
            let mut value = || args.next().ok_or_else(|| format!("{arg} takes a value"));
            match arg.as_str() {
                "--threads" => threads = number(&arg, &value()?, 1, 256)?,
                "--encoder" => {
                    let name = value()?;
                    encoder = [Implementation::AvifTurbo, Implementation::Libaom]
                        .into_iter()
                        .find(|encoder| encoder.name() == name)
                        .ok_or("--encoder takes avif-turbo or libaom")?;
                }
                "--speed" => speed = value()?,
                "--levels" => levels = Some(value()?),
                "--tiles" => tiles = Tiles::Fixed(options::tiles_log2(&value()?)?),
                "--tune" => tune = Some(options::tune(&value()?)?),
                "--tiles-of" => tiles = Tiles::Of(value()?.into()),
                "--ssimulacra2" => ssimulacra2 = value()?.into(),
                "--json" => json = Some(value()?.into()),
                _ => return Err(format!("unknown option {arg}")),
            }
        }
        if paths.is_empty() {
            return Err("no image given".into());
        }
        let libaom = encoder == Implementation::Libaom;
        let (slowest, fastest) = if libaom { (0, 9) } else { (1, 10) };
        let speed = number("--speed", &speed, slowest, fastest)?;
        let (low, high) = if libaom { (0, 63) } else { (1, 100) };
        let mut levels = match levels {
            Some(levels) => levels
                .split(',')
                .map(|level| number("--levels", level, low, high))
                .collect::<Result<Vec<_>, _>>()?,
            None if libaom => CQ_LEVELS.to_vec(),
            None => QUALITIES.to_vec(),
        };
        // The best quality first, which is what the tiles of another run are
        // matched by.
        levels.sort_unstable();
        if !libaom {
            levels.reverse();
        }
        if libaom == (tiles == Tiles::Own) {
            return Err(if libaom {
                "libaom needs --tiles-of or --tiles, because tiles cost bytes".into()
            } else {
                "--tiles and --tiles-of are for libaom; avif-turbo chooses its own".into()
            });
        }
        if tune.is_some() && !libaom {
            return Err("--tune is for libaom".into());
        }
        if for_error && libaom {
            return Err("--for-error is for avif-turbo; libaom has --tune psnr".into());
        }
        Ok(Self {
            encoder,
            threads,
            speed,
            levels,
            tiles,
            tune: tune.unwrap_or_default(),
            for_error,
            ssimulacra2,
            json: json.ok_or("--json says where the curves go")?,
            paths,
        })
    }

    /// Only what is of the encoder that runs is set.
    fn settings(&self, level: u8, tiles_log2: [u8; 2]) -> Settings {
        let settings = Settings {
            threads: self.threads,
            tiles_log2,
            ..Settings::default()
        };
        if self.encoder == Implementation::Libaom {
            Settings {
                cpu_used: self.speed,
                cq_level: level,
                tune: self.tune,
                ..settings
            }
        } else {
            Settings {
                speed: self.speed,
                quality: level,
                for_error: self.for_error,
                ..settings
            }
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
    /// The version and commit of a reference encoder.
    pub version: Option<String>,
    pub threads: u16,
    /// On the encoder's own scale.
    pub speed: u8,
    /// What a reference encoder was tuned for. Files of before it could be
    /// chosen lack it.
    #[serde(default)]
    pub tune: Option<Tune>,
    /// Whether this repository's encoder aimed for the least squared error.
    /// Files of before it could lack it.
    #[serde(default)]
    pub for_error: bool,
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
            "{}{} at speed {}{}{}, threads: {}",
            self.encoder.name(),
            self.version
                .as_ref()
                .map_or(String::new(), |version| format!(" {version}")),
            self.speed,
            self.tune
                .map_or(String::new(), |tune| format!(" tuned for {}", tune.name())),
            if self.for_error {
                " for squared error"
            } else {
                ""
            },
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
    /// The mirrored copies across and down it was scored as, when it is too
    /// small to be scored alone. Files of before that lack it.
    #[serde(default)]
    pub scored_tiled: Option<[u32; 2]>,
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
    /// PSNR of red, green and blue, and the mean SSIM of luma. An encoder tuned
    /// for one measure is better judged by several.
    #[serde(default)]
    pub psnr: Option<f64>,
    #[serde(default)]
    pub ssim: Option<f64>,
    pub cpu_ms: Option<f64>,
    #[serde(default)]
    pub wall_ms: Option<f64>,
    /// Millions of instructions retired and of cycles.
    #[serde(default)]
    pub instructions_m: Option<f64>,
    #[serde(default)]
    pub cycles_m: Option<f64>,
    pub peak_mb: Option<f64>,
    /// Columns and rows of tiles, as powers of two.
    pub tiles_log2: [i32; 2],
}

/// Encodes every image at every level. `false` when one of them failed.
pub fn run(options: &Options) -> Result<bool, String> {
    let libaom = options.encoder == Implementation::Libaom;
    if libaom && !aom_oracle::BUILT {
        return Err(aom_oracle::Error::NotBuilt.to_string());
    }
    let files = source::files(&options.paths, Operation::Encode)?;
    let tiles_of = match &options.tiles {
        Tiles::Of(path) => Some(delta::read(path).map_err(|error| error.to_string())?),
        Tiles::Own | Tiles::Fixed(_) => None,
    };
    // A sweep is long, so that its results can be written is checked first.
    report::check_outside(&options.json)?;
    let scorer = Scorer::new(&options.ssimulacra2)?
        .ok_or_else(|| format!("there is no program {}", options.ssimulacra2.display()))?;

    println!(
        "{:>5} {:>9} {:>7} {:>8} {:>9} {:>9} {:>8} {:>5}  image",
        "level", "AV1 kB", "bpp", "SSIMU2", "CPU ms", "instr M", "peak MB", "tiles"
    );
    let mut images = Vec::new();
    let mut complete = true;
    for file in &files {
        let curve = match (&options.tiles, &tiles_of) {
            (Tiles::Fixed(tiles), _) => Ok(vec![*tiles; options.levels.len()]),
            (_, Some(run)) => tiles_in(run, file, options.levels.len()),
            _ => Ok(vec![[0; 2]; options.levels.len()]),
        }
        .and_then(|tiles| sweep(options, &scorer, file, &tiles));
        match curve {
            Ok(curve) => images.push(curve),
            Err(error) => {
                eprintln!("avif-bench: {}: {error}", file.display());
                complete = false;
            }
        }
    }
    let document = Document {
        encoder: options.encoder,
        version: libaom.then(|| format!("{} ({})", aom_oracle::VERSION, aom_oracle::COMMIT)),
        threads: options.threads,
        speed: options.speed,
        tune: libaom.then_some(options.tune),
        for_error: options.for_error,
        debug_build: cfg!(debug_assertions),
        os: std::env::consts::OS.into(),
        arch: std::env::consts::ARCH.into(),
        ssimulacra2: scorer.program().into(),
        images,
    };
    report::write_document(&options.json, &document)?;
    Ok(complete)
}

/// The tiles an image had at each point of another run, best quality first.
/// The quality can change the number of tiles, so the points are paired in the
/// order of their quality.
fn tiles_in(run: &Document, file: &Path, levels: usize) -> Result<Vec<[u8; 2]>, String> {
    let curve = run
        .images
        .iter()
        .find(|curve| Path::new(curve.name()).as_os_str() == file.file_name().unwrap_or_default())
        .ok_or("the run of --tiles-of lacks the image")?;
    if curve.points.len() != levels {
        return Err(format!(
            "the run of --tiles-of has {} levels, not {levels}",
            curve.points.len()
        ));
    }
    let tiles = |point: &Point| point.tiles_log2.map(|log2| log2.clamp(0, 6) as u8);
    let mut points: Vec<&Point> = curve.points.iter().collect();
    points.sort_by(|a, b| b.score.total_cmp(&a.score));
    Ok(points.into_iter().map(tiles).collect())
}

/// Encodes an image at every level, each with its tiles.
fn sweep(
    options: &Options,
    scorer: &Scorer,
    file: &Path,
    tiles: &[[u8; 2]],
) -> Result<Curve, String> {
    let input = source::read(file, Operation::Encode)?;
    let source = scorer.source(&input)?;
    if let Some(copies) = source.tiled() {
        println!("{}", score::tiled_note(file, copies));
    }
    let mut points = Vec::with_capacity(options.levels.len());
    for (&level, &tiles) in options.levels.iter().zip(tiles) {
        let request = Request {
            operation: Operation::Encode,
            implementation: options.encoder,
            settings: options.settings(level, tiles),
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
            psnr: Some(score::psnr(&input, &rendered.image)),
            ssim: Some(score::ssim(&input, &rendered.image)),
            cpu_ms: millionths(sample.cpu_ns),
            wall_ms: millionths(Some(sample.wall_ns)),
            instructions_m: millionths(sample.instructions),
            cycles_m: millionths(sample.cycles),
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
        scored_tiled: source.tiled(),
        points,
    })
}

fn print(point: &Point, file: &Path) {
    let cell = |value: Option<f64>| value.map_or("-".into(), |value| format!("{value:.1}"));
    let [columns, rows] = point.tiles_log2.map(|log2| 1_u64 << log2.clamp(0, 6));
    println!(
        "{:>5} {:>9.2} {:>7.3} {:>8.2} {:>9} {:>9} {:>8} {:>5}  {}",
        point.level,
        point.av1_bytes as f64 / 1e3,
        point.bits_per_pixel,
        point.score,
        cell(point.cpu_ms),
        cell(point.instructions_m),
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
        assert_eq!(levels("--json o a.png"), Ok(vec![90, 85, 80, 75, 70, 60]));
        assert_eq!(
            levels("--levels 60,50,70,95 --json o a.png"),
            Ok(vec![95, 70, 60, 50])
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
        let settings = options.settings(70, [0; 2]);
        assert_eq!(
            (settings.speed, settings.threads, settings.quality),
            (4, 2, 70)
        );
        let line = "--speed 0 --encoder libaom --tiles 4x2 --json o a.png";
        let options = parse(line).expect("options");
        assert_eq!(options.levels, CQ_LEVELS);
        let settings = options.settings(18, [2, 1]);
        assert_eq!((settings.cpu_used, settings.cq_level), (0, 18));
        assert_eq!(settings.tiles_log2, [2, 1]);
    }

    #[test]
    fn asks_for_the_tiles_of_libaom() {
        let tiles = |line: &str| parse(line).map(|options| options.tiles);
        let libaom = "--encoder libaom --json o a.png";
        assert!(tiles(libaom).is_err());
        assert_eq!(
            tiles(&format!("--tiles 4x2 {libaom}")),
            Ok(Tiles::Fixed([2, 1]))
        );
        assert_eq!(
            tiles(&format!("--tiles-of a.json {libaom}")),
            Ok(Tiles::Of("a.json".into()))
        );
        assert!(tiles(&format!("--tiles 3x2 {libaom}")).is_err());
        assert!(tiles("--tiles 4x2 --json o a.png").is_err());
        assert!(parse("--tune iq --json o a.png").is_err());
        assert!(parse(&format!("--tiles 1x1 --tune fast {libaom}")).is_err());
        let tuned = parse(&format!("--tiles 1x1 --tune iq {libaom}"));
        assert_eq!(
            tuned.map(|options| options.settings(20, [0; 2]).tune),
            Ok(Tune::Iq)
        );
        assert!(tiles("--encoder dav1d --json o a.png").is_err());
        assert!(tiles(&format!("--tiles 1x1 --levels 64 {libaom}")).is_err());
        assert!(tiles(&format!("--tiles 1x1 --speed 10 {libaom}")).is_err());
    }

    #[test]
    fn codes_for_squared_error_when_asked() {
        let of = |line: &str| parse(line).map(|o| o.settings(70, [0; 2]).for_error);
        assert_eq!(of("--json o a.png"), Ok(false));
        assert_eq!(of("--for-error --speed 1 --json o a.png"), Ok(true));
        assert!(of("--for-error --encoder libaom --tiles 1x1 --json o a.png").is_err());
    }

    #[test]
    fn takes_the_tiles_of_the_same_place_on_the_ladder() {
        let point = |level, score, tiles_log2| Point {
            level,
            av1_bytes: 1,
            file_bytes: None,
            bits_per_pixel: 1.0,
            score,
            psnr: None,
            ssim: None,
            cpu_ms: None,
            wall_ms: None,
            instructions_m: None,
            cycles_m: None,
            peak_mb: None,
            tiles_log2,
        };
        let run = Document {
            encoder: Implementation::AvifTurbo,
            version: None,
            threads: 1,
            speed: 4,
            tune: None,
            for_error: false,
            debug_build: false,
            os: String::new(),
            arch: String::new(),
            ssimulacra2: PathBuf::new(),
            images: vec![Curve {
                file: "x/a.jpg".into(),
                width: 1,
                height: 1,
                scored_tiled: None,
                points: vec![point(60, 60.0, [2, 2]), point(90, 90.0, [3, 3])],
            }],
        };
        let tiles = |file: &str, levels| tiles_in(&run, Path::new(file), levels);
        assert_eq!(tiles("y/a.jpg", 2), Ok(vec![[3, 3], [2, 2]]));
        assert!(tiles("y/a.jpg", 3).is_err());
        assert!(tiles("y/b.jpg", 2).is_err());
    }
}
