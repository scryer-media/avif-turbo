//! The table on the standard output and the JSON file.

use std::{fs, io::Write, path::Path};

use serde::Serialize;

use crate::{
    child::Sample,
    codec::{Implementation, Operation, Settings},
    options::Options,
};

/// The figures of one image.
#[derive(Serialize)]
pub struct Entry {
    pub file: String,
    pub threads: u16,
    /// One for each implementation, this repository's codec first.
    pub measurements: Vec<Measurement>,
    /// The `cq-level` libaom ran at.
    pub cq_level: Option<u8>,
}

/// What an image costs with one implementation.
#[derive(Serialize)]
pub struct Measurement {
    pub implementation: Implementation,
    /// SSIMULACRA 2 of what an encoder wrote against the source.
    pub score: Option<f64>,
    /// Columns and rows of tiles an encoder wrote.
    pub tiles: Option<[i32; 2]>,
    pub median: Sample,
    pub runs: Vec<Sample>,
}

/// What is known of an encoder's output besides its size.
#[derive(Clone, Copy, Default)]
pub struct Written {
    pub score: Option<f64>,
    pub tiles: Option<[i32; 2]>,
}

impl Measurement {
    /// `None` without any runs.
    pub fn new(
        implementation: Implementation,
        runs: Vec<Sample>,
        written: Written,
    ) -> Option<Self> {
        let first = runs.first()?;
        let median = Sample {
            width: first.width,
            height: first.height,
            av1_bytes: median(&runs, |run| run.av1_bytes),
            file_bytes: median(&runs, |run| run.file_bytes),
            wall_ns: median(&runs, |run| Some(run.wall_ns))?,
            cpu_ns: median(&runs, |run| run.cpu_ns),
            instructions: median(&runs, |run| run.instructions),
            cycles: median(&runs, |run| run.cycles),
            peak_bytes: median(&runs, |run| run.peak_bytes),
            added_bytes: median(&runs, |run| run.added_bytes),
        };
        Some(Self {
            implementation,
            score: written.score,
            tiles: written.tiles,
            median,
            runs,
        })
    }
}

/// The middle value, or the upper of the two middle ones. `None` when a run
/// lacks the figure.
fn median(runs: &[Sample], figure: impl Fn(&Sample) -> Option<u64>) -> Option<u64> {
    let mut values = runs.iter().map(figure).collect::<Option<Vec<_>>>()?;
    values.sort_unstable();
    values.get(values.len() / 2).copied()
}

/// A line of the table: one image, or all of them.
#[derive(Clone, Copy, Default)]
struct Figures {
    pixels: u64,
    wall_ns: u64,
    cpu_ns: Option<u64>,
    instructions: Option<u64>,
    cycles: Option<u64>,
    peak_bytes: Option<u64>,
    added_bytes: Option<u64>,
    av1_bytes: Option<u64>,
    file_bytes: Option<u64>,
}

impl Figures {
    fn of(sample: &Sample) -> Self {
        Self {
            pixels: u64::from(sample.width) * u64::from(sample.height),
            wall_ns: sample.wall_ns,
            cpu_ns: sample.cpu_ns,
            instructions: sample.instructions,
            cycles: sample.cycles,
            peak_bytes: sample.peak_bytes,
            added_bytes: sample.added_bytes,
            av1_bytes: sample.av1_bytes,
            file_bytes: sample.file_bytes,
        }
    }

    /// Adds times and sizes up, and keeps the larger peak.
    fn and(self, other: Self) -> Self {
        let sum = |a: Option<u64>, b: Option<u64>| Some(a? + b?);
        Self {
            pixels: self.pixels + other.pixels,
            wall_ns: self.wall_ns + other.wall_ns,
            cpu_ns: sum(self.cpu_ns, other.cpu_ns),
            instructions: sum(self.instructions, other.instructions),
            cycles: sum(self.cycles, other.cycles),
            peak_bytes: self.peak_bytes.max(other.peak_bytes),
            added_bytes: self.added_bytes.max(other.added_bytes),
            av1_bytes: sum(self.av1_bytes, other.av1_bytes),
            file_bytes: sum(self.file_bytes, other.file_bytes),
        }
    }

    /// The columns after the size of the image, in the order of [`COLUMNS`].
    fn columns(&self) -> [Option<f64>; 8] {
        let scaled = |value: Option<u64>, scale: f64| value.map(|value| value as f64 / scale);
        [
            scaled(Some(self.wall_ns), 1e6),
            scaled(self.cpu_ns, 1e6),
            scaled(self.instructions, 1e6),
            scaled(self.cycles, 1e6),
            scaled(self.peak_bytes, 1e6),
            scaled(self.added_bytes, 1e6),
            scaled(self.av1_bytes, 1e3),
            scaled(self.file_bytes, 1e3),
        ]
    }
}

const COLUMNS: [&str; 8] = [
    "wall ms", "CPU ms", "instr M", "cycles M", "peak MB", "added MB", "AV1 kB", "file kB",
];

fn cell(value: Option<f64>) -> String {
    value.map_or("-".into(), |value| format!("{value:.2}"))
}

/// The scores of an image or the means of several, the level libaom ran at,
/// and the tiles of each encoder.
#[derive(Clone, PartialEq, Debug)]
struct Quality {
    scores: Vec<Option<f64>>,
    cq_level: Option<u8>,
    tiles: Vec<Option<[i32; 2]>>,
}

impl Quality {
    fn of(entry: &Entry) -> Self {
        Self {
            scores: entry.measurements.iter().map(|one| one.score).collect(),
            cq_level: entry.cq_level,
            tiles: entry.measurements.iter().map(|one| one.tiles).collect(),
        }
    }

    /// The means over the images; the level and the tiles are kept where all
    /// have the same.
    fn mean(all: &[Self]) -> Option<Self> {
        let first = all.first()?;
        let mean = |index: usize| {
            let scores = all.iter().map(|one| one.scores.get(index).copied()?);
            let scores = scores.collect::<Option<Vec<_>>>()?;
            Some(scores.iter().sum::<f64>() / scores.len() as f64)
        };
        Some(Self {
            scores: (0..first.scores.len()).map(mean).collect(),
            cq_level: first
                .cq_level
                .filter(|_| all.iter().all(|one| one.cq_level == first.cq_level)),
            tiles: if all.iter().all(|one| one.tiles == first.tiles) {
                first.tiles.clone()
            } else {
                vec![None; first.tiles.len()]
            },
        })
    }

    /// Empty where there is nothing to compare.
    fn columns(&self) -> String {
        if self.scores.len() < 2 {
            return String::new();
        }
        let level = self.cq_level.map_or("-".into(), |level| level.to_string());
        let scores = self
            .scores
            .iter()
            .map(|&score| format!(" {:>9}", cell(score)));
        let tiles = self.tiles.iter().map(|tiles| {
            let tiles = tiles.map_or("-".into(), |[columns, rows]| format!("{columns}x{rows}"));
            format!(" {tiles:>7}")
        });
        let (scores, tiles): (String, String) = (scores.collect(), tiles.collect());
        format!("{scores} {level:>5}{tiles}")
    }
}

/// Prints a table for each number of threads: a line for each image and one
/// for all of them. With a reference, every figure is followed by the
/// reference's and by their ratio.
pub fn print(implementations: &[Implementation], threads: &[u16], entries: &[Entry]) {
    for &count in threads {
        if threads.len() > 1 {
            println!("threads: {count}");
        }
        let entries: Vec<&Entry> = entries.iter().filter(|one| one.threads == count).collect();
        print_table(implementations, &entries);
    }
}

fn print_table(implementations: &[Implementation], entries: &[&Entry]) {
    let lines: Vec<(Vec<Figures>, &str)> = entries
        .iter()
        .map(|entry| {
            let figures = entry.measurements.iter();
            let figures = figures.map(|measurement| Figures::of(&measurement.median));
            (figures.collect(), entry.file.as_str())
        })
        .collect();
    let Some(((first, _), rest)) = lines.split_first() else {
        return;
    };
    let total = rest.iter().fold(first.clone(), |total, (figures, _)| {
        let pairs = total.into_iter().zip(figures);
        pairs.map(|(total, &figures)| total.and(figures)).collect()
    });

    let reference = implementations.get(1);
    if let Some(reference) = reference {
        println!(
            "ratio: {} / {}; above 1, {1} takes less",
            reference.name(),
            Implementation::AvifTurbo.name()
        );
    }
    let mut heading = format!("{:>8}", "MP");
    for column in COLUMNS {
        heading += &format!(" {column:>9}");
        if let Some(reference) = reference {
            heading += &format!(" {:>9} {:>6}", reference.name(), "ratio");
        }
    }
    let qualities: Vec<Quality> = entries.iter().map(|entry| Quality::of(entry)).collect();
    let encoders = reference.filter(|&&reference| reference == Implementation::Libaom);
    let columns = |quality: &Quality| encoders.map_or(String::new(), |_| quality.columns());
    let mean = Quality::mean(&qualities).map_or(String::new(), |mean| columns(&mean));
    if let Some(reference) = encoders {
        let name = reference.name();
        heading += &format!(
            " {:>9} {name:>9} {:>5} {:>7} {name:>7}",
            "SSIMU2", "level", "tiles"
        );
    }
    println!("{heading}  image");
    for ((figures, name), quality) in lines.iter().zip(&qualities) {
        print_line(figures, &columns(quality), name);
    }
    if lines.len() > 1 {
        print_line(&total, &mean, "all (largest peaks, mean scores)");
    }
}

fn print_line(figures: &[Figures], quality: &str, name: &str) {
    let Some((ours, reference)) = figures.split_first() else {
        return;
    };
    let mut line = format!("{:>8.3}", ours.pixels as f64 / 1e6);
    let reference = reference.first().map(Figures::columns);
    for (index, ours) in ours.columns().into_iter().enumerate() {
        line += &format!(" {:>9}", cell(ours));
        if let Some(reference) = reference {
            let theirs = reference[index];
            let ratio = theirs.zip(ours).map(|(theirs, ours)| theirs / ours);
            line += &format!(" {:>9} {:>6}", cell(theirs), cell(ratio));
        }
    }
    println!("{line}{quality}  {name}");
}

#[derive(Serialize)]
struct Document<'a> {
    operation: Operation,
    settings: &'a Settings,
    runs: usize,
    debug_build: bool,
    os: &'static str,
    arch: &'static str,
    dav1d_version: &'static str,
    dav1d_commit: &'static str,
    dav1d_assembly: bool,
    libaom_version: &'static str,
    libaom_commit: &'static str,
    /// Whether each image has a libaom level of its own.
    match_quality: bool,
    /// Whether libaom's tiles are those of this repository's encoder.
    match_tiles: bool,
    /// The program that gave the scores.
    ssimulacra2: Option<&'a Path>,
    images: &'a [Entry],
}

/// Writes every figure to a file outside this repository.
pub fn write_json(
    path: &Path,
    options: &Options,
    ssimulacra2: Option<&Path>,
    entries: &[Entry],
) -> Result<(), String> {
    let document = Document {
        operation: options.operation,
        settings: &options.settings,
        runs: options.runs,
        debug_build: cfg!(debug_assertions),
        os: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        dav1d_version: dav1d_oracle::VERSION,
        dav1d_commit: dav1d_oracle::COMMIT,
        dav1d_assembly: dav1d_oracle::has_assembly(),
        libaom_version: aom_oracle::VERSION,
        libaom_commit: aom_oracle::COMMIT,
        match_quality: options.match_quality,
        match_tiles: options.match_tiles,
        ssimulacra2,
        images: entries,
    };
    write_document(path, &document)
}

/// Writes measurements to a file outside this repository.
pub fn write_document(path: &Path, document: &impl Serialize) -> Result<(), String> {
    check_outside(path)?;
    let failed = |error: &dyn std::fmt::Display| format!("{}: {error}", path.display());
    let mut text = serde_json::to_string_pretty(document).map_err(|error| failed(&error))?;
    text.push('\n');
    fs::write(path, text).map_err(|error| failed(&error))
}

/// Refuses a file for measurements that would lie in this repository, or whose
/// directory does not exist.
pub fn check_outside(path: &Path) -> Result<(), String> {
    match in_repository(path) {
        Ok(false) => Ok(()),
        Ok(true) => Err(format!(
            "{}: measurements stay outside the repository",
            path.display()
        )),
        Err(error) => Err(format!("{}: {error}", path.display())),
    }
}

/// Writes an encoded file to a directory outside this repository, under the
/// name of the image it was made from.
pub fn save(directory: &Path, image: &Path, file: &[u8]) -> Result<(), String> {
    let mut path = directory.join(image.file_name().ok_or("the image has no name")?);
    path.set_extension("avif");
    let failed = |error: &dyn std::fmt::Display| format!("{}: {error}", path.display());
    if in_repository(&path).map_err(|error| failed(&error))? {
        return Err(failed(&"encoded images stay outside the repository"));
    }
    fs::File::create_new(&path)
        .and_then(|mut output| output.write_all(file))
        .map_err(|error| failed(&error))
}

/// Whether a file to be written lies in a checkout of this repository.
fn in_repository(path: &Path) -> std::io::Result<bool> {
    let directory = match path.parent() {
        Some(parent) if parent != Path::new("") => parent,
        _ => Path::new("."),
    };
    Ok(directory
        .canonicalize()?
        .ancestors()
        .any(|ancestor| ancestor.join("tools/avif-bench/Cargo.toml").is_file()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(wall_ns: u64, cpu_ns: Option<u64>) -> Sample {
        Sample {
            width: 10,
            height: 20,
            av1_bytes: None,
            file_bytes: Some(wall_ns),
            wall_ns,
            cpu_ns,
            instructions: Some(wall_ns * 3),
            cycles: None,
            peak_bytes: Some(wall_ns * 2),
            added_bytes: Some(1),
        }
    }

    #[test]
    fn takes_the_median_of_each_figure() {
        let runs = vec![sample(9, Some(1)), sample(1, Some(7)), sample(5, Some(3))];
        let measurement = Measurement::new(Implementation::AvifTurbo, runs, Written::default())
            .expect("three runs");
        assert_eq!(measurement.median.wall_ns, 5);
        assert_eq!(measurement.median.cpu_ns, Some(3));
        assert_eq!(measurement.median.instructions, Some(15));
        assert_eq!(measurement.median.cycles, None);
        assert_eq!(measurement.median.peak_bytes, Some(10));
        assert_eq!(measurement.median.av1_bytes, None);
        assert_eq!(measurement.median.file_bytes, Some(5));

        let runs = vec![sample(9, Some(1)), sample(1, None)];
        let measurement = Measurement::new(Implementation::AvifTurbo, runs, Written::default())
            .expect("two runs");
        assert_eq!(measurement.median.wall_ns, 9);
        assert_eq!(measurement.median.cpu_ns, None);
        assert!(
            Measurement::new(Implementation::AvifTurbo, Vec::new(), Written::default()).is_none()
        );
    }

    #[test]
    fn averages_the_scores() {
        let quality = |ours, theirs, level| Quality {
            scores: vec![ours, theirs],
            cq_level: Some(level),
            tiles: vec![Some([i32::from(level), 2]), None],
        };
        let all = [
            quality(Some(80.0), Some(70.0), 20),
            quality(Some(90.0), None, 24),
        ];
        let mean = Quality::mean(&all).expect("two images");
        assert_eq!(mean.scores, [Some(85.0), None]);
        assert_eq!(mean.cq_level, None);
        assert_eq!(mean.tiles, [None, None]);
        assert_eq!(Quality::mean(&all[..1]), Some(all[0].clone()));
        assert_eq!(Quality::mean(&[]), None);
    }

    #[test]
    fn knows_its_own_repository() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        assert!(in_repository(&root.join("out.json")).expect("the directory exists"));
        let outside = root.ancestors().last().expect("a root directory");
        assert!(!in_repository(&outside.join("out.json")).expect("the directory exists"));
    }
}
