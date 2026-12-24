//! The table on the standard output and the JSON file.

use std::{fs, path::Path};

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
    /// One for each implementation, this repository's codec first.
    pub measurements: Vec<Measurement>,
}

/// What an image costs with one implementation.
#[derive(Serialize)]
pub struct Measurement {
    pub implementation: Implementation,
    pub median: Sample,
    pub runs: Vec<Sample>,
}

impl Measurement {
    /// `None` without any runs.
    pub fn new(implementation: Implementation, runs: Vec<Sample>) -> Option<Self> {
        let first = runs.first()?;
        let median = Sample {
            width: first.width,
            height: first.height,
            encoded_bytes: median(&runs, |run| run.encoded_bytes),
            wall_ns: median(&runs, |run| Some(run.wall_ns))?,
            cpu_ns: median(&runs, |run| run.cpu_ns),
            peak_bytes: median(&runs, |run| run.peak_bytes),
            added_bytes: median(&runs, |run| run.added_bytes),
        };
        Some(Self {
            implementation,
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
    peak_bytes: Option<u64>,
    added_bytes: Option<u64>,
    encoded_bytes: Option<u64>,
}

impl Figures {
    fn of(sample: &Sample) -> Self {
        Self {
            pixels: u64::from(sample.width) * u64::from(sample.height),
            wall_ns: sample.wall_ns,
            cpu_ns: sample.cpu_ns,
            peak_bytes: sample.peak_bytes,
            added_bytes: sample.added_bytes,
            encoded_bytes: sample.encoded_bytes,
        }
    }

    /// Adds times and sizes up, and keeps the larger peak.
    fn and(self, other: Self) -> Self {
        let sum = |a: Option<u64>, b: Option<u64>| Some(a? + b?);
        Self {
            pixels: self.pixels + other.pixels,
            wall_ns: self.wall_ns + other.wall_ns,
            cpu_ns: sum(self.cpu_ns, other.cpu_ns),
            peak_bytes: self.peak_bytes.max(other.peak_bytes),
            added_bytes: self.added_bytes.max(other.added_bytes),
            encoded_bytes: sum(self.encoded_bytes, other.encoded_bytes),
        }
    }

    /// The columns after the size of the image, in the order of [`COLUMNS`].
    fn columns(&self) -> [Option<f64>; 5] {
        let scaled = |value: Option<u64>, scale: f64| value.map(|value| value as f64 / scale);
        [
            scaled(Some(self.wall_ns), 1e6),
            scaled(self.cpu_ns, 1e6),
            scaled(self.peak_bytes, 1e6),
            scaled(self.added_bytes, 1e6),
            scaled(self.encoded_bytes, 1e3),
        ]
    }
}

const COLUMNS: [&str; 5] = ["wall ms", "CPU ms", "peak MB", "added MB", "AV1 kB"];

fn cell(value: Option<f64>) -> String {
    value.map_or("-".into(), |value| format!("{value:.2}"))
}

/// Prints a line for each image and one for all of them. With a reference,
/// every figure is followed by the reference's and by their ratio.
pub fn print(implementations: &[Implementation], entries: &[Entry]) {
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
            Implementation::Dav1fe.name()
        );
    }
    let mut heading = format!("{:>8}", "MP");
    for column in COLUMNS {
        heading += &format!(" {column:>9}");
        if let Some(reference) = reference {
            heading += &format!(" {:>9} {:>6}", reference.name(), "ratio");
        }
    }
    println!("{heading}  image");
    for (figures, name) in &lines {
        print_line(figures, name);
    }
    if lines.len() > 1 {
        print_line(&total, "all (largest peaks)");
    }
}

fn print_line(figures: &[Figures], name: &str) {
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
    println!("{line}  {name}");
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
    images: &'a [Entry],
}

/// Writes every figure to a file outside this repository.
pub fn write_json(path: &Path, options: &Options, entries: &[Entry]) -> Result<(), String> {
    let failed = |error: &dyn std::fmt::Display| format!("{}: {error}", path.display());
    if in_repository(path).map_err(|error| failed(&error))? {
        return Err(failed(&"measurements stay outside the repository"));
    }
    let document = Document {
        operation: options.operation,
        settings: &options.settings,
        runs: options.runs,
        debug_build: cfg!(debug_assertions),
        os: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        dav1d_version: dav1d_oracle::VERSION,
        dav1d_commit: dav1d_oracle::COMMIT,
        images: entries,
    };
    let mut text = serde_json::to_string_pretty(&document).map_err(|error| failed(&error))?;
    text.push('\n');
    fs::write(path, text).map_err(|error| failed(&error))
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
            encoded_bytes: None,
            wall_ns,
            cpu_ns,
            peak_bytes: Some(wall_ns * 2),
            added_bytes: Some(1),
        }
    }

    #[test]
    fn takes_the_median_of_each_figure() {
        let runs = vec![sample(9, Some(1)), sample(1, Some(7)), sample(5, Some(3))];
        let measurement = Measurement::new(Implementation::Dav1fe, runs).expect("three runs");
        assert_eq!(measurement.median.wall_ns, 5);
        assert_eq!(measurement.median.cpu_ns, Some(3));
        assert_eq!(measurement.median.peak_bytes, Some(10));
        assert_eq!(measurement.median.encoded_bytes, None);

        let runs = vec![sample(9, Some(1)), sample(1, None)];
        let measurement = Measurement::new(Implementation::Dav1fe, runs).expect("two runs");
        assert_eq!(measurement.median.wall_ns, 9);
        assert_eq!(measurement.median.cpu_ns, None);
        assert!(Measurement::new(Implementation::Dav1fe, Vec::new()).is_none());
    }

    #[test]
    fn knows_its_own_repository() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        assert!(in_repository(&root.join("out.json")).expect("the directory exists"));
        let outside = root.ancestors().last().expect("a root directory");
        assert!(!in_repository(&outside.join("out.json")).expect("the directory exists"));
    }
}
