//! Measures what encoding and decoding AVIF stills costs: wall time, CPU time
//! and peak memory.
//!
//! ```sh
//! cargo run --release --locked -p avif-bench -- encode [options] <images>
//! cargo run --release --locked -p avif-bench -- decode [options] <images>
//! cargo run --release --locked -p avif-bench -- compare decode [options] <images>
//! ```
//!
//! # How it measures
//!
//! Every run of every image is a process of its own that does the operation
//! once, so no run inherits memory, caches or thread pools from another. The
//! figures are the medians over the runs. The first-call set-up of a codec is
//! part of each run, which weighs on small images.
//!
//! The parent process reads the source and hands it to the child through a
//! pipe, so the reading of a JPEG or PNG is in none of the figures. "peak MB"
//! is the most memory the child held at any time, its input included; "added
//! MB" is how far that is above what it held just before the operation.
//!
//! Encoding takes 8-bit RGBA and ends with the AV1 data in memory. Decoding
//! takes an AVIF file and ends with the YUV planes in memory; only the primary
//! image is decoded, not its alpha.
//!
//! # Comparing
//!
//! `compare` also runs the reference implementation for the operation. Every
//! ratio is what the reference takes divided by what this repository's codec
//! takes: above 1, this codec is better. `compare decode` also decodes each
//! file with both and fails when a sample differs. Its reference is dav1d
//! built without assembly, so its times say nothing about dav1d as shipped.
//! There is no reference encoder yet; `codec::Implementation` is where one is
//! added.

mod child;
mod codec;
mod options;
mod report;
mod source;
mod usage;

use std::{env, path::Path, process::ExitCode};

use child::{Request, Sample};
use codec::{Implementation, Operation};
use options::Options;
use report::{Entry, Measurement};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.first().is_some_and(|arg| arg == child::COMMAND) {
        return child::main(&args[1..]);
    }
    if args.is_empty() || args.iter().any(|arg| arg == "-h" || arg == "--help") {
        println!("{}", options::USAGE);
        return ExitCode::SUCCESS;
    }
    let options = match Options::parse(args) {
        Ok(options) => options,
        Err(error) => {
            eprintln!("avif-bench: {error}\n\n{}", options::USAGE);
            return ExitCode::from(2);
        }
    };
    if cfg!(debug_assertions) {
        eprintln!("avif-bench: this is a debug build; its figures are no results");
    }
    match run(&options) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("avif-bench: {error}");
            ExitCode::FAILURE
        }
    }
}

/// Measures every image. `false` when one of them failed.
fn run(options: &Options) -> Result<bool, String> {
    let files = source::files(&options.paths, options.operation)?;
    let mut implementations = vec![Implementation::Dav1fe];
    if options.compare {
        implementations.push(Implementation::reference(options.operation).ok_or_else(|| {
            format!(
                "no reference to compare {} with is built in",
                options.operation.name()
            )
        })?);
    }

    let mut entries = Vec::new();
    let mut complete = true;
    for file in &files {
        match measure(options, &implementations, file) {
            Ok(entry) => entries.push(entry),
            Err(error) => {
                eprintln!("avif-bench: {}: {error}", file.display());
                complete = false;
            }
        }
    }
    report::print(&implementations, &entries);
    if let Some(path) = &options.json {
        report::write_json(path, options, &entries)?;
    }
    Ok(complete)
}

/// Measures one image with each implementation.
fn measure(
    options: &Options,
    implementations: &[Implementation],
    file: &Path,
) -> Result<Entry, String> {
    let input = source::read(file, options.operation)?;
    if options.compare && options.operation == Operation::Decode {
        child::verify(&input)?;
    }
    let mut samples: Vec<Vec<Sample>> = vec![Vec::new(); implementations.len()];
    // The implementations take turns, so that a machine that slows down slows
    // all of them.
    for _ in 0..options.runs {
        for (&implementation, samples) in implementations.iter().zip(&mut samples) {
            let request = Request {
                operation: options.operation,
                implementation,
                settings: options.settings,
            };
            let sample = child::run(&request, &input)
                .map_err(|error| format!("{}: {error}", implementation.name()))?;
            samples.push(sample);
        }
    }
    let measurements = implementations
        .iter()
        .zip(samples)
        .map(|(&implementation, samples)| Measurement::new(implementation, samples))
        .collect::<Option<Vec<_>>>()
        .ok_or("no runs")?;
    Ok(Entry {
        file: file.display().to_string(),
        measurements,
    })
}
