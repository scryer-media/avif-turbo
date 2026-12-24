//! Measures what encoding and decoding AVIF stills costs: wall time, CPU time
//! and peak memory.
//!
//! ```sh
//! cargo run --release --locked -p avif-bench -- encode [options] <images>
//! cargo run --release --locked -p avif-bench -- decode [options] <images>
//! cargo run --release --locked -p avif-bench -- compare decode [options] <images>
//! LIBAOM_SOURCE=<libaom> \
//! cargo run --release --locked -p avif-bench -- compare encode [options] <images>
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
//! takes: above 1, this codec is better.
//!
//! `compare decode` also decodes each file with both and fails when a sample
//! differs. Its reference is dav1d built without assembly, so its times say
//! nothing about dav1d as shipped.
//!
//! The reference of `compare encode` is libaom in its all-intra configuration,
//! built with its assembly; `tools/aom-oracle` says how to build with it. Both
//! encoders get the same YCbCr samples. The table ends with the SSIMULACRA 2
//! score of what each wrote and the `cq-level` libaom ran at. The two quality
//! scales differ, and so do the speeds: a size says little beside another
//! score. `--match-quality` therefore searches, for each image, the level
//! whose score is closest to that of this repository's encoder. What the
//! search and the scoring take is in none of the figures.

mod child;
mod codec;
mod matching;
mod options;
mod report;
mod score;
mod source;
mod usage;

use std::{env, path::Path, process::ExitCode};

use child::{Request, Sample};
use codec::{Encoded, Implementation, Operation, Settings};
use options::Options;
use report::{Entry, Measurement};
use score::Scorer;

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
        implementations.push(Implementation::reference(options.operation));
    }
    let mut scorer = None;
    if options.compare && options.operation == Operation::Encode {
        if !aom_oracle::BUILT {
            return Err(aom_oracle::Error::NotBuilt.to_string());
        }
        scorer = Scorer::new(&options.ssimulacra2)?;
        if scorer.is_none() {
            let missing = format!("there is no program {}", options.ssimulacra2.display());
            if options.match_quality {
                return Err(missing);
            }
            eprintln!("avif-bench: {missing}, so nothing is scored");
        }
    }

    let mut entries = Vec::new();
    let mut complete = true;
    for file in &files {
        match measure(options, &implementations, scorer.as_ref(), file) {
            Ok(entry) => entries.push(entry),
            Err(error) => {
                eprintln!("avif-bench: {}: {error}", file.display());
                complete = false;
            }
        }
    }
    report::print(&implementations, &entries);
    if let Some(path) = &options.json {
        report::write_json(
            path,
            options,
            scorer.as_ref().map(Scorer::program),
            &entries,
        )?;
    }
    Ok(complete)
}

/// Measures one image with each implementation.
fn measure(
    options: &Options,
    implementations: &[Implementation],
    scorer: Option<&Scorer>,
    file: &Path,
) -> Result<Entry, String> {
    let input = source::read(file, options.operation)?;
    if options.compare && options.operation == Operation::Decode {
        child::verify(&input)?;
    }
    let source = scorer.map(|scorer| scorer.source(&input)).transpose()?;
    let score = |encoded: Option<Encoded>| match (&source, encoded) {
        (Some(source), Some(encoded)) => source.score(&encoded).map(Some),
        _ => Ok(None),
    };
    let mut settings = options.settings;
    let run = |implementation: Implementation, settings| {
        let request = Request {
            operation: options.operation,
            implementation,
            settings,
        };
        child::run(&request, &input).map_err(|error| format!("{}: {error}", implementation.name()))
    };

    let mut samples: Vec<Vec<Sample>> = vec![Vec::new(); implementations.len()];
    // An encoder writes the same bytes every time, so its first run is scored.
    let mut scores = vec![None; implementations.len()];
    // The implementations take turns, so that a machine that slows down slows
    // all of them.
    for round in 0..options.runs {
        for (index, &implementation) in implementations.iter().enumerate() {
            let (sample, encoded) = run(implementation, settings)?;
            samples[index].push(sample);
            if round > 0 {
                continue;
            }
            scores[index] = score(encoded)?;
            if options.match_quality
                && implementation == Implementation::Dav1fe
                && let Some(target) = scores[index]
            {
                settings.cq_level = matching::closest_level(target, |cq_level| {
                    let settings = Settings {
                        cq_level,
                        ..settings
                    };
                    let (_, encoded) = run(Implementation::Libaom, settings)?;
                    score(encoded)?.ok_or_else(|| "no score".to_owned())
                })?;
            }
        }
    }
    let measurements = implementations
        .iter()
        .zip(samples)
        .zip(scores)
        .map(|((&implementation, samples), score)| Measurement::new(implementation, samples, score))
        .collect::<Option<Vec<_>>>()
        .ok_or("no runs")?;
    Ok(Entry {
        file: file.display().to_string(),
        measurements,
        cq_level: implementations
            .contains(&Implementation::Libaom)
            .then_some(settings.cq_level),
    })
}
