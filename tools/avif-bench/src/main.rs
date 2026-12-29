//! Measures what encoding and decoding AVIF stills costs: wall time, CPU time
//! and peak memory.
//!
//! ```sh
//! cargo run --release --locked -p avif-bench -- encode [options] <images>
//! cargo run --release --locked -p avif-bench -- decode [options] <images>
//! cargo run --release --locked -p avif-bench -- compare decode [options] <images>
//! LIBAOM_SOURCE=<libaom> \
//! cargo run --release --locked -p avif-bench -- compare encode [options] <images>
//! cargo run --release --locked -p avif-bench -- curve --json A.json [options] <images>
//! cargo run --release --locked -p avif-bench -- curve-compare A.json B.json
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
//! MB" is how far that is above what it held just before the operation. "instr
//! M" and "cycles M" are the millions of instructions retired and of cycles, of
//! all threads, where the system counts them (macOS): other programs disturb
//! the instructions the least.
//!
//! Encoding is `avif_turbo::encode_rgba8`: it takes 8-bit RGBA and ends with an
//! AVIF file in memory. Decoding is `avif_turbo::read` and `write_rgba8`: it takes
//! an AVIF file and ends with 8-bit RGBA in memory. "AV1 kB" is the AV1 data of
//! the picture and its alpha; "file kB" is that and the container.
//!
//! `--feed rows` and `--feed reread` measure `encode_rgba8_rows` and
//! `encode_rgba8_reread`. The child then reads the rows from a temporary file as
//! the encoder asks for them and never holds the picture. With one thread the
//! reading is left out of the figures; with more it is in them, because it goes
//! on beside the encoding.
//!
//! # Comparing
//!
//! `compare` also runs the reference implementation for the operation. Every
//! ratio is what the reference takes divided by what this repository's codec
//! takes: above 1, this codec is better.
//!
//! `compare decode` also decodes each file with both, this repository's decoder
//! on 1, 2, 4 and 8 threads, and fails when a pixel differs. Its reference is `dav1d-c`, dav1d built without assembly, whose times
//! say nothing about dav1d as shipped. Built with `--features dav1d-asm` it is
//! `dav1d-asm`, with assembly. The conversion of its planes to RGBA is this
//! program's. It takes files of the format this repository's encoder writes.
//!
//! The reference of `compare encode` is libaom in its all-intra configuration,
//! built with its assembly; `tools/aom-oracle` says how to build with it. Both
//! encoders start from the same RGBA and encode the same YCbCr samples. For an
//! image with transparent pixels the samples are not quite the same, because
//! `avif-turbo` smooths the colour there first. libaom writes no container, so the
//! sizes to compare are those of the AV1 data. libaom is asked for as many
//! tiles as this repository's encoder chose for the image, because tiles cost
//! bytes; `--tiles` sets another number.
//!
//! Left alone, libaom is tuned for PSNR and its tools for stills are off.
//! `--tune iq` and `--tune ssimulacra2` are its own settings for stills.
//!
//! The table ends with the SSIMULACRA 2 score of what each wrote, the
//! `cq-level` libaom ran at, and the tiles each wrote. The two quality
//! scales differ, and so do the speeds: a size says little beside another
//! score. `--match-quality` therefore searches, for each image, the level
//! whose score is closest to that of this repository's encoder. What the
//! search and the scoring take is in none of the figures.
//!
//! An image with a side under 113 samples is scored as mirrored copies of
//! itself, because the program does not score such images like larger ones; a
//! line says so. `curve` scores the same way.
//!
//! # Curves
//!
//! A change to the encoder that alters what it writes moves both the size and
//! the score, so one point for each image does not say whether it is better.
//! `curve` encodes each image at several qualities and writes the size, the
//! score, the CPU time and the peak memory of each to a file. `curve-compare`
//! takes two such files and gives the mean difference of the sizes, and of the
//! CPU times, at equal score; [`delta`] says how. Each point is one run: the
//! sizes and scores are exact, the CPU times are as good as the machine is
//! idle.
//!
//! With `--encoder libaom` the points are libaom's. `--tiles-of` gives it the
//! tiles this repository's encoder chose in an earlier run, the best quality of
//! the one paired with the best of the other, and so on down.

mod child;
mod codec;
mod curve;
mod delta;
mod matching;
mod options;
mod private;
mod report;
mod score;
mod source;
mod usage;

use std::{
    env,
    path::{Path, PathBuf},
    process::ExitCode,
};

use child::{Request, Sample};
use codec::{Encoded, Implementation, Operation, Rendered, Settings};
use options::Options;
use report::{Entry, Measurement, Written};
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
    let task = match Task::parse(args) {
        Ok(task) => task,
        Err(error) => {
            eprintln!("avif-bench: {error}\n\n{}", options::USAGE);
            return ExitCode::from(2);
        }
    };
    if cfg!(debug_assertions) && !matches!(task, Task::CompareCurves(_)) {
        eprintln!("avif-bench: this is a debug build; its figures are no results");
    }
    let result = match &task {
        Task::Measure(options) => run(options),
        Task::Curve(options) => curve::run(options),
        Task::CompareCurves([first, second]) => delta::run(first, second)
            .map(|()| true)
            .map_err(|error| error.to_string()),
    };
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("avif-bench: {error}");
            ExitCode::FAILURE
        }
    }
}

/// What the command line asks for.
enum Task {
    Measure(Options),
    Curve(curve::Options),
    CompareCurves([PathBuf; 2]),
}

impl Task {
    fn parse(mut args: Vec<String>) -> Result<Self, String> {
        match args.first().map(String::as_str) {
            Some("curve") => curve::Options::parse(args.split_off(1)).map(Self::Curve),
            Some("curve-compare") => <[String; 2]>::try_from(args.split_off(1))
                .map(|files| Self::CompareCurves(files.map(PathBuf::from)))
                .map_err(|_| "curve-compare takes two files".into()),
            _ => Options::parse(args).map(Self::Measure),
        }
    }
}

/// Measures every image. `false` when one of them failed.
fn run(options: &Options) -> Result<bool, String> {
    let files = source::files(&options.paths, options.operation)?;
    let mut implementations = vec![Implementation::AvifTurbo];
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
            Ok(measured) => entries.extend(measured),
            Err(error) => {
                eprintln!("avif-bench: {}: {error}", file.display());
                complete = false;
            }
        }
    }
    report::print(&implementations, &options.threads, &entries);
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

/// Measures one image with each implementation, at each number of threads.
fn measure(
    options: &Options,
    implementations: &[Implementation],
    scorer: Option<&Scorer>,
    file: &Path,
) -> Result<Vec<Entry>, String> {
    let input = source::read(file, options.operation)?;
    if options.compare && options.operation == Operation::Decode {
        child::verify(&input)?;
    }
    let source = scorer.map(|scorer| scorer.source(&input)).transpose()?;
    if let Some(copies) = source.as_ref().and_then(score::Source::tiled) {
        println!("{}", score::tiled_note(file, copies));
    }
    let render = |encoded: Option<&Encoded>| -> Result<Rendered, String> {
        codec::render(encoded.ok_or("no encoded image")?).map_err(|error| error.to_string())
    };
    let score = |rendered: &Rendered| {
        let source = source.as_ref();
        source
            .map(|source| source.score(&rendered.image))
            .transpose()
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

    let mut entries = Vec::new();
    // The level does not depend on the threads.
    let mut matched = false;
    for &threads in &options.threads {
        settings.threads = threads;
        let mut samples: Vec<Vec<Sample>> = vec![Vec::new(); implementations.len()];
        // An encoder writes the same bytes every time, so its first run is looked
        // at.
        let mut written = vec![Written::default(); implementations.len()];
        // The implementations take turns, so that a machine that slows down slows
        // all of them.
        for round in 0..options.runs {
            for (index, &implementation) in implementations.iter().enumerate() {
                let (sample, encoded) = run(implementation, settings)?;
                samples[index].push(sample);
                if round > 0 {
                    continue;
                }
                if let (Some(directory), Some(Encoded::File(encoded))) = (&options.save, &encoded)
                    && entries.is_empty()
                {
                    report::save(directory, file, encoded)?;
                }
                if !options.compare || options.operation != Operation::Encode {
                    continue;
                }
                let rendered = render(encoded.as_ref())?;
                let (own_score, tiles) = (score(&rendered)?, rendered.tiles);
                drop(rendered);
                written[index] = Written {
                    score: own_score,
                    tiles: Some([tiles.columns, tiles.rows]),
                };
                if implementation != Implementation::AvifTurbo {
                    continue;
                }
                if options.match_tiles {
                    settings.tiles_log2 =
                        [tiles.columns_log2, tiles.rows_log2].map(|log2| log2.clamp(0, 6) as u8);
                }
                if options.match_quality
                    && !matched
                    && let Some(target) = own_score
                {
                    settings.cq_level = matching::closest_level(target, |cq_level| {
                        let settings = Settings {
                            cq_level,
                            ..settings
                        };
                        let (_, encoded) = run(Implementation::Libaom, settings)?;
                        score(&render(encoded.as_ref())?)?.ok_or_else(|| "no score".to_owned())
                    })?;
                    matched = true;
                }
            }
        }
        let measurements = implementations
            .iter()
            .zip(samples)
            .zip(written)
            .map(|((&implementation, samples), written)| {
                Measurement::new(implementation, samples, written)
            })
            .collect::<Option<Vec<_>>>()
            .ok_or("no runs")?;
        entries.push(Entry {
            file: file.display().to_string(),
            threads,
            measurements,
            cq_level: implementations
                .contains(&Implementation::Libaom)
                .then_some(settings.cq_level),
        });
    }
    Ok(entries)
}
