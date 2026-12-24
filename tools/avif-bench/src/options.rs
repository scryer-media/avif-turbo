//! The command line.

use std::path::PathBuf;

use crate::{
    codec::{self, Operation, Settings},
    score,
};

pub const USAGE: &str = "\
avif-bench encode [options] <images or directories>    JPEG and PNG
avif-bench decode [options] <images or directories>    AVIF
avif-bench compare encode|decode [options] <images or directories>

  --runs N     processes per image and implementation; the median counts
               (default 5)
  --threads N  threads the codec may use, 1 to 256 (default 1)
  --speed S    encoder speed, 0 (slowest) to 10 (default 6)
  --quality Q  encoder quality, 1 to 100 (default 80)
  --json PATH  also write the figures of every run to PATH, which has to be
               outside this repository

compare encode, whose reference is libaom:

  --cpu-used N      libaom's speed, 0 (slowest) to 9 (default 6)
  --cq-level N      libaom's quality, 0 (lossless) to 63 (worst); by default
                    what --quality is when moved to that scale
  --match-quality   for each image, use the level whose SSIMULACRA 2 score is
                    closest to that of this repository's encoder
  --ssimulacra2 PATH
                    the program that scores (default: ssimulacra2 in PATH)";

pub struct Options {
    pub operation: Operation,
    pub compare: bool,
    pub runs: usize,
    pub settings: Settings,
    pub match_quality: bool,
    /// The program that scores what the encoders wrote.
    pub ssimulacra2: PathBuf,
    pub json: Option<PathBuf>,
    pub paths: Vec<PathBuf>,
}

impl Options {
    pub fn parse(args: Vec<String>) -> Result<Self, String> {
        let mut args = args.into_iter().peekable();
        let compare = args.next_if(|arg| arg == "compare").is_some();
        let operation = args
            .next()
            .and_then(|name| Operation::from_name(&name))
            .ok_or("name an operation: encode or decode")?;
        let mut options = Self {
            operation,
            compare,
            runs: 5,
            settings: Settings::default(),
            match_quality: false,
            ssimulacra2: score::PROGRAM.into(),
            json: None,
            paths: Vec::new(),
        };
        let encode = operation == Operation::Encode;
        let compare_encode = compare && encode;
        let mut cq_level = None;
        while let Some(arg) = args.next() {
            let mut number = |low: usize, high: usize| {
                args.next()
                    .and_then(|value| value.parse().ok())
                    .filter(|value| (low..=high).contains(value))
                    .ok_or_else(|| format!("{arg} takes {low} to {high}"))
            };
            // The bounds make the narrowing conversions exact.
            match arg.as_str() {
                "--runs" => options.runs = number(1, 10_000)?,
                "--threads" => options.settings.threads = number(1, 256)? as u16,
                "--speed" if encode => options.settings.speed = number(0, 10)? as u8,
                "--quality" if encode => options.settings.quality = number(1, 100)? as u8,
                "--cpu-used" if compare_encode => options.settings.cpu_used = number(0, 9)? as u8,
                "--cq-level" if compare_encode => cq_level = Some(number(0, 63)? as u8),
                "--match-quality" if compare_encode => options.match_quality = true,
                "--ssimulacra2" if compare_encode => {
                    options.ssimulacra2 = args.next().ok_or("--ssimulacra2 takes a path")?.into();
                }
                "--json" => {
                    let path = args.next().ok_or("--json takes a path")?;
                    options.json = Some(path.into());
                }
                _ if arg.starts_with('-') => return Err(format!("unknown option {arg}")),
                _ => options.paths.push(arg.into()),
            }
        }
        if options.paths.is_empty() {
            return Err("no image given".into());
        }
        if cq_level.is_some() && options.match_quality {
            return Err("--match-quality chooses the --cq-level itself".into());
        }
        options.settings.cq_level =
            cq_level.unwrap_or_else(|| codec::cq_level(options.settings.quality));
        Ok(options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(line: &str) -> Result<Options, String> {
        Options::parse(line.split(' ').map(String::from).collect())
    }

    #[test]
    fn sets_the_level_of_libaom() {
        let level = |line| parse(line).map(|options| options.settings.cq_level);
        assert_eq!(level("compare encode a.png"), Ok(12));
        assert_eq!(level("compare encode --quality 50 a.png"), Ok(31));
        assert_eq!(
            level("compare encode --cq-level 7 --quality 50 a.png"),
            Ok(7)
        );
        assert!(level("compare encode --cq-level 64 a.png").is_err());
        assert!(level("compare encode --cq-level 7 --match-quality a.png").is_err());
        assert!(level("encode --cq-level 7 a.png").is_err());
        assert!(level("compare decode --match-quality a.avif").is_err());
    }
}
