//! The command line.

use std::path::PathBuf;

use crate::codec::{Operation, Settings};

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
               outside this repository";

pub struct Options {
    pub operation: Operation,
    pub compare: bool,
    pub runs: usize,
    pub settings: Settings,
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
            json: None,
            paths: Vec::new(),
        };
        let encode = operation == Operation::Encode;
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
        Ok(options)
    }
}
