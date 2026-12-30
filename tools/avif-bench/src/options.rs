//! The command line.

use std::path::PathBuf;

use crate::{
    codec::{self, Feed, Operation, Settings, Tune},
    score,
};

pub const USAGE: &str = "\
avif-bench encode [options] <images or directories>    JPEG and PNG
avif-bench decode [options] <images or directories>    AVIF
avif-bench compare encode|decode [options] <images or directories>
avif-bench curve --json PATH [options] <images or directories>
avif-bench curve-compare A.json B.json

  --runs N     processes per image and implementation; the median counts
               (default 5)
  --json PATH  also write the figures of every run to PATH, which has to be
               outside this repository
  --threads A,B,...
               threads each codec may use, 1 to 256 (default 1); each number
               gives a table of its own

encode:

  --speed S    encoder speed, 1 (slowest) to 10 (default 6)
  --quality Q  encoder quality, 1 to 100 (default 80)
  --feed NAME  how this repository's encoder gets the picture: owned (default),
               borrowed, rows (a few at a time, once) or reread (a few at a
               time, more than once)
  --for-error  at speed 1, code for the least squared error and not for looks,
               as libaom does with --tune psnr; other speeds do not change
  --save DIR   also write each AVIF file of this repository's encoder to DIR,
               which has to exist and be outside this repository; a file that
               exists is an error

compare encode, whose reference is libaom:

  --cpu-used N      libaom's speed, 0 (slowest) to 9 (default 6)
  --cq-level N      libaom's quality, 0 (lossless) to 63 (worst); by default
                    what --quality is when moved to that scale
  --tune NAME       what libaom is tuned for: psnr (its default), ssim, or one of
                    its two for stills, iq and ssimulacra2, which also turn on
                    quantizer matrices and a quantizer for each superblock
  --match-quality   for each image, use the level whose SSIMULACRA 2 score is
                    closest to that of this repository's encoder
  --tiles CxR       libaom's columns and rows of tiles, powers of two up to 64;
                    by default, for each image, those of this repository's
                    encoder
  --ssimulacra2 PATH
                    the program that scores (default: ssimulacra2 in PATH)

curve, which encodes each image once at each of several qualities; --json,
--tune and --ssimulacra2 are as above, and --threads takes one number:

  --encoder NAME    avif-turbo (the default) or libaom
  --speed S         on the scale of the encoder: --speed or --cpu-used above
                    (default 6)
  --levels A,B,...  the qualities on the scale of the encoder, --quality or
                    --cq-level above; four or more to compare the result
                    (default 60,70,75,80,85,90, or 13,18,22,26,30,34)
  --for-error       avif-turbo only: as above
  --tiles-of A.json libaom only: the tiles each image had in this file of
                    curve, which needs as many levels
  --tiles CxR       libaom only: these tiles for every image

curve-compare, which takes two files of curve: how much more or less B takes
than A at equal score";

pub struct Options {
    pub operation: Operation,
    pub compare: bool,
    pub runs: usize,
    /// Its threads are the first of `threads`.
    pub settings: Settings,
    pub threads: Vec<u16>,
    pub match_quality: bool,
    /// Give libaom the tiles this repository's encoder chose.
    pub match_tiles: bool,
    /// The program that scores what the encoders wrote.
    pub ssimulacra2: PathBuf,
    pub json: Option<PathBuf>,
    /// The directory the encoded files go to.
    pub save: Option<PathBuf>,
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
            threads: vec![1],
            match_quality: false,
            match_tiles: compare && operation == Operation::Encode,
            ssimulacra2: score::PROGRAM.into(),
            json: None,
            save: None,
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
                "--threads" => {
                    let list = args.next().ok_or("--threads takes a value")?;
                    options.threads = threads(&list)?;
                    options.settings.threads = options.threads[0];
                }
                "--tune" if compare_encode => {
                    options.settings.tune = tune(&args.next().ok_or("--tune takes a name")?)?;
                }
                "--speed" if encode => options.settings.speed = number(1, 10)? as u8,
                "--quality" if encode => options.settings.quality = number(1, 100)? as u8,
                "--for-error" if encode => options.settings.for_error = true,
                "--feed" if encode => {
                    options.settings.feed = args
                        .next()
                        .and_then(|name| Feed::from_name(&name))
                        .ok_or("--feed takes owned, borrowed, rows or reread")?;
                }
                "--cpu-used" if compare_encode => options.settings.cpu_used = number(0, 9)? as u8,
                "--cq-level" if compare_encode => cq_level = Some(number(0, 63)? as u8),
                "--match-quality" if compare_encode => options.match_quality = true,
                "--tiles" if compare_encode => {
                    options.settings.tiles_log2 = args
                        .next()
                        .ok_or_else(|| "--tiles takes a value".to_owned())
                        .and_then(|value| tiles_log2(&value))?;
                    options.match_tiles = false;
                }
                "--ssimulacra2" if compare_encode => {
                    options.ssimulacra2 = args.next().ok_or("--ssimulacra2 takes a path")?.into();
                }
                "--json" => {
                    let path = args.next().ok_or("--json takes a path")?;
                    options.json = Some(path.into());
                }
                "--save" if encode => {
                    let path = args.next().ok_or("--save takes a directory")?;
                    options.save = Some(path.into());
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

/// One number of threads or more, from such as `1,4,8`.
fn threads(list: &str) -> Result<Vec<u16>, String> {
    list.split(',')
        .map(|count| count.parse().ok().filter(|count| (1..=256).contains(count)))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| "--threads takes 1 to 256, or several such as 1,4,8".into())
}

/// What libaom can be tuned for, by its name there.
pub fn tune(name: &str) -> Result<Tune, String> {
    Tune::from_name(name).ok_or_else(|| "--tune takes psnr, ssim, iq or ssimulacra2".into())
}

/// Columns and rows of tiles as powers of two, from such as `4x2`.
pub fn tiles_log2(value: &str) -> Result<[u8; 2], String> {
    let log2 = |count: &str| {
        let count: u8 = count.parse().ok()?;
        (count.is_power_of_two() && count <= 64).then(|| count.trailing_zeros() as u8)
    };
    value
        .split_once('x')
        .and_then(|(columns, rows)| Some([log2(columns)?, log2(rows)?]))
        .ok_or_else(|| "--tiles takes two powers of two up to 64, such as 4x2".into())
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

    #[test]
    fn takes_several_numbers_of_threads() {
        let threads =
            |line: &str| parse(line).map(|options| (options.threads, options.settings.threads));
        assert_eq!(threads("encode a.png"), Ok((vec![1], 1)));
        assert_eq!(threads("encode --threads 4,1 a.png"), Ok((vec![4, 1], 4)));
        for wrong in ["0", "1,", "257", "1,x"] {
            let line = format!("encode --threads {wrong} a.png");
            assert!(threads(&line).is_err());
        }
        assert_eq!(threads("decode --threads 2 a.avif"), Ok((vec![2], 2)));
        assert_eq!(
            threads("compare decode --threads 1,8 a.avif"),
            Ok((vec![1, 8], 1))
        );
    }

    #[test]
    fn tunes_libaom() {
        let tune = |line| parse(line).map(|options| options.settings.tune);
        assert_eq!(tune("compare encode a.png"), Ok(Tune::Psnr));
        assert_eq!(tune("compare encode --tune iq a.png"), Ok(Tune::Iq));
        assert!(tune("compare encode --tune vmaf a.png").is_err());
        assert!(tune("encode --tune iq a.png").is_err());
    }

    #[test]
    fn codes_for_squared_error_when_asked() {
        let for_error = |line| parse(line).map(|options| options.settings.for_error);
        assert_eq!(for_error("encode a.png"), Ok(false));
        assert_eq!(for_error("encode --for-error a.png"), Ok(true));
        assert_eq!(for_error("compare encode --for-error a.png"), Ok(true));
        assert!(for_error("decode --for-error a.avif").is_err());
    }

    #[test]
    fn sets_the_tiles_of_libaom() {
        let tiles = |line| {
            let options = parse(line);
            options.map(|options| (options.match_tiles, options.settings.tiles_log2))
        };
        assert_eq!(tiles("compare encode a.png"), Ok((true, [0, 0])));
        assert_eq!(tiles("encode a.png"), Ok((false, [0, 0])));
        assert_eq!(
            tiles("compare encode --tiles 64x2 a.png"),
            Ok((false, [6, 1]))
        );
        for wrong in ["3x1", "0x1", "128x1", "4", "1x", "1x1x1"] {
            let line = format!("compare encode --tiles {wrong} a.png");
            assert!(parse(&line).is_err());
        }
        assert!(tiles("encode --tiles 1x1 a.png").is_err());
    }
}
