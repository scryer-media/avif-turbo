//! Compares two encoders, or two versions of one, over a range of qualities.
//!
//! The method is the Bjontegaard delta rate: G. Bjontegaard, "Calculation of
//! average PSNR differences between RD-curves", ITU-T SG16 Q.6 document
//! VCEG-M33, 2001. Each encoder gives a curve, the logarithm of the size as a
//! function of the score. The mean vertical distance between the two over the
//! scores both reach, which is the difference of their integrals divided by
//! the width of that range, is the logarithm of the mean ratio of the sizes.
//! The score here is SSIMULACRA 2 instead of PSNR.
//!
//! Bjontegaard fits one cubic polynomial to four points, which can swing
//! between them. This uses the piecewise cubic Hermite interpolation of
//! F. N. Fritsch and R. E. Carlson, "Monotone Piecewise Cubic Interpolation",
//! SIAM J. Numer. Anal. 17 (1980), with the slopes of F. N. Fritsch and
//! J. Butland, "A Method for Constructing Local Monotone Piecewise Cubic
//! Interpolants", SIAM J. Sci. Stat. Comput. 5 (1984): it goes through every
//! point and rises and falls only where the points do.
//!
//! The CPU time at equal score is compared the same way, with the logarithm of
//! the time in place of that of the size.

use std::{collections::BTreeMap, fmt, fs, path::Path};

use crate::curve::{Curve, Document, Point};

/// The fewest points a curve needs, as many as Bjontegaard's method takes.
const MIN_POINTS: usize = 4;
/// The part of the narrower curve's scores the other has to reach too.
const MIN_OVERLAP: f64 = 0.5;

#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// The file cannot be read, or holds no curves.
    Unreadable { file: String, reason: String },
    /// A run has two images of the same name.
    DuplicateImage { image: String },
    /// Fewer than half of the images are in both runs.
    FewCommonImages { common: usize, images: usize },
    /// The two runs have different images under one name.
    DifferentSize { image: String },
    /// One run scored the image alone and the other as mirrored copies.
    DifferentScoring { image: String },
    /// The curve has too few different points.
    FewPoints { image: String, points: usize },
    /// A size or a score no encoder can have.
    InvalidPoint { image: String },
    /// Two points of a curve have the same score and different sizes.
    AmbiguousScore { image: String, score: f64 },
    /// The scores of the two curves have too little in common. The value is
    /// the part of the narrower curve that is shared.
    LittleOverlap { image: String, shared: f64 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Unreadable { file, reason } => write!(f, "{file}: {reason}"),
            Error::DuplicateImage { image } => write!(f, "a run has two images named {image}"),
            Error::FewCommonImages { common, images } => {
                write!(f, "only {common} of {images} images are in both runs")
            }
            Error::DifferentSize { image } => {
                write!(f, "{image}: the image has another size in the other run")
            }
            Error::DifferentScoring { image } => write!(
                f,
                "{image}: only one of the runs scored the image as mirrored copies, so their \
                 scores do not compare"
            ),
            Error::FewPoints { image, points } => write!(
                f,
                "{image}: a curve needs {MIN_POINTS} different points and has {points}"
            ),
            Error::InvalidPoint { image } => write!(f, "{image}: a point has no valid figures"),
            Error::AmbiguousScore { image, score } => {
                write!(f, "{image}: two sizes have the same score of {score}")
            }
            Error::LittleOverlap { image, shared } => write!(
                f,
                "{image}: the runs share {:.0}% of the narrower range of scores, and {:.0}% \
                 is the least to compare",
                shared * 100.0,
                MIN_OVERLAP * 100.0
            ),
        }
    }
}

impl std::error::Error for Error {}

/// How the second run differs from the first at equal score, as a part of the
/// first: -0.5 is half as much.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Delta {
    pub size: f64,
    /// `None` when a run lacks the times.
    pub cpu: Option<f64>,
}

/// The difference for one image.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageDelta {
    pub image: String,
    /// The lowest and highest score both runs reach.
    pub scores: [f64; 2],
    /// It was scored as mirrored copies of itself.
    pub tiled: bool,
    pub delta: Delta,
}

/// The differences between two runs.
#[derive(Clone, Debug, PartialEq)]
pub struct Comparison {
    pub images: Vec<ImageDelta>,
    /// The geometric mean of the ratios of the images, each counting the same.
    pub overall: Delta,
    /// Images that only one of the runs has.
    pub skipped: Vec<String>,
}

/// Reads two files `curve` wrote, and prints how the second differs from the
/// first.
pub fn run(first: &Path, second: &Path) -> Result<(), Error> {
    let (first, second) = (read(first)?, read(second)?);
    let comparison = compare(&first.images, &second.images)?;
    print(&first, &second, &comparison);
    Ok(())
}

/// Reads a file `curve` wrote.
pub fn read(path: &Path) -> Result<Document, Error> {
    let unreadable = |reason: String| Error::Unreadable {
        file: path.display().to_string(),
        reason,
    };
    let text = fs::read(path).map_err(|error| unreadable(error.to_string()))?;
    serde_json::from_slice(&text).map_err(|error| unreadable(error.to_string()))
}

fn print(first: &Document, second: &Document, comparison: &Comparison) {
    println!("A: {}\nB: {}", first.describe(), second.describe());
    println!("B against A at equal score; below 0%, B takes less");
    println!("{:>8} {:>8}  {:>15}  image", "size", "CPU", "scores");
    let line = |delta: &Delta, scores: &str, name: &str| {
        let cpu = delta.cpu.map_or("-".into(), percent);
        println!("{:>8} {cpu:>8}  {scores:>15}  {name}", percent(delta.size));
    };
    for ImageDelta {
        image,
        scores: [low, high],
        tiled,
        delta,
    } in &comparison.images
    {
        let name = if *tiled {
            format!("{image} (scored as mirrored copies)")
        } else {
            image.clone()
        };
        line(delta, &format!("{low:.2}-{high:.2}"), &name);
    }
    line(&comparison.overall, "", "all (geometric mean)");
    let sizes = comparison.images.iter().map(|image| image.delta.size);
    let least = sizes.clone().fold(f64::INFINITY, f64::min);
    let most = sizes.fold(f64::NEG_INFINITY, f64::max);
    println!("size from {} to {}", percent(least), percent(most));
    for image in &comparison.skipped {
        println!("only in one run, left out: {image}");
    }
    if first.debug_build || second.debug_build {
        println!("a debug build was measured: its CPU times are no results");
    }
}

fn percent(part: f64) -> String {
    format!("{:+.2}%", part * 100.0)
}

/// Compares the images both runs have, which are found by their file names.
pub fn compare(first: &[Curve], second: &[Curve]) -> Result<Comparison, Error> {
    let (first, mut second) = (by_name(first)?, by_name(second)?);
    let images = first.len().max(second.len());
    let mut skipped = Vec::new();
    let mut pairs = Vec::new();
    for (name, one) in first {
        match second.remove(name) {
            Some(other) => pairs.push((name, one, other)),
            None => skipped.push(name.to_owned()),
        }
    }
    skipped.extend(second.into_keys().map(str::to_owned));
    let common = pairs.len();
    if common == 0 || common * 2 < images {
        return Err(Error::FewCommonImages { common, images });
    }

    let mut compared = Vec::new();
    // Sums of the logarithms.
    let (mut size, mut cpu) = (0.0, Some(0.0));
    for (name, one, other) in pairs {
        if (one.width, one.height) != (other.width, other.height) {
            return Err(Error::DifferentSize { image: name.into() });
        }
        if one.scored_tiled != other.scored_tiled {
            return Err(Error::DifferentScoring { image: name.into() });
        }
        let (scores, logs) = compare_curves(name, &one.points, &other.points)?;
        size += logs.size;
        cpu = cpu.zip(logs.cpu).map(|(sum, log)| sum + log);
        compared.push(ImageDelta {
            image: name.into(),
            scores,
            tiled: one.scored_tiled.is_some(),
            delta: logs.ratio(1.0),
        });
    }
    Ok(Comparison {
        images: compared,
        overall: Logs { size, cpu }.ratio(common as f64),
        skipped,
    })
}

fn by_name(curves: &[Curve]) -> Result<BTreeMap<&str, &Curve>, Error> {
    let mut named = BTreeMap::new();
    for curve in curves {
        if named.insert(curve.name(), curve).is_some() {
            return Err(Error::DuplicateImage {
                image: curve.name().into(),
            });
        }
    }
    Ok(named)
}

/// Logarithms of the ratios of the second run to the first.
struct Logs {
    size: f64,
    cpu: Option<f64>,
}

impl Logs {
    /// The difference, when these are the sums over so many images.
    fn ratio(&self, images: f64) -> Delta {
        let ratio = |log: f64| (log / images).exp_m1();
        Delta {
            size: ratio(self.size),
            cpu: self.cpu.map(ratio),
        }
    }
}

/// The range of scores that is compared, and the mean differences over it.
fn compare_curves(
    image: &str,
    first: &[Point],
    second: &[Point],
) -> Result<([f64; 2], Logs), Error> {
    let first = Nodes::new(image, first)?;
    let second = Nodes::new(image, second)?;
    let ([a_low, a_high], [b_low, b_high]) = (first.range(), second.range());
    let (low, high) = (a_low.max(b_low), a_high.min(b_high));
    // A curve has several scores, so neither range is empty.
    let shared = ((high - low) / (a_high - a_low).min(b_high - b_low)).max(0.0);
    if shared < MIN_OVERLAP {
        return Err(Error::LittleOverlap {
            image: image.into(),
            shared,
        });
    }
    let difference = |a: &[f64], b: &[f64]| {
        let a = integral(&first.scores, a, low, high);
        (integral(&second.scores, b, low, high) - a) / (high - low)
    };
    let cpu = first.cpu.as_deref().zip(second.cpu.as_deref());
    Ok((
        [low, high],
        Logs {
            size: difference(&first.sizes, &second.sizes),
            cpu: cpu.map(|(a, b)| difference(a, b)),
        },
    ))
}

/// A curve in the order of its scores, which are all different.
struct Nodes {
    scores: Vec<f64>,
    /// Logarithms.
    sizes: Vec<f64>,
    cpu: Option<Vec<f64>>,
}

impl Nodes {
    fn new(image: &str, points: &[Point]) -> Result<Self, Error> {
        if points
            .iter()
            .any(|point| point.av1_bytes == 0 || !point.score.is_finite())
        {
            return Err(Error::InvalidPoint {
                image: image.into(),
            });
        }
        let mut points: Vec<&Point> = points.iter().collect();
        points.sort_by(|a, b| a.score.total_cmp(&b.score));
        // Two levels can come down to the same quantizer.
        points.dedup_by(|a, b| a.score == b.score && a.av1_bytes == b.av1_bytes);
        if points.len() < MIN_POINTS {
            return Err(Error::FewPoints {
                image: image.into(),
                points: points.len(),
            });
        }
        if let Some(pair) = points
            .windows(2)
            .find(|pair| pair[0].score == pair[1].score)
        {
            return Err(Error::AmbiguousScore {
                image: image.into(),
                score: pair[0].score,
            });
        }
        let cpu = points.iter().map(|point| {
            let time = point.cpu_ms?;
            (time.is_finite() && time > 0.0).then(|| time.ln())
        });
        Ok(Self {
            scores: points.iter().map(|point| point.score).collect(),
            sizes: points
                .iter()
                .map(|point| (point.av1_bytes as f64).ln())
                .collect(),
            cpu: cpu.collect(),
        })
    }

    fn range(&self) -> [f64; 2] {
        // `new` leaves no curve empty.
        let end = |score: Option<&f64>| score.copied().unwrap_or_default();
        [end(self.scores.first()), end(self.scores.last())]
    }
}

/// The integral from `low` to `high` of the interpolation through the points
/// (`x`, `y`), of which there are three or more with rising `x`.
fn integral(x: &[f64], y: &[f64], low: f64, high: f64) -> f64 {
    let slopes = slopes(x, y);
    let mut sum = 0.0;
    for (index, (x, y)) in x.windows(2).zip(y.windows(2)).enumerate() {
        let (from, to) = (low.max(x[0]), high.min(x[1]));
        if from >= to {
            continue;
        }
        let width = x[1] - x[0];
        let secant = (y[1] - y[0]) / width;
        let (start, end) = (slopes[index], slopes[index + 1]);
        // y = y0 + start t + square t^2 + cube t^3, with t from x0.
        let square = (3.0 * secant - 2.0 * start - end) / width;
        let cube = (start + end - 2.0 * secant) / (width * width);
        let primitive =
            |t: f64| t * (y[0] + t * (start / 2.0 + t * (square / 3.0 + t * (cube / 4.0))));
        sum += primitive(to - x[0]) - primitive(from - x[0]);
    }
    sum
}

/// The slope of the interpolation at each point: inside, the weighted harmonic
/// mean of the slopes to the neighbours, and 0 where the points turn; at the
/// ends, that of the parabola through three points, limited to what keeps the
/// interpolation monotone.
fn slopes(x: &[f64], y: &[f64]) -> Vec<f64> {
    let widths: Vec<f64> = x.windows(2).map(|x| x[1] - x[0]).collect();
    let secants: Vec<f64> = y
        .windows(2)
        .zip(&widths)
        .map(|(y, width)| (y[1] - y[0]) / width)
        .collect();
    let last = widths.len() - 1;
    let mut slopes = Vec::with_capacity(x.len());
    slopes.push(end_slope(widths[0], widths[1], secants[0], secants[1]));
    for (width, secant) in widths.windows(2).zip(secants.windows(2)) {
        slopes.push(if secant[0] * secant[1] > 0.0 {
            let before = width[0] + 2.0 * width[1];
            let after = 2.0 * width[0] + width[1];
            (before + after) / (after / secant[0] + before / secant[1])
        } else {
            0.0
        });
    }
    slopes.push(end_slope(
        widths[last],
        widths[last - 1],
        secants[last],
        secants[last - 1],
    ));
    slopes
}

/// The slope at an end, from the interval there and the one next to it.
fn end_slope(width: f64, next_width: f64, secant: f64, next_secant: f64) -> f64 {
    let slope = ((2.0 * width + next_width) * secant - width * next_secant) / (width + next_width);
    if slope * secant <= 0.0 {
        0.0
    } else if secant * next_secant <= 0.0 && slope.abs() > 3.0 * secant.abs() {
        3.0 * secant
    } else {
        slope
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A size for a score, rising like that of a real encoder.
    fn size(score: f64) -> f64 {
        1e5 * (score / 20.0).exp() + 40.0 * score * score
    }

    fn curve(file: &str, scores: &[f64], scale: f64) -> Curve {
        let point = |&score: &f64| Point {
            level: 50,
            av1_bytes: (size(score) * scale).round() as u64,
            file_bytes: None,
            bits_per_pixel: 1.0,
            score,
            psnr: None,
            ssim: None,
            cpu_ms: Some(size(score) * scale * scale),
            wall_ms: None,
            instructions_m: None,
            cycles_m: None,
            peak_mb: None,
            tiles_log2: [0, 0],
        };
        Curve {
            file: file.into(),
            width: 1000,
            height: 1500,
            scored_tiled: None,
            points: scores.iter().map(point).collect(),
        }
    }

    const SCORES: [f64; 6] = [58.0, 65.5, 70.0, 77.0, 81.0, 88.0];

    #[track_caller]
    fn close(value: f64, expected: f64, tolerance: f64) {
        assert!((value - expected).abs() < tolerance, "{value}");
    }

    #[test]
    fn finds_no_difference_between_a_curve_and_itself() {
        let curves = [curve("a.jpg", &SCORES, 1.0)];
        let comparison = compare(&curves, &curves).expect("the same curves");
        assert_eq!(
            comparison.overall,
            Delta {
                size: 0.0,
                cpu: Some(0.0)
            }
        );
        assert_eq!(comparison.images[0].scores, [58.0, 88.0]);
    }

    #[test]
    fn finds_a_scaled_curve() {
        let whole = [curve("a/a.jpg", &SCORES, 1.0)];
        // The order of the points and the directory do not matter.
        let mut half = [curve("b/a.jpg", &SCORES, 0.5)];
        half[0].points.reverse();
        let halved = compare(&whole, &half).expect("curves").overall;
        close(halved.size, -0.5, 1e-5);
        close(halved.cpu.expect("times"), -0.75, 1e-9);
        let doubled = compare(&half, &whole).expect("curves").overall;
        close(doubled.size, 1.0, 1e-5);
    }

    #[test]
    fn compares_the_shared_scores_of_different_ladders() {
        let one = [curve("a.jpg", &SCORES, 1.0)];
        let other = [curve("a.jpg", &[62.0, 66.0, 72.0, 79.0, 84.0, 92.0], 0.9)];
        let comparison = compare(&one, &other).expect("curves");
        assert_eq!(comparison.images[0].scores, [62.0, 88.0]);
        close(comparison.overall.size, -0.1, 1e-3);
    }

    #[test]
    fn weighs_images_equally() {
        let one = [
            curve("a.jpg", &SCORES, 1.0),
            curve("b.jpg", &SCORES, 100.0),
            curve("only-a.jpg", &SCORES, 1.0),
        ];
        let other = [curve("b.jpg", &SCORES, 50.0), curve("a.jpg", &SCORES, 2.0)];
        let comparison = compare(&one, &other).expect("curves");
        close(comparison.overall.size, 0.0, 1e-5);
        close(comparison.images[0].delta.size, 1.0, 1e-5);
        close(comparison.images[1].delta.size, -0.5, 1e-5);
        assert_eq!(comparison.skipped, ["only-a.jpg"]);
    }

    #[test]
    fn leaves_out_missing_times() {
        let one = [curve("a.jpg", &SCORES, 1.0)];
        let mut other = one.clone();
        other[0].points[2].cpu_ms = None;
        let delta = compare(&one, &other).expect("curves").overall;
        assert_eq!((delta.size, delta.cpu), (0.0, None));
    }

    /// The interpolation of a straight line is that line, and one of points
    /// that turn does not overshoot them.
    #[test]
    fn interpolates_between_the_points() {
        let x = [0.0, 1.0, 3.0, 4.0];
        close(integral(&x, &[1.0, 3.0, 7.0, 9.0], 0.5, 3.5), 15.0, 1e-12);
        let step = [0.0, 0.0, 1.0, 1.0];
        close(integral(&x, &step, 0.0, 1.0), 0.0, 1e-12);
        close(integral(&x, &step, 1.0, 3.0), 1.0, 1e-12);
        close(integral(&x, &step, 3.0, 4.0), 1.0, 1e-12);
        assert_eq!(slopes(&x, &[0.0, 2.0, 0.0, 5.0])[1..3], [0.0, 0.0]);
    }

    #[test]
    fn refuses_what_cannot_be_compared() {
        let one = [curve("a.jpg", &SCORES, 1.0)];
        let error = |other: &[Curve]| compare(&one, other).expect_err("no comparison");
        let image = || "a.jpg".to_owned();

        let none = Error::FewCommonImages {
            common: 0,
            images: 1,
        };
        assert_eq!(error(&[]), none);
        assert_eq!(error(&[curve("b.jpg", &SCORES, 1.0)]), none);
        assert_eq!(
            error(&["a.jpg", "b.jpg", "c.jpg"].map(|name| curve(name, &SCORES, 1.0))),
            Error::FewCommonImages {
                common: 1,
                images: 3
            }
        );
        assert_eq!(
            error(&["x/a.jpg", "y/a.jpg"].map(|name| curve(name, &SCORES, 1.0))),
            Error::DuplicateImage { image: image() }
        );
        let mut small = one.clone();
        small[0].width = 500;
        assert_eq!(error(&small), Error::DifferentSize { image: image() });

        let mut tiled = one.clone();
        tiled[0].scored_tiled = Some([2, 1]);
        assert_eq!(error(&tiled), Error::DifferentScoring { image: image() });

        // The last two points are the same.
        assert_eq!(
            error(&[curve("a.jpg", &[60.0, 70.0, 80.0, 80.0], 1.0)]),
            Error::FewPoints {
                image: image(),
                points: 3
            }
        );
        let mut ambiguous = one.clone();
        ambiguous[0].points[1].score = 70.0;
        assert_eq!(
            error(&ambiguous),
            Error::AmbiguousScore {
                image: image(),
                score: 70.0
            }
        );
        let mut empty = one.clone();
        empty[0].points[1].av1_bytes = 0;
        assert_eq!(error(&empty), Error::InvalidPoint { image: image() });

        assert_eq!(
            error(&[curve("a.jpg", &[80.0, 90.0, 95.0, 100.0], 1.0)]),
            Error::LittleOverlap {
                image: image(),
                shared: 0.4
            }
        );
        assert_eq!(
            error(&[curve("a.jpg", &[90.0, 92.0, 95.0, 100.0], 1.0)]),
            Error::LittleOverlap {
                image: image(),
                shared: 0.0
            }
        );
    }
}
