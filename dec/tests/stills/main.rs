//! Decodes the intra frames of dav1d's conformance streams and compares the
//! samples with the values the reference decoder gives.

mod md5;
mod streams;
mod vectors;

use std::collections::BTreeMap;
use std::path::PathBuf;

use rav1d::{Decoder, Picture, PixelLayout, PlanarImageComponent, Rav1dError, Settings};

use crate::md5::Md5;
use crate::vectors::{Vector, VECTORS};

fn data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/dav1d-test-data")
}

fn temporal_units(path: &str) -> Vec<Vec<u8>> {
    let data = std::fs::read(data_dir().join(path)).unwrap_or_else(|e| panic!("{path}: {e}"));
    streams::temporal_units(path, &data)
}

/// The first picture in `data`.
fn decode(data: &[u8], settings: &Settings) -> Result<Picture, Rav1dError> {
    let mut decoder = Decoder::with_settings(settings)?;
    match decoder.send_data(data.into()) {
        Ok(()) | Err(Rav1dError::TryAgain) => {}
        Err(e) => return Err(e),
    }
    decoder.get_picture()
}

/// Feeds the visible samples to `md5` in the order dav1d's MD5 writer does.
fn hash_picture(picture: &Picture, md5: &mut Md5) {
    let (w, h) = (picture.width() as usize, picture.height() as usize);
    let (cw, ch) = match picture.pixel_layout() {
        PixelLayout::I400 => (0, 0),
        PixelLayout::I420 => (w.div_ceil(2), h.div_ceil(2)),
        PixelLayout::I422 => (w.div_ceil(2), h),
        PixelLayout::I444 => (w, h),
    };
    let bytes = picture.bit_depth().div_ceil(8);
    for (component, w, h) in [
        (PlanarImageComponent::Y, w, h),
        (PlanarImageComponent::U, cw, ch),
        (PlanarImageComponent::V, cw, ch),
    ] {
        if h == 0 {
            continue;
        }
        let stride = picture.stride(component) as usize;
        for row in picture.plane(component).chunks(stride).take(h) {
            md5.update(&row[..w * bytes]);
        }
    }
}

fn picture_md5(picture: &Picture) -> String {
    let mut md5 = Md5::new();
    hash_picture(picture, &mut md5);
    md5.finish()
}

/// Decodes every vector below `dir` and lists the ones that differ.
fn check(dir: &str, n_threads: u32) {
    let mut by_path: BTreeMap<&str, Vec<&Vector>> = BTreeMap::new();
    for vector in VECTORS.iter().filter(|v| v.path.starts_with(dir)) {
        by_path.entry(vector.path).or_default().push(vector);
    }
    assert!(!by_path.is_empty(), "no vectors below {dir}");
    let mut wrong = Vec::new();
    for (path, vectors) in by_path {
        let units = temporal_units(path);
        for vector in vectors {
            let expected = [
                (false, vector.md5),
                (true, vector.grain_md5.unwrap_or(vector.md5)),
            ];
            for (apply_grain, expected) in expected {
                let mut settings = Settings::new();
                settings.set_n_threads(n_threads);
                settings.set_max_frame_delay(1);
                settings.set_apply_grain(apply_grain);
                let actual = decode(&units[vector.unit], &settings).map(|p| picture_md5(&p));
                if actual.as_deref() != Ok(expected) {
                    let unit = vector.unit;
                    wrong.push(format!(
                        "{path} unit {unit} grain {apply_grain}: {actual:?}, expected {expected}"
                    ));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn intra_frames_match_dav1d_8_bit() {
    check("8-bit/", 1);
}

#[test]
fn intra_frames_match_dav1d_10_bit() {
    check("10-bit/", 1);
}

#[test]
fn intra_frames_match_dav1d_12_bit() {
    check("12-bit/", 1);
}

#[test]
fn intra_frames_match_dav1d_multi_bit() {
    check("multi-bit/", 1);
}

#[test]
fn worker_threads_do_not_change_the_samples() {
    for dir in [
        "8-bit/vq_suite/",
        "8-bit/features/",
        "8-bit/film_grain/",
        "10-bit/film_grain/",
        "10-bit/argon/",
        "12-bit/argon/",
    ] {
        check(dir, 4);
    }
}

/// The value `8-bit/intra/meson.build` lists for the whole stream.
#[test]
fn all_intra_stream_matches_dav1d() {
    let mut settings = Settings::new();
    settings.set_n_threads(1);
    settings.set_apply_grain(false);
    let mut md5 = Md5::new();
    for unit in temporal_units("8-bit/intra/av1-1-b8-02-allintra.ivf") {
        hash_picture(&decode(&unit, &settings).unwrap(), &mut md5);
    }
    assert_eq!(md5.finish(), "4f00f5a1a173a99c1bf0406dea809182");
}

/// Temporal units without a vector hold frames that are predicted from earlier
/// ones. In long streams the vectors stop before the intra frames do.
#[test]
fn inter_frames_are_refused() {
    let mut settings = Settings::new();
    settings.set_n_threads(1);
    let mut intra: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for vector in VECTORS {
        intra.entry(vector.path).or_default().push(vector.unit);
    }
    let mut refused = 0;
    let mut wrong = Vec::new();
    for (path, intra) in intra {
        for (unit, data) in temporal_units(path).iter().enumerate() {
            if intra.contains(&unit) {
                continue;
            }
            match decode(data, &settings) {
                Err(Rav1dError::NeedsReference) => refused += 1,
                Ok(_) if intra.iter().all(|&listed| listed < unit) => break,
                result => {
                    let result = result.map(|p| picture_md5(&p));
                    wrong.push(format!("{path} unit {unit}: {result:?}"));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert!(refused > 1000, "only {refused} inter frames found");
}

/// Streams that once broke dav1d end in a picture or in an error.
#[test]
fn malformed_streams_are_survived() {
    let mut settings = Settings::new();
    settings.set_n_threads(1);
    settings.set_frame_size_limit(4096 * 4096);
    let mut files = 0;
    for dir in ["asan", "msan", "ubsan"] {
        for entry in std::fs::read_dir(data_dir().join("oss-fuzz").join(dir)).unwrap() {
            let path = entry.unwrap().path();
            let data = std::fs::read(&path).unwrap();
            files += 1;
            // The fuzzer skips the 32 bytes of the IVF header unread.
            let mut data = &data[32.min(data.len())..];
            while data.len() > 12 {
                let len = u32::from_le_bytes([data[0], data[1], data[2], data[3]]) as usize;
                let (unit, rest) = data[12..].split_at(len.min(data.len() - 12));
                data = rest;
                if !unit.is_empty() {
                    let _ = decode(unit, &settings);
                }
            }
        }
    }
    assert!(files > 100, "only {files} malformed streams found");
}
