//! Writes `tests/sizes.obus` at the root of the repository: small stills
//! whose sides end at every place in a superblock that the filters treat
//! differently, for the decoder's tests on several threads.
//!
//! ```sh
//! LIBAOM_SOURCE=<libaom> cargo nextest run --locked -p aom-oracle \
//!     --features inspect --test sizes --run-ignored only
//! ```
//!
//! The file holds one still after the other, each behind its length in bytes
//! as 4 little-endian bytes. libaom's decoder looks into each, and none is
//! written unless all filters are in use that it is there for.

use std::{fs, path::Path};

use aom_oracle::{
    Color, Inspection, Layout, Options, Picture, Samples, Superblock, Tools, encode_with, inspect,
};

/// Where a side ends in a superblock of 64: at its end, or within the last or
/// the first 8 samples of it, or of the 8 above those, where filters change
/// over from one superblock to the next.
const ENDS: [u32; 8] = [0, 1, 7, 8, 9, 56, 57, 63];

/// The filters that are on after the deblocking filter.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Filters {
    Cdef,
    Restoration,
    Superres,
    All,
}

/// The same noise at the same place, in every build.
fn noise(x: u32, y: u32) -> u32 {
    let mut value = x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA77);
    value ^= value >> 15;
    value = value.wrapping_mul(0x2C1B_3C6D);
    value ^ (value >> 13)
}

/// Waves under some noise, with slanted edges, as 10-bit samples.
fn sample(x: u32, y: u32) -> [u32; 3] {
    let wave = |at: u32| (at % 22).abs_diff(11) * 14;
    let edge = if (2 * x + 3 * y) % 61 < 20 { 260 } else { 0 };
    let luma = 160 + wave(x + 2 * y) + wave(3 * x + y) + edge + noise(x, y) % 48;
    [luma, 900 - luma / 2, 200 + luma / 2]
}

struct Case {
    superblock: Superblock,
    filters: Filters,
    size: (u32, u32),
    layout: Layout,
    bit_depth: u8,
    /// Eighths by which super-resolution narrows the picture.
    denominator: u8,
}

fn cases() -> Vec<Case> {
    const KINDS: [(Layout, u8); 4] = [
        (Layout::I420, 8),
        (Layout::I444, 10),
        (Layout::I444, 8),
        (Layout::I420, 10),
    ];
    // Of the first heights the decoder holds all superblock rows on several
    // threads, and of the last ones only a few at a time.
    let sizes: [(Superblock, &[u32], usize); 2] = [
        (Superblock::Sixty4, &[128, 320], 2),
        (Superblock::OneTwentyEight, &[128, 192, 512, 576], 1),
    ];
    let mut cases = vec![];
    for (superblock, heights, kinds) in sizes {
        let filters = [
            Filters::Cdef,
            Filters::Restoration,
            Filters::Superres,
            Filters::All,
        ];
        for (f, filters) in filters.into_iter().enumerate() {
            for (h, height) in heights.iter().enumerate() {
                for (e, end) in ENDS.into_iter().enumerate() {
                    for kind in 0..kinds {
                        // Each end of the height goes with each kind once.
                        let (layout, bit_depth) = KINDS[(h * kinds + kind + e) % 4];
                        let width = ENDS[(e * 3 + f * 2 + h * kinds + kind) % 8];
                        cases.push(Case {
                            superblock,
                            filters,
                            size: (64 + width, height + end),
                            layout,
                            bit_depth,
                            denominator: 9 + (cases.len() * 5 % 8) as u8,
                        });
                    }
                }
            }
        }
    }
    cases
}

impl Case {
    fn encode(&self, cq_level: u8) -> Vec<u8> {
        let (width, height) = self.size;
        let shift = u32::from(self.layout == Layout::I420);
        let planes: Vec<Vec<u16>> = (0..3)
            .map(|plane| {
                let shift = if plane == 0 { 0 } else { shift };
                let (columns, rows) = (width.div_ceil(1 << shift), height.div_ceil(1 << shift));
                let at = (0..rows).flat_map(|y| (0..columns).map(move |x| (x, y)));
                at.map(|(x, y)| {
                    (sample(x << shift, y << shift)[plane] >> (10 - self.bit_depth)) as u16
                })
                .collect()
            })
            .collect();
        let narrow: Vec<Vec<u8>> = planes
            .iter()
            .map(|plane| plane.iter().map(|&sample| sample as u8).collect())
            .collect();
        let narrow: Vec<&[u8]> = narrow.iter().map(Vec::as_slice).collect();
        let wide: Vec<&[u16]> = planes.iter().map(Vec::as_slice).collect();
        let picture = Picture {
            width,
            height,
            layout: self.layout,
            samples: if self.bit_depth == 8 {
                Samples::Eight(&narrow)
            } else {
                Samples::Ten(&wide)
            },
            color: Color {
                primaries: 1,
                transfer: 13,
                matrix: 6,
                full_range: true,
            },
        };
        let options = Options {
            cq_level,
            cpu_used: 3,
            ..Options::default()
        };
        let on = |filters| Some(self.filters == filters || self.filters == Filters::All);
        let tools = Tools {
            intra_block_copy: Some(false),
            cdef: on(Filters::Cdef),
            loop_restoration: on(Filters::Restoration),
            superblock: Some(self.superblock),
            superres_denominator: on(Filters::Superres)
                .filter(|&on| on)
                .map(|_| self.denominator),
            ..Tools::default()
        };
        encode_with(&picture, &options, &tools).expect("the picture encodes")
    }

    /// Whether exactly the filters are in use that are asked for.
    fn is_shown_by(&self, found: &Inspection) -> bool {
        let on = |filters| self.filters == filters || self.filters == Filters::All;
        let side = match self.superblock {
            Superblock::Sixty4 => 64,
            Superblock::OneTwentyEight => 128,
        };
        found.superblock_size == side
            && (found.cdef_strengths > 0) == on(Filters::Cdef)
            && (found.wiener_units + found.self_guided_units > 0) == on(Filters::Restoration)
            && (found.superres_denominator > 8) == on(Filters::Superres)
    }
}

#[test]
#[cfg_attr(not(libaom), ignore = "LIBAOM_SOURCE is not set")]
#[cfg_attr(libaom, ignore = "rewrites tests/sizes.obus")]
fn write_the_sizes() {
    let mut file = vec![];
    let mut missing = vec![];
    for case in cases() {
        // The first quantizer that has libaom use the filters.
        let shown = [50, 44, 56, 38, 32, 26, 60, 20]
            .into_iter()
            .find_map(|cq_level| {
                let obus = case.encode(cq_level);
                let found = inspect(&obus).expect("libaom decodes its own stream");
                case.is_shown_by(&found).then_some(obus)
            });
        let Some(obus) = shown else {
            missing.push(format!(
                "{:?} {:?} {:?} {:?} {}",
                case.superblock, case.filters, case.size, case.layout, case.bit_depth
            ));
            continue;
        };
        file.extend((obus.len() as u32).to_le_bytes());
        file.extend(obus);
    }
    println!("{} stills, {} bytes", cases().len(), file.len());
    assert!(missing.is_empty(), "not in the streams: {missing:#?}");
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests");
    fs::write(tests.join("sizes.obus"), file).expect("write the stills");
}
