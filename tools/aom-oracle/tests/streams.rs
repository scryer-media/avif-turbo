//! Writes `tests/streams` and `tests/CREDITS.md` at the root of the
//! repository: small stills that use the coding tools this repository's own
//! encoder never does, for the decoder's tests.
//!
//! ```sh
//! LIBAOM_SOURCE=<libaom> cargo nextest run --locked -p aom-oracle \
//!     --features inspect --test streams --run-ignored only
//! ```
//!
//! libaom's decoder looks into each stream, and one that does not use what it
//! is there for is not written.

use std::{fmt::Write as _, fs, path::Path};

use aom_oracle::{
    COMMIT, Color, Inspection, Layout, Options, Picture, Samples, Superblock, Tools, VERSION,
    encode_with, inspect,
};

/// The pictures, all computed.
#[derive(Clone, Copy, Debug)]
enum Subject {
    /// A shaded ball, slanted stripes, waves and noise, with chroma that
    /// follows luma.
    Scene,
    /// A page of glyphs in a few flat colours, with the same ones again and
    /// again.
    Page,
    /// The same glyphs in cells of odd sides, so that they repeat at odd
    /// distances.
    Print,
    /// Gradients of the red, green and blue samples that wrap around.
    Ramps,
}

/// The same noise at the same place, in every build.
fn noise(x: u32, y: u32) -> u32 {
    let mut value = x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA77);
    value ^= value >> 15;
    value = value.wrapping_mul(0x2C1B_3C6D);
    value ^ (value >> 13)
}

impl Subject {
    /// The samples of the three planes, of 10 bits.
    fn sample(self, x: u32, y: u32) -> [u32; 3] {
        match self {
            Subject::Scene => {
                let ground = 200 + x + 2 * y;
                let (dx, dy) = (x.abs_diff(60), y.abs_diff(70));
                let distance = dx * dx + dy * dy;
                let luma = if distance < 45 * 45 {
                    // A shaded ball.
                    900 - distance / 4
                } else if x > 120 && y < 60 {
                    // Slanted stripes with hard edges.
                    if (2 * x + 3 * y) % 34 < 12 { 150 } else { 780 }
                } else if x > 120 {
                    // Waves under a little noise.
                    let wave = |at: u32| (at % 22).abs_diff(11) * 16;
                    ground + wave(x + 2 * y) + wave(3 * x + y) + noise(x, y) % 40
                } else {
                    ground + noise(x, y) % 12
                }
                .min(1023);
                [luma, 900 - luma / 2 - y, 200 + luma / 2]
            }
            Subject::Page => page(x, y, 16, 16),
            Subject::Print => page(x, y, 19, 13),
            Subject::Ramps => ramps(x, y).map(|sample| u32::from(sample) << 2),
        }
    }
}

/// Glyphs in cells of `width` by `height` samples.
fn page(x: u32, y: u32, width: u32, height: u32) -> [u32; 3] {
    const INKS: [[u32; 3]; 5] = [
        [80, 512, 512],
        [320, 860, 400],
        [420, 300, 800],
        [640, 200, 300],
        [200, 640, 700],
    ];
    // One of three glyphs, each with an ink of its own a cell.
    let (column, row) = (x / width, y / height);
    let glyph = (column + 2 * row) % 3;
    let (px, py) = (x % width / 2, y % height / 2);
    if noise(px + 8 * glyph, py) & 1 == 1 && px != 7 && py != 7 {
        INKS[((noise(glyph, px / 3) >> 4) % 5) as usize]
    } else {
        [940, 512, 512]
    }
}

/// Green, blue and red, the order of the planes under the identity matrix.
/// `src/decode/reference_tests.rs` computes the same picture.
fn ramps(x: u32, y: u32) -> [u8; 3] {
    [(x * 5 + y) as u8, (x + y * 7) as u8, (x * y / 3) as u8]
}

/// One stream.
struct Case {
    name: &'static str,
    subject: Subject,
    size: (u32, u32),
    layout: Layout,
    bit_depth: u8,
    color: Color,
    cq_level: u8,
    cpu_used: u8,
    tools: Tools<'static>,
    /// What has to be found in the stream, none of it 0.
    shows: &'static [Fact],
}

/// A name and where to look it up.
type Fact = (&'static str, fn(&Inspection) -> u32);

const SCENE: Case = Case {
    name: "",
    subject: Subject::Scene,
    size: (203, 141),
    layout: Layout::I420,
    bit_depth: 8,
    color: Color {
        primaries: 1,
        transfer: 13,
        matrix: 6,
        full_range: true,
    },
    cq_level: 30,
    cpu_used: 2,
    tools: NONE,
    shows: &[],
};
const PAGE: Case = Case {
    subject: Subject::Page,
    size: (208, 144),
    cq_level: 24,
    ..SCENE
};

const PRINT: Case = Case {
    subject: Subject::Print,
    ..PAGE
};

const NONE: Tools<'static> = Tools {
    lossless: false,
    screen_content: false,
    palette: None,
    intra_block_copy: None,
    filter_intra: None,
    chroma_from_luma: None,
    cdef: None,
    loop_restoration: None,
    superblock: None,
    superres_denominator: None,
    film_grain: None,
    segmentation: false,
    delta_q: false,
    delta_loop_filter: false,
    chroma_delta_q: false,
    quantizer_matrices: false,
    fixed_probabilities: false,
    full_header: false,
    tile_groups: None,
    tile_widths: &[],
    tile_heights: &[],
    tune: None,
};
const LOSSLESS: Tools<'static> = Tools {
    lossless: true,
    ..NONE
};
const PALETTE: Tools<'static> = Tools {
    screen_content: true,
    palette: Some(true),
    intra_block_copy: Some(false),
    ..NONE
};
const BLOCK_COPY: Tools<'static> = Tools {
    screen_content: true,
    palette: Some(false),
    intra_block_copy: Some(true),
    ..NONE
};
const FILTER_INTRA: Tools<'static> = Tools {
    intra_block_copy: Some(false),
    filter_intra: Some(true),
    chroma_from_luma: Some(false),
    ..NONE
};
const FROM_LUMA: Tools<'static> = Tools {
    intra_block_copy: Some(false),
    filter_intra: Some(false),
    chroma_from_luma: Some(true),
    ..NONE
};
const RESTORATION: Tools<'static> = Tools {
    intra_block_copy: Some(false),
    cdef: Some(false),
    loop_restoration: Some(true),
    ..NONE
};
/// Superblocks of 128 samples rule out restoration units of 64.
const SMALL_UNITS: Tools<'static> = Tools {
    superblock: Some(Superblock::Sixty4),
    ..RESTORATION
};
const CDEF: Tools<'static> = Tools {
    intra_block_copy: Some(false),
    cdef: Some(true),
    loop_restoration: Some(false),
    ..NONE
};
const DELTA_Q: Tools<'static> = Tools {
    delta_q: true,
    superblock: Some(Superblock::Sixty4),
    ..NONE
};
const UNEVEN_TILES: Tools<'static> = Tools {
    superblock: Some(Superblock::Sixty4),
    tile_widths: &[1, 2, 1],
    tile_heights: &[2, 1],
    ..NONE
};
const MATRICES: Tools<'static> = Tools {
    quantizer_matrices: true,
    ..NONE
};

const fn grain(vector: u8) -> Tools<'static> {
    Tools {
        film_grain: Some(vector),
        ..NONE
    }
}

const fn superres(denominator: u8) -> Tools<'static> {
    Tools {
        superres_denominator: Some(denominator),
        ..NONE
    }
}

const fn superres_restored(denominator: u8) -> Tools<'static> {
    Tools {
        loop_restoration: Some(true),
        ..superres(denominator)
    }
}

const IS_LOSSLESS: Fact = ("lossless", |found| found.lossless);
const HAS_PALETTE: Fact = ("palette luma blocks", |found| found.palette_area);
const HAS_CHROMA_PALETTE: Fact = ("palette chroma blocks", |found| found.chroma_palette_area);
const HAS_BLOCK_COPY: Fact = ("block copy blocks", |found| found.intra_block_copy_area);
const HAS_HALFWAY_COLUMNS: Fact = ("block copies between chroma columns", |found| {
    found.halfway_block_copies[0]
});
const HAS_HALFWAY_ROWS: Fact = ("block copies between chroma rows", |found| {
    found.halfway_block_copies[1]
});
const HAS_HALFWAY_BOTH: Fact = ("block copies between both", |found| {
    found.halfway_block_copies[2]
});
const HAS_FILTER_INTRA: Fact = ("filter intra blocks", |found| found.filter_intra_area);
const HAS_FROM_LUMA: Fact = ("chroma from luma blocks", |found| {
    found.chroma_from_luma_area
});
const HAS_WIENER: Fact = ("Wiener units", |found| found.wiener_units);
const HAS_SELF_GUIDED: Fact = ("self-guided units", |found| found.self_guided_units);
const HAS_3X3: Fact = ("self-guided units with the 3x3 box", |found| {
    found.self_guided_kinds[0]
});
const HAS_5X5: Fact = ("self-guided units with the 5x5 box", |found| {
    found.self_guided_kinds[1]
});
const HAS_BOTH_BOXES: Fact = ("self-guided units with both boxes", |found| {
    found.self_guided_kinds[2]
});
const HAS_SMALL_UNITS: Fact = ("restoration unit size", |found| {
    if found.restoration_unit_sizes[0] == 64 {
        64
    } else {
        0
    }
});
const HAS_CDEF: Fact = ("CDEF strengths above 0", |found| found.cdef_strengths);
const HAS_GRAIN: Fact = ("film grain", |found| found.film_grain);
const HAS_LUMA_GRAIN: Fact = ("luma grain points", |found| found.grain_luma_points);
const HAS_CHROMA_GRAIN: Fact = ("chroma grain points", |found| found.grain_chroma_points);
const HAS_GRAIN_FROM_LUMA: Fact = ("chroma grain scaled by luma", |found| {
    found.grain_chroma_from_luma
});
const IS_NARROWED: Fact = ("superres denominator", |found| {
    if found.superres_denominator > 8 {
        found.superres_denominator
    } else {
        0
    }
});
const HAS_QUANTIZERS: Fact = ("quantizers in use", |found| {
    if found.delta_q == 1 && found.quantizers > 1 {
        found.quantizers
    } else {
        0
    }
});
const HAS_FILTER_DELTAS: Fact = ("deblocking deltas in use", |found| {
    if found.delta_loop_filter == 1 && found.loop_filter_deltas > 1 {
        found.loop_filter_deltas
    } else {
        0
    }
});
const HAS_SEGMENTS: Fact = ("segments in use", |found| {
    if found.segmentation == 1 && found.segments > 1 {
        found.segments
    } else {
        0
    }
});
const HAS_UNEVEN_TILES: Fact = ("tiles of uneven size", |found| {
    if found.uniform_tiles == 0 {
        found.tile_columns * found.tile_rows
    } else {
        0
    }
});
const HAS_MATRICES: Fact = ("quantizer matrices", |found| found.quantizer_matrices);
const HAS_LARGE_SUPERBLOCKS: Fact = ("superblock size", |found| {
    if found.superblock_size == 128 { 128 } else { 0 }
});

const CASES: &[Case] = &[
    // Lossless
    Case {
        name: "lossless-400-10",
        layout: Layout::I400,
        bit_depth: 10,
        size: (75, 53),
        tools: LOSSLESS,
        shows: &[IS_LOSSLESS],
        ..SCENE
    },
    Case {
        name: "lossless-420-8",
        size: (75, 53),
        tools: LOSSLESS,
        shows: &[IS_LOSSLESS],
        ..SCENE
    },
    Case {
        name: "lossless-422-8",
        layout: Layout::I422,
        size: (75, 53),
        tools: LOSSLESS,
        shows: &[IS_LOSSLESS],
        ..SCENE
    },
    Case {
        name: "lossless-444-10",
        layout: Layout::I444,
        bit_depth: 10,
        size: (75, 53),
        tools: LOSSLESS,
        shows: &[IS_LOSSLESS],
        ..SCENE
    },
    Case {
        name: "lossless-400-12",
        layout: Layout::I400,
        bit_depth: 12,
        size: (75, 53),
        tools: LOSSLESS,
        shows: &[IS_LOSSLESS],
        ..SCENE
    },
    Case {
        name: "lossless-420-12",
        bit_depth: 12,
        size: (75, 53),
        tools: LOSSLESS,
        shows: &[IS_LOSSLESS],
        ..SCENE
    },
    Case {
        name: "lossless-422-12",
        layout: Layout::I422,
        bit_depth: 12,
        size: (75, 53),
        tools: LOSSLESS,
        shows: &[IS_LOSSLESS],
        ..SCENE
    },
    Case {
        name: "lossless-444-12",
        layout: Layout::I444,
        bit_depth: 12,
        size: (75, 53),
        tools: LOSSLESS,
        shows: &[IS_LOSSLESS],
        ..SCENE
    },
    Case {
        name: "lossless-rgb-8",
        subject: Subject::Ramps,
        layout: Layout::I444,
        color: Color {
            primaries: 1,
            transfer: 13,
            matrix: 0,
            full_range: true,
        },
        size: (61, 43),
        tools: LOSSLESS,
        shows: &[IS_LOSSLESS],
        ..SCENE
    },
    Case {
        name: "lossless-page-444-8",
        layout: Layout::I444,
        tools: Tools {
            lossless: true,
            screen_content: true,
            palette: Some(true),
            intra_block_copy: Some(true),
            ..NONE
        },
        shows: &[IS_LOSSLESS, HAS_PALETTE, HAS_BLOCK_COPY],
        ..PAGE
    },
    Case {
        name: "lossless-400-8",
        layout: Layout::I400,
        size: (75, 53),
        tools: LOSSLESS,
        shows: &[IS_LOSSLESS],
        ..SCENE
    },
    Case {
        name: "lossless-420-10",
        bit_depth: 10,
        size: (75, 53),
        tools: LOSSLESS,
        shows: &[IS_LOSSLESS],
        ..SCENE
    },
    Case {
        name: "lossless-422-10",
        layout: Layout::I422,
        bit_depth: 10,
        size: (75, 53),
        tools: LOSSLESS,
        shows: &[IS_LOSSLESS],
        ..SCENE
    },
    // Palettes, with the loop filters that intra block copies turn off
    Case {
        name: "palette-400-8",
        layout: Layout::I400,
        tools: PALETTE,
        shows: &[HAS_PALETTE],
        ..PAGE
    },
    Case {
        name: "palette-420-10",
        bit_depth: 10,
        tools: PALETTE,
        shows: &[HAS_PALETTE, HAS_CHROMA_PALETTE],
        ..PAGE
    },
    Case {
        name: "palette-444-8",
        layout: Layout::I444,
        tools: PALETTE,
        shows: &[HAS_PALETTE, HAS_CHROMA_PALETTE],
        ..PAGE
    },
    Case {
        name: "palette-400-12",
        layout: Layout::I400,
        bit_depth: 12,
        tools: PALETTE,
        shows: &[HAS_PALETTE],
        ..PAGE
    },
    Case {
        name: "palette-420-12",
        bit_depth: 12,
        tools: PALETTE,
        shows: &[HAS_PALETTE, HAS_CHROMA_PALETTE],
        ..PAGE
    },
    Case {
        name: "palette-444-12",
        layout: Layout::I444,
        bit_depth: 12,
        tools: PALETTE,
        shows: &[HAS_PALETTE, HAS_CHROMA_PALETTE],
        ..PAGE
    },
    // Intra block copy
    Case {
        name: "block-copy-400-10",
        layout: Layout::I400,
        bit_depth: 10,
        tools: BLOCK_COPY,
        shows: &[HAS_BLOCK_COPY],
        ..PAGE
    },
    Case {
        name: "block-copy-420-8",
        tools: BLOCK_COPY,
        shows: &[HAS_BLOCK_COPY],
        ..PAGE
    },
    Case {
        name: "block-copy-422-10",
        layout: Layout::I422,
        bit_depth: 10,
        tools: BLOCK_COPY,
        shows: &[HAS_BLOCK_COPY],
        ..PAGE
    },
    Case {
        name: "block-copy-444-8",
        layout: Layout::I444,
        tools: BLOCK_COPY,
        shows: &[HAS_BLOCK_COPY],
        ..PAGE
    },
    Case {
        name: "block-copy-400-12",
        layout: Layout::I400,
        bit_depth: 12,
        tools: BLOCK_COPY,
        shows: &[HAS_BLOCK_COPY],
        ..PAGE
    },
    Case {
        name: "block-copy-420-12",
        bit_depth: 12,
        tools: BLOCK_COPY,
        shows: &[HAS_BLOCK_COPY],
        ..PAGE
    },
    Case {
        name: "block-copy-422-12",
        layout: Layout::I422,
        bit_depth: 12,
        tools: BLOCK_COPY,
        shows: &[HAS_BLOCK_COPY],
        ..PAGE
    },
    Case {
        name: "block-copy-444-12",
        layout: Layout::I444,
        bit_depth: 12,
        tools: BLOCK_COPY,
        shows: &[HAS_BLOCK_COPY],
        ..PAGE
    },
    Case {
        name: "block-copy-400-8",
        layout: Layout::I400,
        tools: BLOCK_COPY,
        shows: &[HAS_BLOCK_COPY],
        ..PAGE
    },
    Case {
        name: "block-copy-444-10",
        layout: Layout::I444,
        bit_depth: 10,
        tools: BLOCK_COPY,
        shows: &[HAS_BLOCK_COPY],
        ..PAGE
    },
    Case {
        name: "block-copy-odd-420-8",
        tools: BLOCK_COPY,
        shows: &[HAS_HALFWAY_COLUMNS, HAS_HALFWAY_ROWS, HAS_HALFWAY_BOTH],
        ..PRINT
    },
    Case {
        name: "block-copy-odd-420-10",
        bit_depth: 10,
        tools: BLOCK_COPY,
        shows: &[HAS_HALFWAY_COLUMNS, HAS_HALFWAY_ROWS, HAS_HALFWAY_BOTH],
        ..PRINT
    },
    Case {
        name: "block-copy-odd-420-12",
        bit_depth: 12,
        tools: BLOCK_COPY,
        shows: &[HAS_HALFWAY_COLUMNS, HAS_HALFWAY_ROWS, HAS_HALFWAY_BOTH],
        ..PRINT
    },
    Case {
        name: "block-copy-odd-422-8",
        layout: Layout::I422,
        tools: BLOCK_COPY,
        shows: &[HAS_HALFWAY_COLUMNS],
        ..PRINT
    },
    Case {
        name: "block-copy-odd-422-10",
        layout: Layout::I422,
        bit_depth: 10,
        tools: BLOCK_COPY,
        shows: &[HAS_HALFWAY_COLUMNS],
        ..PRINT
    },
    Case {
        name: "block-copy-odd-422-12",
        layout: Layout::I422,
        bit_depth: 12,
        tools: BLOCK_COPY,
        shows: &[HAS_HALFWAY_COLUMNS],
        ..PRINT
    },
    // Prediction
    Case {
        name: "filter-intra-420-8",
        tools: FILTER_INTRA,
        shows: &[HAS_FILTER_INTRA],
        ..SCENE
    },
    Case {
        name: "filter-intra-444-10",
        layout: Layout::I444,
        bit_depth: 10,
        tools: FILTER_INTRA,
        shows: &[HAS_FILTER_INTRA],
        ..SCENE
    },
    Case {
        name: "chroma-from-luma-420-8",
        tools: FROM_LUMA,
        shows: &[HAS_FROM_LUMA],
        ..SCENE
    },
    Case {
        name: "chroma-from-luma-422-8",
        layout: Layout::I422,
        tools: FROM_LUMA,
        shows: &[HAS_FROM_LUMA],
        ..SCENE
    },
    Case {
        name: "chroma-from-luma-444-10",
        layout: Layout::I444,
        bit_depth: 10,
        tools: FROM_LUMA,
        shows: &[HAS_FROM_LUMA],
        ..SCENE
    },
    Case {
        name: "chroma-from-luma-420-12",
        bit_depth: 12,
        tools: FROM_LUMA,
        shows: &[HAS_FROM_LUMA],
        ..SCENE
    },
    Case {
        name: "chroma-from-luma-422-12",
        layout: Layout::I422,
        bit_depth: 12,
        tools: FROM_LUMA,
        shows: &[HAS_FROM_LUMA],
        ..SCENE
    },
    Case {
        name: "chroma-from-luma-444-12",
        layout: Layout::I444,
        bit_depth: 12,
        tools: FROM_LUMA,
        shows: &[HAS_FROM_LUMA],
        ..SCENE
    },
    // Super-resolution
    Case {
        name: "superres-420-8",
        tools: superres(16),
        shows: &[IS_NARROWED, HAS_WIENER],
        ..SCENE
    },
    Case {
        name: "superres-444-10",
        layout: Layout::I444,
        bit_depth: 10,
        tools: Tools {
            loop_restoration: Some(true),
            ..superres(11)
        },
        shows: &[IS_NARROWED, HAS_WIENER],
        ..SCENE
    },
    Case {
        name: "superres-400-8",
        layout: Layout::I400,
        tools: superres(9),
        shows: &[IS_NARROWED],
        ..SCENE
    },
    Case {
        name: "superres-422-8",
        layout: Layout::I422,
        tools: superres_restored(13),
        shows: &[IS_NARROWED],
        ..SCENE
    },
    Case {
        name: "superres-444-8",
        layout: Layout::I444,
        tools: superres_restored(15),
        shows: &[IS_NARROWED],
        ..SCENE
    },
    Case {
        name: "superres-422-10",
        layout: Layout::I422,
        bit_depth: 10,
        tools: superres_restored(12),
        shows: &[IS_NARROWED],
        ..SCENE
    },
    Case {
        name: "superres-400-12",
        layout: Layout::I400,
        bit_depth: 12,
        tools: superres_restored(10),
        shows: &[IS_NARROWED],
        ..SCENE
    },
    Case {
        name: "superres-420-12",
        bit_depth: 12,
        tools: superres_restored(14),
        shows: &[IS_NARROWED],
        ..SCENE
    },
    Case {
        name: "superres-422-12",
        layout: Layout::I422,
        bit_depth: 12,
        tools: superres_restored(9),
        shows: &[IS_NARROWED],
        ..SCENE
    },
    Case {
        name: "superres-444-12",
        layout: Layout::I444,
        bit_depth: 12,
        tools: superres_restored(16),
        shows: &[IS_NARROWED],
        ..SCENE
    },
    // Loop filters
    Case {
        name: "restoration-420-8",
        size: (331, 269),
        cq_level: 20,
        tools: RESTORATION,
        shows: &[HAS_SELF_GUIDED],
        ..SCENE
    },
    Case {
        name: "restoration-420-10",
        bit_depth: 10,
        size: (331, 269),
        cq_level: 20,
        tools: RESTORATION,
        shows: &[HAS_WIENER, HAS_SELF_GUIDED],
        ..SCENE
    },
    Case {
        name: "restoration-444-8",
        layout: Layout::I444,
        size: (331, 269),
        cq_level: 20,
        tools: RESTORATION,
        shows: &[HAS_WIENER, HAS_SELF_GUIDED],
        ..SCENE
    },
    Case {
        name: "restoration-400-12",
        layout: Layout::I400,
        bit_depth: 12,
        size: (331, 269),
        cq_level: 20,
        tools: RESTORATION,
        shows: &[HAS_WIENER],
        ..SCENE
    },
    Case {
        name: "restoration-420-12",
        bit_depth: 12,
        size: (331, 269),
        cq_level: 30,
        tools: RESTORATION,
        shows: &[HAS_SELF_GUIDED],
        ..SCENE
    },
    Case {
        name: "restoration-422-12",
        layout: Layout::I422,
        bit_depth: 12,
        size: (331, 269),
        cq_level: 30,
        tools: RESTORATION,
        shows: &[HAS_SELF_GUIDED],
        ..SCENE
    },
    Case {
        name: "restoration-444-12",
        layout: Layout::I444,
        bit_depth: 12,
        size: (331, 269),
        cq_level: 20,
        tools: RESTORATION,
        shows: &[HAS_WIENER],
        ..SCENE
    },
    // The rest of the filters, and units of 64 samples
    Case {
        name: "restoration-400-10",
        layout: Layout::I400,
        bit_depth: 10,
        size: (331, 269),
        cq_level: 28,
        cpu_used: 0,
        tools: SMALL_UNITS,
        shows: &[HAS_WIENER, HAS_3X3, HAS_5X5, HAS_BOTH_BOXES],
        ..SCENE
    },
    Case {
        name: "restoration-64-400-8",
        layout: Layout::I400,
        size: (267, 203),
        cq_level: 24,
        cpu_used: 0,
        tools: SMALL_UNITS,
        shows: &[HAS_SMALL_UNITS, HAS_WIENER, HAS_3X3, HAS_BOTH_BOXES],
        ..SCENE
    },
    Case {
        name: "restoration-64-422-8",
        layout: Layout::I422,
        size: (267, 203),
        cq_level: 34,
        cpu_used: 0,
        tools: SMALL_UNITS,
        shows: &[HAS_SMALL_UNITS, HAS_WIENER, HAS_3X3, HAS_BOTH_BOXES],
        ..SCENE
    },
    Case {
        name: "restoration-64-444-8",
        layout: Layout::I444,
        size: (267, 203),
        cq_level: 28,
        cpu_used: 0,
        tools: SMALL_UNITS,
        shows: &[HAS_SMALL_UNITS, HAS_WIENER, HAS_3X3, HAS_BOTH_BOXES],
        ..SCENE
    },
    Case {
        name: "restoration-64-422-10",
        layout: Layout::I422,
        bit_depth: 10,
        size: (331, 269),
        cq_level: 10,
        cpu_used: 0,
        tools: SMALL_UNITS,
        shows: &[HAS_SMALL_UNITS, HAS_WIENER, HAS_3X3, HAS_BOTH_BOXES],
        ..SCENE
    },
    Case {
        name: "restoration-64-444-10",
        layout: Layout::I444,
        bit_depth: 10,
        size: (267, 203),
        cq_level: 20,
        cpu_used: 0,
        tools: SMALL_UNITS,
        shows: &[HAS_SMALL_UNITS, HAS_WIENER, HAS_3X3, HAS_BOTH_BOXES],
        ..SCENE
    },
    Case {
        name: "restoration-64-400-12",
        layout: Layout::I400,
        bit_depth: 12,
        size: (267, 203),
        cq_level: 16,
        cpu_used: 0,
        tools: SMALL_UNITS,
        shows: &[HAS_SMALL_UNITS, HAS_WIENER, HAS_5X5, HAS_BOTH_BOXES],
        ..SCENE
    },
    Case {
        name: "restoration-64-420-12",
        bit_depth: 12,
        size: (331, 269),
        cq_level: 10,
        cpu_used: 0,
        tools: SMALL_UNITS,
        shows: &[HAS_SMALL_UNITS, HAS_WIENER, HAS_3X3, HAS_BOTH_BOXES],
        ..SCENE
    },
    Case {
        name: "restoration-64-422-12",
        layout: Layout::I422,
        bit_depth: 12,
        size: (267, 203),
        cq_level: 28,
        cpu_used: 0,
        tools: SMALL_UNITS,
        shows: &[HAS_SMALL_UNITS, HAS_WIENER, HAS_5X5, HAS_BOTH_BOXES],
        ..SCENE
    },
    Case {
        name: "restoration-5x5-400-8",
        layout: Layout::I400,
        size: (331, 269),
        cq_level: 44,
        cpu_used: 0,
        tools: RESTORATION,
        shows: &[HAS_5X5],
        ..SCENE
    },
    Case {
        name: "restoration-5x5-422-8",
        layout: Layout::I422,
        size: (331, 269),
        cq_level: 44,
        cpu_used: 0,
        tools: RESTORATION,
        shows: &[HAS_5X5],
        ..SCENE
    },
    Case {
        name: "restoration-5x5-444-8",
        layout: Layout::I444,
        size: (331, 269),
        cq_level: 44,
        cpu_used: 0,
        tools: RESTORATION,
        shows: &[HAS_5X5],
        ..SCENE
    },
    Case {
        name: "restoration-3x3-422-12",
        layout: Layout::I422,
        bit_depth: 12,
        size: (267, 203),
        cq_level: 37,
        cpu_used: 0,
        tools: SMALL_UNITS,
        shows: &[HAS_3X3, HAS_5X5],
        ..SCENE
    },
    Case {
        name: "cdef-420-8",
        tools: CDEF,
        shows: &[HAS_CDEF],
        ..SCENE
    },
    Case {
        name: "cdef-422-10",
        layout: Layout::I422,
        bit_depth: 10,
        tools: CDEF,
        shows: &[HAS_CDEF],
        ..SCENE
    },
    Case {
        name: "cdef-422-8",
        layout: Layout::I422,
        tools: CDEF,
        shows: &[HAS_CDEF],
        ..SCENE
    },
    Case {
        name: "cdef-400-10",
        layout: Layout::I400,
        bit_depth: 10,
        tools: CDEF,
        shows: &[HAS_CDEF],
        ..SCENE
    },
    Case {
        name: "cdef-400-12",
        layout: Layout::I400,
        bit_depth: 12,
        tools: CDEF,
        shows: &[HAS_CDEF],
        ..SCENE
    },
    // Film grain
    Case {
        name: "grain-400-10",
        layout: Layout::I400,
        bit_depth: 10,
        tools: grain(2),
        shows: &[HAS_GRAIN, HAS_LUMA_GRAIN],
        ..SCENE
    },
    Case {
        name: "grain-420-8",
        tools: grain(1),
        shows: &[HAS_GRAIN, HAS_CHROMA_GRAIN],
        ..SCENE
    },
    Case {
        name: "grain-420-10",
        bit_depth: 10,
        tools: grain(4),
        shows: &[HAS_GRAIN, HAS_LUMA_GRAIN, HAS_CHROMA_GRAIN],
        ..SCENE
    },
    Case {
        name: "grain-422-8",
        layout: Layout::I422,
        tools: grain(16),
        shows: &[HAS_GRAIN, HAS_CHROMA_GRAIN],
        ..SCENE
    },
    Case {
        name: "grain-444-8",
        layout: Layout::I444,
        tools: grain(11),
        shows: &[HAS_GRAIN, HAS_CHROMA_GRAIN],
        ..SCENE
    },
    Case {
        name: "grain-400-12",
        layout: Layout::I400,
        bit_depth: 12,
        tools: grain(5),
        shows: &[HAS_GRAIN, HAS_LUMA_GRAIN],
        ..SCENE
    },
    Case {
        name: "grain-420-12",
        bit_depth: 12,
        tools: grain(11),
        shows: &[HAS_GRAIN, HAS_LUMA_GRAIN, HAS_CHROMA_GRAIN],
        ..SCENE
    },
    Case {
        name: "grain-422-12",
        layout: Layout::I422,
        bit_depth: 12,
        tools: grain(4),
        shows: &[HAS_GRAIN, HAS_LUMA_GRAIN, HAS_CHROMA_GRAIN],
        ..SCENE
    },
    Case {
        name: "grain-444-12",
        layout: Layout::I444,
        bit_depth: 12,
        tools: grain(12),
        shows: &[HAS_GRAIN, HAS_LUMA_GRAIN, HAS_CHROMA_GRAIN],
        ..SCENE
    },
    Case {
        name: "grain-422-10",
        layout: Layout::I422,
        bit_depth: 10,
        tools: grain(11),
        shows: &[HAS_GRAIN, HAS_LUMA_GRAIN, HAS_CHROMA_GRAIN],
        ..SCENE
    },
    Case {
        name: "grain-444-10",
        layout: Layout::I444,
        bit_depth: 10,
        tools: grain(11),
        shows: &[HAS_GRAIN, HAS_LUMA_GRAIN, HAS_CHROMA_GRAIN],
        ..SCENE
    },
    Case {
        name: "grain-from-luma-422-8",
        layout: Layout::I422,
        tools: grain(15),
        shows: &[HAS_GRAIN_FROM_LUMA],
        ..SCENE
    },
    Case {
        name: "grain-from-luma-444-8",
        layout: Layout::I444,
        tools: grain(15),
        shows: &[HAS_GRAIN_FROM_LUMA],
        ..SCENE
    },
    Case {
        name: "grain-from-luma-422-10",
        layout: Layout::I422,
        bit_depth: 10,
        tools: grain(15),
        shows: &[HAS_GRAIN_FROM_LUMA],
        ..SCENE
    },
    Case {
        name: "grain-from-luma-444-10",
        layout: Layout::I444,
        bit_depth: 10,
        tools: grain(15),
        shows: &[HAS_GRAIN_FROM_LUMA],
        ..SCENE
    },
    Case {
        name: "grain-from-luma-420-12",
        bit_depth: 12,
        tools: grain(15),
        shows: &[HAS_GRAIN_FROM_LUMA],
        ..SCENE
    },
    Case {
        name: "grain-from-luma-422-12",
        layout: Layout::I422,
        bit_depth: 12,
        tools: grain(15),
        shows: &[HAS_GRAIN_FROM_LUMA],
        ..SCENE
    },
    Case {
        name: "grain-from-luma-444-12",
        layout: Layout::I444,
        bit_depth: 12,
        tools: grain(15),
        shows: &[HAS_GRAIN_FROM_LUMA],
        ..SCENE
    },
    // Quantizers
    Case {
        name: "delta-q-420-8",
        tools: DELTA_Q,
        shows: &[HAS_QUANTIZERS],
        ..SCENE
    },
    Case {
        name: "delta-q-444-10",
        layout: Layout::I444,
        bit_depth: 10,
        tools: Tools {
            delta_loop_filter: true,
            ..DELTA_Q
        },
        shows: &[HAS_QUANTIZERS, HAS_FILTER_DELTAS],
        ..SCENE
    },
    Case {
        name: "segments-420-8",
        tools: Tools {
            segmentation: true,
            intra_block_copy: Some(false),
            ..NONE
        },
        shows: &[HAS_SEGMENTS],
        ..SCENE
    },
    Case {
        name: "segments-444-10",
        layout: Layout::I444,
        bit_depth: 10,
        tools: Tools {
            segmentation: true,
            intra_block_copy: Some(false),
            ..NONE
        },
        shows: &[HAS_SEGMENTS],
        ..SCENE
    },
    Case {
        name: "matrices-420-8",
        tools: MATRICES,
        shows: &[HAS_MATRICES],
        ..SCENE
    },
    Case {
        name: "matrices-444-10",
        layout: Layout::I444,
        bit_depth: 10,
        tools: Tools {
            chroma_delta_q: true,
            ..MATRICES
        },
        shows: &[
            HAS_MATRICES,
            ("chroma quantizers", |found| found.chroma_delta_q),
        ],
        ..SCENE
    },
    Case {
        name: "matrices-422-8",
        layout: Layout::I422,
        tools: MATRICES,
        shows: &[HAS_MATRICES],
        ..SCENE
    },
    Case {
        name: "matrices-444-8",
        layout: Layout::I444,
        tools: MATRICES,
        shows: &[HAS_MATRICES],
        ..SCENE
    },
    Case {
        name: "matrices-422-10",
        layout: Layout::I422,
        bit_depth: 10,
        tools: MATRICES,
        shows: &[HAS_MATRICES],
        ..SCENE
    },
    Case {
        name: "matrices-420-12",
        bit_depth: 12,
        tools: MATRICES,
        shows: &[HAS_MATRICES],
        ..SCENE
    },
    Case {
        name: "matrices-422-12",
        layout: Layout::I422,
        bit_depth: 12,
        tools: MATRICES,
        shows: &[HAS_MATRICES],
        ..SCENE
    },
    // Structure
    Case {
        name: "superblock-128-420-10",
        bit_depth: 10,
        tools: Tools {
            superblock: Some(Superblock::OneTwentyEight),
            ..NONE
        },
        shows: &[HAS_LARGE_SUPERBLOCKS],
        ..SCENE
    },
    Case {
        name: "superblock-128-444-8",
        layout: Layout::I444,
        size: (331, 269),
        cq_level: 20,
        tools: Tools {
            superblock: Some(Superblock::OneTwentyEight),
            loop_restoration: Some(true),
            ..NONE
        },
        shows: &[HAS_LARGE_SUPERBLOCKS, HAS_WIENER],
        ..SCENE
    },
    Case {
        name: "tiles-420-8",
        tools: UNEVEN_TILES,
        shows: &[HAS_UNEVEN_TILES],
        ..SCENE
    },
    Case {
        name: "tiles-444-10",
        layout: Layout::I444,
        bit_depth: 10,
        tools: Tools {
            tile_groups: Some(3),
            ..UNEVEN_TILES
        },
        shows: &[
            HAS_UNEVEN_TILES,
            ("tile groups", |found| {
                if found.tile_groups > 1 {
                    found.tile_groups
                } else {
                    0
                }
            }),
        ],
        ..SCENE
    },
    Case {
        name: "fixed-probabilities-420-8",
        tools: Tools {
            fixed_probabilities: true,
            ..NONE
        },
        shows: &[("fixed probabilities", |found| found.fixed_probabilities)],
        ..SCENE
    },
    Case {
        name: "full-header-420-10",
        bit_depth: 10,
        tools: Tools {
            full_header: true,
            ..NONE
        },
        shows: &[("full sequence header", |found| {
            u32::from(found.reduced_header == 0)
        })],
        ..SCENE
    },
];

impl Case {
    fn encode(&self) -> Vec<u8> {
        let (width, height) = self.size;
        let shift = match self.layout {
            Layout::I400 | Layout::I444 => (0, 0),
            Layout::I422 => (1, 0),
            Layout::I420 => (1, 1),
        };
        let count = if self.layout == Layout::I400 { 1 } else { 3 };
        let planes: Vec<Vec<u16>> = (0..count)
            .map(|plane| {
                let (across, down) = if plane == 0 { (0, 0) } else { shift };
                let (columns, rows) = (width.div_ceil(1 << across), height.div_ceil(1 << down));
                let at = (0..rows).flat_map(|y| (0..columns).map(move |x| (x, y)));
                at.map(|(x, y)| {
                    let sample = self.subject.sample(x << across, y << down)[plane];
                    let sample = match self.bit_depth {
                        12 => sample << 2 | sample >> 8,
                        depth => sample >> (10 - depth),
                    };
                    sample as u16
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
            samples: match self.bit_depth {
                8 => Samples::Eight(&narrow),
                10 => Samples::Ten(&wide),
                _ => Samples::Twelve(&wide),
            },
            color: self.color,
        };
        let options = Options {
            cq_level: self.cq_level,
            cpu_used: self.cpu_used,
            ..Options::default()
        };
        encode_with(&picture, &options, &self.tools).expect("the picture encodes")
    }

    /// The settings that are not libaom's defaults, under `aomenc`'s names.
    fn settings(&self) -> String {
        let tools = &self.tools;
        let mut out = format!("cpu-used={}", self.cpu_used);
        if tools.lossless {
            out += " lossless=1";
        } else {
            write!(out, " cq-level={}", self.cq_level).expect("writes to a string");
        }
        if tools.screen_content {
            out += " tune-content=screen";
        }
        let mut number = |name: &str, value: Option<u32>| {
            if let Some(value) = value {
                write!(out, " {name}={value}").expect("writes to a string");
            }
        };
        let on = |asked: bool| asked.then_some(1);
        number("enable-palette", tools.palette.map(u32::from));
        number("enable-intrabc", tools.intra_block_copy.map(u32::from));
        number("enable-filter-intra", tools.filter_intra.map(u32::from));
        number("enable-cfl-intra", tools.chroma_from_luma.map(u32::from));
        number("enable-cdef", tools.cdef.map(u32::from));
        number("enable-restoration", tools.loop_restoration.map(u32::from));
        number(
            "sb-size",
            tools.superblock.map(|size| match size {
                Superblock::Sixty4 => 64,
                Superblock::OneTwentyEight => 128,
            }),
        );
        let superres = tools.superres_denominator.map(u32::from);
        number("superres-mode", superres.map(|_| 1));
        number("superres-denominator", superres);
        number("superres-kf-denominator", superres);
        number("film-grain-test", tools.film_grain.map(u32::from));
        number("passes", tools.segmentation.then_some(2));
        number("aq-mode", on(tools.segmentation));
        number("deltaq-mode", tools.delta_q.then_some(6));
        number("delta-lf-mode", on(tools.delta_loop_filter));
        number("enable-chroma-deltaq", on(tools.chroma_delta_q));
        number("enable-qm", on(tools.quantizer_matrices));
        number("cdf-update-mode", tools.fixed_probabilities.then_some(0));
        number("full-still-picture-hdr", on(tools.full_header));
        number("num-tile-groups", tools.tile_groups.map(u32::from));
        let list = |sizes: &[u8]| {
            let sizes: Vec<String> = sizes.iter().map(u8::to_string).collect();
            sizes.join(",")
        };
        if !tools.tile_widths.is_empty() {
            write!(out, " tile-width={}", list(tools.tile_widths)).expect("writes to a string");
        }
        if !tools.tile_heights.is_empty() {
            write!(out, " tile-height={}", list(tools.tile_heights)).expect("writes to a string");
        }
        out
    }
}

#[test]
#[cfg_attr(not(libaom), ignore = "LIBAOM_SOURCE is not set")]
#[cfg_attr(libaom, ignore = "rewrites the streams in tests/streams")]
fn write_the_streams() {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests");
    let streams = tests.join("streams");

    let mut credits = format!(
        "# Test streams

Every file in `streams` is one AV1 still picture, as an AVIF image item holds
it. They were generated for this repository: the pictures are computed by
`tools/aom-oracle/tests/streams.rs`, which holds no image, and encoded by
libaom {VERSION} at commit `{COMMIT}`.
No other work is in them, and they are under the licence of this repository.

The same file writes the streams and this page again:

```sh
LIBAOM_SOURCE=<libaom> cargo nextest run --locked -p aom-oracle \\
    --features inspect --test streams --run-ignored only
```

The settings are those of `aomenc --allintra --end-usage=q --limit=1` with the
options named, or `--good` where there are two passes; everything else is
libaom's default. The last column is what libaom's decoder found in the
stream; shares are of the picture's area. A stream in which it does not find
what the stream is for is not written.

`sizes.obus` holds 256 more, each behind its length, which
`tools/aom-oracle/tests/sizes.rs` computes, encodes and checks in the same
way. Their sides end at every place in a superblock of 64 or 128 samples that
the filters treat differently, with CDEF, loop restoration, super-resolution
or all three of them on.

`hostile/found` holds AV1 stills on which this decoder and dav1d once differed.
`tests/hostile` generated them here, by changing bytes and header fields of
files in `streams`, and nothing else is in them.

| File | Picture | Layout | Bits | Settings | Found in the stream |
| --- | --- | --- | --- | --- | --- |
"
    );
    let mut missing = vec![];
    let mut written = vec![];
    for case in CASES {
        let obus = case.encode();
        let found = inspect(&obus).expect("libaom decodes its own stream");
        println!("{} {} {found:?}", case.name, obus.len());
        let mut facts = vec![];
        for (fact, look) in case.shows {
            let value = look(&found);
            if value == 0 {
                missing.push(format!("{}: {fact}", case.name));
            }
            facts.push(if fact.ends_with("blocks") {
                let share = (value * 100).div_ceil(found.area);
                format!("{fact}: {share}%")
            } else {
                format!("{fact}: {value}")
            });
        }
        let (width, height) = case.size;
        writeln!(
            credits,
            "| `{}.obu` | {:?}, {width}x{height} | {:?} | {} | `{}` | {} |",
            case.name,
            case.subject,
            case.layout,
            case.bit_depth,
            case.settings(),
            facts.join(", ")
        )
        .expect("writes to a string");
        written.push((streams.join(format!("{}.obu", case.name)), obus));
    }
    assert!(missing.is_empty(), "not in the streams: {missing:#?}");
    fs::create_dir_all(&streams).expect("make the directory");
    for (path, obus) in written {
        fs::write(path, obus).expect("write the stream");
    }
    fs::write(tests.join("CREDITS.md"), credits).expect("write the credits");
}
