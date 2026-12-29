//! The headers of an AV1 still, taken apart into named fields and put back
//! together with some of them changed. A change that brings other fields with
//! it, such as a filter that is turned on, gets those too, so the header stays
//! well formed and the decoder goes on to the tiles.
//!
//! Written from sections 5.5, 5.9 and 5.11 of the AV1 specification, for
//! stills with the reduced header.

use std::{
    collections::{HashMap, VecDeque},
    panic::catch_unwind,
};

use crate::Random;

/// One OBU: its type and what follows its size.
#[derive(Clone, Debug)]
pub struct Obu {
    pub kind: u8,
    pub payload: Vec<u8>,
}

pub const SEQUENCE: u8 = 1;
pub const FRAME_HEADER: u8 = 3;
pub const FRAME: u8 = 6;

pub fn split(mut data: &[u8]) -> Vec<Obu> {
    let mut obus = Vec::new();
    while let [header, rest @ ..] = data {
        assert_eq!(header & 6, 2, "a size and no extension");
        let (size, len) = leb128(rest);
        let (payload, rest) = rest[len..].split_at(size);
        obus.push(Obu {
            kind: header >> 3 & 15,
            payload: payload.to_vec(),
        });
        data = rest;
    }
    obus
}

/// A value and how many bytes it takes.
fn leb128(data: &[u8]) -> (usize, usize) {
    let len = data.iter().position(|byte| byte & 0x80 == 0).unwrap() + 1;
    let value = data[..len]
        .iter()
        .rev()
        .fold(0, |value, &byte| value << 7 | usize::from(byte & 0x7F));
    (value, len)
}

pub fn join(obus: &[Obu]) -> Vec<u8> {
    let mut out = Vec::new();
    for obu in obus {
        out.push(obu.kind << 3 | 2);
        let mut size = obu.payload.len();
        while size > 0x7F {
            out.push(size as u8 | 0x80);
            size >>= 7;
        }
        out.push(size as u8);
        out.extend_from_slice(&obu.payload);
    }
    out
}

/// Where the values of the fields come from.
enum Source<'a> {
    /// The header, which they are read from.
    Read(&'a [u8]),
    /// The values read before, by name and in order, with some changed. A
    /// field that was not there, or not as often, gets any value.
    Change {
        random: &'a mut Random,
        /// The fields to change, and how many of 16 of each.
        changed: Vec<(&'static str, u64)>,
    },
}

/// Goes over the fields of a header.
struct Fields<'a> {
    source: Source<'a>,
    values: HashMap<&'static str, VecDeque<u32>>,
    /// The bits so far, one each.
    bits: Vec<bool>,
}

impl Fields<'_> {
    fn get(&mut self, name: &'static str, count: u32) -> u32 {
        let known = self.values.entry(name).or_default();
        let value = match &mut self.source {
            Source::Read(data) => {
                let value = (0..count).fold(0, |value, _| {
                    let at = self.bits.len();
                    let bit = data[at / 8] >> (7 - at % 8) & 1;
                    self.bits.push(bit != 0);
                    value << 1 | u32::from(bit)
                });
                known.push_back(value);
                return value;
            }
            Source::Change { random, changed } => {
                let change = changed
                    .iter()
                    .any(|&(changed, of_16)| changed == name && random.below(16) < of_16);
                match known.pop_front() {
                    Some(value) if !change => value,
                    value => random.field(value, count),
                }
            }
        };
        self.bits
            .extend((0..count).rev().map(|bit| value >> bit & 1 != 0));
        value
    }

    fn flag(&mut self, name: &'static str) -> bool {
        self.get(name, 1) != 0
    }

    /// A number below `count`, as `ns(n)` codes it.
    fn below(&mut self, name: &'static str, count: u32) -> u32 {
        let bits = 32 - count.leading_zeros();
        let short = (1 << bits) - count;
        let value = self.get(name, bits - 1);
        if value < short {
            value
        } else {
            (value << 1) - short + self.get(name, 1)
        }
    }

    /// A flag, and `count` bits when it is set.
    fn delta(&mut self, name: &'static str, count: u32) -> u32 {
        if self.flag(name) {
            self.get(name, count)
        } else {
            0
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Sequence {
    pub width: u32,
    pub height: u32,
    large_superblocks: bool,
    super_resolution: bool,
    cdef: bool,
    restoration: bool,
    monochrome: bool,
    subsampling: (bool, bool),
    separate_chroma: bool,
    grain: bool,
}

/// `None` for a header that is not the reduced one.
fn sequence(f: &mut Fields<'_>) -> Option<Sequence> {
    let profile = f.get("profile", 3);
    f.get("still_picture", 1);
    if !f.flag("reduced_header") {
        return None;
    }
    f.get("level", 5);
    let width_bits = f.get("width_bits", 4) + 1;
    let height_bits = f.get("height_bits", 4) + 1;
    let width = f.get("width", width_bits) + 1;
    let height = f.get("height", height_bits) + 1;
    let large_superblocks = f.flag("large_superblocks");
    f.get("enable_filter_intra", 1);
    f.get("enable_edge_filter", 1);
    let super_resolution = f.flag("enable_super_resolution");
    let cdef = f.flag("enable_cdef");
    let restoration = f.flag("enable_restoration");
    let high_depth = f.flag("high_depth");
    let twelve_bits = profile == 2 && high_depth && f.flag("twelve_bits");
    let monochrome = profile != 1 && f.flag("monochrome");
    let mut rgb = false;
    if f.flag("color_description") {
        let primaries = f.get("primaries", 8);
        let transfer = f.get("transfer", 8);
        rgb = (primaries, transfer, f.get("matrix", 8)) == (1, 13, 0);
    }
    let mut subsampling = (false, false);
    if monochrome {
        f.get("full_range", 1);
        subsampling = (true, true);
    } else if !rgb {
        f.get("full_range", 1);
        subsampling = match profile {
            0 => (true, true),
            1 => (false, false),
            _ if twelve_bits => {
                let across = f.flag("subsampling_x");
                (across, across && f.flag("subsampling_y"))
            }
            _ => (true, false),
        };
        if subsampling == (true, true) {
            f.get("chroma_position", 2);
        }
    }
    let separate_chroma = !monochrome && f.flag("separate_chroma");
    Some(Sequence {
        width,
        height,
        large_superblocks,
        super_resolution,
        cdef,
        restoration,
        monochrome,
        subsampling,
        separate_chroma,
        grain: f.flag("enable_grain"),
    })
}

/// How the tiles of a frame lie in its data.
#[derive(Clone, Copy, Debug)]
struct Tiles {
    count: usize,
    /// Bytes of a tile's size.
    size_bytes: usize,
    /// Bits of a tile's number.
    number_bits: u32,
}

fn log2_up(value: u32) -> u32 {
    value.next_power_of_two().trailing_zeros()
}

fn frame(f: &mut Fields<'_>, s: &Sequence) -> Tiles {
    f.get("disable_adaption", 1);
    let screen_content = f.flag("screen_content");
    if screen_content {
        f.get("whole_vectors", 1);
    }
    let mut width = s.width;
    if s.super_resolution && f.flag("super_resolution") {
        let denominator = 9 + f.get("denominator", 3);
        width = ((width * 8 + denominator / 2) / denominator).max(width.min(16));
    }
    // A narrow picture keeps its width.
    let shrunk = width != s.width;
    if f.flag("other_render_size") {
        f.get("render_width", 16);
        f.get("render_height", 16);
    }
    let block_copy = screen_content && !shrunk && f.flag("block_copy");
    let tiles = tiling(f, s, width);

    let quantizer = f.get("quantizer", 8);
    let mut deltas = f.delta("quantizer_delta", 7);
    if !s.monochrome {
        let apart = s.separate_chroma && f.flag("chroma_apart");
        for _ in 0..if apart { 4 } else { 2 } {
            deltas |= f.delta("quantizer_delta", 7);
        }
    }
    if f.flag("matrices") {
        f.get("matrix_level", 4);
        f.get("matrix_level", 4);
        if s.separate_chroma {
            f.get("matrix_level", 4);
        }
    }
    let mut lossless = quantizer == 0 && deltas == 0;
    if f.flag("segmentation") {
        lossless = deltas == 0;
        for _ in 0..8 {
            let delta = f.delta("segment_quantizer", 9);
            // Nine bits with a sign.
            let delta = (delta << 23) as i32 >> 23;
            lossless &= quantizer as i32 + delta <= 0;
            for _ in 0..4 {
                f.delta("segment_filter", 7);
            }
            f.delta("segment_reference", 3);
            f.get("segment_skip", 1);
            f.get("segment_motion", 1);
        }
    }
    if quantizer > 0 && f.flag("delta_q") {
        f.get("delta_q_scale", 2);
        if !block_copy && f.flag("delta_lf") {
            f.get("delta_lf_scale", 2);
            f.get("delta_lf_multi", 1);
        }
    }
    if !lossless && !block_copy {
        let edges = f.get("deblock", 6) | f.get("deblock", 6);
        if !s.monochrome && edges != 0 {
            f.get("deblock", 6);
            f.get("deblock", 6);
        }
        f.get("sharpness", 3);
        if f.flag("mode_deltas") && f.flag("mode_delta_update") {
            for _ in 0..10 {
                f.delta("mode_delta", 7);
            }
        }
        if s.cdef {
            f.get("cdef_damping", 2);
            let bits = f.get("cdef_bits", 2);
            for _ in 0..1 << bits {
                f.get("cdef_strength", 6);
                if !s.monochrome {
                    f.get("cdef_strength", 6);
                }
            }
        }
    }
    if (!lossless || shrunk) && !block_copy && s.restoration {
        let luma = f.get("restoration", 2);
        let chroma = if s.monochrome {
            0
        } else {
            f.get("restoration", 2) | f.get("restoration", 2)
        };
        if luma | chroma != 0 {
            if f.flag("restoration_unit") && !s.large_superblocks {
                f.get("restoration_unit", 1);
            }
            if chroma != 0 && s.subsampling == (true, true) {
                f.get("restoration_unit", 1);
            }
        }
    }
    if !lossless {
        f.get("transform_sizes", 1);
    }
    f.get("fewer_transforms", 1);
    if s.grain && f.flag("grain") {
        grain(f, s);
    }
    tiles
}

fn tiling(f: &mut Fields<'_>, s: &Sequence, width: u32) -> Tiles {
    let log2 = if s.large_superblocks { 7 } else { 6 };
    let (across, down) = (width.div_ceil(1 << log2), s.height.div_ceil(1 << log2));
    let widest = 4096 >> log2;
    let largest = (4096 * 2304) >> (2 * log2);
    let least_columns = log2_up(across.div_ceil(widest));
    let least = log2_up((across * down).div_ceil(largest)).max(least_columns);
    let (columns, rows);
    if f.flag("uniform_tiles") {
        let mut log2_columns = least_columns;
        while log2_columns < log2_up(across.min(64)) && f.flag("more_columns") {
            log2_columns += 1;
        }
        columns = across.div_ceil(((across - 1) >> log2_columns) + 1);
        let mut log2_rows = least.saturating_sub(log2_columns);
        while log2_rows < log2_up(down.min(64)) && f.flag("more_rows") {
            log2_rows += 1;
        }
        rows = down.div_ceil(((down - 1) >> log2_rows) + 1);
        return tile_sizes(f, columns, rows, log2_columns + log2_rows);
    }
    let mut parts = |name, whole: u32, most: u32| {
        let (mut at, mut count, mut largest) = (0, 0, 0);
        while at < whole && count < 64 {
            let most = most.min(whole - at);
            let size = 1 + if most > 1 { f.below(name, most) } else { 0 };
            largest = largest.max(size);
            at += size;
            count += 1;
        }
        (count, largest)
    };
    let (columns, widest) = parts("tile_width", across, widest);
    let area = (across * down) >> if least > 0 { least + 1 } else { 0 };
    let (rows, _) = parts("tile_height", down, (area / widest).max(1));
    tile_sizes(f, columns, rows, log2_up(columns) + log2_up(rows))
}

fn tile_sizes(f: &mut Fields<'_>, columns: u32, rows: u32, number_bits: u32) -> Tiles {
    let mut size_bytes = 0;
    if number_bits > 0 {
        f.get("probabilities_of", number_bits);
        size_bytes = f.get("tile_size_bytes", 2) as usize + 1;
    }
    Tiles {
        count: (columns * rows) as usize,
        size_bytes,
        number_bits,
    }
}

fn grain(f: &mut Fields<'_>, s: &Sequence) {
    f.get("grain_seed", 16);
    let luma = f.get("grain_points", 4);
    let points = |f: &mut Fields<'_>, count| {
        for _ in 0..count {
            f.get("grain_point", 8);
            f.get("grain_scale", 8);
        }
    };
    points(f, luma);
    let from_luma = !s.monochrome && f.flag("grain_from_luma");
    let mut chroma = [0; 2];
    if !(s.monochrome || from_luma || s.subsampling == (true, true) && luma == 0) {
        for count in &mut chroma {
            *count = f.get("grain_points", 4);
            points(f, *count);
        }
    }
    f.get("grain_scale_shift", 2);
    let lag = f.get("grain_lag", 2);
    let coefficients = 2 * lag * (lag + 1);
    if luma != 0 {
        for _ in 0..coefficients {
            f.get("grain_coefficient", 8);
        }
    }
    for count in chroma {
        if count != 0 || from_luma {
            for _ in 0..coefficients + u32::from(luma != 0) {
                f.get("grain_coefficient", 8);
            }
        }
    }
    f.get("grain_shift", 2);
    f.get("grain_shift", 2);
    for count in chroma {
        if count != 0 {
            f.get("grain_multiplier", 8);
            f.get("grain_multiplier", 8);
            f.get("grain_multiplier", 9);
        }
    }
    f.get("grain_overlap", 1);
    f.get("grain_clip", 1);
}

/// What the first sequence header says, when it is one this module reads.
pub fn sequence_of(obus: &[Obu]) -> Option<Sequence> {
    let obu = obus.iter().find(|obu| obu.kind == SEQUENCE)?;
    let read = |data: &[u8]| sequence(&mut reader(data));
    // Room for a header that ends early.
    read(&[&obu.payload[..], &[0; 32]].concat())
}

/// Whether a picture has segments that differ in nothing: segmentation is on,
/// and no segment has a feature. Data that cannot be read has none.
pub fn has_equal_segments(av1: &[u8]) -> bool {
    let read = || {
        let obus = split(av1);
        let header = sequence_of(&obus)?;
        let picture = obus
            .iter()
            .find(|obu| obu.kind == FRAME_HEADER || obu.kind == FRAME)?;
        let data = [&picture.payload[..], &[0; 256]].concat();
        let mut read = reader(&data);
        frame(&mut read, &header);
        // Each of these starts with a flag, and only a set one has a number after it.
        let none = |(name, count): (&str, usize)| {
            let values = &read.values[name];
            values.len() == count && values.iter().all(|&value| value == 0)
        };
        let features = [
            ("segment_quantizer", 8),
            ("segment_filter", 32),
            ("segment_reference", 8),
            ("segment_skip", 8),
            ("segment_motion", 8),
        ];
        Some(read.values["segmentation"] == [1] && features.into_iter().all(none))
    };
    matches!(catch_unwind(read), Ok(Some(true)))
}

fn reader(data: &[u8]) -> Fields<'_> {
    Fields {
        source: Source::Read(data),
        values: HashMap::new(),
        bits: Vec::new(),
    }
}

/// The fields a change starts from. Those of the size are in it twice.
const CHANGED: &[&str] = &[
    "width",
    "width",
    "height",
    "height",
    "profile",
    "large_superblocks",
    "enable_filter_intra",
    "enable_edge_filter",
    "enable_super_resolution",
    "enable_cdef",
    "enable_restoration",
    "high_depth",
    "twelve_bits",
    "monochrome",
    "matrix",
    "full_range",
    "subsampling_x",
    "subsampling_y",
    "separate_chroma",
    "enable_grain",
    "disable_adaption",
    "screen_content",
    "super_resolution",
    "denominator",
    "other_render_size",
    "block_copy",
    "uniform_tiles",
    "more_columns",
    "more_rows",
    "tile_width",
    "tile_height",
    "probabilities_of",
    "tile_size_bytes",
    "quantizer",
    "quantizer_delta",
    "chroma_apart",
    "matrices",
    "matrix_level",
    "segmentation",
    "segment_quantizer",
    "segment_filter",
    "segment_skip",
    "delta_q",
    "delta_q_scale",
    "delta_lf",
    "delta_lf_multi",
    "deblock",
    "sharpness",
    "mode_deltas",
    "mode_delta_update",
    "cdef_damping",
    "cdef_bits",
    "cdef_strength",
    "restoration",
    "restoration_unit",
    "transform_sizes",
    "fewer_transforms",
    "grain",
    "grain_points",
    "grain_point",
    "grain_from_luma",
    "grain_lag",
    "grain_coefficient",
    "grain_shift",
    "grain_multiplier",
    "grain_overlap",
    "grain_clip",
];

/// Changes a few fields of the headers, and splits the data into the tiles the
/// header then asks for. Returns what changed, or `None` when the headers are
/// not those this module reads.
pub fn change(obus: &mut [Obu], random: &mut Random) -> Option<String> {
    let at = obus.iter().position(|obu| obu.kind == SEQUENCE)?;
    let mut values = HashMap::new();
    let mut read = reader(&obus[at].payload);
    let old = sequence(&mut read)?;
    values.extend(read.values);

    let mut changed: Vec<_> = (0..1 + random.below(4))
        .map(|_| (*random.pick(CHANGED), *random.pick(&[2, 8, 16])))
        .collect();
    // A tool can only be turned on where the sequence allows it.
    for (tool, allowed) in [
        ("super_resolution", "enable_super_resolution"),
        ("restoration", "enable_restoration"),
        ("cdef_strength", "enable_cdef"),
        ("grain", "enable_grain"),
        ("block_copy", "screen_content"),
    ] {
        if changed.iter().any(|&(name, _)| name == tool) {
            changed.push((allowed, 12));
        }
    }
    let says = format!("fields {changed:?}");
    let mut write = Fields {
        source: Source::Change {
            random,
            changed: changed.clone(),
        },
        values,
        bits: Vec::new(),
    };
    let new = sequence(&mut write);
    obus[at].payload = bytes(write.bits, true);
    // Without a reduced header there is nothing more to do here.
    let Some(new) = new else {
        return Some(says);
    };

    for obu in obus {
        if obu.kind != FRAME_HEADER && obu.kind != FRAME {
            continue;
        }
        let mut read = reader(&obu.payload);
        let old_tiles = frame(&mut read, &old);
        let data = &obu.payload[read.bits.len().div_ceil(8)..];
        let values = read.values;
        let mut write = Fields {
            source: Source::Change {
                random,
                changed: changed.clone(),
            },
            values,
            bits: Vec::new(),
        };
        let tiles = frame(&mut write, &new);
        let mut payload = bytes(write.bits, obu.kind == FRAME_HEADER);
        if obu.kind == FRAME {
            payload.extend(tile_group(tiles, &tiles_in(old_tiles, data), random));
        }
        obu.payload = payload;
    }
    Some(says)
}

/// A still of one frame, with the full headers in place of the reduced ones: a
/// sequence header for each size in `sequences`, and a frame that gives its
/// size itself when there is an `own`.
///
/// The frame keeps its tiles when it has the size it had. Else it asks for as
/// few as it can, and its data ends with the header.
pub fn in_full(av1: &[u8], sequences: &[(u32, u32)], own: Option<(u32, u32)>) -> Vec<u8> {
    let put = |bits: &mut Vec<bool>, value: u32, count: u32| {
        bits.extend((0..count).rev().map(|bit| value >> bit & 1 != 0));
    };
    let put_size = |bits: &mut Vec<bool>, (width, height): (u32, u32)| {
        put(bits, width - 1, 16);
        put(bits, height - 1, 16);
    };
    let mut old = Sequence::default();
    let mut obus = Vec::new();
    for obu in split(av1) {
        let mut read = reader(&obu.payload);
        if obu.kind == SEQUENCE {
            old = sequence(&mut read).expect("a reduced header");
            let size_bits = read.values["width_bits"][0] + read.values["height_bits"][0] + 2;
            let (head, tools) = read.bits.split_at(18 + size_bits as usize);
            for &size in sequences {
                let mut bits = head[..3].to_vec();
                // A still, whose header is not the reduced one, without times,
                // and with one operating point that names no layers.
                put(&mut bits, 1 << 20, 21);
                bits.extend(&head[5..10]);
                if read.values["level"][0] > 7 {
                    bits.push(false);
                }
                put(&mut bits, 15 << 4 | 15, 8);
                put_size(&mut bits, size);
                bits.push(false);
                bits.extend(&tools[..3]);
                // No tools of other frames, and the frame chooses the two that
                // are for screen content.
                put(&mut bits, 0b11, 7);
                bits.extend(&tools[3..]);
                obus.push(Obu {
                    kind: SEQUENCE,
                    payload: bytes(bits, true),
                });
            }
            continue;
        }
        if obu.kind != FRAME {
            assert_ne!(obu.kind, FRAME_HEADER, "a frame in one OBU");
            obus.push(obu);
            continue;
        }
        frame(&mut read, &old);
        assert!(!old.super_resolution && read.values["other_render_size"] == [0]);
        let data = &obu.payload[read.bits.len().div_ceil(8)..];
        let mut values = read.values;
        let (width, height) = own.or(sequences.last().copied()).expect("a size");
        let is_same = (width, height) == (old.width, old.height);
        if !is_same {
            values.insert("uniform_tiles", VecDeque::from([1]));
            for name in [
                "more_columns",
                "more_rows",
                "probabilities_of",
                "tile_size_bytes",
            ] {
                values.insert(name, VecDeque::from([0]));
            }
        }
        let mut write = Fields {
            source: Source::Change {
                random: &mut Random(0),
                changed: Vec::new(),
            },
            values,
            bits: Vec::new(),
        };
        let new = Sequence {
            width,
            height,
            ..old
        };
        frame(&mut write, &new);
        let screen_content = usize::from(write.bits[1]);
        let (head, rest) = write.bits.split_at(2 + screen_content);
        let (tools, rest) = rest.split_at(1 + screen_content);
        // A key frame that is shown.
        let mut bits = vec![false, false, false, true];
        bits.extend(head);
        bits.push(own.is_some());
        if let Some(size) = own {
            put_size(&mut bits, size);
        }
        bits.extend(tools);
        if !head[0] {
            // No later frame starts from its probabilities.
            bits.push(true);
        }
        bits.extend(rest);
        let mut payload = bytes(bits, false);
        if is_same {
            payload.extend(data);
        }
        obus.push(Obu {
            kind: FRAME,
            payload,
        });
    }
    join(&obus)
}

fn bytes(mut bits: Vec<bool>, trailing_bit: bool) -> Vec<u8> {
    if trailing_bit {
        bits.push(true);
    }
    bits.chunks(8)
        .map(|bits| {
            (0..8).fold(0, |byte, at| {
                byte << 1 | u8::from(bits.get(at) == Some(&true))
            })
        })
        .collect()
}

/// The tiles in the data of a frame that has all of them.
fn tiles_in(tiles: Tiles, mut data: &[u8]) -> Vec<&[u8]> {
    if tiles.count == 1 || data[0] & 0x80 != 0 {
        return vec![data];
    }
    data = &data[1..];
    let mut found = Vec::new();
    for _ in 1..tiles.count {
        let (size, rest) = data.split_at(tiles.size_bytes);
        let size = size
            .iter()
            .rev()
            .fold(0, |size, &byte| size << 8 | usize::from(byte));
        let (tile, rest) = rest.split_at(size + 1);
        found.push(tile);
        data = rest;
    }
    found.push(data);
    found
}

/// A tile group for `tiles` made of the data of others. Now and then a size
/// is wrong, or the group says it has other tiles.
fn tile_group(tiles: Tiles, from: &[&[u8]], random: &mut Random) -> Vec<u8> {
    if tiles.count == 1 {
        return from[0].to_vec();
    }
    let mut out = if random.below(12) == 0 {
        let mut bits = vec![true];
        bits.extend((0..2 * tiles.number_bits).map(|_| random.below(2) != 0));
        bytes(bits, false)
    } else {
        vec![0]
    };
    let lies = random.below(4) == 0;
    for index in 0..tiles.count {
        let tile = from[index % from.len()];
        // Short enough that a picture of many tiles stays small.
        let tile = &tile[..tile.len().min(1 + 20_000 / tiles.count)];
        if index + 1 < tiles.count {
            let mut size = tile.len() as u32 - 1;
            if lies && random.below(4) == 0 {
                size = random.field(Some(size), 8 * tiles.size_bytes as u32);
            }
            out.extend(&size.to_le_bytes()[..tiles.size_bytes]);
        }
        out.extend(tile);
    }
    out
}

/// Reading a header and writing it with no change gives the same bytes, so
/// the fields are the ones it has.
#[test]
fn headers_come_back_as_they_were() {
    let mut read_all = 0;
    for (name, stream) in crate::streams() {
        let obus = split(&stream);
        assert!(join(&obus) == stream, "{name}");
        let Some(at) = obus.iter().position(|obu| obu.kind == SEQUENCE) else {
            panic!("{name}: no sequence header");
        };
        let mut read = reader(&obus[at].payload);
        let Some(header) = sequence(&mut read) else {
            assert!(name.starts_with("full-header"), "{name}");
            continue;
        };
        assert!(bytes(read.bits, true) == obus[at].payload, "{name}");
        for obu in &obus {
            if obu.kind == FRAME_HEADER {
                let mut read = reader(&obu.payload);
                frame(&mut read, &header);
                assert!(bytes(read.bits, true) == obu.payload, "{name}");
            } else if obu.kind == FRAME {
                let mut read = reader(&obu.payload);
                let tiles = frame(&mut read, &header);
                let bits = read.bits.len();
                // What is left of the last byte is zero.
                let padding = obu.payload[bits / 8] << (bits % 8);
                assert!(bits.is_multiple_of(8) || padding == 0, "{name}");
                let data = &obu.payload[bits.div_ceil(8)..];
                assert_eq!(tiles_in(tiles, data).len(), tiles.count, "{name}");
            }
        }
        read_all += 1;
    }
    assert!(read_all > 300, "{read_all}");
}
