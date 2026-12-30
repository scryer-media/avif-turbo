use crate::av1::enc::prelude::*;

use super::{
    clean::{Background, Cleaner, Pixels, Samples, reference::reference_clean},
    tuning::{quality_to_quantizer, speed_settings},
    *,
};
use crate::{
    AlphaOutput,
    container::{ALPHA_ID, COLOR_ID, EXIF_ID},
};

/// An encode of borrowed pixels, with every option spelled out, on as many
/// threads as the pool has that this runs on.
fn encode(
    rgba: &[u8],
    width: u32,
    height: u32,
    speed: u8,
    quality: u8,
    exif: Option<&[u8]>,
) -> Result<Vec<u8>, EncodeError> {
    let mut options = EncodeOptions::new(speed, quality).with_threads(pool_size());
    options.exif = exif;
    encode_rgba8(rgba, width, height, &options)
}

/// The threads of the pool this runs on, and 1 outside of one.
fn pool_size() -> u16 {
    match rayon::current_thread_index() {
        Some(_) => rayon::current_num_threads() as u16,
        None => 1,
    }
}

/// A deterministic opaque test card: gradients plus seeded noise, so every
/// size exercises real prediction and quantization work.
fn test_card(width: u32, height: u32, seed: u32) -> Vec<u8> {
    let mut state = seed | 1;
    let mut noise = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state & 0x1f) as u8
    };
    let mut out = Vec::with_capacity(width as usize * height as usize * 4);
    for y in 0..height {
        for x in 0..width {
            let r = (x * 255 / width.max(1)) as u8;
            let g = (y * 255 / height.max(1)) as u8;
            let b = ((x ^ y) & 0xff) as u8;
            out.extend_from_slice(&[
                r.saturating_add(noise()),
                g.saturating_sub(noise()),
                b.wrapping_add(noise()),
                255,
            ]);
        }
    }
    out
}

/// A pool of `threads` workers for an encode to run on.
#[cfg(not(target_family = "wasm"))]
pub(super) fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("test pool")
}

/// The calling thread, where there are no others.
#[cfg(target_family = "wasm")]
pub(super) fn pool(_: usize) -> Caller {
    Caller
}

#[cfg(target_family = "wasm")]
pub(super) struct Caller;

#[cfg(target_family = "wasm")]
impl Caller {
    pub fn install<R>(&self, work: impl FnOnce() -> R) -> R {
        work()
    }

    pub fn current_num_threads(&self) -> usize {
        1
    }
}

/// A decoded file: its size, whether it has an alpha plane, and its pixels
/// as straight RGBA8.
struct Decoded {
    width: u32,
    height: u32,
    has_alpha: bool,
    rgba: Vec<u8>,
}

fn decode(file: &[u8]) -> Decoded {
    let picture = crate::decode(file, u64::MAX).expect("the file decodes");
    let mut rgba = vec![0; picture.rgba_len()];
    picture
        .write_rgba8(&mut rgba, AlphaOutput::Straight)
        .expect("the picture converts");
    Decoded {
        width: picture.width(),
        height: picture.height(),
        has_alpha: picture.has_alpha(),
        rgba,
    }
}

/// Peak signal-to-noise ratio of the colour of the pixels `keep` selects,
/// in dB; infinite when they match exactly or none are selected.
fn colour_psnr(source: &[u8], decoded: &[u8], keep: impl Fn(&[u8; 4]) -> bool) -> f64 {
    let (mut squares, mut samples) = (0f64, 0usize);
    for (a, b) in source
        .as_chunks::<4>()
        .0
        .iter()
        .zip(decoded.as_chunks::<4>().0)
    {
        if keep(a) {
            for c in 0..3 {
                squares += (f64::from(a[c]) - f64::from(b[c])).powi(2);
            }
            samples += 3;
        }
    }
    if squares == 0.0 {
        return f64::INFINITY;
    }
    10.0 * (255f64.powi(2) * samples as f64 / squares).log10()
}

/// The largest and the mean difference between the source's and the
/// decoded alpha.
fn alpha_error(source: &[u8], decoded: &[u8]) -> (u8, f64) {
    let errors: Vec<u8> = source
        .as_chunks::<4>()
        .0
        .iter()
        .zip(decoded.as_chunks::<4>().0)
        .map(|(a, b)| a[3].abs_diff(b[3]))
        .collect();
    let total: u64 = errors.iter().map(|&e| u64::from(e)).sum();
    (
        errors.iter().copied().max().unwrap_or(0),
        total as f64 / errors.len().max(1) as f64,
    )
}

/// Strokes with soft edges over a transparent field, as a logo has.
fn strokes(width: u32, height: u32) -> Vec<u8> {
    let mut rgba = test_card(width, height, 7);
    for (at, pixel) in (0..).zip(rgba.as_chunks_mut::<4>().0) {
        let (x, y) = (at % width, at / width);
        let upright = ((x % 40) as f32 - 20. + (y as f32 / 9.).sin() * 6.).abs();
        let level = ((y % 56) as f32 - 28.).abs();
        pixel[3] = ((5. - upright.min(level)) * 110.).clamp(0., 255.) as u8;
    }
    rgba
}

#[test]
fn a_mask_is_never_far_off_at_any_speed() {
    let (w, h) = (500, 300);
    let rgba = strokes(w, h);
    for speed in 3..=10 {
        let file = pool(1).install(|| encode(&rgba, w, h, speed, 85, None).unwrap());
        let (most, _) = alpha_error(&rgba, &decode(&file).rgba);
        assert!(most <= 24, "alpha off by up to {most} at speed {speed}");
    }
}

/// Reads bits most significant first, as AV1 headers are written.
struct Bits<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, at: 0 }
    }

    fn bit(&mut self) -> bool {
        let byte = self.data[self.at / 8];
        self.at += 1;
        (byte >> (7 - (self.at - 1) % 8)) & 1 == 1
    }

    fn read(&mut self, bits: u32) -> u32 {
        (0..bits).fold(0, |value, _| (value << 1) | u32::from(self.bit()))
    }

    /// The spec's `ns(n)`: a value below `n` in the fewest bits.
    fn ns(&mut self, n: u32) -> u32 {
        let w = n.ilog2() + 1;
        let m = (1 << w) - n;
        let v = self.read(w - 1);
        if v < m {
            v
        } else {
            (v << 1) - m + self.read(1)
        }
    }
}

const OBU_SEQUENCE_HEADER: u8 = 1;
const OBU_FRAME_HEADER: u8 = 3;
const OBU_FRAME: u8 = 6;

/// The OBUs of an AV1 item, as (type, payload).
fn obus(mut data: &[u8]) -> Vec<(u8, &[u8])> {
    let mut found = Vec::new();
    while !data.is_empty() {
        let header = data[0];
        assert_eq!(header & 0x81, 0, "forbidden and reserved bits are zero");
        assert_ne!(header & 2, 0, "every OBU carries its size");
        let mut at = 1 + usize::from(header & 4 != 0);
        let mut size = 0usize;
        for shift in (0..8).map(|byte| byte * 7) {
            let byte = data[at];
            at += 1;
            size |= usize::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                break;
            }
        }
        found.push(((header >> 3) & 0xf, &data[at..at + size]));
        data = &data[at + size..];
    }
    found
}

/// The colour config of a sequence header.
#[derive(Debug, PartialEq, Eq)]
enum Colour {
    Monochrome {
        full_range: bool,
    },
    Described {
        primaries: u32,
        transfer: u32,
        matrix: u32,
        full_range: bool,
    },
}

/// The sequence header fields the encoder sets.
#[derive(Debug)]
struct Sequence {
    profile: u32,
    still_picture: bool,
    width: u32,
    height: u32,
    superblock_128: bool,
    superres: bool,
    cdef: bool,
    restoration: bool,
    high_bit_depth: bool,
    colour: Colour,
}

/// An AV1 item's sequence header, which must be the reduced still-picture
/// form.
fn sequence(av1: &[u8]) -> Sequence {
    let (_, payload) = obus(av1)
        .into_iter()
        .find(|(kind, _)| *kind == OBU_SEQUENCE_HEADER)
        .expect("a sequence header");
    let mut bits = Bits::new(payload);
    let profile = bits.read(3);
    let still_picture = bits.bit();
    assert!(bits.bit(), "reduced still-picture header");
    let _level = bits.read(5);
    let width_bits = bits.read(4) + 1;
    let height_bits = bits.read(4) + 1;
    let width = bits.read(width_bits) + 1;
    let height = bits.read(height_bits) + 1;
    let superblock_128 = bits.bit();
    let _filter_intra = bits.bit();
    let _intra_edge = bits.bit();
    let superres = bits.bit();
    let cdef = bits.bit();
    let restoration = bits.bit();
    let high_bit_depth = bits.bit();
    let monochrome = profile != 1 && bits.bit();
    let (primaries, transfer, matrix) = if bits.bit() {
        (bits.read(8), bits.read(8), bits.read(8))
    } else {
        (2, 2, 2)
    };
    let colour = if monochrome {
        Colour::Monochrome {
            full_range: bits.bit(),
        }
    } else {
        let full_range = (primaries, transfer, matrix) == (1, 13, 0) || bits.bit();
        Colour::Described {
            primaries,
            transfer,
            matrix,
            full_range,
        }
    };
    Sequence {
        profile,
        still_picture,
        width,
        height,
        superblock_128,
        superres,
        cdef,
        restoration,
        high_bit_depth,
        colour,
    }
}

/// What the frame header of a reduced still picture records: its tile
/// columns and rows, and its base quantizer index.
#[derive(Debug, PartialEq, Eq)]
struct FrameHeader {
    tile_cols: u32,
    tile_rows: u32,
    base_q_idx: u32,
}

/// Reads the uncompressed header of an AV1 item's one key frame, up to the
/// base quantizer index, following the spec's syntax for a reduced
/// still-picture header.
fn frame_header(av1: &[u8]) -> FrameHeader {
    let seq = sequence(av1);
    assert!(!seq.superres, "no superres");
    let (_, payload) = obus(av1)
        .into_iter()
        .find(|(kind, _)| matches!(*kind, OBU_FRAME | OBU_FRAME_HEADER))
        .expect("a frame");
    let mut bits = Bits::new(payload);
    let _disable_cdf_update = bits.bit();
    // The reduced header selects screen content tools per frame.
    let screen_content = bits.bit();
    if screen_content {
        let _force_integer_mv = bits.bit();
    }
    // frame_size() reads nothing without an override or superres.
    if bits.bit() {
        let _render_size = bits.read(32);
    }
    if screen_content {
        let _allow_intrabc = bits.bit();
    }
    // tile_info()
    let mi = |side: u32| 2 * ((side + 7) >> 3);
    let sb_shift = if seq.superblock_128 { 5 } else { 4 };
    let sb_size = sb_shift + 2;
    let sb_cols = (mi(seq.width) + (1 << sb_shift) - 1) >> sb_shift;
    let sb_rows = (mi(seq.height) + (1 << sb_shift) - 1) >> sb_shift;
    let max_tile_width_sb = 4096 >> sb_size;
    let max_tile_area_sb = (4096 * 2304) >> (2 * sb_size);
    let tile_log2 = |block: u32, target: u32| (0u32..).find(|&k| (block << k) >= target).unwrap();
    let min_log2_cols = tile_log2(max_tile_width_sb, sb_cols);
    let max_log2_cols = tile_log2(1, sb_cols.min(64));
    let max_log2_rows = tile_log2(1, sb_rows.min(64));
    let min_log2_tiles = min_log2_cols.max(tile_log2(max_tile_area_sb, sb_rows * sb_cols));
    let (tile_cols, tile_rows, tiles_log2) = if bits.bit() {
        let mut cols_log2 = min_log2_cols;
        while cols_log2 < max_log2_cols && bits.bit() {
            cols_log2 += 1;
        }
        let width_sb = (sb_cols + (1 << cols_log2) - 1) >> cols_log2;
        let mut rows_log2 = min_log2_tiles.saturating_sub(cols_log2);
        while rows_log2 < max_log2_rows && bits.bit() {
            rows_log2 += 1;
        }
        let height_sb = (sb_rows + (1 << rows_log2) - 1) >> rows_log2;
        (
            sb_cols.div_ceil(width_sb),
            sb_rows.div_ceil(height_sb),
            cols_log2 + rows_log2,
        )
    } else {
        let (mut cols, mut start, mut widest) = (0, 0, 0);
        while start < sb_cols {
            let size = bits.ns((sb_cols - start).min(max_tile_width_sb)) + 1;
            widest = widest.max(size);
            start += size;
            cols += 1;
        }
        let area = if min_log2_tiles > 0 {
            (sb_rows * sb_cols) >> (min_log2_tiles + 1)
        } else {
            sb_rows * sb_cols
        };
        let max_height_sb = (area / widest).max(1);
        let (mut rows, mut start) = (0, 0);
        while start < sb_rows {
            start += bits.ns((sb_rows - start).min(max_height_sb)) + 1;
            rows += 1;
        }
        let log2 = |n: u32| tile_log2(1, n);
        (cols, rows, log2(cols) + log2(rows))
    };
    if tiles_log2 > 0 {
        let _context_update_tile_id = bits.read(tiles_log2);
        let _tile_size_bytes_minus_1 = bits.read(2);
    }
    FrameHeader {
        tile_cols,
        tile_rows,
        base_q_idx: bits.read(8),
    }
}

/// One ISOBMFF box: its type and its body (after the 8-byte header).
fn boxes(mut data: &[u8]) -> Vec<([u8; 4], &[u8])> {
    let mut found = Vec::new();
    while !data.is_empty() {
        assert!(data.len() >= 8, "truncated box header");
        let len = u32::from_be_bytes(data[..4].try_into().unwrap()) as usize;
        assert!(
            len >= 8 && len <= data.len(),
            "box length {len} out of range"
        );
        found.push((data[4..8].try_into().unwrap(), &data[8..len]));
        data = &data[len..];
    }
    found
}

fn child<'a>(boxes: &[([u8; 4], &'a [u8])], kind: &[u8; 4]) -> &'a [u8] {
    let matches: Vec<_> = boxes.iter().filter(|(k, _)| k == kind).collect();
    assert_eq!(
        matches.len(),
        1,
        "expected one {}",
        // Lossy on purpose: a box type is four bytes shown in a failure
        // message, not decoded.
        String::from_utf8_lossy(kind)
    );
    matches[0].1
}

fn be16(b: &[u8], at: usize) -> u16 {
    u16::from_be_bytes([b[at], b[at + 1]])
}

fn be32(b: &[u8], at: usize) -> u32 {
    u32::from_be_bytes(b[at..at + 4].try_into().unwrap())
}

/// Every iloc item, as (id, [(absolute offset, length)]).
fn iloc_items(iloc: &[u8]) -> Vec<(u16, Vec<(usize, usize)>)> {
    assert_eq!(&iloc[..4], &[0; 4], "iloc version 0, no flags");
    assert_eq!(
        &iloc[4..6],
        &[0x44, 0],
        "4-byte offsets and lengths, no base offset"
    );
    let count = be16(iloc, 6);
    let mut at = 8;
    (0..count)
        .map(|_| {
            let id = be16(iloc, at);
            assert_eq!(be16(iloc, at + 2), 0, "data_reference_index");
            let extents = be16(iloc, at + 4);
            at += 6;
            let extents = (0..extents)
                .map(|_| {
                    let extent = (be32(iloc, at) as usize, be32(iloc, at + 4) as usize);
                    at += 8;
                    extent
                })
                .collect();
            (id, extents)
        })
        .collect()
}

fn item_bytes(file: &[u8], id: u16) -> Vec<u8> {
    let top = boxes(file);
    let meta = boxes(&child(&top, b"meta")[4..]);
    let items = iloc_items(child(&meta, b"iloc"));
    let (_, extents) = items
        .iter()
        .find(|(item, _)| *item == id)
        .expect("item in iloc");
    extents
        .iter()
        .flat_map(|&(offset, len)| file[offset..offset + len].to_vec())
        .collect()
}

/// A little-endian TIFF block whose only tag is the image description.
fn description_tiff(text: &[u8]) -> Vec<u8> {
    let mut text = text.to_vec();
    text.push(0);
    let mut tiff = b"II*\0".to_vec();
    tiff.extend_from_slice(&8u32.to_le_bytes());
    tiff.extend_from_slice(&1u16.to_le_bytes());
    tiff.extend_from_slice(&0x010Eu16.to_le_bytes());
    tiff.extend_from_slice(&2u16.to_le_bytes());
    tiff.extend_from_slice(&(text.len() as u32).to_le_bytes());
    tiff.extend_from_slice(&26u32.to_le_bytes());
    tiff.extend_from_slice(&0u32.to_le_bytes());
    tiff.extend_from_slice(&text);
    tiff
}

/// The least colour PSNR, in dB, a test card decodes back to at each
/// quality used below. The cards carry 5 bits of noise per channel, so
/// these sit well under what a photograph reaches. A card of a few pixels
/// whose alpha leaves only one or two opaque reaches less at quality 60.
/// Quality 85 is used at speed 4 and quality 60 at speed 10. Their
/// quantization matrices spend less on such noise: at speed 10 and quality
/// 60 a card takes half the bytes it takes without them. At equal size it
/// scores better with them by SSIMULACRA 2 and Butteraugli. At speed 4 the
/// quantizers of chroma and of flat superblocks are for how a card looks too,
/// and a small card with soft alpha comes to 29.9 dB at quality 85.
fn least_psnr(quality: u8, few_opaque_pixels: bool) -> f64 {
    match (quality, few_opaque_pixels) {
        (85, _) => 29.5,
        (75, _) => 28.0,
        (60, false) => 26.0,
        (60, true) => 23.0,
        _ => unreachable!("no bound for quality {quality}"),
    }
}

#[test]
fn opaque_images_decode_back_to_the_source() {
    let settings = [(4, 85), (7, 75), (10, 60)];
    let sizes = [(1, 1), (37, 53), (200, 300), (520, 520)];
    for (speed, quality) in settings {
        for (seed, (w, h)) in sizes.into_iter().enumerate() {
            let rgba = test_card(w, h, seed as u32 + 7);
            // One worker runs every tile in turn; four run several at once.
            let one = pool(1).install(|| encode(&rgba, w, h, speed, quality, None).unwrap());
            let four = pool(4).install(|| encode(&rgba, w, h, speed, quality, None).unwrap());
            let case = format!("{w}x{h} s{speed} q{quality}");
            assert!(one == four, "the pool size changed the bytes, {case}");
            let decoded = decode(&one);
            assert_eq!((decoded.width, decoded.height), (w, h), "{case}");
            assert!(!decoded.has_alpha, "an opaque image has no alpha, {case}");
            assert!(
                decoded
                    .rgba
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|px| px[3] == 255)
            );
            let psnr = colour_psnr(&rgba, &decoded.rgba, |_| true);
            assert!(
                psnr >= least_psnr(quality, false),
                "PSNR {psnr:.2} dB, {case}"
            );
        }
    }
}

/// The encoder's colour item is an 8-bit, 4:4:4 still with BT.709
/// primaries, the sRGB transfer, the BT.601 matrix and full range, at the
/// picture's size; the alpha item is an 8-bit, full-range monochrome still.
#[test]
fn sequence_headers_describe_the_picture() {
    let (w, h) = (123, 77);
    let rgba = translucent_card(w, h, 4, Alpha::SoftDisc);
    let file = pool(1).install(|| encode(&rgba, w, h, 10, 60, None).unwrap());
    let colour = sequence(&item_bytes(&file, COLOR_ID));
    assert_eq!(colour.profile, 1, "profile 1 carries 4:4:4");
    assert!(colour.still_picture);
    assert_eq!((colour.width, colour.height), (w, h));
    assert!(!colour.high_bit_depth);
    assert_eq!(
        colour.colour,
        Colour::Described {
            primaries: 1,
            transfer: 13,
            matrix: 6,
            full_range: true,
        }
    );
    let alpha = sequence(&item_bytes(&file, ALPHA_ID));
    assert_eq!(alpha.profile, 0);
    assert!(alpha.still_picture);
    assert_eq!((alpha.width, alpha.height), (w, h));
    assert!(!alpha.high_bit_depth);
    assert_eq!(alpha.colour, Colour::Monochrome { full_range: true });
}

/// Each speed's filter choices show in the sequence header: above quality
/// 55, CDEF runs at every speed, and at 55 or below it does not, nor with a
/// side under 32 pixels. Loop restoration runs at speed 1 only.
#[test]
fn speed_and_quality_choose_the_loop_filters() {
    let (w, h) = (64, 48);
    let rgba = test_card(w, h, 2);
    let cases = [
        // (speed, quality, CDEF, restoration)
        (1, 85, true, true),
        (2, 85, true, false),
        (4, 85, true, false),
        (9, 85, true, false),
        (10, 85, true, false),
        (4, 40, false, false),
        (10, 40, false, false),
    ];
    for (speed, quality, cdef, restoration) in cases {
        let file = pool(1).install(|| encode(&rgba, w, h, speed, quality, None).unwrap());
        let seq = sequence(&item_bytes(&file, COLOR_ID));
        assert_eq!(
            (seq.cdef, seq.restoration),
            (cdef, restoration),
            "speed {speed} quality {quality}"
        );
    }
    let small = test_card(31, 48, 2);
    for speed in [1, 3] {
        let file = pool(1).install(|| encode(&small, 31, 48, speed, 85, None).unwrap());
        let seq = sequence(&item_bytes(&file, COLOR_ID));
        assert_eq!((seq.cdef, seq.restoration), (false, false));
    }
}

/// A higher quality gives a lower base quantizer, a larger file and a
/// closer picture.
#[test]
fn quality_lowers_the_quantizer() {
    let (w, h) = (96, 64);
    let rgba = test_card(w, h, 6);
    let encoded: Vec<_> = [20, 40, 60, 80, 95]
        .into_iter()
        .map(|quality| {
            let file = pool(1).install(|| encode(&rgba, w, h, 8, quality, None).unwrap());
            let header = frame_header(&item_bytes(&file, COLOR_ID));
            let psnr = colour_psnr(&rgba, &decode(&file).rgba, |_| true);
            (quality, header.base_q_idx, file.len(), psnr)
        })
        .collect();
    for pair in encoded.windows(2) {
        let ((low, low_q, low_len, low_psnr), (high, high_q, high_len, high_psnr)) =
            (pair[0], pair[1]);
        assert!(
            high_q < low_q,
            "quality {high} quantizer {high_q} vs {low} {low_q}"
        );
        assert!(
            high_len > low_len,
            "quality {high} is {high_len} bytes vs {low} {low_len}"
        );
        assert!(
            high_psnr > low_psnr,
            "quality {high} {high_psnr:.2} dB vs {low} {low_psnr:.2}"
        );
    }
}

/// The quantizer each quality maps to: each end of the scale, some between,
/// and both sides of the mapping's breakpoints at 82 and 25.
#[test]
fn quality_maps_to_these_quantizers() {
    let cases: [(u8, u8); 9] = [
        (100, 0),
        (85, 99),
        (82, 119),
        (81, 120),
        (80, 121),
        (55, 153),
        (26, 190),
        (25, 191),
        (1, 252),
    ];
    for (quality, quantizer) in cases {
        assert_eq!(
            quality_to_quantizer(f32::from(quality)),
            quantizer,
            "quality {quality}"
        );
    }
}

/// The base quantizer index some encodes write for this card. It is lower
/// than the configured quantizer because rav1e lowers a key frame's quantizer and, under psychovisual
/// tuning, scales it by the picture's activity, and because the speeds that
/// weight the quantizer make it finer.
#[test]
fn encodes_write_these_base_quantizers() {
    let (w, h) = (96, 64);
    let rgba = test_card(w, h, 12);
    let cases: [(u8, u8, u8, u32); 3] = [(4, 85, 99, 61), (6, 85, 99, 61), (7, 80, 121, 91)];
    for (speed, quality, quantizer, base_q_idx) in cases {
        assert_eq!(quality_to_quantizer(f32::from(quality)), quantizer);
        let file = pool(1).install(|| encode(&rgba, w, h, speed, quality, None).unwrap());
        assert_eq!(
            frame_header(&item_bytes(&file, COLOR_ID)).base_q_idx,
            base_q_idx,
            "speed {speed} quality {quality}"
        );
    }
}

/// The fields of a [`SpeedSettings`] that shape a still, by name, as their
/// debug text.
fn settings_fields(s: &SpeedSettings) -> Vec<(&'static str, String)> {
    vec![
        ("fast_deblock", format!("{:?}", s.fast_deblock)),
        ("cdef", format!("{:?}", s.cdef)),
        ("segmentation", format!("{:?}", s.segmentation)),
        (
            "non_square_partition_max_threshold",
            format!("{:?}", s.partition.non_square_partition_max_threshold),
        ),
        (
            "partition_range",
            format!("{:?}", s.partition.partition_range),
        ),
        (
            "reduced_tx_set",
            format!("{:?}", s.transform.reduced_tx_set),
        ),
        (
            "tx_domain_distortion",
            format!("{:?}", s.transform.tx_domain_distortion),
        ),
        (
            "tx_domain_rate",
            format!("{:?}", s.transform.tx_domain_rate),
        ),
        (
            "rdo_tx_decision",
            format!("{:?}", s.transform.rdo_tx_decision),
        ),
        (
            "prune_tx_search",
            format!("{:?}", s.transform.prune_tx_search),
        ),
        (
            "coeff_rate_tables",
            format!("{:?}", s.transform.coeff_rate_tables),
        ),
        (
            "prediction_modes",
            format!("{:?}", s.prediction.prediction_modes),
        ),
        (
            "fine_directional_intra",
            format!("{:?}", s.prediction.fine_directional_intra),
        ),
        ("screening", format!("{:?}", s.screening.is_some())),
        ("direct", format!("{:?}", s.direct)),
    ]
}

/// Before the settings that depend on the picture.
#[test]
fn speed_1_starts_as_speed_2() {
    for quality in [40_u8, 70, 85] {
        let settings = |speed| {
            let (settings, min_tile) =
                speed_settings(speed, quality_to_quantizer(f32::from(quality)));
            (settings_fields(&settings), min_tile)
        };
        assert_eq!(settings(1), settings(2), "quality {quality}");
    }
}

/// The still-picture settings of four speeds, field by field, and the smallest tile side each allows. Any change to a
/// per-speed setting changes the output, so it must change this table too.
#[test]
fn speeds_use_these_settings() {
    let cases: [(u8, u8, usize, [&str; 15]); 4] = [
        (
            4,
            85,
            256,
            [
                "false",
                "true",
                "Simple",
                "BLOCK_8X8",
                "PartitionRange { min: BLOCK_8X8, max: BLOCK_32X32 }",
                "false",
                "true",
                "false",
                "false",
                "false",
                "true",
                "Simple",
                "true",
                "true",
                "None",
            ],
        ),
        (
            6,
            85,
            128,
            [
                "false",
                "true",
                "Simple",
                "BLOCK_8X8",
                "PartitionRange { min: BLOCK_8X8, max: BLOCK_32X32 }",
                "false",
                "true",
                "false",
                "false",
                "false",
                "true",
                "Simple",
                "true",
                "true",
                "None",
            ],
        ),
        (
            7,
            80,
            128,
            [
                "true",
                "true",
                "Simple",
                "BLOCK_8X8",
                "PartitionRange { min: BLOCK_8X8, max: BLOCK_32X32 }",
                "false",
                "true",
                "false",
                "false",
                "false",
                "true",
                "Simple",
                "false",
                "true",
                "None",
            ],
        ),
        (
            9,
            80,
            128,
            [
                "true",
                "true",
                "Simple",
                "BLOCK_8X8",
                "PartitionRange { min: BLOCK_8X8, max: BLOCK_16X16 }",
                "true",
                "true",
                "false",
                "false",
                "false",
                "false",
                "Simple",
                "false",
                "false",
                "Some(DirectSettings { flat: 800, close_layouts: 10, flatter_chroma: 2 })",
            ],
        ),
    ];
    for (speed, quality, min_tile, expected) in cases {
        let (settings, tile) = speed_settings(speed, quality_to_quantizer(f32::from(quality)));
        assert_eq!(tile, min_tile, "speed {speed} quality {quality}");
        let fields = settings_fields(&settings);
        assert_eq!(fields.len(), expected.len());
        for ((name, got), want) in fields.iter().zip(expected) {
            assert_eq!(got, want, "{name} at speed {speed} quality {quality}");
        }
    }
}

/// The frame header records the tile layout [`picture_tiles`] chose, for
/// the colour and the alpha item alike.
#[test]
fn frame_headers_record_the_picture_tiles() {
    let cases = [
        (250, 375, 10, 60, 1),
        (520, 780, 7, 75, 4),
        (1000, 1500, 10, 60, 16),
    ];
    for (w, h, speed, quality, tiles) in cases {
        assert_eq!(
            picture_tiles(w, h, speed, quality, ChromaSampling::Cs444),
            tiles
        );
        let rgba = translucent_card(w, h, 8, Alpha::Veil);
        let file = pool(4).install(|| encode(&rgba, w, h, speed, quality, None).unwrap());
        for id in [COLOR_ID, ALPHA_ID] {
            let header = frame_header(&item_bytes(&file, id));
            assert_eq!(
                header.tile_cols * header.tile_rows,
                tiles as u32,
                "{w}x{h} item {id}: {header:?}"
            );
        }
    }
}

/// Alpha shapes that reach each branch of the colour clean-up.
#[derive(Clone, Copy, Debug)]
enum Alpha {
    /// A soft disc on a fully transparent field: partly transparent pixels
    /// touch fully transparent ones, so the colour under them is cleaned.
    SoftDisc,
    /// Hard-edged holes only (0 or 255): nothing to clean, colour kept.
    HardHoles,
    /// Partly transparent everywhere, never 0: nothing to clean.
    Veil,
    /// Scattered single transparent pixels in a gradient.
    Speckle,
}

fn translucent_card(width: u32, height: u32, seed: u32, alpha: Alpha) -> Vec<u8> {
    let mut rgba = test_card(width, height, seed);
    let (cx, cy) = (width as f32 / 2., height as f32 / 2.);
    let radius = cx.min(cy).max(1.);
    for y in 0..height {
        for x in 0..width {
            let at = ((y * width + x) * 4 + 3) as usize;
            rgba[at] = match alpha {
                Alpha::SoftDisc => {
                    let d = ((x as f32 - cx).hypot(y as f32 - cy) / radius).min(1.);
                    ((1. - d) * 3. * 255.).min(255.) as u8
                }
                Alpha::HardHoles => {
                    if (x / 5 + y / 7) % 3 == 0 {
                        0
                    } else {
                        255
                    }
                }
                Alpha::Veil => (64 + (x * 3 + y * 5) % 190) as u8,
                Alpha::Speckle => {
                    if (x * 7 + y * 13 + seed).is_multiple_of(11) {
                        0
                    } else {
                        (x * 255 / width.max(1)) as u8 | 1
                    }
                }
            };
        }
    }
    rgba
}

/// The largest single and mean alpha error a translucent card decodes back
/// with at each quality used below. The sawtooth and speckled cards are
/// harder than any real picture's alpha; a card of a few pixels has a
/// larger mean at quality 60.
fn most_alpha_error(quality: u8, few_pixels: bool) -> (u8, f64) {
    match (quality, few_pixels) {
        (85, _) => (24, 3.5),
        (60, false) => (72, 8.0),
        (60, true) => (32, 18.0),
        _ => unreachable!("no bound for quality {quality}"),
    }
}

#[test]
fn translucent_images_keep_their_alpha() {
    let shapes = [
        Alpha::SoftDisc,
        Alpha::HardHoles,
        Alpha::Veil,
        Alpha::Speckle,
    ];
    let sizes = [(1, 1), (1, 9), (9, 1), (2, 2), (37, 53), (200, 300)];
    for (speed, quality) in [(4, 85), (10, 60)] {
        for (seed, (w, h)) in sizes.into_iter().enumerate() {
            for shape in shapes {
                let rgba = translucent_card(w, h, seed as u32 + 3, shape);
                let one = pool(1).install(|| encode(&rgba, w, h, speed, quality, None).unwrap());
                let four = pool(4).install(|| encode(&rgba, w, h, speed, quality, None).unwrap());
                let case = format!("{shape:?} {w}x{h} s{speed} q{quality}");
                assert!(one == four, "the pool size changed the bytes, {case}");
                let opaque = rgba.as_chunks::<4>().0.iter().all(|px| px[3] == 255);
                let decoded = decode(&one);
                assert_eq!((decoded.width, decoded.height), (w, h), "{case}");
                assert_eq!(decoded.has_alpha, !opaque, "{case}");
                let items = iloc_items(child(&boxes(&child(&boxes(&one), b"meta")[4..]), b"iloc"));
                let ids: Vec<_> = items.iter().map(|(id, _)| *id).collect();
                if opaque {
                    assert_eq!(ids, [COLOR_ID], "{case}");
                    continue;
                }
                assert_eq!(ids, [ALPHA_ID, COLOR_ID], "{case}");
                let (most, mean) = alpha_error(&rgba, &decoded.rgba);
                // The colour under a transparent pixel is cleaned on purpose,
                // so only opaque pixels are held to the source colour.
                let psnr = colour_psnr(&rgba, &decoded.rgba, |px| px[3] == 255);
                let few_pixels = w * h <= 4;
                let (most_bound, mean_bound) = most_alpha_error(quality, few_pixels);
                assert!(
                    most <= most_bound && mean <= mean_bound,
                    "alpha off by up to {most}, {mean:.3} on average, {case}"
                );
                assert!(
                    psnr >= least_psnr(quality, few_pixels),
                    "PSNR {psnr:.2} dB, {case}"
                );
            }
        }
    }
}

/// A file with Exif and alpha holds three items: Exif, alpha and colour in
/// `iloc` and `mdat`; colour, Exif and alpha in `iinf`; the Exif item
/// describes the colour item and the alpha item is its auxiliary.
#[test]
fn exif_and_alpha_items_sit_together() {
    let (w, h) = (64, 96);
    let rgba = translucent_card(w, h, 5, Alpha::SoftDisc);
    let tiff = description_tiff(b"synthetic");
    let file = pool(2).install(|| encode(&rgba, w, h, 4, 85, Some(&tiff)).unwrap());
    let top = boxes(&file);
    let meta = boxes(&child(&top, b"meta")[4..]);
    let ids: Vec<_> = iloc_items(child(&meta, b"iloc"))
        .iter()
        .map(|(id, _)| *id)
        .collect();
    assert_eq!(ids, [EXIF_ID, ALPHA_ID, COLOR_ID]);
    let iinf = child(&meta, b"iinf");
    let infes: Vec<_> = boxes(&iinf[6..])
        .iter()
        .map(|(_, b)| (be16(b, 4), b[8..12].to_vec()))
        .collect();
    assert_eq!(
        infes,
        [
            (COLOR_ID, b"av01".to_vec()),
            (EXIF_ID, b"Exif".to_vec()),
            (ALPHA_ID, b"av01".to_vec()),
        ]
    );
    let refs: Vec<_> = boxes(&child(&meta, b"iref")[4..])
        .iter()
        .map(|(kind, b)| (*kind, be16(b, 0), be16(b, 2), be16(b, 4)))
        .collect();
    assert_eq!(
        refs,
        [
            (*b"cdsc", EXIF_ID, 1, COLOR_ID),
            (*b"auxl", ALPHA_ID, 1, COLOR_ID),
        ]
    );
    assert_eq!(&item_bytes(&file, EXIF_ID)[4..], tiff);
    let decoded = decode(&file);
    assert!(decoded.has_alpha);
    assert_eq!((decoded.width, decoded.height), (w, h));
}

/// The colour clean-up, run on its own: the streamed rows equal the
/// whole-image passes, written out here as a plain reference.
#[test]
fn streamed_clean_up_matches_the_whole_image_passes() {
    for shape in [Alpha::SoftDisc, Alpha::Speckle] {
        for (w, h) in [(1, 1), (1, 5), (5, 1), (3, 3), (31, 17)] {
            let rgba = translucent_card(w, h, 9, shape);
            let (w, h) = (w as usize, h as usize);
            let expected = reference_clean(&rgba, w, h);
            let mut planes: [Vec<u8>; 4] =
                std::array::from_fn(|c| rgba.iter().skip(c).step_by(4).copied().collect());
            fn pixels(planes: &[Vec<u8>; 4], width: usize) -> Pixels<'_> {
                Pixels {
                    samples: Samples::Planes(planes.each_ref().map(|plane| (&plane[..], width))),
                    first: 0,
                }
            }
            let mut background = Background::default();
            (0..h).for_each(|y| background.add_row(&pixels(&planes, w), y, w, h));
            // Each row is overwritten as soon as the clean-up gave it.
            let got = background.color().map(|background| {
                let mut cleaner = Cleaner::new(&pixels(&planes, w), background, w, h);
                let mut got = Vec::new();
                for y in 0..h {
                    let row = cleaner.row(&pixels(&planes, w), y);
                    got.extend(row.iter().map(|&[r, g, b, _]| [r, g, b]));
                    for plane in &mut planes[..3] {
                        plane[y * w..][..w].fill(0x55);
                    }
                }
                got
            });
            assert_eq!(got, expected, "{shape:?} {w}x{h}");

            let pixels = Pixels {
                samples: Samples::Rgba(&rgba),
                first: 0,
            };
            let mut background = Background::default();
            (0..h).for_each(|y| background.add_row(&pixels, y, w, h));
            let got: Option<Vec<_>> = background.color().map(|background| {
                let mut cleaner = Cleaner::new(&pixels, background, w, h);
                let mut row = |y| cleaner.row(&pixels, y).to_vec();
                let cleaned = (0..h).flat_map(&mut row);
                cleaned.map(|[r, g, b, _]| [r, g, b]).collect()
            });
            assert_eq!(got, expected, "RGBA8, {shape:?} {w}x{h}");
            if (w, h) == (31, 17) {
                let cleaned = expected.expect("the colour is cleaned");
                let source = rgba.as_chunks::<4>().0;
                assert!(
                    cleaned
                        .iter()
                        .zip(source)
                        .any(|(clean, px)| clean[..] != px[..3]),
                    "{shape:?}: some colour changes"
                );
            }
        }
    }
}

/// A TIFF block is stored behind a zero offset to its header, and an item
/// that is already framed that way is stored as given.
#[test]
fn exif_item_carries_the_tiff_block() {
    let (w, h) = (90, 135);
    let rgba = test_card(w, h, 3);
    let tiff = description_tiff(b"synthetic marker");
    let direct = pool(2).install(|| encode(&rgba, w, h, 4, 85, Some(&tiff)).unwrap());
    let decoded = decode(&direct);
    assert_eq!((decoded.width, decoded.height), (w, h));

    let mut framed = vec![0; 4];
    framed.extend_from_slice(&tiff);
    assert_eq!(item_bytes(&direct, EXIF_ID), framed);

    // An item that is already framed keeps its single extent.
    let reframed = pool(1).install(|| encode(&rgba, w, h, 10, 60, Some(&framed)).unwrap());
    let top = boxes(&reframed);
    let meta = boxes(&child(&top, b"meta")[4..]);
    let items = iloc_items(child(&meta, b"iloc"));
    assert_eq!(items[0].0, EXIF_ID);
    assert_eq!(items[0].1.len(), 1);
    assert_eq!(item_bytes(&reframed, EXIF_ID), framed);
}

#[test]
fn container_fields_parse_back() {
    let (w, h) = (123, 77);
    let rgba = test_card(w, h, 11);
    let tiff = description_tiff(b"synthetic");
    for exif in [None, Some(tiff.as_slice())] {
        let file = pool(1).install(|| encode(&rgba, w, h, 10, 60, exif).unwrap());
        let top = boxes(&file);
        let kinds: Vec<_> = top.iter().map(|(k, _)| *k).collect();
        assert_eq!(kinds, [*b"ftyp", *b"meta", *b"mdat"]);
        assert_eq!(child(&top, b"ftyp"), b"avif\0\0\0\0mif1miaf");

        let meta_body = child(&top, b"meta");
        assert_eq!(&meta_body[..4], &[0; 4]);
        let meta = boxes(&meta_body[4..]);
        let hdlr = child(&meta, b"hdlr");
        assert_eq!(&hdlr[8..12], b"pict");
        assert_eq!(be16(child(&meta, b"pitm"), 4), COLOR_ID);

        let iinf = child(&meta, b"iinf");
        let infes = boxes(&iinf[6..]);
        let types: Vec<_> = infes
            .iter()
            .map(|(_, b)| (b[0], be16(b, 4), b[8..12].to_vec()))
            .collect();
        let mut expected = vec![(2, COLOR_ID, b"av01".to_vec())];
        if exif.is_some() {
            expected.push((2, EXIF_ID, b"Exif".to_vec()));
        }
        assert_eq!(be16(iinf, 4) as usize, expected.len());
        assert_eq!(types, expected);

        let iprp = boxes(child(&meta, b"iprp"));
        let ipco = boxes(child(&iprp, b"ipco"));
        let kinds: Vec<_> = ipco.iter().map(|(k, _)| *k).collect();
        assert_eq!(kinds, [*b"ispe", *b"av1C", *b"pixi"], "no colr box");
        let ispe = child(&ipco, b"ispe");
        assert_eq!((be32(ispe, 4), be32(ispe, 8)), (w, h));
        assert_eq!(child(&ipco, b"av1C"), &[0x81, 0x3f, 0, 0]);
        assert_eq!(child(&ipco, b"pixi"), &[0, 0, 0, 0, 3, 8, 8, 8]);
        assert_eq!(
            child(&iprp, b"ipma"),
            &[0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 3, 1, 0x82, 3]
        );

        let items = iloc_items(child(&meta, b"iloc"));
        let mdat_start = file.len() - child(&top, b"mdat").len();
        let mut next = mdat_start;
        for (_, extents) in &items {
            for &(offset, len) in extents {
                assert_eq!(offset, next, "extents are packed in iloc order");
                next += len;
            }
        }
        assert_eq!(next, file.len(), "iloc covers mdat exactly");
        let ids: Vec<_> = items.iter().map(|(id, _)| *id).collect();
        match exif {
            None => {
                assert_eq!(ids, [COLOR_ID]);
                assert!(meta.iter().all(|(k, _)| k != b"iref"));
            }
            Some(tiff) => {
                assert_eq!(ids, [EXIF_ID, COLOR_ID]);
                let iref = child(&meta, b"iref");
                let refs = boxes(&iref[4..]);
                assert_eq!(refs.len(), 1);
                assert_eq!(&refs[0].0, b"cdsc");
                assert_eq!(
                    (be16(refs[0].1, 0), be16(refs[0].1, 2), be16(refs[0].1, 4)),
                    (EXIF_ID, 1, COLOR_ID)
                );
                assert_eq!(&item_bytes(&file, EXIF_ID)[4..], tiff);
            }
        }
        // The color item opens with a sequence header or temporal delimiter OBU.
        let av1 = item_bytes(&file, COLOR_ID);
        assert!(matches!((av1[0] >> 3) & 0xf, 1 | 2), "first OBU type");
    }
}

#[test]
fn refuses_bad_input_without_panicking() {
    let one = [0, 0, 0, 255];
    let attempt = |rgba: &[u8], w, h, speed, quality| {
        pool(1).install(|| encode(rgba, w, h, speed, quality, None))
    };
    for (w, h) in [
        (0, 1),
        (1, 0),
        (0, 0),
        (MAX_DIMENSION + 1, 1),
        (1, MAX_DIMENSION + 1),
        (MAX_DIMENSION, MAX_DIMENSION),
    ] {
        assert_eq!(
            attempt(&one, w, h, 4, 85),
            Err(EncodeError::Dimensions {
                width: w,
                height: h
            })
        );
    }
    assert_eq!(
        attempt(&one[..3], 1, 1, 4, 85),
        Err(EncodeError::BufferLength {
            expected: 4,
            actual: 3
        })
    );
    assert_eq!(
        attempt(&[255; 8], 1, 1, 4, 85),
        Err(EncodeError::BufferLength {
            expected: 4,
            actual: 8
        })
    );
    assert_eq!(
        attempt(&[], 2, 2, 4, 85),
        Err(EncodeError::BufferLength {
            expected: 16,
            actual: 0
        })
    );
    assert!(attempt(&[9, 9, 9, 254], 1, 1, 4, 85).is_ok());
    assert!(attempt(&[9, 9, 9, 0], 1, 1, 4, 85).is_ok());
    assert_eq!(attempt(&one, 1, 1, 11, 85), Err(EncodeError::Speed(11)));
    assert_eq!(attempt(&one, 1, 1, 4, 101), Err(EncodeError::Quality(101)));
    assert_eq!(attempt(&one, 1, 1, 0, 85), Err(EncodeError::Speed(0)));
    assert_eq!(attempt(&one, 1, 1, 4, 0), Err(EncodeError::Quality(0)));
    assert!(attempt(&one, 1, 1, 10, 1).is_ok());
}

#[test]
fn tiles_follow_the_picture_area_and_never_drop_below_one() {
    // Each case is (width, height, speed, quality, tiles rav1e encodes). A
    // 1000x1500 picture holds 16 tiles of 300x300; a 2000x3000 one 33 of twice
    // that area, rounded down to 32; a 3840x2160 background 46, rounded down
    // to 32.
    let cases = [
        (1000, 1500, 6, 85, 16),
        (2000, 3000, 4, 85, 32),
        (3840, 2160, 7, 80, 32),
        // Smaller pictures: 500 wide holds four, 250 and 70 wide one.
        (500, 750, 4, 85, 4),
        (250, 375, 4, 85, 1),
        (70, 105, 4, 85, 1),
        // The smallest tile area caps it: 1000x1500 at speed 4 holds 22
        // tiles of 256, so it still gets 16; 600x600 at speed 4 holds 5
        // and gets 4.
        (1000, 1500, 4, 85, 16),
        (600, 600, 4, 85, 4),
        (16, 16, 4, 85, 1),
        (300, 300, 4, 85, 1),
    ];
    for (width, height, speed, quality, tiles) in cases {
        let requested = picture_tiles(width, height, speed, quality, ChromaSampling::Cs444);
        assert_eq!(
            rav1e_tiles(width, height, requested, ChromaSampling::Cs444),
            tiles,
            "{width}x{height} at speed {speed}"
        );
        assert_eq!(requested, tiles, "{width}x{height} requests what it gets");
    }
}

/// rav1e's ladder is not powers of two: asked for 64 tiles at 3840x2160 it
/// encodes 105, and the nearest layout below is 56.
#[test]
fn rav1e_rounds_a_tile_request_up_to_its_next_layout() {
    assert_eq!(rav1e_tiles(3840, 2160, 64, ChromaSampling::Cs444), 105);
    assert_eq!(rav1e_tiles(3840, 2160, 56, ChromaSampling::Cs444), 56);
    assert_eq!(rav1e_tiles(3840, 2160, 57, ChromaSampling::Cs444), 105);
    assert_eq!(rav1e_tiles(250, 375, 16, ChromaSampling::Cs444), 12);
    assert_eq!(rav1e_tiles(70, 105, 64, ChromaSampling::Cs444), 2);
}

/// The tiles of 4:2:2 are an even number of superblocks wide, which changes
/// the layouts there are; the count asked for is still the one encoded.
#[test]
fn a_4_2_2_picture_gets_the_tiles_it_asks_for() {
    let (w, h) = (680, 540);
    assert_eq!(picture_tiles(w, h, 10, 60, ChromaSampling::Cs444), 4);
    let tiles = picture_tiles(w, h, 10, 60, ChromaSampling::Cs422);
    let samples = vec![90u8; (w * h) as usize];
    let planes = [w, w / 2, w / 2]
        .map(|stride| InputPlane::new(crate::Samples::U8(&samples), stride as usize));
    let cicp = Cicp::new(1, 13, 6, true);
    let image = PlanarImage::new(w, h, crate::Layout::I422, 8, cicp, &planes);
    let file = pool(2)
        .install(|| encode_planes(&image, &EncodeOptions::new(10, 60).with_threads(2)).unwrap());
    let header = frame_header(&item_bytes(&file, COLOR_ID));
    assert_eq!(header.tile_cols * header.tile_rows, tiles as u32);
    assert!(tiles > 1);
}

/// The same picture encodes to the same bytes on a one-thread and a
/// four-thread pool: the pool decides only how many tiles run at once.
#[test]
fn the_pool_size_never_changes_the_bytes() {
    let (w, h) = (520, 780);
    let rgba = test_card(w, h, 5);
    assert_eq!(picture_tiles(w, h, 7, 75, ChromaSampling::Cs444), 4);
    let one = pool(1).install(|| encode(&rgba, w, h, 7, 75, None).expect("encode"));
    let four = pool(4).install(|| encode(&rgba, w, h, 7, 75, None).expect("encode"));
    assert!(one == four, "a four-thread pool changed the bytes");
    let header = frame_header(&item_bytes(&one, COLOR_ID));
    assert_eq!(
        header.tile_cols * header.tile_rows,
        4,
        "the encode used the picture's tiles"
    );
    let top = boxes(&one);
    let ipco = boxes(child(
        &boxes(child(&boxes(&child(&top, b"meta")[4..]), b"iprp")),
        b"ipco",
    ));
    let ispe = child(&ipco, b"ispe");
    assert_eq!((be32(ispe, 4), be32(ispe, 8)), (w, h));
}

/// Two concurrent encodes on a two-worker pool: the pool starts exactly two
/// threads, each encode sees a two-thread pool, and the global Rayon pool is
/// never created (rav1e builds no pool of its own and borrows no other).
/// Each nextest test runs in its own process, so the global pool is fresh.
#[cfg(not(target_family = "wasm"))]
#[test]
fn a_two_worker_pool_carries_all_of_the_encode_work() {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    let started = std::sync::Arc::new(AtomicUsize::new(0));
    let counter = started.clone();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .start_handler(move |_| {
            counter.fetch_add(1, Ordering::SeqCst);
        })
        .build()
        .unwrap();
    let seen = Mutex::new(std::collections::BTreeSet::new());
    let cards = [test_card(520, 780, 1), test_card(520, 780, 2)];
    let files: Vec<_> = pool.install(|| {
        use rayon::prelude::*;
        cards
            .par_iter()
            .map(|card| {
                seen.lock().unwrap().insert(rayon::current_thread_index());
                assert_eq!(rayon::current_num_threads(), 2);
                encode(card, 520, 780, 7, 75, None).expect("encode")
            })
            .collect()
    });
    assert_eq!(
        started.load(Ordering::SeqCst),
        2,
        "the pool started two threads"
    );
    assert!(
        seen.lock()
            .unwrap()
            .iter()
            .all(|index| matches!(index, Some(0 | 1)))
    );
    for file in &files {
        assert!(!item_bytes(file, COLOR_ID).is_empty());
    }
    assert!(
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build_global()
            .is_ok(),
        "the global Rayon pool was created"
    );
}

/// Without a thread count an encode stays on the calling thread: no function
/// creates the global Rayon pool, and several threads, in a pool of their own
/// or on the caller's, give the same bytes.
#[test]
fn an_encode_uses_one_thread_unless_asked() {
    // The small picture is one tile and kept whole, the large one is encoded a
    // row of tiles at a time.
    for (speed, w, h) in [(2, 130, 98), (8, 520, 780)] {
        let pixels = [
            test_card(w, h, 5),
            translucent_card(w, h, 5, Alpha::SoftDisc),
        ];
        let luma = test_card(w, h, 6);
        let plane = |at: usize| InputPlane::new(crate::Samples::U8(&luma[at..]), w as usize);
        let color = [plane(0)];
        let image =
            PlanarImage::new(w, h, crate::Layout::I400, 8, Cicp::SRGB, &color).with_alpha(plane(7));
        let files = |threads| -> Vec<Vec<u8>> {
            let options = EncodeOptions::new(speed, 75).with_threads(threads);
            let mut files = vec![encode_planes(&image, &options).expect("planes")];
            for rgba in &pixels {
                files.push(encode_rgba8(rgba, w, h, &options).expect("borrowed"));
                files.push(encode_rgba8(rgba.clone(), w, h, &options).expect("owned"));
            }
            files
        };
        let one = files(1);
        assert!(one == files(0), "speed {speed}");
        assert!(one == files(3), "speed {speed}");
        let shared = pool(2).install(|| files(3));
        assert!(one == shared, "speed {speed}");
    }
    #[cfg(not(target_family = "wasm"))]
    assert!(
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build_global()
            .is_ok(),
        "the global Rayon pool was never created"
    );
}

/// The encoder's assembly is built in: in a portable build (or when the
/// assembler step is skipped) the CPU level type only has `RUST`, and on
/// x86-64 and aarch64 every CPU has at least the SSE2 or NEON level.
#[cfg(all(
    any(target_arch = "x86_64", target_arch = "aarch64"),
    not(any(avif_turbo_portable, miri))
))]
#[test]
fn the_encoder_dispatches_to_assembly() {
    if std::env::var_os("RAV1E_CPU_TARGET").is_some() {
        return;
    }
    let level = format!("{:?}", crate::av1::enc::config::CpuFeatureLevel::default());
    assert_ne!(level, "RUST", "the encoder was built without its assembly");
}

/// An encode that takes its buffer over gives the bytes the borrowing one
/// gives, opaque and translucent, over several tiles, and refuses what it
/// refuses.
#[test]
fn an_owned_buffer_encodes_to_the_borrowed_bytes() {
    let (w, h) = (520, 780);
    for rgba in [
        test_card(w, h, 9),
        translucent_card(w, h, 9, Alpha::SoftDisc),
        translucent_card(w, h, 9, Alpha::HardHoles),
    ] {
        assert!(picture_tiles(w, h, 7, 75, ChromaSampling::Cs444) > 1);
        let options = EncodeOptions::new(7, 75).with_threads(2);
        let (borrowed, owned) = pool(2).install(|| {
            (
                encode(&rgba, w, h, 7, 75, None).expect("borrowed"),
                encode_rgba8(rgba.clone(), w, h, &options).expect("owned"),
            )
        });
        assert!(
            borrowed == owned,
            "taking the buffer over changed the bytes"
        );
    }
    let short = vec![0; 15];
    assert_eq!(
        pool(1).install(|| encode_rgba8(short, 2, 2, &EncodeOptions::new(7, 75))),
        Err(EncodeError::BufferLength {
            expected: 16,
            actual: 15
        })
    );
}
