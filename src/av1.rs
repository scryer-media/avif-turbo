//! AV1: the codec, and its sequence header.
//!
//! [`enc`] encodes a still and [`dec`] decodes one. They are rav1e and rav1d
//! reduced to that, and share no code.
//!
//! The sequence header is read here from the AV1 specification's syntax
//! (sections 5.3 and 5.5) without starting a decoder: the size is checked
//! against the caller's limit, and the colour description read, before any
//! picture is decoded.

use std::{iter, slice};

use crate::{container::Cicp, error::Av1Error};

// Imported code keeps its own formatting, which `rustfmt.toml` in its folder
// describes. Nothing in it is part of the API of this crate, which asks for
// less than all of it: the rest is what the tests of the repository call.
#[rustfmt::skip]
#[allow(missing_docs)]
#[cfg_attr(not(repository), allow(dead_code, unused_imports))]
pub mod dec;
#[rustfmt::skip]
#[allow(missing_docs)]
#[cfg_attr(not(repository), allow(dead_code, unused_imports))]
pub mod enc;

/// The parts of a sequence header a still picture needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SequenceHeader {
    pub profile: u8,
    /// The level index and tier of the first operating point.
    pub level: u8,
    pub high_tier: bool,
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub monochrome: bool,
    /// Horizontal and vertical chroma subsampling.
    pub subsampling: (bool, bool),
    /// Where 4:2:0 chroma sits; 0, unknown, for the other layouts.
    pub chroma_sample_position: u8,
    pub cicp: Cicp,
    /// More than one spatial layer.
    pub layered: bool,
}

const OBU_SEQUENCE_HEADER: u8 = 1;
/// CICP's code point for "not specified".
const UNSPECIFIED: u16 = 2;
/// The most bytes of a sequence header that are read. A valid one takes 393 at
/// most to the end of its colour description: 32 operating points of 89 bits
/// are nearly all of it. What says it is longer is a run of zeros in a `uvlc()`
/// that no valid header has.
const LONGEST_HEADER: usize = 512;

impl SequenceHeader {
    /// The first sequence header in an item's OBUs.
    pub fn find(data: &[u8]) -> Result<Self, Av1Error> {
        Self::find_in(&[data])
    }

    /// The same for an item whose bytes lie in `pieces`. They are not put
    /// together: OBUs are skipped by their sizes, and of the header no more
    /// than [`LONGEST_HEADER`] bytes are copied, when it lies in several.
    pub fn find_in(pieces: &[&[u8]]) -> Result<Self, Av1Error> {
        let mut data = Pieces::new(pieces);
        while let Some((kind, size)) = data.obu() {
            if kind == OBU_SEQUENCE_HEADER {
                let mut buffer = [0; LONGEST_HEADER];
                let payload = data.first(size.min(LONGEST_HEADER), &mut buffer);
                return Self::parse(payload).ok_or(Av1Error::SequenceHeader);
            }
            data.skip(size);
        }
        Err(Av1Error::SequenceHeader)
    }

    fn parse(payload: &[u8]) -> Option<Self> {
        let mut bits = Bits::new(payload);
        let profile = bits.read(3)?;
        let _still_picture = bits.flag()?;
        let reduced = bits.flag()?;
        let mut layered = false;
        let (mut level, mut high_tier) = (0, false);
        if reduced {
            level = bits.read(5)?;
        } else {
            let mut delay_bits = None;
            if bits.flag()? {
                bits.read(32)?; // num_units_in_display_tick
                bits.read(32)?; // time_scale
                if bits.flag()? {
                    bits.uvlc()?; // num_ticks_per_picture_minus_1
                }
                if bits.flag()? {
                    delay_bits = Some(bits.read(5)? + 1);
                    bits.read(32)?; // num_units_in_decoding_tick
                    bits.read(5)?; // buffer_removal_time_length_minus_1
                    bits.read(5)?; // frame_presentation_time_length_minus_1
                }
            }
            let display_delay = bits.flag()?;
            let points = bits.read(5)? + 1;
            for point in 0..points {
                let idc = bits.read(12)?;
                layered |= (idc >> 8).count_ones() > 1;
                let point_level = bits.read(5)?;
                let point_tier = point_level > 7 && bits.flag()?;
                if point == 0 {
                    (level, high_tier) = (point_level, point_tier);
                }
                if let Some(delay_bits) = delay_bits
                    && bits.flag()?
                {
                    bits.read(delay_bits)?; // decoder_buffer_delay
                    bits.read(delay_bits)?; // encoder_buffer_delay
                    bits.flag()?; // low_delay_mode_flag
                }
                if display_delay && bits.flag()? {
                    bits.read(4)?; // initial_display_delay_minus_1
                }
            }
        }
        let width_bits = bits.read(4)? + 1;
        let height_bits = bits.read(4)? + 1;
        let width = bits.read(width_bits)? + 1;
        let height = bits.read(height_bits)? + 1;
        if !reduced && bits.flag()? {
            bits.read(7)?; // frame id lengths
        }
        bits.read(3)?; // use_128x128_superblock, filter intra, intra edge
        if !reduced {
            bits.read(4)?; // interintra, masked, warped, dual filter
            let order_hint = bits.flag()?;
            if order_hint {
                bits.read(2)?; // jnt_comp, ref_frame_mvs
            }
            let screen_content = bits.flag()? || bits.flag()?;
            if screen_content && !bits.flag()? {
                bits.flag()?; // seq_force_integer_mv
            }
            if order_hint {
                bits.read(3)?; // order_hint_bits_minus_1
            }
        }
        bits.read(3)?; // superres, cdef, restoration

        // color_config()
        let high_bit_depth = bits.flag()?;
        let bit_depth = match (profile, high_bit_depth) {
            (_, false) => 8,
            (2, true) if bits.flag()? => 12,
            _ => 10,
        };
        let monochrome = profile != 1 && bits.flag()?;
        let (primaries, transfer, matrix) = if bits.flag()? {
            (
                bits.read(8)? as u16,
                bits.read(8)? as u16,
                bits.read(8)? as u16,
            )
        } else {
            (UNSPECIFIED, UNSPECIFIED, UNSPECIFIED)
        };
        let (full_range, subsampling) = if monochrome {
            (bits.flag()?, (true, true))
        } else if (primaries, transfer, matrix) == (1, 13, 0) {
            // sRGB is always full range and 4:4:4.
            (true, (false, false))
        } else {
            let full_range = bits.flag()?;
            let subsampling = match profile {
                0 => (true, true),
                1 => (false, false),
                _ if bit_depth == 12 => {
                    let horizontal = bits.flag()?;
                    (horizontal, horizontal && bits.flag()?)
                }
                _ => (true, false),
            };
            (full_range, subsampling)
        };
        let chroma_sample_position = if !monochrome && subsampling == (true, true) {
            bits.read(2)? as u8
        } else {
            0
        };
        Some(Self {
            profile: profile as u8,
            level: level as u8,
            high_tier,
            width,
            height,
            bit_depth,
            monochrome,
            subsampling,
            chroma_sample_position,
            cicp: Cicp {
                primaries,
                transfer,
                matrix,
                full_range,
            },
            layered,
        })
    }
}

/// Bytes in several pieces, read front to back.
struct Pieces<'a> {
    /// What is left of the piece that is read.
    piece: &'a [u8],
    more: slice::Iter<'a, &'a [u8]>,
    /// The bytes left in all of them.
    left: usize,
}

impl<'a> Pieces<'a> {
    fn new(pieces: &'a [&'a [u8]]) -> Self {
        Self {
            piece: &[],
            more: pieces.iter(),
            left: pieces.iter().map(|piece| piece.len()).sum(),
        }
    }

    fn byte(&mut self) -> Option<u8> {
        loop {
            if let Some((&byte, rest)) = self.piece.split_first() {
                self.piece = rest;
                self.left -= 1;
                return Some(byte);
            }
            self.piece = self.more.next()?;
        }
    }

    /// Goes past `len` bytes, or to the end when there are fewer.
    fn skip(&mut self, len: usize) {
        let mut len = len.min(self.left);
        self.left -= len;
        while len > self.piece.len() {
            len -= self.piece.len();
            self.piece = self.more.next().copied().unwrap_or_default();
        }
        self.piece = &self.piece[len..];
    }

    /// The next `len` bytes, or as many as there are. They are copied to
    /// `buffer`, which bounds them, only when they lie in several pieces.
    fn first<'b>(&self, len: usize, buffer: &'b mut [u8; LONGEST_HEADER]) -> &'b [u8]
    where
        'a: 'b,
    {
        let len = len.min(self.left).min(buffer.len());
        if let Some(whole) = self.piece.get(..len) {
            return whole;
        }
        let mut filled = 0;
        for piece in iter::once(&self.piece).chain(self.more.clone()) {
            let count = piece.len().min(len - filled);
            buffer[filled..][..count].copy_from_slice(&piece[..count]);
            filled += count;
            if filled == len {
                break;
            }
        }
        &buffer[..filled]
    }

    /// Reads the header of the next OBU: its type, and the size of its payload,
    /// which is there in full and comes next. `None` when there is no OBU, or
    /// its header is not valid.
    fn obu(&mut self) -> Option<(u8, usize)> {
        let header = self.byte()?;
        if header & 0x80 != 0 {
            return None;
        }
        if header & 4 != 0 {
            self.byte()?;
        }
        let mut size = self.left;
        if header & 2 != 0 {
            // leb128: seven bits a byte, at most eight bytes.
            let mut value = 0u64;
            let mut shift = 0;
            loop {
                let byte = self.byte()?;
                value |= u64::from(byte & 0x7F) << shift;
                if byte & 0x80 == 0 {
                    break;
                }
                shift += 7;
                if shift == 56 {
                    return None;
                }
            }
            size = usize::try_from(value).ok()?;
        }
        (size <= self.left).then_some(((header >> 3) & 15, size))
    }
}

/// Reads bits, most significant first.
struct Bits<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, at: 0 }
    }

    fn flag(&mut self) -> Option<bool> {
        let byte = *self.data.get(self.at / 8)?;
        let bit = byte >> (7 - self.at % 8) & 1;
        self.at += 1;
        Some(bit == 1)
    }

    /// Up to 32 bits.
    fn read(&mut self, count: u32) -> Option<u32> {
        (0..count).try_fold(0u32, |value, _| Some(value << 1 | u32::from(self.flag()?)))
    }

    /// The specification's `uvlc()`, read past; its value is not needed.
    fn uvlc(&mut self) -> Option<()> {
        let mut zeros = 0;
        while !self.flag()? {
            zeros += 1;
        }
        if zeros < 32 {
            self.read(zeros)?;
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Packs `(value, bits)` fields, most significant bit first.
    fn pack(fields: &[(u32, u32)]) -> Vec<u8> {
        let bits: Vec<u8> = fields
            .iter()
            .flat_map(|&(value, count)| (0..count).rev().map(move |bit| (value >> bit & 1) as u8))
            .collect();
        bits.chunks(8)
            .map(|chunk| {
                chunk
                    .iter()
                    .enumerate()
                    .fold(0, |byte, (at, bit)| byte | bit << (7 - at))
            })
            .collect()
    }

    fn obu(kind: u8, payload: &[u8]) -> Vec<u8> {
        let mut out = vec![kind << 3 | 2, payload.len() as u8];
        out.extend_from_slice(payload);
        out
    }

    /// A header in the full form: timing and decoder model information, two
    /// operating points, frame ids and order hints, profile 2 at 12 bits
    /// with 4:2:2 chroma.
    fn full_header(first_idc: u32) -> Vec<u8> {
        pack(&[
            (2, 3),
            (0, 1),
            (0, 1),
            // timing_info with equal_picture_interval, uvlc of 1 bit + 1.
            (1, 1),
            (1, 32),
            (30, 32),
            (1, 1),
            (0b010, 3),
            // decoder model with 10-bit delays.
            (1, 1),
            (9, 5),
            (1, 32),
            (3, 5),
            (3, 5),
            // initial display delay, two operating points.
            (1, 1),
            (1, 5),
            (first_idc, 12),
            (9, 5),
            (0, 1),
            (1, 1),
            (77, 10),
            (78, 10),
            (0, 1),
            (1, 1),
            (5, 4),
            (0, 12),
            (4, 5),
            (0, 1),
            (0, 1),
            // 1000x600 in 10 bits each.
            (9, 4),
            (9, 4),
            (999, 10),
            (599, 10),
            // frame ids
            (1, 1),
            (0, 7),
            (0, 3),
            (0, 4),
            // order hints; screen content chosen per frame, integer mv not.
            (1, 1),
            (0, 2),
            (1, 1),
            (0, 1),
            (1, 1),
            (6, 3),
            (0, 3),
            // high bit depth, twelve, colour, described, limited, 4:2:2
            (1, 1),
            (1, 1),
            (0, 1),
            (1, 1),
            (9, 8),
            (16, 8),
            (9, 8),
            (0, 1),
            (1, 1),
            (0, 1),
        ])
    }

    #[test]
    fn a_full_header_is_read_to_its_colour_description() {
        let mut data = obu(2, &[]);
        data.extend(obu(OBU_SEQUENCE_HEADER, &full_header(0x101)));
        let header = SequenceHeader::find(&data).unwrap();
        assert_eq!(
            header,
            SequenceHeader {
                profile: 2,
                level: 9,
                high_tier: false,
                width: 1000,
                height: 600,
                bit_depth: 12,
                monochrome: false,
                subsampling: (true, false),
                chroma_sample_position: 0,
                cicp: Cicp {
                    primaries: 9,
                    transfer: 16,
                    matrix: 9,
                    full_range: false,
                },
                layered: false,
            }
        );
        let two_layers = obu(OBU_SEQUENCE_HEADER, &full_header(0x301));
        assert!(SequenceHeader::find(&two_layers).unwrap().layered);
    }

    #[test]
    fn a_header_cut_anywhere_is_refused() {
        let payload = full_header(0x101);
        for len in 0..payload.len() - 1 {
            let data = obu(OBU_SEQUENCE_HEADER, &payload[..len]);
            assert_eq!(SequenceHeader::find(&data), Err(Av1Error::SequenceHeader));
        }
        let whole = obu(OBU_SEQUENCE_HEADER, &payload);
        for len in 0..whole.len() {
            assert_eq!(
                SequenceHeader::find(&whole[..len]),
                Err(Av1Error::SequenceHeader)
            );
        }
        // A size field that never ends, and a set forbidden bit.
        assert!(SequenceHeader::find(&[0x0A; 1]).is_err());
        assert!(SequenceHeader::find(&[&[0x0A][..], &[0xFF; 12]].concat()).is_err());
        assert!(SequenceHeader::find(&[0x8A, 0]).is_err());
    }

    /// Wherever an item is cut in three, with pieces of no bytes too, its
    /// header is the one of the item in one piece.
    #[test]
    fn a_header_in_pieces_is_read_like_a_whole_one() {
        let data = [
            obu(2, &[]),
            obu(15, &[7; 5]),
            // An OBU with an extension byte.
            vec![15 << 3 | 6, 0, 1, 9],
            obu(OBU_SEQUENCE_HEADER, &full_header(0x101)),
            obu(6, &[1, 2, 3]),
        ]
        .concat();
        let expected = SequenceHeader::find(&data).unwrap();
        for first in 0..=data.len() {
            for second in first..=data.len() {
                let pieces = [&data[..first], &data[first..second], &[], &data[second..]];
                assert_eq!(
                    SequenceHeader::find_in(&pieces),
                    Ok(expected),
                    "cut at {first} and {second}"
                );
            }
        }
        let bytes: Vec<&[u8]> = data.chunks(1).collect();
        assert_eq!(SequenceHeader::find_in(&bytes), Ok(expected));
        // Cut short in the header, it is refused however it is split.
        let short = &bytes[..data.len() - 5 - 2];
        assert!(SequenceHeader::find_in(short).is_err());
        assert!(SequenceHeader::find_in(&[]).is_err());
    }

    #[test]
    fn a_header_is_read_to_a_fixed_length_only() {
        // The longest valid header: every operating point has all its fields.
        let mut fields = vec![(2, 3), (0, 2), (1, 1), (1, 32), (30, 32), (1, 1)];
        fields.extend([(1, 32), (0, 31)]);
        fields.extend([(1, 1), (31, 5), (1, 32), (31, 5), (31, 5)]);
        fields.extend([(1, 1), (31, 5)]);
        for _ in 0..32 {
            fields.extend([(0, 12), (31, 5), (0, 1), (1, 1), (0, 32), (0, 32), (0, 1)]);
            fields.extend([(1, 1), (9, 4)]);
        }
        fields.extend([
            (15, 4),
            (15, 4),
            (999, 16),
            (599, 16),
            (1, 1),
            (0, 7),
            (0, 3),
        ]);
        fields.extend([(0, 4), (1, 1), (0, 2), (1, 1), (1, 1), (6, 3), (0, 3)]);
        fields.extend([(1, 1), (1, 1), (0, 1), (1, 1), (9, 8), (16, 8), (9, 8)]);
        fields.extend([(0, 1), (1, 1), (1, 1), (0, 2)]);
        let payload = pack(&fields);
        assert!((380..400).contains(&payload.len()), "{}", payload.len());
        // Without a size, the payload runs to the end of the data.
        let long = |payload: &[u8]| [&[OBU_SEQUENCE_HEADER << 3], payload].concat();
        let data = long(&payload);
        let header = SequenceHeader::find(&data).unwrap();
        assert_eq!((header.width, header.height), (1000, 600));
        assert_eq!(header.cicp.transfer, 16);
        let pieces: Vec<&[u8]> = data.chunks(7).collect();
        assert_eq!(SequenceHeader::find_in(&pieces), Ok(header));

        // A `uvlc()` that starts with more zeros than any number has.
        let start = pack(&[(2, 3), (0, 2), (1, 1), (1, 32), (30, 32), (1, 1), (0, 1)]);
        let mut endless = [start, vec![0; LONGEST_HEADER]].concat();
        endless.extend(vec![0xFF; 1000]);
        let refused = Err(Av1Error::SequenceHeader);
        assert_eq!(SequenceHeader::find(&long(&endless)), refused);
    }
}
