//! AV1: the codec, and its sequence header.
//!
//! [`enc`] encodes a still and [`dec`] decodes one. They are rav1e and rav1d
//! reduced to that, and share no code.
//!
//! The sequence header is read here from the AV1 specification's syntax
//! (sections 5.3 and 5.5) without starting a decoder: the size is checked
//! against the caller's limit, and the colour description read, before any
//! picture is decoded.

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

impl SequenceHeader {
    /// The first sequence header in an item's OBUs.
    pub fn find(mut data: &[u8]) -> Result<Self, Av1Error> {
        while let Some((kind, payload, rest)) = next_obu(data) {
            if kind == OBU_SEQUENCE_HEADER {
                return Self::parse(payload).ok_or(Av1Error::SequenceHeader);
            }
            data = rest;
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

/// The first OBU of `data`: its type, its payload and what follows it.
/// `None` when there is none, or its header is not valid.
fn next_obu(data: &[u8]) -> Option<(u8, &[u8], &[u8])> {
    let (&header, mut rest) = data.split_first()?;
    if header & 0x80 != 0 {
        return None;
    }
    if header & 4 != 0 {
        rest = rest.get(1..)?;
    }
    let mut size = rest.len();
    if header & 2 != 0 {
        // leb128: seven bits a byte, at most eight bytes.
        let mut value = 0u64;
        let mut shift = 0;
        loop {
            let (&byte, after) = rest.split_first()?;
            rest = after;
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
    let (payload, rest) = rest.split_at_checked(size)?;
    Some(((header >> 3) & 15, payload, rest))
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
}
