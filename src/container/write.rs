//! Writes an AVIF file: one colour item, with an optional alpha item and
//! optional Exif and XMP items.

use super::{
    ALPHA_URN, AUXC, AUXL, AV01, AV1C, BRAND_AVIF, CDSC, COLR, Cicp, EXIF, FTYP, HDLR, IINF, ILOC,
    INFE, IPCO, IPMA, IPRP, IREF, ISPE, MDAT, META, MIME, PITM, PIXI, XMP_CONTENT_TYPE, exif_tiff,
};
use crate::{
    av1::SequenceHeader,
    error::{EncodeError, FourCc},
};

pub(crate) const COLOR_ID: u16 = 1;
pub(crate) const ALPHA_ID: u16 = 2;
pub(crate) const EXIF_ID: u16 = 3;
const XMP_ID: u16 = 4;
/// The Exif item's leading offset to the TIFF header, zero when it follows.
const EXIF_TIFF_OFFSET_ZERO: [u8; 4] = [0; 4];

pub(super) fn put_box(out: &mut Vec<u8>, kind: FourCc, body: impl FnOnce(&mut Vec<u8>)) {
    let start = out.len();
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(&kind.0);
    body(out);
    let len = (out.len() - start) as u32;
    out[start..start + 4].copy_from_slice(&len.to_be_bytes());
}

pub(super) fn put_full_box(
    out: &mut Vec<u8>,
    kind: FourCc,
    version: u8,
    body: impl FnOnce(&mut Vec<u8>),
) {
    put_box(out, kind, |out| {
        out.extend_from_slice(&(u32::from(version) << 24).to_be_bytes());
        body(out);
    });
}

fn put_infe(out: &mut Vec<u8>, id: u16, kind: FourCc) {
    put_full_box(out, INFE, 2, |out| {
        out.extend_from_slice(&id.to_be_bytes());
        out.extend_from_slice(&0u16.to_be_bytes());
        out.extend_from_slice(&kind.0);
        out.push(0);
    });
}

/// The Exif item's extents. A raw TIFF block gets the zero offset prefix; an
/// item that already starts with a valid offset to a TIFF header is kept.
fn exif_extents(exif: &[u8]) -> Vec<&[u8]> {
    if exif_tiff(exif).is_some() {
        vec![exif]
    } else {
        vec![&EXIF_TIFF_OFFSET_ZERO, exif]
    }
}

/// One coded picture and what its sequence header says.
#[derive(Clone, Copy)]
pub(crate) struct Coded<'a> {
    pub data: &'a [u8],
    pub header: SequenceHeader,
}

/// What goes into a file.
#[derive(Clone, Copy)]
pub(crate) struct Still<'a> {
    pub width: u32,
    pub height: u32,
    pub color: SequenceHeader,
    /// A picture of the same size whose luma is the alpha.
    pub alpha: Option<Coded<'a>>,
    /// The `nclx` colour description. Without one, readers take it from the
    /// AV1 sequence header.
    pub cicp: Option<Cicp>,
    pub icc: Option<&'a [u8]>,
    pub exif: Option<&'a [u8]>,
    pub xmp: Option<&'a [u8]>,
}

/// The AV1 configuration box: the fields of the sequence header a reader
/// chooses its decoder by.
fn put_av1c(out: &mut Vec<u8>, header: &SequenceHeader) {
    let flag = |set: bool, bit: u8| u8::from(set) << bit;
    let (across, down) = header.subsampling;
    put_box(out, AV1C, |out| {
        out.extend_from_slice(&[
            0x81, // marker and version
            header.profile << 5 | header.level,
            flag(header.high_tier, 7)
                | flag(header.bit_depth > 8, 6)
                | flag(header.bit_depth == 12, 5)
                | flag(header.monochrome, 4)
                | flag(across, 3)
                | flag(down, 2)
                | header.chroma_sample_position,
            0, // no initial presentation delay
        ]);
    });
}

fn put_pixi(out: &mut Vec<u8>, channels: u8, depth: u8) {
    put_full_box(out, PIXI, 0, |out| {
        out.push(channels);
        out.extend((0..channels).map(|_| depth));
    });
}

/// The most bytes the boxes of a file take, without the ICC profile and what
/// is in the `mdat` box.
const BOXES: usize = 600;

/// How much there is to write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Sizes {
    /// The bytes of all extents: what is in the `mdat` box.
    payload: usize,
    /// The most bytes that come before the colour.
    before_color: usize,
}

impl Sizes {
    /// From the lengths of the extents, which end with the colour's. The
    /// caller chooses some of the lengths, and one slice can be given more than
    /// once, so their sum need not fit a `usize`.
    fn new(
        before_color: impl IntoIterator<Item = usize>,
        color: usize,
        icc: usize,
    ) -> Result<Self, EncodeError> {
        let sum = |a: usize, b: usize| a.checked_add(b).ok_or(EncodeError::TooLarge);
        let others = before_color.into_iter().try_fold(0, sum)?;
        let payload = sum(others, color)?;
        if u32::try_from(sum(payload, icc)?).is_err() {
            return Err(EncodeError::TooLarge);
        }
        Ok(Self {
            payload,
            before_color: sum(sum(others, icc)?, BOXES)?,
        })
    }
}

/// Makes room in `out` for exactly `len` bytes more.
fn reserve(out: &mut Vec<u8>, len: usize) -> Result<(), EncodeError> {
    out.try_reserve_exact(len)
        .map_err(|_| EncodeError::OutOfMemory)
}

/// The property boxes of a file, in order.
#[derive(Default)]
struct Properties {
    boxes: Vec<u8>,
    count: u8,
}

impl Properties {
    /// Adds a property and gives its association: the index from 1, with the
    /// top bit for one a reader must understand.
    fn add(&mut self, essential: bool, put: impl FnOnce(&mut Vec<u8>)) -> u8 {
        put(&mut self.boxes);
        self.count += 1;
        self.count | u8::from(essential) << 7
    }
}

/// Writes a still, whose colour is `color_data`. The file is made in that buffer.
///
/// The file is ftyp, meta and mdat: the Exif item, the XMP item, the alpha
/// item, then the colour item in `iloc` and in `mdat`; colour, Exif, alpha,
/// XMP in `iinf`.
pub(crate) fn write(still: &Still<'_>, color_data: Vec<u8>) -> Result<Vec<u8>, EncodeError> {
    let &Still {
        width,
        height,
        color,
        alpha,
        cicp,
        icc,
        exif,
        xmp,
    } = still;
    let mut items: Vec<(u16, Vec<&[u8]>)> = Vec::with_capacity(4);
    if let Some(exif) = exif {
        items.push((EXIF_ID, exif_extents(exif)));
    }
    if let Some(xmp) = xmp {
        items.push((XMP_ID, vec![xmp]));
    }
    if let Some(alpha) = alpha {
        items.push((ALPHA_ID, vec![alpha.data]));
    }
    items.push((COLOR_ID, vec![&color_data]));
    // The colour comes last, and the rest goes before it.
    let (_, before) = items.split_last().ok_or(EncodeError::Encoder)?;
    let before = before.iter().flat_map(|(_, extents)| extents);
    let icc_len = icc.map_or(0, <[u8]>::len);
    // Nothing is copied before the sizes are known to fit.
    let Sizes {
        payload,
        before_color,
    } = Sizes::new(before.clone().map(|e| e.len()), color_data.len(), icc_len)?;
    let mut out = Vec::new();
    reserve(&mut out, before_color)?;
    let mut properties = Properties::default();
    // No more than `before_color`, so this does not overflow.
    reserve(&mut properties.boxes, icc_len + BOXES)?;
    put_box(&mut out, FTYP, |out| {
        out.extend_from_slice(&BRAND_AVIF.0);
        out.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(b"mif1miaf");
    });
    let mut offset_slots = Vec::with_capacity(5);
    put_full_box(&mut out, META, 0, |out| {
        put_full_box(out, HDLR, 0, |out| {
            out.extend_from_slice(&0u32.to_be_bytes());
            out.extend_from_slice(b"pict");
            out.extend_from_slice(&[0; 13]);
        });
        put_full_box(out, PITM, 0, |out| {
            out.extend_from_slice(&COLOR_ID.to_be_bytes())
        });
        put_full_box(out, ILOC, 0, |out| {
            out.extend_from_slice(&[0x44, 0]); // 4-byte offsets and lengths
            out.extend_from_slice(&(items.len() as u16).to_be_bytes());
            for (id, extents) in &items {
                out.extend_from_slice(&id.to_be_bytes());
                out.extend_from_slice(&0u16.to_be_bytes()); // data_reference_index
                out.extend_from_slice(&(extents.len() as u16).to_be_bytes());
                for extent in extents {
                    offset_slots.push(out.len());
                    out.extend_from_slice(&0u32.to_be_bytes());
                    out.extend_from_slice(&(extent.len() as u32).to_be_bytes());
                }
            }
        });
        put_full_box(out, IINF, 0, |out| {
            out.extend_from_slice(&(items.len() as u16).to_be_bytes());
            put_infe(out, COLOR_ID, AV01);
            if exif.is_some() {
                put_infe(out, EXIF_ID, EXIF);
            }
            if alpha.is_some() {
                put_infe(out, ALPHA_ID, AV01);
            }
            if xmp.is_some() {
                put_full_box(out, INFE, 2, |out| {
                    out.extend_from_slice(&XMP_ID.to_be_bytes());
                    out.extend_from_slice(&0u16.to_be_bytes());
                    out.extend_from_slice(&MIME.0);
                    out.push(0); // no name
                    out.extend_from_slice(XMP_CONTENT_TYPE);
                    out.push(0);
                });
            }
        });
        if exif.is_some() || alpha.is_some() || xmp.is_some() {
            let reference = |out: &mut Vec<u8>, kind: FourCc, from: u16| {
                put_box(out, kind, |out| {
                    out.extend_from_slice(&from.to_be_bytes());
                    out.extend_from_slice(&1u16.to_be_bytes());
                    out.extend_from_slice(&COLOR_ID.to_be_bytes());
                });
            };
            put_full_box(out, IREF, 0, |out| {
                if exif.is_some() {
                    reference(out, CDSC, EXIF_ID);
                }
                if alpha.is_some() {
                    reference(out, AUXL, ALPHA_ID);
                }
                if xmp.is_some() {
                    reference(out, CDSC, XMP_ID);
                }
            });
        }
        put_box(out, IPRP, |out| {
            let ispe = properties.add(false, |out| {
                put_full_box(out, ISPE, 0, |out| {
                    out.extend_from_slice(&width.to_be_bytes());
                    out.extend_from_slice(&height.to_be_bytes());
                });
            });
            let header = &color;
            let channels = if header.monochrome { 1 } else { 3 };
            let mut color_uses = vec![
                ispe,
                properties.add(true, |out| put_av1c(out, header)),
                properties.add(false, |out| put_pixi(out, channels, header.bit_depth)),
            ];
            if let Some(cicp) = cicp {
                color_uses.push(properties.add(false, |out| {
                    put_box(out, COLR, |out| {
                        out.extend_from_slice(b"nclx");
                        for code in [cicp.primaries, cicp.transfer, cicp.matrix] {
                            out.extend_from_slice(&code.to_be_bytes());
                        }
                        out.push(u8::from(cicp.full_range) << 7);
                    });
                }));
            }
            if let Some(icc) = icc {
                color_uses.push(properties.add(false, |out| {
                    put_box(out, COLR, |out| {
                        out.extend_from_slice(b"prof");
                        out.extend_from_slice(icc);
                    });
                }));
            }
            let mut uses = vec![(COLOR_ID, color_uses)];
            uses.extend(alpha.map(|alpha| {
                let header = &alpha.header;
                let av1c = properties.add(true, |out| put_av1c(out, header));
                let pixi = properties.add(false, |out| put_pixi(out, 1, header.bit_depth));
                let kind = properties.add(false, |out| {
                    put_full_box(out, AUXC, 0, |out| {
                        out.extend_from_slice(ALPHA_URN);
                        out.push(0);
                    });
                });
                (ALPHA_ID, vec![ispe, av1c, kind, pixi])
            }));
            put_box(out, IPCO, |out| out.extend_from_slice(&properties.boxes));
            put_full_box(out, IPMA, 0, |out| {
                out.extend_from_slice(&(uses.len() as u32).to_be_bytes());
                for (id, properties) in &uses {
                    out.extend_from_slice(&id.to_be_bytes());
                    out.push(properties.len() as u8);
                    out.extend_from_slice(properties);
                }
            });
        });
    });
    let mdat_payload_start = out.len() + 8;
    // The boxes are a few hundred bytes that `Sizes` did not count.
    let file_len = mdat_payload_start.checked_add(payload);
    if file_len.is_none_or(|len| u32::try_from(len).is_err()) {
        return Err(EncodeError::TooLarge);
    }
    // So every offset and length from here on fits 32 bits.
    let mut next = mdat_payload_start as u32;
    let extents = items.iter().flat_map(|(_, extents)| extents);
    for (slot, extent) in offset_slots.into_iter().zip(extents.clone()) {
        out[slot..slot + 4].copy_from_slice(&next.to_be_bytes());
        next += extent.len() as u32;
    }
    out.extend_from_slice(&((8 + payload) as u32).to_be_bytes());
    out.extend_from_slice(&MDAT.0);
    for extent in before {
        out.extend_from_slice(extent);
    }
    debug_assert!(out.len() <= before_color, "`BOXES` is too small");
    let mut file = color_data;
    reserve(&mut file, out.len())?;
    file.splice(0..0, out);
    file.shrink_to_fit();
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MOST: usize = u32::MAX as usize;

    #[test]
    fn sizes_add_up() {
        assert_eq!(
            Sizes::new([4, 10, 20], 100, 7),
            Ok(Sizes {
                payload: 134,
                before_color: 41 + BOXES,
            })
        );
    }

    /// Lengths that a file has no room for, or whose sum has no `usize`, are
    /// refused, whichever part they belong to.
    #[test]
    fn sizes_past_32_bits_are_refused() {
        let quarter = MOST / 4 + 1;
        for (before, color, icc) in [
            (vec![MOST], 1, 0),
            (vec![1], MOST, 0),
            (vec![MOST], 0, 1),
            (vec![], 1, MOST),
            (vec![quarter; 4], 0, 0),
            (vec![quarter, quarter], quarter, quarter),
            (vec![usize::MAX, 1], 0, 0),
            (vec![usize::MAX], 1, 0),
            (vec![], usize::MAX, 1),
            (vec![isize::MAX as usize; 2], 2, 0),
            (vec![isize::MAX as usize; 3], 0, 0),
        ] {
            assert_eq!(
                Sizes::new(before.clone(), color, icc),
                Err(EncodeError::TooLarge),
                "{before:?}, {color}, {icc}"
            );
        }
    }

    /// The boxes are not counted yet at the limit itself: `write` does that.
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn sizes_up_to_32_bits_are_not_refused() {
        let sizes = Sizes::new([MOST - 3], 2, 1).unwrap();
        assert_eq!(sizes.payload, MOST - 1);
        assert_eq!(sizes.before_color, MOST - 2 + BOXES);
    }

    #[test]
    fn room_there_cannot_be_is_an_error() {
        let mut out = vec![1];
        for len in [isize::MAX as usize, usize::MAX] {
            assert_eq!(reserve(&mut out, len), Err(EncodeError::OutOfMemory));
        }
    }
}
