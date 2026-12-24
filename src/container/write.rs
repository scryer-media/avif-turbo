//! Writes an AVIF file: one colour item, an optional alpha item and an
//! optional Exif item.

use super::{
    ALPHA_URN, AUXC, AUXL, AV01, AV1C, BRAND_AVIF, CDSC, EXIF, FTYP, HDLR, IINF, ILOC, INFE, IPCO,
    IPMA, IPRP, IREF, ISPE, MDAT, META, PITM, PIXI, exif_tiff,
};
use crate::error::{EncodeError, FourCc};

pub(crate) const COLOR_ID: u16 = 1;
pub(crate) const ALPHA_ID: u16 = 2;
pub(crate) const EXIF_ID: u16 = 3;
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

/// An 8-bit still: `color` is a 4:4:4 AV1 picture, `alpha` a monochrome one
/// of the same size.
///
/// The file is ftyp, meta and mdat: the Exif item, then the alpha item, then
/// the colour item in `iloc` and in `mdat`; colour, Exif, alpha in `iinf`.
pub(crate) fn write(
    color: &[u8],
    alpha: Option<&[u8]>,
    width: u32,
    height: u32,
    exif: Option<&[u8]>,
) -> Result<Vec<u8>, EncodeError> {
    let mut items: Vec<(u16, Vec<&[u8]>)> = Vec::with_capacity(3);
    if let Some(exif) = exif {
        items.push((EXIF_ID, exif_extents(exif)));
    }
    if let Some(alpha) = alpha {
        items.push((ALPHA_ID, vec![alpha]));
    }
    items.push((COLOR_ID, vec![color]));
    let payload: usize = items.iter().flat_map(|(_, e)| e).map(|e| e.len()).sum();
    let mut out = Vec::with_capacity(payload + 400);
    put_box(&mut out, FTYP, |out| {
        out.extend_from_slice(&BRAND_AVIF.0);
        out.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(b"mif1miaf");
    });
    let mut offset_slots = Vec::with_capacity(3);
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
        });
        if exif.is_some() || alpha.is_some() {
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
            });
        }
        put_box(out, IPRP, |out| {
            put_box(out, IPCO, |out| {
                put_full_box(out, ISPE, 0, |out| {
                    out.extend_from_slice(&width.to_be_bytes());
                    out.extend_from_slice(&height.to_be_bytes());
                });
                // Marker and version, profile 1 (4:4:4) at level 3.1, 8-bit.
                put_box(out, AV1C, |out| {
                    out.extend_from_slice(&[0x81, (1 << 5) | 31, 0, 0])
                });
                put_full_box(out, PIXI, 0, |out| out.extend_from_slice(&[3, 8, 8, 8]));
                // No colr: readers take the primaries, transfer, matrix and
                // range from the AV1 sequence header.
                if alpha.is_some() {
                    // Profile 0, level 3.1, 8-bit, monochrome, 4:2:0 flags.
                    put_box(out, AV1C, |out| {
                        out.extend_from_slice(&[0x81, 31, (1 << 4) | (1 << 3) | (1 << 2), 0])
                    });
                    put_full_box(out, PIXI, 0, |out| out.extend_from_slice(&[1, 8]));
                    put_full_box(out, AUXC, 0, |out| {
                        out.extend_from_slice(ALPHA_URN);
                        out.push(0);
                    });
                }
            });
            put_full_box(out, IPMA, 0, |out| {
                let entries: u32 = if alpha.is_some() { 2 } else { 1 };
                out.extend_from_slice(&entries.to_be_bytes());
                out.extend_from_slice(&COLOR_ID.to_be_bytes());
                // ispe, av1C (essential), pixi.
                out.extend_from_slice(&[3, 1, 0x80 | 2, 3]);
                if alpha.is_some() {
                    out.extend_from_slice(&ALPHA_ID.to_be_bytes());
                    // ispe, alpha av1C (essential), auxC, alpha pixi.
                    out.extend_from_slice(&[4, 1, 0x80 | 4, 6, 5]);
                }
            });
        });
    });
    let mdat_payload_start = out.len() + 8;
    let file_len = mdat_payload_start + payload;
    if u32::try_from(file_len).is_err() {
        return Err(EncodeError::TooLarge);
    }
    let mut next = mdat_payload_start as u32;
    let extents = items.iter().flat_map(|(_, extents)| extents);
    for (slot, extent) in offset_slots.into_iter().zip(extents.clone()) {
        out[slot..slot + 4].copy_from_slice(&next.to_be_bytes());
        next += extent.len() as u32;
    }
    out.reserve_exact(file_len - out.len());
    put_box(&mut out, MDAT, |out| {
        for extent in extents {
            out.extend_from_slice(extent);
        }
    });
    Ok(out)
}
