//! AVIF files put together from AV1 stills, and changes to their boxes.

use crate::Random;

/// Tiles of one size, side by side.
#[derive(Clone)]
pub struct Image {
    pub columns: u8,
    pub rows: u8,
    pub tile: (u32, u32),
    /// The size of the picture that is cut from the tiles.
    pub size: (u32, u32),
    /// The AV1 data of each tile.
    pub tiles: Vec<Vec<u8>>,
}

impl Image {
    pub fn single(av1: Vec<u8>, size: (u32, u32)) -> Self {
        Self {
            columns: 1,
            rows: 1,
            tile: size,
            size,
            tiles: vec![av1],
        }
    }
}

fn boxed(kind: &[u8; 4], parts: &[&[u8]]) -> Vec<u8> {
    let body = parts.concat();
    [&(body.len() as u32 + 8).to_be_bytes()[..], kind, &body].concat()
}

fn be(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_be_bytes()).collect()
}

const FULL: &[u8] = &[0; 4];

/// An item: its type, its properties by number and its data.
struct Item {
    kind: [u8; 4],
    properties: Vec<u8>,
    data: Vec<u8>,
}

/// A file with a colour image and maybe alpha. `shown` is property boxes that
/// change how the picture is shown.
pub fn file(color: &Image, alpha: Option<&Image>, shown: &[Vec<u8>]) -> Vec<u8> {
    let mut properties = Vec::new();
    let mut property = |essential: bool, bytes: Vec<u8>| {
        properties.push(bytes);
        properties.len() as u8 | u8::from(essential) << 7
    };
    let mut items: Vec<Item> = Vec::new();
    let mut references = Vec::new();
    for image in [Some(color), alpha].into_iter().flatten() {
        let is_alpha = !items.is_empty();
        let first = items.len() as u16 + 1;
        let ispe = |size: (u32, u32)| boxed(b"ispe", &[FULL, &be(&[size.0, size.1])]);
        let mut primary = if is_alpha {
            references.extend(boxed(b"auxl", &[&[0, first as u8, 0, 1, 0, 1]]));
            let urn = b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha\0";
            vec![property(true, boxed(b"auxC", &[FULL, urn]))]
        } else {
            shown.iter().map(|b| property(true, b.clone())).collect()
        };
        let coded = [
            property(false, ispe(image.tile)),
            property(true, boxed(b"av1C", &[&[0x81, 0, 0, 0]])),
        ];
        if (image.columns, image.rows) == (1, 1) {
            primary.extend(coded);
            items.push(Item {
                kind: *b"av01",
                properties: primary,
                data: image.tiles[0].clone(),
            });
            continue;
        }
        primary.push(property(false, ispe(image.size)));
        let (width, height) = (image.size.0 as u16, image.size.1 as u16);
        items.push(Item {
            kind: *b"grid",
            properties: primary,
            data: [
                &[0, 0, image.rows - 1, image.columns - 1],
                &width.to_be_bytes()[..],
                &height.to_be_bytes(),
            ]
            .concat(),
        });
        let mut tiles = [first, image.tiles.len() as u16]
            .map(u16::to_be_bytes)
            .concat();
        for tile in &image.tiles {
            items.push(Item {
                kind: *b"av01",
                properties: coded.to_vec(),
                data: tile.clone(),
            });
            tiles.extend((items.len() as u16).to_be_bytes());
        }
        references.extend(boxed(b"dimg", &[&tiles]));
    }

    let count = (items.len() as u16).to_be_bytes();
    let with_locations = |mut at: u32| {
        // Version 1, with 32-bit offsets and lengths.
        let mut locations = [&[1, 0, 0, 0, 0x44, 0][..], &count].concat();
        let mut infos = Vec::new();
        let mut associations = be(&[items.len() as u32]);
        let mut described = Vec::new();
        for (item, id) in items.iter().zip(1u16..) {
            let id = id.to_be_bytes();
            let in_meta = item.kind == *b"grid";
            let start = if in_meta { described.len() as u32 } else { at };
            locations.extend([id[0], id[1], 0, u8::from(in_meta), 0, 0, 0, 1]);
            locations.extend(be(&[start, item.data.len() as u32]));
            if in_meta {
                described.extend(&item.data);
            } else {
                at += item.data.len() as u32;
            }
            infos.extend(boxed(
                b"infe",
                &[&[2, 0, 0, 0], &id, &[0, 0], &item.kind, &[0]],
            ));
            associations.extend([id[0], id[1], item.properties.len() as u8]);
            associations.extend(&item.properties);
        }
        let meta = [
            boxed(b"pitm", &[FULL, &[0, 1]]),
            boxed(b"iloc", &[&locations]),
            boxed(b"iinf", &[FULL, &count, &infos]),
            boxed(b"iref", &[FULL, &references]),
            boxed(
                b"iprp",
                &[
                    &boxed(b"ipco", &[&properties.concat()]),
                    &boxed(b"ipma", &[FULL, &associations]),
                ],
            ),
            boxed(b"idat", &[&described]),
        ]
        .concat();
        [
            boxed(b"ftyp", &[b"avif\0\0\0\0mif1miaf"]),
            boxed(b"meta", &[FULL, &meta]),
        ]
        .concat()
    };
    let start = with_locations(0).len() as u32 + 8;
    let data: Vec<&[u8]> = items
        .iter()
        .filter(|item| item.kind != *b"grid")
        .map(|item| &item.data[..])
        .collect();
    [with_locations(start), boxed(b"mdat", &data)].concat()
}

/// A crop of two columns and four rows on each side, a rotation and mirroring.
pub fn views((width, height): (u32, u32)) -> Vec<Vec<u8>> {
    vec![
        boxed(b"clap", &[&be(&[width - 4, 1, height - 8, 1, 0, 1, 0, 1])]),
        boxed(b"irot", &[&[1]]),
        boxed(b"imir", &[&[1]]),
    ]
}

/// The boxes of `file` that hold no others, and where their contents lie.
fn leaves(file: &[u8]) -> Vec<([u8; 4], std::ops::Range<usize>)> {
    fn walk(
        file: &[u8],
        mut at: usize,
        end: usize,
        out: &mut Vec<([u8; 4], std::ops::Range<usize>)>,
    ) {
        while at + 8 <= end {
            let size = u32::from_be_bytes(file[at..at + 4].try_into().unwrap()) as usize;
            let kind: [u8; 4] = file[at + 4..at + 8].try_into().unwrap();
            if size < 8 || at + size > end {
                return;
            }
            let skip = match &kind {
                b"meta" | b"iref" => 4,
                b"iinf" => 6,
                b"iprp" | b"ipco" => 0,
                _ => {
                    out.push((kind, at..at + size));
                    at += size;
                    continue;
                }
            };
            // The box's own size and type can change too.
            out.push((kind, at..at + 8 + skip));
            walk(file, at + 8 + skip, at + size, out);
            at += size;
        }
    }
    let mut out = Vec::new();
    walk(file, 0, file.len(), &mut out);
    out
}

/// Overwrites fields of the boxes, or cuts, repeats or drops one.
pub fn change(file: &mut Vec<u8>, random: &mut Random) -> String {
    let leaves = leaves(file);
    let mut says = String::new();
    // The coded data is changed elsewhere.
    let boxes: Vec<_> = leaves.iter().filter(|leaf| leaf.0 != *b"mdat").collect();
    if boxes.is_empty() {
        return "nothing".into();
    }
    if random.below(10) == 0 {
        // The box that held it keeps its size, so what follows is out of step.
        let (kind, range) = random.pick(&boxes);
        let bytes = file[range.clone()].to_vec();
        let kind = String::from_utf8_lossy(kind);
        if random.below(2) == 0 {
            file.splice(range.start..range.start, bytes);
            return format!("{kind} twice");
        }
        file.drain(range.clone());
        return format!("no {kind}");
    }
    for _ in 0..1 + random.below(3) {
        // Sizes, places and grids more often than their share of the bytes.
        let wanted = *random.pick(&[*b"ispe", *b"iloc", *b"idat", *b"dimg", *b"clap", *b"ipma"]);
        let chosen: Vec<_> = boxes.iter().filter(|leaf| leaf.0 == wanted).collect();
        let (kind, range) = if chosen.is_empty() || random.below(3) == 0 {
            *random.pick(&boxes)
        } else {
            **random.pick(&chosen)
        };
        let first = if random.below(8) == 0 { 0 } else { 8 };
        let range = (range.start + first).min(range.end - 1)..range.end;
        let len = [1, 1, 2, 4][random.below(4) as usize].min(range.len());
        // Fields lie at even places more often than not.
        let mut at = random.below((range.len() - len + 1) as u64) as usize;
        if len > 1 && random.below(4) != 0 {
            at &= !1;
        }
        let at = range.start + at;
        let old = file[at..at + len]
            .iter()
            .fold(0, |value, &byte| value << 8 | u32::from(byte));
        let new = random.field(Some(old), 8 * len as u32);
        file[at..at + len].copy_from_slice(&new.to_be_bytes()[4 - len..]);
        let kind = String::from_utf8_lossy(kind);
        says += &format!("{kind} at {at}: {old} to {new}; ");
    }
    says
}
