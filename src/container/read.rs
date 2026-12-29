//! Reads an AVIF file's structure: which bytes are the primary picture and
//! its alpha, how they are arranged, and what describes them. No AV1 data
//! is looked at here.
//!
//! Every size in the file is checked against the bytes the file has before
//! anything is read or reserved from it. Boxes nest to a fixed depth because
//! each level is read by its own code, never by recursion; a grid's cells
//! must be coded images, so derived images do not nest either.

use std::{
    borrow::Cow,
    collections::{BTreeMap, btree_map::Entry},
};

use super::{
    A1LX, A1OP, ALPHA_URN, ALPHA_URN_HEVC, AUXC, AUXL, AV01, AV1C, BRAND_AVIF, BRAND_AVIS, CDSC,
    CLAP, COLR, Cicp, DIMG, EXIF, FTYP, GRID, IDAT, IINF, ILOC, IMIR, INFE, IPCO, IPMA, IPRP, IREF,
    IROT, ISPE, LSEL, META, MIME, MOOV, PITM, PIXI, PREM, XMP_CONTENT_TYPE,
    bytes::{Bytes, RawBox},
};
use crate::error::{DecodeError, FourCc, Limit, Malformed, Unsupported};

/// The most items a file may describe.
const MAX_ITEMS: usize = 65_536;
/// The most data extents a file may list, over all items. An extent can
/// take no bytes at all in the file, so the file's size does not bound them.
const MAX_EXTENTS: usize = 131_072;
/// The most properties a file may hold; an association's index has 15 bits.
const MAX_PROPERTIES: usize = 32_767;
/// The most item references a file may hold, over all items.
const MAX_REFERENCES: usize = 131_072;

/// Properties that describe a picture without changing its samples. They
/// are read past even when marked essential.
const DESCRIPTIVE: [FourCc; 8] = [
    FourCc(*b"pasp"),
    FourCc(*b"clli"),
    FourCc(*b"mdcv"),
    FourCc(*b"cclv"),
    FourCc(*b"amve"),
    FourCc(*b"reve"),
    FourCc(*b"ndwt"),
    FourCc(*b"udes"),
];

/// What a file holds, borrowed from its bytes.
#[derive(Debug)]
pub(crate) struct Container<'a> {
    pub color: Image<'a>,
    pub alpha: Option<Image<'a>>,
    /// The colour is multiplied by the alpha.
    pub premultiplied: bool,
    /// The primary item's `nclx` colour description.
    pub cicp: Option<Cicp>,
    pub icc: Option<&'a [u8]>,
    /// What to do to the decoded picture, in order.
    pub transforms: Vec<Transform>,
    pub exif: Option<Cow<'a, [u8]>>,
    pub xmp: Option<Cow<'a, [u8]>>,
}

/// One picture: a single coded image, or a grid of them.
#[derive(Debug)]
pub(crate) struct Image<'a> {
    pub width: u32,
    pub height: u32,
    /// Cells in a row; 1 for a single coded image.
    pub columns: u32,
    /// The distinct coded images.
    pub coded: Vec<CodedImage<'a>>,
    /// For each cell, row by row, the coded image it shows.
    pub cells: Vec<usize>,
}

/// One AV1 item.
#[derive(Debug)]
pub(crate) struct CodedImage<'a> {
    pub data: ItemData<'a>,
    /// The size its `ispe` property declares.
    pub width: u32,
    pub height: u32,
    /// The bit depths its `pixi` property declares, one per channel.
    pub depths: &'a [u8],
}

impl Image<'_> {
    /// The size of all cells together, which a grid's picture is cut from.
    pub fn canvas(&self) -> (u64, u64) {
        let columns = u64::from(self.columns);
        let rows = (self.cells.len() as u64).div_ceil(columns);
        let (width, height) = self
            .coded
            .first()
            .map_or((0, 0), |tile| (tile.width, tile.height));
        (columns * u64::from(width), rows * u64::from(height))
    }
}

impl<'a> CodedImage<'a> {
    /// What tells this image from the others of a grid: where each piece of its
    /// data lies, not the bytes in it, and what the container says of it.
    fn identity(&self) -> impl Ord + use<'a> {
        let pieces = self.data.pieces.iter();
        let pieces: Vec<_> = pieces.map(|piece| (piece.as_ptr(), piece.len())).collect();
        (pieces, self.width, self.height, self.depths)
    }
}

/// An item's bytes: one or more pieces of the file.
#[derive(Debug)]
pub(crate) struct ItemData<'a> {
    pieces: Vec<&'a [u8]>,
    len: usize,
}

impl<'a> ItemData<'a> {
    /// The item's bytes where they are in the file.
    pub fn pieces(&self) -> &[&'a [u8]] {
        &self.pieces
    }

    /// The item's bytes, copied together only when they are in pieces.
    pub fn joined(&self) -> Result<Cow<'a, [u8]>, DecodeError> {
        if let [piece] = self.pieces[..] {
            return Ok(Cow::Borrowed(piece));
        }
        self.copied().map(Cow::Owned)
    }

    /// The bytes that [`Self::joined`] copies.
    pub fn copy_len(&self) -> usize {
        if self.pieces.len() == 1 { 0 } else { self.len }
    }

    /// The item's bytes in a buffer of their own. `len` is at most the
    /// file's length.
    pub fn copied(&self) -> Result<Vec<u8>, DecodeError> {
        let mut out = Vec::new();
        out.try_reserve_exact(self.len)
            .map_err(|_| DecodeError::OutOfMemory)?;
        for piece in &self.pieces {
            out.extend_from_slice(piece);
        }
        Ok(out)
    }
}

/// A change a file asks for between the coded picture and the shown one,
/// from its `clap`, `irot` and `imir` properties.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Transform {
    /// Only this part of the picture is shown, in whole luma samples.
    Crop {
        /// Columns cut off on the left.
        left: u32,
        /// Rows cut off at the top.
        top: u32,
        /// Columns kept.
        width: u32,
        /// Rows kept.
        height: u32,
    },
    /// The picture is turned anticlockwise.
    Rotate(Rotation),
    /// The top and bottom change places.
    FlipVertical,
    /// The left and right change places.
    FlipHorizontal,
}

/// How far [`Transform::Rotate`] turns a picture, anticlockwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Rotation {
    /// 90 degrees anticlockwise.
    Quarter,
    /// 180 degrees.
    Half,
    /// 270 degrees anticlockwise, which is 90 degrees clockwise.
    ThreeQuarters,
}

impl Rotation {
    /// The number of quarter turns anticlockwise: 1, 2 or 3.
    pub const fn quarter_turns(self) -> u8 {
        match self {
            Self::Quarter => 1,
            Self::Half => 2,
            Self::ThreeQuarters => 3,
        }
    }

    /// `None` when `turns` leaves the picture as it is.
    pub(crate) fn from_quarter_turns(turns: u8) -> Option<Self> {
        match turns % 4 {
            1 => Some(Self::Quarter),
            2 => Some(Self::Half),
            3 => Some(Self::ThreeQuarters),
            _ => None,
        }
    }
}

/// Reads a file's structure.
pub(crate) fn read(data: &[u8]) -> Result<Container<'_>, DecodeError> {
    let meta = match find_meta(data)? {
        TopLevel::Meta(meta) => Meta::read(meta, data)?,
        TopLevel::SequenceOnly => return Err(Unsupported::ImageSequence.into()),
        TopLevel::Neither => return Err(Malformed::MissingBox(META).into()),
    };
    meta.container()
}

enum TopLevel<'a> {
    Meta(RawBox<'a>),
    /// A movie box and no `meta`.
    SequenceOnly,
    Neither,
}

fn find_meta(data: &[u8]) -> Result<TopLevel<'_>, DecodeError> {
    let mut file = Bytes::file(data);
    // Bytes that do not open with a file type box are some other format,
    // whatever they say about sizes.
    if data.get(4..8) != Some(&FTYP.0[..]) {
        return Err(DecodeError::NotAvif);
    }
    let Some(ftyp) = file.next_box()? else {
        return Err(DecodeError::NotAvif);
    };
    let mut brands = ftyp.bytes();
    let major = brands.four_cc()?;
    brands.u32()?; // minor_version
    let is_avif = |brand: FourCc| brand == BRAND_AVIF || brand == BRAND_AVIS;
    let (compatible, _) = brands.rest().as_chunks::<4>();
    if !is_avif(major) && !compatible.iter().any(|&brand| is_avif(FourCc(brand))) {
        return Err(DecodeError::NotAvif);
    }
    let mut meta = None;
    let mut movie = false;
    while let Some(found) = file.next_box()? {
        if found.kind == META {
            set_once(&mut meta, found)?;
        }
        movie |= found.kind == MOOV;
    }
    Ok(match meta {
        Some(meta) => TopLevel::Meta(meta),
        None if movie => TopLevel::SequenceOnly,
        None => TopLevel::Neither,
    })
}

fn set_once<'a>(slot: &mut Option<RawBox<'a>>, found: RawBox<'a>) -> Result<(), DecodeError> {
    if slot.replace(found).is_some() {
        return Err(Malformed::DuplicateBox(found.kind).into());
    }
    Ok(())
}

/// An entry of the item information box.
struct ItemInfo<'a> {
    kind: FourCc,
    protected: bool,
    /// For a `mime` item.
    content_type: &'a [u8],
}

/// An entry of the item location box.
struct Location {
    construction: u8,
    external: bool,
    base: u64,
    /// Offset from `base`, and length.
    extents: Vec<(u64, u64)>,
}

struct Association {
    /// One-based; zero means no property.
    index: u16,
    essential: bool,
}

struct Reference {
    kind: FourCc,
    from: u32,
    to: Vec<u32>,
}

/// The `meta` box, taken apart but not yet followed.
struct Meta<'a> {
    file: &'a [u8],
    idat: &'a [u8],
    primary: Option<u32>,
    items: BTreeMap<u32, ItemInfo<'a>>,
    locations: BTreeMap<u32, Location>,
    references: Vec<Reference>,
    properties: Vec<RawBox<'a>>,
    associations: BTreeMap<u32, Vec<Association>>,
}

impl<'a> Meta<'a> {
    fn read(meta: RawBox<'a>, file: &'a [u8]) -> Result<Self, DecodeError> {
        let (_, _, mut body) = meta.versioned(0)?;
        let [mut pitm, mut iloc, mut iinf, mut iref, mut iprp, mut idat] = [None; 6];
        while let Some(found) = body.next_box()? {
            let slot = match found.kind {
                PITM => &mut pitm,
                ILOC => &mut iloc,
                IINF => &mut iinf,
                IREF => &mut iref,
                IPRP => &mut iprp,
                IDAT => &mut idat,
                _ => continue,
            };
            set_once(slot, found)?;
        }
        let required = |slot: Option<RawBox<'a>>, kind| slot.ok_or(Malformed::MissingBox(kind));
        let mut read = Self {
            file,
            idat: idat.map_or(&[], |found| found.body),
            primary: pitm.map(read_pitm).transpose()?,
            items: BTreeMap::new(),
            locations: BTreeMap::new(),
            references: Vec::new(),
            properties: Vec::new(),
            associations: BTreeMap::new(),
        };
        read.read_iinf(required(iinf, IINF)?)?;
        read.read_iloc(required(iloc, ILOC)?)?;
        read.read_iprp(required(iprp, IPRP)?)?;
        if let Some(iref) = iref {
            read.read_iref(iref)?;
        }
        Ok(read)
    }

    fn read_iinf(&mut self, iinf: RawBox<'a>) -> Result<(), DecodeError> {
        let (version, _, mut body) = iinf.versioned(1)?;
        let count = body.u16_or_u32(version > 0)?;
        for _ in 0..count {
            let Some(entry) = body.next_box()? else {
                return Err(DecodeError::Truncated { within: Some(IINF) });
            };
            if entry.kind != INFE {
                continue;
            }
            let (version, _, mut entry) = entry.versioned(3)?;
            if version < 2 {
                // The older forms carry no item type, so none of them is an
                // image, Exif or XMP item.
                continue;
            }
            let id = entry.u16_or_u32(version > 2)?;
            let protected = entry.u16()? != 0;
            let kind = entry.four_cc()?;
            entry.string(); // item_name
            let content_type = if kind == MIME { entry.string() } else { &[] };
            if self.items.len() == MAX_ITEMS {
                return Err(DecodeError::TooMany(Limit::Items));
            }
            let info = ItemInfo {
                kind,
                protected,
                content_type,
            };
            if self.items.insert(id, info).is_some() {
                return Err(Malformed::DuplicateItem(id).into());
            }
        }
        Ok(())
    }

    fn read_iloc(&mut self, iloc: RawBox<'a>) -> Result<(), DecodeError> {
        let (version, _, mut body) = iloc.versioned(2)?;
        let [sizes, more_sizes] = body.array()?;
        let width = |bits: u8| match bits {
            0 | 4 | 8 => Ok(bits),
            other => Err(Malformed::FieldWidth(other)),
        };
        let offset_width = width(sizes >> 4)?;
        let length_width = width(sizes & 15)?;
        let base_width = width(more_sizes >> 4)?;
        // Version 0 leaves these bits reserved.
        let index_width = if version == 0 {
            0
        } else {
            width(more_sizes & 15)?
        };
        let number = |body: &mut Bytes<'a>, width: u8| match width {
            0 => Ok(0),
            4 => body.u32().map(u64::from),
            _ => body.u64(),
        };
        let count = body.u16_or_u32(version > 1)?;
        let mut total_extents = 0;
        for _ in 0..count {
            let id = body.u16_or_u32(version > 1)?;
            let construction = if version == 0 {
                0
            } else {
                (body.u16()? & 15) as u8
            };
            let external = body.u16()? != 0;
            let base = number(&mut body, base_width)?;
            let extent_count = usize::from(body.u16()?);
            total_extents += extent_count;
            if total_extents > MAX_EXTENTS {
                return Err(DecodeError::TooMany(Limit::Extents));
            }
            let mut extents = Vec::with_capacity(extent_count);
            for _ in 0..extent_count {
                number(&mut body, index_width)?;
                let offset = number(&mut body, offset_width)?;
                let length = number(&mut body, length_width)?;
                extents.push((offset, length));
            }
            if self.locations.len() == MAX_ITEMS {
                return Err(DecodeError::TooMany(Limit::Items));
            }
            let location = Location {
                construction,
                external,
                base,
                extents,
            };
            if self.locations.insert(id, location).is_some() {
                return Err(Malformed::DuplicateItem(id).into());
            }
        }
        Ok(())
    }

    fn read_iref(&mut self, iref: RawBox<'a>) -> Result<(), DecodeError> {
        let (version, _, mut body) = iref.versioned(1)?;
        let wide = version > 0;
        let mut total = 0;
        while let Some(reference) = body.next_box()? {
            let mut targets = reference.bytes();
            let from = targets.u16_or_u32(wide)?;
            let count = usize::from(targets.u16()?);
            total += count.max(1);
            if total > MAX_REFERENCES {
                return Err(DecodeError::TooMany(Limit::References));
            }
            if ![AUXL, CDSC, DIMG, PREM].contains(&reference.kind) {
                continue;
            }
            let to = (0..count)
                .map(|_| targets.u16_or_u32(wide))
                .collect::<Result<_, _>>()?;
            self.references.push(Reference {
                kind: reference.kind,
                from,
                to,
            });
        }
        Ok(())
    }

    fn read_iprp(&mut self, iprp: RawBox<'a>) -> Result<(), DecodeError> {
        let mut body = iprp.bytes();
        let mut ipco = None;
        while let Some(found) = body.next_box()? {
            match found.kind {
                IPCO => set_once(&mut ipco, found)?,
                // There may be several, each for other items.
                IPMA => self.read_ipma(found)?,
                _ => {}
            }
        }
        let mut properties = ipco.ok_or(Malformed::MissingBox(IPCO))?.bytes();
        while let Some(property) = properties.next_box()? {
            if self.properties.len() == MAX_PROPERTIES {
                return Err(DecodeError::TooMany(Limit::Properties));
            }
            self.properties.push(property);
        }
        Ok(())
    }

    fn read_ipma(&mut self, ipma: RawBox<'a>) -> Result<(), DecodeError> {
        let (version, flags, mut body) = ipma.versioned(1)?;
        let wide_index = flags & 1 != 0;
        let count = body.u32()?;
        for _ in 0..count {
            let id = body.u16_or_u32(version > 0)?;
            let associations = (0..body.u8()?)
                .map(|_| {
                    Ok(if wide_index {
                        let value = body.u16()?;
                        Association {
                            index: value & 0x7FFF,
                            essential: value & 0x8000 != 0,
                        }
                    } else {
                        let value = body.u8()?;
                        Association {
                            index: u16::from(value & 0x7F),
                            essential: value & 0x80 != 0,
                        }
                    })
                })
                .collect::<Result<_, DecodeError>>()?;
            if self.associations.len() == MAX_ITEMS {
                return Err(DecodeError::TooMany(Limit::Items));
            }
            if self.associations.insert(id, associations).is_some() {
                return Err(Malformed::DuplicateItem(id).into());
            }
        }
        Ok(())
    }

    /// Follows the primary item to everything that belongs to it.
    fn container(&self) -> Result<Container<'a>, DecodeError> {
        let primary = self.primary.ok_or(Malformed::MissingBox(PITM))?;
        let described = self.describe(primary)?;
        let color = self.image(primary, &described)?;

        let alphas = self.alphas()?;
        let alpha_id = alphas.get(&primary).copied();
        let alpha = match alpha_id {
            Some(id) => Some(self.image(id, &self.describe(id)?)?),
            None => self.tile_alpha(primary, &color, &alphas)?,
        };
        if alpha
            .as_ref()
            .is_some_and(|alpha| (alpha.width, alpha.height) != (color.width, color.height))
        {
            return Err(Malformed::AlphaSize.into());
        }
        let premultiplied = self
            .references
            .iter()
            .any(|r| r.kind == PREM && r.from == primary && alpha.is_some());

        // Metadata that is missing, empty or damaged does not stop the picture.
        let metadata = |wanted: &dyn Fn(&ItemInfo<'a>) -> bool| {
            self.references
                .iter()
                .filter(|r| r.kind == CDSC && r.to.contains(&primary))
                .find(|r| self.items.get(&r.from).is_some_and(wanted))
                .and_then(|r| self.data(r.from).ok()?.joined().ok())
        };
        let exif = metadata(&|item| item.kind == EXIF);
        let xmp = metadata(&|item| item.kind == MIME && item.content_type == XMP_CONTENT_TYPE);
        Ok(Container {
            color,
            alpha,
            premultiplied,
            cicp: described.cicp,
            icc: described.icc.filter(|icc| !icc.is_empty()),
            transforms: described.transforms,
            exif,
            xmp,
        })
    }

    /// Alpha pictures by the item they belong to. The first one listed for an
    /// item counts.
    fn alphas(&self) -> Result<BTreeMap<u32, u32>, DecodeError> {
        let mut alphas = BTreeMap::new();
        // An item may refer to others many times; it is looked at once.
        let mut known = BTreeMap::new();
        for reference in self.references.iter().filter(|r| r.kind == AUXL) {
            let is_alpha = match known.entry(reference.from) {
                Entry::Occupied(entry) => *entry.get(),
                Entry::Vacant(entry) => *entry.insert(self.is_alpha(reference.from)?),
            };
            if is_alpha {
                for &to in &reference.to {
                    alphas.entry(to).or_insert(reference.from);
                }
            }
        }
        Ok(alphas)
    }

    /// The alpha of a grid whose tiles each have an alpha picture of their
    /// own, instead of the grid having one.
    fn tile_alpha(
        &self,
        primary: u32,
        color: &Image<'a>,
        alphas: &BTreeMap<u32, u32>,
    ) -> Result<Option<Image<'a>>, DecodeError> {
        let Some(tiles) = self.grid_tiles(primary) else {
            return Ok(None);
        };
        if !tiles.iter().any(|tile| alphas.contains_key(tile)) {
            return Ok(None);
        }
        let alpha_tiles = tiles
            .iter()
            .map(|tile| alphas.get(tile).copied())
            .collect::<Option<Vec<_>>>()
            .ok_or(Malformed::GridCells)?;
        self.tiled(color.width, color.height, color.columns, &alpha_tiles)
            .map(Some)
    }

    fn is_alpha(&self, id: u32) -> Result<bool, DecodeError> {
        for association in self.associations.get(&id).into_iter().flatten() {
            if let Some(property) = self.property(association)?
                && property.kind == AUXC
            {
                let (_, _, body) = property.versioned(0)?;
                return Ok(names_alpha(body.rest()));
            }
        }
        Ok(false)
    }

    fn property(&self, association: &Association) -> Result<Option<RawBox<'a>>, DecodeError> {
        let Some(at) = association.index.checked_sub(1) else {
            return Ok(None);
        };
        match self.properties.get(usize::from(at)) {
            Some(property) => Ok(Some(*property)),
            None => Err(Malformed::PropertyIndex(association.index).into()),
        }
    }

    /// The images a grid is made of, row by row; `None` for an item that is
    /// not a grid or refers to none.
    fn grid_tiles(&self, id: u32) -> Option<&[u32]> {
        self.items.get(&id).filter(|item| item.kind == GRID)?;
        self.references
            .iter()
            .find(|r| r.kind == DIMG && r.from == id)
            .map(|r| &r.to[..])
    }

    /// The picture of an image item: a coded image, or a grid of them.
    fn image(&self, id: u32, described: &Described<'a>) -> Result<Image<'a>, DecodeError> {
        let item = self.items.get(&id).ok_or(Malformed::MissingItem(id))?;
        match item.kind {
            AV01 => {
                let coded = self.coded(id, described)?;
                Ok(Image {
                    width: coded.width,
                    height: coded.height,
                    columns: 1,
                    coded: vec![coded],
                    cells: vec![0],
                })
            }
            GRID => {
                let grid = Grid::read(&self.data(id)?.joined()?)?;
                let size = described.size.ok_or(Malformed::MissingProperty(ISPE))?;
                if size != (grid.width, grid.height) {
                    return Err(Malformed::ImageSize.into());
                }
                let tiles = self.grid_tiles(id).ok_or(Malformed::GridCells)?;
                if tiles.len() as u64 != u64::from(grid.columns) * u64::from(grid.rows) {
                    return Err(Malformed::GridCells.into());
                }
                self.tiled(grid.width, grid.height, grid.columns, tiles)
            }
            other => Err(Unsupported::ItemType(other).into()),
        }
    }

    /// A grid picture of the coded images `tiles`, each read once however
    /// many cells show it, and however many items have the same data.
    fn tiled(
        &self,
        width: u32,
        height: u32,
        columns: u32,
        tiles: &[u32],
    ) -> Result<Image<'a>, DecodeError> {
        let mut coded = Vec::new();
        let mut known = BTreeMap::new();
        let mut known_data = BTreeMap::new();
        let mut len = 0usize;
        let mut cells = Vec::with_capacity(tiles.len());
        for &tile in tiles {
            let at = match known.entry(tile) {
                Entry::Occupied(entry) => *entry.get(),
                Entry::Vacant(entry) => {
                    let item = self.items.get(&tile).ok_or(Malformed::MissingItem(tile))?;
                    if item.kind != AV01 {
                        return Err(Unsupported::ItemType(item.kind).into());
                    }
                    let image = self.coded(tile, &self.describe(tile)?)?;
                    let at = match known_data.entry(image.identity()) {
                        Entry::Occupied(same) => *same.get(),
                        Entry::Vacant(new) => {
                            // Data may overlap without being the same. All of
                            // it is held to the size of the file, so that the
                            // work on the tiles is too. Tiles that share
                            // nothing cannot add up to more. Nor can those that
                            // have their sequence header in common: the boxes
                            // take some 50 bytes for each tile, more than the
                            // header of a still does.
                            len = len.saturating_add(image.data.len);
                            if len > self.file.len() {
                                return Err(Malformed::ItemData(tile).into());
                            }
                            coded.push(image);
                            *new.insert(coded.len() - 1)
                        }
                    };
                    *entry.insert(at)
                }
            };
            cells.push(at);
        }
        let rows = tiles.len().div_ceil(columns.max(1) as usize) as u64;
        let Some(first) = coded.first() else {
            return Err(Malformed::GridCells.into());
        };
        let tile = (first.width, first.height);
        if coded.iter().any(|c| (c.width, c.height) != tile) {
            return Err(Malformed::GridTiles.into());
        }
        // The tiles cover the picture and no row or column of them lies
        // wholly outside it. The smallest tile MIAF allows has 64 pixels a
        // side, which bounds how many there are for a picture's size.
        let covers = |tile: u32, count: u64, picture: u32| {
            let (tile, picture) = (u64::from(tile), u64::from(picture));
            tile >= 64 && tile * count >= picture && tile * (count - 1) < picture
        };
        if !covers(tile.0, u64::from(columns), width) || !covers(tile.1, rows, height) {
            return Err(Malformed::GridCoverage.into());
        }
        Ok(Image {
            width,
            height,
            columns,
            coded,
            cells,
        })
    }

    fn coded(&self, id: u32, described: &Described<'a>) -> Result<CodedImage<'a>, DecodeError> {
        if !described.av1_config {
            return Err(Malformed::MissingProperty(AV1C).into());
        }
        let (width, height) = described.size.ok_or(Malformed::MissingProperty(ISPE))?;
        Ok(CodedImage {
            data: self.data(id)?,
            width,
            height,
            depths: described.depths,
        })
    }

    /// Where an item's bytes are.
    fn data(&self, id: u32) -> Result<ItemData<'a>, DecodeError> {
        if self.items.get(&id).is_some_and(|item| item.protected) {
            return Err(Unsupported::ProtectedItem.into());
        }
        let location = self.locations.get(&id).ok_or(Malformed::EmptyItem(id))?;
        if location.external {
            return Err(Unsupported::ExternalData.into());
        }
        let source = match location.construction {
            0 => self.file,
            1 => self.idat,
            other => return Err(Unsupported::ConstructionMethod(other).into()),
        };
        let out_of_bounds = || DecodeError::from(Malformed::ItemData(id));
        let single = location.extents.len() == 1;
        let mut len = 0usize;
        let pieces = location
            .extents
            .iter()
            .map(|&(offset, length)| {
                let start = location
                    .base
                    .checked_add(offset)
                    .and_then(|start| usize::try_from(start).ok())
                    .ok_or_else(out_of_bounds)?;
                let from_start = source.get(start..).ok_or_else(out_of_bounds)?;
                // A single extent without a length, or with one of 0, runs to
                // the end, whatever the item is (ISO/IEC 14496-12, 8.11.3).
                let piece = if single && length == 0 {
                    from_start
                } else {
                    usize::try_from(length)
                        .ok()
                        .and_then(|length| from_start.get(..length))
                        .ok_or_else(out_of_bounds)?
                };
                // Extents may overlap, so their sum is held to the size of
                // what they are taken from.
                len = len.saturating_add(piece.len());
                if len > source.len() {
                    return Err(out_of_bounds());
                }
                Ok(piece)
            })
            .collect::<Result<Vec<_>, DecodeError>>()?;
        if len == 0 {
            return Err(Malformed::EmptyItem(id).into());
        }
        Ok(ItemData { pieces, len })
    }

    /// Reads the properties of an image item.
    fn describe(&self, id: u32) -> Result<Described<'a>, DecodeError> {
        let mut described = Described::default();
        for association in self.associations.get(&id).into_iter().flatten() {
            if let Some(property) = self.property(association)? {
                described.add(property, association.essential)?;
            }
        }
        // A crop is measured from the centre of the picture it is applied
        // to, so it waits for the size.
        if let Some((width, height)) = described.size {
            described.resolve_transforms(width, height)?;
        }
        Ok(described)
    }
}

/// Whether the type in an `auxC` property, which ends with a zero or with the
/// box, is one of those of alpha. No more of it is looked at than they are long.
fn names_alpha(body: &[u8]) -> bool {
    [ALPHA_URN, ALPHA_URN_HEVC].iter().any(|urn| {
        body.strip_prefix(*urn)
            .is_some_and(|rest| matches!(rest.first(), None | Some(0)))
    })
}

fn read_pitm(pitm: RawBox<'_>) -> Result<u32, DecodeError> {
    let (version, _, mut body) = pitm.versioned(1)?;
    body.u16_or_u32(version > 0)
}

/// A `grid` item's data.
struct Grid {
    columns: u32,
    rows: u32,
    width: u32,
    height: u32,
}

impl Grid {
    fn read(data: &[u8]) -> Result<Self, DecodeError> {
        let mut bytes = RawBox {
            kind: GRID,
            body: data,
        }
        .bytes();
        let [version, flags, rows, columns] = bytes.array()?;
        if version != 0 {
            return Err(Unsupported::BoxVersion {
                kind: GRID,
                version,
            }
            .into());
        }
        let wide = flags & 1 != 0;
        let width = bytes.u16_or_u32(wide)?;
        let height = bytes.u16_or_u32(wide)?;
        if width == 0 || height == 0 {
            return Err(Malformed::Grid.into());
        }
        Ok(Self {
            columns: u32::from(columns) + 1,
            rows: u32::from(rows) + 1,
            width,
            height,
        })
    }
}

/// A `clap` property's fields, not yet applied to a picture.
#[derive(Clone, Copy)]
struct CleanAperture {
    width: (u32, u32),
    height: (u32, u32),
    horizontal: (i32, u32),
    vertical: (i32, u32),
}

impl CleanAperture {
    /// The first pixel and the length of the crop along one side `full`
    /// pixels long. The crop's centre lies `offset` from the picture's.
    fn side(full: u32, length: (u32, u32), offset: (i32, u32)) -> Result<(u32, u32), DecodeError> {
        let bad = || DecodeError::from(Malformed::PropertyValue(CLAP));
        let cut = length.0.checked_div(length.1).ok_or_else(bad)?;
        if !length.0.is_multiple_of(length.1) {
            return Err(Unsupported::FractionalCrop.into());
        }
        if offset.1 == 0 || cut == 0 {
            return Err(bad());
        }
        // start = offset + (full - cut) / 2, over a common denominator.
        let below = 2 * i128::from(offset.1);
        let above =
            2 * i128::from(offset.0) + (i128::from(full) - i128::from(cut)) * i128::from(offset.1);
        if above % below != 0 {
            return Err(Unsupported::FractionalCrop.into());
        }
        let start = above / below;
        if start < 0 || start + i128::from(cut) > i128::from(full) {
            return Err(Malformed::Crop.into());
        }
        Ok((start as u32, cut))
    }

    fn on(self, width: u32, height: u32) -> Result<Transform, DecodeError> {
        let (left, cut_width) = Self::side(width, self.width, self.horizontal)?;
        let (top, cut_height) = Self::side(height, self.height, self.vertical)?;
        Ok(Transform::Crop {
            left,
            top,
            width: cut_width,
            height: cut_height,
        })
    }
}

/// A transform as its property states it.
#[derive(Clone, Copy)]
enum Step {
    Crop(CleanAperture),
    Ready(Transform),
}

/// What an image item's properties say.
#[derive(Default)]
struct Described<'a> {
    size: Option<(u32, u32)>,
    av1_config: bool,
    depths: &'a [u8],
    cicp: Option<Cicp>,
    icc: Option<&'a [u8]>,
    steps: Vec<Step>,
    transforms: Vec<Transform>,
}

impl<'a> Described<'a> {
    fn add(&mut self, property: RawBox<'a>, essential: bool) -> Result<(), DecodeError> {
        let kind = property.kind;
        let bad = || DecodeError::from(Malformed::PropertyValue(kind));
        let twice = |already: bool| {
            if already {
                Err(DecodeError::from(Malformed::DuplicateProperty(kind)))
            } else {
                Ok(())
            }
        };
        match kind {
            ISPE => {
                twice(self.size.is_some())?;
                let (_, _, mut body) = property.versioned(0)?;
                let size = (body.u32()?, body.u32()?);
                if size.0 == 0 || size.1 == 0 {
                    return Err(bad());
                }
                self.size = Some(size);
            }
            AV1C => {
                twice(self.av1_config)?;
                // The sequence header repeats everything else in here.
                let [marker_and_version, ..] = property.bytes().array::<4>()?;
                if marker_and_version != 0x81 {
                    return Err(bad());
                }
                self.av1_config = true;
            }
            PIXI => {
                twice(!self.depths.is_empty())?;
                let (_, _, mut body) = property.versioned(0)?;
                let channels = body.u8()?;
                self.depths = body.take(usize::from(channels))?;
            }
            COLR => {
                let mut body = property.bytes();
                match &body.array::<4>()? {
                    b"nclx" => {
                        twice(self.cicp.is_some())?;
                        self.cicp = Some(Cicp {
                            primaries: body.u16()?,
                            transfer: body.u16()?,
                            matrix: body.u16()?,
                            full_range: body.u8()? & 0x80 != 0,
                        });
                    }
                    b"rICC" | b"prof" => {
                        twice(self.icc.is_some())?;
                        self.icc = Some(body.rest());
                    }
                    _ => {}
                }
            }
            CLAP => {
                let mut body = property.bytes();
                let width = (body.u32()?, body.u32()?);
                let height = (body.u32()?, body.u32()?);
                let horizontal = (body.u32()? as i32, body.u32()?);
                let vertical = (body.u32()? as i32, body.u32()?);
                self.steps.push(Step::Crop(CleanAperture {
                    width,
                    height,
                    horizontal,
                    vertical,
                }));
            }
            IROT => {
                let turns = property.bytes().u8()? & 3;
                if let Some(rotation) = Rotation::from_quarter_turns(turns) {
                    self.steps.push(Step::Ready(Transform::Rotate(rotation)));
                }
            }
            IMIR => {
                let axis = property.bytes().u8()? & 1;
                self.steps.push(Step::Ready(if axis == 0 {
                    Transform::FlipVertical
                } else {
                    Transform::FlipHorizontal
                }));
            }
            A1OP => {
                let point = property.bytes().u8()?;
                if point != 0 {
                    return Err(Unsupported::OperatingPoint(point).into());
                }
            }
            A1LX | LSEL => return Err(Unsupported::Layered.into()),
            _ if essential && kind != AUXC && !DESCRIPTIVE.contains(&kind) => {
                return Err(Unsupported::EssentialProperty(kind).into());
            }
            _ => {}
        }
        Ok(())
    }

    /// Turns the steps into transforms, following the picture's size
    /// through them.
    fn resolve_transforms(&mut self, mut width: u32, mut height: u32) -> Result<(), DecodeError> {
        for step in std::mem::take(&mut self.steps) {
            let transform = match step {
                Step::Crop(crop) => crop.on(width, height)?,
                Step::Ready(transform) => transform,
            };
            match transform {
                Transform::Crop {
                    width: cut_width,
                    height: cut_height,
                    ..
                } => (width, height) = (cut_width, cut_height),
                Transform::Rotate(Rotation::Quarter | Rotation::ThreeQuarters) => {
                    (width, height) = (height, width);
                }
                Transform::Rotate(Rotation::Half)
                | Transform::FlipVertical
                | Transform::FlipHorizontal => {}
            }
            self.transforms.push(transform);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_types_of_alpha_name_alpha() {
        for urn in [ALPHA_URN, ALPHA_URN_HEVC] {
            assert!(names_alpha(urn), "a type may end with its box");
            assert!(names_alpha(&[urn, &[0]].concat()));
            // What follows the type is of no concern here.
            assert!(names_alpha(&[urn, b"\0subtype"].concat()));
            assert!(!names_alpha(&[urn, b"2\0"].concat()));
            assert!(!names_alpha(&[urn, &[b'x'; 5000]].concat()));
            assert!(!names_alpha(&urn[..urn.len() - 1]));
            assert!(!names_alpha(&[&[0], urn].concat()));
        }
        assert!(!names_alpha(&[]));
        assert!(!names_alpha(b"urn:other\0"));
        assert!(!names_alpha(&[b'u'; 5000]));
    }
}
