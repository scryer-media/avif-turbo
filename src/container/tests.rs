//! The reader against files built here byte by byte. The items' contents are
//! plain text: nothing in this module looks at AV1 data.

use super::*;
use crate::{
    av1::SequenceHeader,
    error::{DecodeError, Limit, Malformed, Unsupported},
    testing::{
        Item, TestFile, alpha_type, av1c, be32, boxed, extents_of, full, grid, ispe, nclx, pixi,
        share_data,
    },
};

fn joined(image: &CodedImage<'_>) -> Vec<u8> {
    image.data.joined().unwrap().into_owned()
}

fn refusal(file: &[u8]) -> DecodeError {
    read(file).expect_err("the file is refused")
}

fn picture() -> Item {
    Item::av1(7, b"picture", 40, 30)
}

fn clap(fields: [i32; 8]) -> Vec<u8> {
    boxed(CLAP, &be32(&fields.map(|field| field as u32)))
}

/// A 40x30 picture with alpha for the writer: 8-bit 4:4:4 over luma alone.
fn still(exif: Option<&[u8]>) -> Still<'_> {
    let color = SequenceHeader {
        profile: 1,
        level: 31,
        high_tier: false,
        width: 40,
        height: 30,
        bit_depth: 8,
        monochrome: false,
        subsampling: (false, false),
        chroma_sample_position: 0,
        cicp: Cicp::new(1, 13, 6, true),
        layered: false,
    };
    let alpha = SequenceHeader {
        profile: 0,
        monochrome: true,
        subsampling: (true, true),
        ..color
    };
    Still {
        width: 40,
        height: 30,
        color,
        alpha: Some(Coded {
            data: b"alpha",
            header: alpha,
        }),
        cicp: None,
        icc: None,
        exif,
        xmp: None,
    }
}

#[test]
fn a_file_with_everything_reads_back() {
    let plain = still(Some(b"II\x2A\0tiff"));
    let mut deep = plain;
    deep.color.bit_depth = 12;
    deep.color.chroma_sample_position = 2;
    deep.color.high_tier = true;
    let alpha = deep.alpha.as_mut().unwrap();
    alpha.header.bit_depth = 10;
    let file = write(
        &Still {
            cicp: Some(Cicp::new(9, 16, 300, false)),
            icc: Some(b"profile"),
            xmp: Some(b"<x:xmpmeta/>"),
            ..deep
        },
        b"colour".to_vec(),
    )
    .unwrap();
    let read = read(&file).unwrap();
    assert_eq!(joined(&read.color.coded[0]), b"colour");
    assert_eq!(read.color.coded[0].depths, [12; 3]);
    let alpha = read.alpha.unwrap();
    assert_eq!(joined(&alpha.coded[0]), b"alpha");
    assert_eq!(alpha.coded[0].depths, [10]);
    assert_eq!(read.cicp, Some(Cicp::new(9, 16, 300, false)));
    assert_eq!(read.icc, Some(&b"profile"[..]));
    assert_eq!(read.xmp.as_deref(), Some(&b"<x:xmpmeta/>"[..]));
    assert_eq!(exif_tiff(&read.exif.unwrap()), Some(&b"II\x2A\0tiff"[..]));
    // Tier, two depth flags and the chroma position, in the colour's av1C.
    let at = file.windows(4).position(|w| w == b"av1C").unwrap();
    assert_eq!(file[at + 4..at + 8], [0x81, 0x3F, 0xE2, 0]);
}

#[test]
fn a_written_file_reads_back() {
    let tiff = b"II\x2A\0\x08\0\0\0metadata";
    let file = write(&still(Some(tiff)), b"colour".to_vec()).unwrap();
    let read = read(&file).unwrap();
    assert_eq!((read.color.width, read.color.height), (40, 30));
    assert_eq!(joined(&read.color.coded[0]), b"colour");
    assert_eq!(read.color.coded[0].depths, [8, 8, 8]);
    let alpha = read.alpha.unwrap();
    assert_eq!(joined(&alpha.coded[0]), b"alpha");
    assert_eq!(alpha.coded[0].depths, [8]);
    assert!(!read.premultiplied);
    assert_eq!(exif_tiff(&read.exif.unwrap()), Some(&tiff[..]));
    assert_eq!((read.cicp, read.icc, read.xmp), (None, None, None));
    assert_eq!(read.transforms, []);
}

#[test]
fn a_file_cut_anywhere_is_refused() {
    let written = write(&still(Some(b"exif")), b"colour".to_vec()).unwrap();
    let built = TestFile {
        items: vec![picture().with(nclx(6, true), false)],
        references: Vec::new(),
    }
    .build();
    for file in [written, built] {
        assert!(read(&file).is_ok());
        for len in 0..file.len() {
            assert!(read(&file[..len]).is_err(), "cut at {len}");
        }
    }
}

/// Every byte of a file set to each of several values: refused or read, but
/// never a panic.
#[test]
fn a_file_with_any_byte_changed_never_panics() {
    let tiles = TestFile {
        items: vec![
            Item {
                in_idat: true,
                ..Item::new(1, GRID, &grid(1, 2, 100, 64)).with(ispe(100, 64), false)
            },
            Item::av1(2, b"left", 64, 64),
            Item::av1(3, b"right", 64, 64),
            Item::av1(4, b"alpha", 100, 64).with(alpha_type(), true),
        ],
        references: Vec::new(),
    }
    .refer(DIMG, 1, &[2, 3])
    .refer(AUXL, 4, &[1])
    .build();
    assert!(read(&tiles).unwrap().alpha.is_some());
    let written = write(&still(Some(b"exif")), b"colour".to_vec()).unwrap();
    for file in [tiles, written] {
        for at in 0..file.len() {
            for value in [
                0,
                1,
                0x7F,
                0x80,
                0xFF,
                file[at] ^ 1,
                file[at].wrapping_add(1),
            ] {
                let mut changed = file.clone();
                changed[at] = value;
                let _ = read(&changed);
            }
        }
    }
}

#[test]
fn only_avif_brands_are_read() {
    assert_eq!(refusal(b""), DecodeError::NotAvif);
    assert_eq!(refusal(b"not an image"), DecodeError::NotAvif);
    let heic = boxed(FTYP, b"heic\0\0\0\0mif1");
    assert_eq!(refusal(&heic), DecodeError::NotAvif);
    // A compatible brand is enough.
    let file = boxed(FTYP, b"mif1\0\0\0\0miafavif");
    assert_eq!(refusal(&file), Malformed::MissingBox(META).into());
}

#[test]
fn a_sequence_without_a_still_is_named() {
    let ftyp = boxed(FTYP, b"avis\0\0\0\0msf1");
    let sequence = [&ftyp[..], &boxed(MOOV, &[])].concat();
    assert_eq!(refusal(&sequence), Unsupported::ImageSequence.into());
    // One with a primary still beside the movie is read for the still.
    let both = [TestFile::single(picture()).build(), boxed(MOOV, &[])].concat();
    assert_eq!(joined(&read(&both).unwrap().color.coded[0]), b"picture");
}

#[test]
fn box_sizes_are_held_to_the_file() {
    let file = TestFile::single(picture()).build();
    let mdat = file.len() - b"picture".len() - 8;
    // To the end of the file.
    let mut open_ended = file.clone();
    open_ended[mdat..mdat + 4].copy_from_slice(&[0; 4]);
    assert!(read(&open_ended).is_ok());
    // Smaller than its own header, and one byte too long.
    let mut small = file.clone();
    small[mdat..mdat + 4].copy_from_slice(&be32(&[7]));
    assert_eq!(refusal(&small), Malformed::BoxSize(MDAT).into());
    let mut long = file.clone();
    long[mdat + 3] += 1;
    let cut = DecodeError::Truncated { within: Some(MDAT) };
    assert_eq!(refusal(&long), cut);
    // 64-bit sizes: a right one, one smaller than the header, a huge one.
    let wide = |size: u64| [&be32(&[1])[..], &MDAT.0, &size.to_be_bytes()].concat();
    let with = |tail: Vec<u8>| [&file[..], &tail].concat();
    assert!(read(&with(wide(16))).is_ok());
    assert_eq!(refusal(&with(wide(15))), Malformed::BoxSize(MDAT).into());
    assert_eq!(refusal(&with(wide(u64::MAX))), cut);
    // A box inside another may not run to "the end of the file".
    let ftyp = boxed(FTYP, b"avif\0\0\0\0");
    let inner = full(META, 0, &[&be32(&[0])[..], &PITM.0].concat());
    let nested = [ftyp, inner].concat();
    assert_eq!(refusal(&nested), Malformed::BoxSize(PITM).into());
}

#[test]
fn item_data_may_be_split_or_inside_the_meta_box() {
    let mut split = picture();
    split.extents = vec![b"pic".to_vec(), Vec::new(), b"tu".to_vec(), b"re".to_vec()];
    for in_idat in [false, true] {
        split.in_idat = in_idat;
        let file = TestFile::single(split.clone()).build();
        let read = read(&file).unwrap();
        assert_eq!(joined(&read.color.coded[0]), b"picture");
        assert_eq!(read.color.coded[0].data.copied().unwrap(), b"picture");
    }
}

/// A file whose `iloc` body is given; its one item is an image.
fn located(version: u8, iloc: &[u8]) -> Vec<u8> {
    let file = TestFile::single(picture()).build();
    let at = file.windows(4).position(|w| w == ILOC.0).unwrap() - 4;
    let len = u32::from_be_bytes(file[at..at + 4].try_into().unwrap()) as usize;
    let new = full(ILOC, version, iloc);
    let mut out = [&file[..at], &new, &file[at + len..]].concat();
    let meta = out.windows(4).position(|w| w == META.0).unwrap() - 4;
    let size = u32::from_be_bytes(out[meta..meta + 4].try_into().unwrap());
    let size = size + new.len() as u32 - len as u32;
    out[meta..meta + 4].copy_from_slice(&size.to_be_bytes());
    out
}

#[test]
fn item_locations_are_held_to_the_file() {
    // Version 2: ids and counts of 32 bits. One item, id 7.
    let item = |sizes: [u8; 2], method: u8, external: u8, tail: &[u8]| {
        let head = [&sizes[..], &be32(&[1, 7]), &[0, method, 0, external]].concat();
        located(2, &[&head[..], tail].concat())
    };
    let extent = |offset: u32, len: u32| [&[0, 1][..], &be32(&[offset, len])].concat();
    assert_eq!(
        joined(
            &read(&item([0x44, 0], 0, 0, &extent(4, 4)))
                .unwrap()
                .color
                .coded[0]
        ),
        b"ftyp"
    );
    let outside = DecodeError::from(Malformed::ItemData(7));
    assert_eq!(
        refusal(&item([0x44, 0], 0, 0, &extent(4, 1 << 30))),
        outside
    );
    assert_eq!(
        refusal(&item([0x44, 0], 0, 0, &extent(1 << 30, 4))),
        outside
    );
    // Base and offset of 64 bits that overflow together.
    let huge = [
        &u64::MAX.to_be_bytes()[..],
        &[0, 1],
        &[0xFF; 8],
        &be32(&[4]),
    ]
    .concat();
    assert_eq!(refusal(&item([0x84, 0x80], 0, 0, &huge)), outside);
    // No offset and no length: the whole file, which is allowed once.
    let whole = item([0, 0], 0, 0, &[0, 1]);
    assert_eq!(joined(&read(&whole).unwrap().color.coded[0]), whole);
    // A length that is given as 0 means the same.
    let stated = item([0x44, 0], 0, 0, &extent(0, 0));
    assert_eq!(joined(&read(&stated).unwrap().color.coded[0]), stated);
    // Overlapping extents that add up to more than the file.
    let twice = [&[0, 2][..], &be32(&[0, 300, 0, 300])].concat();
    assert_eq!(refusal(&item([0x44, 0], 0, 0, &twice)), outside);
    // Empty.
    let empty = DecodeError::from(Malformed::EmptyItem(7));
    assert_eq!(refusal(&item([0x44, 0], 0, 0, &[0, 0])), empty);
    assert_eq!(refusal(&located(2, &[0x44, 0, 0, 0, 0, 0])), empty);
    // From elsewhere.
    assert_eq!(
        refusal(&item([0x44, 0], 0, 1, &extent(0, 4))),
        Unsupported::ExternalData.into()
    );
    assert_eq!(
        refusal(&item([0x44, 0], 2, 0, &extent(0, 4))),
        Unsupported::ConstructionMethod(2).into()
    );
    assert_eq!(
        refusal(&item([0x54, 0], 0, 0, &extent(0, 4))),
        Malformed::FieldWidth(5).into()
    );
    assert_eq!(
        refusal(&located(3, &[])),
        Unsupported::BoxVersion {
            kind: ILOC,
            version: 3
        }
        .into()
    );
}

/// Extents of no bytes cost the file nothing, so their number is capped.
#[test]
fn counts_are_capped_before_anything_is_reserved() {
    let mut iloc = vec![0, 0, 0, 4];
    for id in 0..4u16 {
        iloc.extend(id.to_be_bytes());
        iloc.extend([0, 0, 0xFF, 0xFF]);
    }
    let file = located(0, &iloc);
    assert_eq!(refusal(&file), DecodeError::TooMany(Limit::Extents));
    // Counts far above what the box holds.
    let cut = DecodeError::Truncated { within: Some(ILOC) };
    assert_eq!(
        refusal(&located(2, &[0x44, 0, 0xFF, 0xFF, 0xFF, 0xFF])),
        cut
    );
    let many = [&[0x44, 0][..], &be32(&[1, 7]), &[0, 0, 0, 0, 0xFF, 0xFF]].concat();
    assert_eq!(refusal(&located(2, &many)), cut);
}

#[test]
fn missing_and_repeated_parts_are_named() {
    let file = TestFile::single(picture()).build();
    for kind in [PITM, ILOC, IINF, IPRP, IPCO] {
        let mut renamed = file.clone();
        let at = renamed.windows(4).position(|w| w == kind.0).unwrap();
        renamed[at..at + 4].copy_from_slice(b"free");
        assert_eq!(refusal(&renamed), Malformed::MissingBox(kind).into());
    }
    let meta_at = file.windows(4).position(|w| w == META.0).unwrap() - 4;
    let twice = [&file[..], &file[meta_at..]].concat();
    assert_eq!(refusal(&twice), Malformed::DuplicateBox(META).into());

    let same_id = TestFile {
        items: vec![picture(), picture()],
        references: Vec::new(),
    };
    assert_eq!(
        refusal(&same_id.build()),
        Malformed::DuplicateItem(7).into()
    );

    let bare = |item: Item| refusal(&TestFile::single(item).build());
    assert_eq!(
        bare(Item::new(1, AV01, b"x").with(ispe(4, 4), false)),
        Malformed::MissingProperty(AV1C).into()
    );
    assert_eq!(
        bare(Item::new(1, AV01, b"x").with(av1c(), true)),
        Malformed::MissingProperty(ISPE).into()
    );
    assert_eq!(
        bare(picture().with(ispe(40, 30), false)),
        Malformed::DuplicateProperty(ISPE).into()
    );
    assert_eq!(
        bare(Item::new(1, FourCc(*b"hvc1"), b"x")),
        Unsupported::ItemType(FourCc(*b"hvc1")).into()
    );
}

#[test]
fn properties_that_change_the_meaning_are_not_ignored() {
    let with = |property: Vec<u8>, essential| {
        read(&TestFile::single(picture().with(property, essential)).build()).map(|_| ())
    };
    let unknown = FourCc(*b"zzzz");
    assert_eq!(with(boxed(unknown, &[]), false), Ok(()));
    assert_eq!(
        with(boxed(unknown, &[]), true),
        Err(Unsupported::EssentialProperty(unknown).into())
    );
    assert_eq!(with(boxed(FourCc(*b"pasp"), &[0; 8]), true), Ok(()));
    for layered in [boxed(A1LX, &[0; 7]), boxed(LSEL, &[0, 1])] {
        assert_eq!(with(layered, false), Err(Unsupported::Layered.into()));
    }
    assert_eq!(with(boxed(A1OP, &[0]), true), Ok(()));
    assert_eq!(
        with(boxed(A1OP, &[2]), true),
        Err(Unsupported::OperatingPoint(2).into())
    );
    assert_eq!(
        with(boxed(PIXI, &[0, 0, 0, 0, 3, 8]), false),
        Err(DecodeError::Truncated { within: Some(PIXI) })
    );
    assert_eq!(with(pixi(&[8, 8, 8]), false), Ok(()));
}

#[test]
fn crops_and_turns_are_read_in_order() {
    let transforms = |properties: &[Vec<u8>]| {
        let mut item = picture();
        for property in properties {
            item = item.with(property.clone(), true);
        }
        read(&TestFile::single(item).build()).map(|file| file.transforms)
    };
    let turn = |turns| boxed(IROT, &[turns]);
    // 20x10 taken 5 right of and 2 below the middle of 40x30.
    let crop = clap([20, 1, 10, 1, 5, 1, 2, 1]);
    let expected = Transform::Crop {
        left: 15,
        top: 12,
        width: 20,
        height: 10,
    };
    assert_eq!(
        transforms(&[crop.clone(), turn(1), boxed(IMIR, &[1])]).unwrap(),
        [
            expected,
            Transform::Rotate(Rotation::Quarter),
            Transform::FlipHorizontal
        ]
    );
    // After a quarter turn the picture is 30x40.
    assert_eq!(
        transforms(&[turn(3), clap([30, 1, 40, 1, 0, 1, 0, 1])]).unwrap()[1],
        Transform::Crop {
            left: 0,
            top: 0,
            width: 30,
            height: 40
        }
    );
    assert_eq!(transforms(&[turn(0), boxed(IMIR, &[0])]).unwrap().len(), 1);
    // An odd difference needs a half-pixel offset to land on whole pixels.
    let odd = |offset| transforms(&[clap([39, 1, 30, 1, offset, 2, 0, 1])]);
    assert!(matches!(
        odd(1).unwrap()[0],
        Transform::Crop { left: 1, .. }
    ));
    let fractional = Err(DecodeError::from(Unsupported::FractionalCrop));
    assert_eq!(odd(0), fractional);
    assert_eq!(transforms(&[clap([41, 2, 30, 1, 0, 1, 0, 1])]), fractional);
    for outside in [[42, 1, 30, 1, 0, 1, 0, 1], [20, 1, 30, 1, 11, 1, 0, 1]] {
        assert_eq!(transforms(&[clap(outside)]), Err(Malformed::Crop.into()));
    }
    let bad = Err(DecodeError::from(Malformed::PropertyValue(CLAP)));
    for zero in [
        [20, 0, 30, 1, 0, 1, 0, 1],
        [0, 1, 30, 1, 0, 1, 0, 1],
        [20, 1, 30, 1, 0, 0, 0, 1],
    ] {
        assert_eq!(transforms(&[clap(zero)]), bad);
    }
}

#[test]
fn colour_and_metadata_belong_to_the_primary_item() {
    let icc = boxed(COLR, b"profan ICC profile");
    let mut xmp = Item::new(9, MIME, b"<x:xmpmeta/>");
    xmp.content_type = b"application/rdf+xml";
    let file = TestFile {
        items: vec![
            picture().with(nclx(9, false), false).with(icc, false),
            Item::new(8, EXIF, b"\0\0\0\x01xMM\0\x2Arest"),
            xmp,
            Item::av1(10, b"depth", 40, 30).with(full(AUXC, 0, b"urn:other\0"), true),
        ],
        references: Vec::new(),
    }
    .refer(CDSC, 8, &[7])
    .refer(CDSC, 9, &[7])
    .refer(AUXL, 10, &[7])
    .build();
    let read = read(&file).unwrap();
    assert_eq!(
        read.cicp,
        Some(Cicp {
            primaries: 1,
            transfer: 13,
            matrix: 9,
            full_range: false
        })
    );
    assert_eq!(read.icc, Some(&b"an ICC profile"[..]));
    // The offset skips one byte before the TIFF header.
    assert_eq!(exif_tiff(&read.exif.unwrap()), Some(&b"MM\0\x2Arest"[..]));
    assert_eq!(read.xmp.as_deref(), Some(&b"<x:xmpmeta/>"[..]));
    assert!(read.alpha.is_none(), "a depth map is not alpha");
}

#[test]
fn alpha_must_match_and_may_be_premultiplied() {
    let with_alpha = |width| {
        TestFile {
            items: vec![
                picture(),
                Item::av1(8, b"alpha", width, 30).with(alpha_type(), true),
            ],
            references: Vec::new(),
        }
        .refer(AUXL, 8, &[7])
    };
    assert!(!read(&with_alpha(40).build()).unwrap().premultiplied);
    let premultiplied = with_alpha(40).refer(PREM, 7, &[8]).build();
    assert!(read(&premultiplied).unwrap().premultiplied);
    assert_eq!(
        refusal(&with_alpha(41).build()),
        Malformed::AlphaSize.into()
    );
}

#[test]
fn grids_are_checked_against_their_tiles() {
    let build = |data: &[u8], size: (u32, u32), tiles: &[(u32, u32)], cells: &[u32]| {
        let mut items = vec![Item::new(1, GRID, data).with(ispe(size.0, size.1), false)];
        for (at, &(width, height)) in tiles.iter().enumerate() {
            let id = at as u32 + 2;
            items.push(Item::av1(
                id,
                format!("tile {id}").as_bytes(),
                width,
                height,
            ));
        }
        let references = Vec::new();
        TestFile { items, references }.refer(DIMG, 1, cells).build()
    };
    let tile = (64, 64);
    let file = build(&grid(2, 2, 100, 128), (100, 128), &[tile; 3], &[2, 3, 4, 2]);
    let color = read(&file).unwrap().color;
    assert_eq!((color.width, color.height, color.columns), (100, 128, 2));
    assert_eq!(color.canvas(), (128, 128));
    assert_eq!(color.coded.len(), 3, "a repeated tile is held once");
    assert_eq!(color.cells, [0, 1, 2, 0]);

    let refused =
        |data: &[u8], size, tiles: &[_], cells: &[u32]| refusal(&build(data, size, tiles, cells));
    let row = grid(1, 2, 100, 64);
    let size = (100, 64);
    let cases = [
        // Too few or too many images for the cells.
        (refused(&row, size, &[tile], &[2]), Malformed::GridCells),
        (
            refused(&row, size, &[tile; 3], &[2, 3, 4]),
            Malformed::GridCells,
        ),
        (
            refused(&row, size, &[tile], &[2, 99]),
            Malformed::MissingItem(99),
        ),
        // Tiles that differ, fall short, leave a column unused, are tiny.
        (
            refused(&row, size, &[tile, (64, 65)], &[2, 3]),
            Malformed::GridTiles,
        ),
        (
            refused(&grid(1, 2, 129, 64), (129, 64), &[tile; 2], &[2, 3]),
            Malformed::GridCoverage,
        ),
        (
            refused(&grid(1, 2, 64, 64), (64, 64), &[tile; 2], &[2, 3]),
            Malformed::GridCoverage,
        ),
        (
            refused(&row, size, &[(50, 64); 2], &[2, 3]),
            Malformed::GridCoverage,
        ),
        // The description itself.
        (
            refused(&row, (101, 64), &[tile; 2], &[2, 3]),
            Malformed::ImageSize,
        ),
        (
            refused(&grid(1, 2, 0, 64), size, &[tile; 2], &[2, 3]),
            Malformed::Grid,
        ),
    ];
    for (at, (got, want)) in cases.into_iter().enumerate() {
        assert_eq!(got, want.into(), "case {at}");
    }
    assert_eq!(
        refused(&row[..5], size, &[tile; 2], &[2, 3]),
        DecodeError::Truncated { within: Some(GRID) }
    );
    // A grid of grids.
    assert_eq!(
        refused(&row, size, &[tile], &[2, 1]),
        Unsupported::ItemType(GRID).into()
    );
}

/// Some writers give each tile an alpha picture instead of the grid.
#[test]
fn a_grid_takes_the_alpha_of_its_tiles() {
    let file = |alphas: &[(u32, u32)]| {
        let mut file = TestFile {
            items: vec![
                Item::new(1, GRID, &grid(1, 2, 128, 64)).with(ispe(128, 64), false),
                Item::av1(2, b"left", 64, 64),
                Item::av1(3, b"right", 64, 64),
            ],
            references: Vec::new(),
        }
        .refer(DIMG, 1, &[2, 3]);
        for &(id, tile) in alphas {
            let data = format!("alpha of {tile}");
            file.items
                .push(Item::av1(id, data.as_bytes(), 64, 64).with(alpha_type(), true));
            file = file.refer(AUXL, id, &[tile]);
        }
        file.build()
    };
    let both = file(&[(4, 3), (5, 2)]);
    let alpha = read(&both).unwrap().alpha.unwrap();
    assert_eq!((alpha.width, alpha.columns), (128, 2));
    assert_eq!(joined(&alpha.coded[alpha.cells[0]]), b"alpha of 2");
    assert_eq!(joined(&alpha.coded[alpha.cells[1]]), b"alpha of 3");
    assert!(read(&file(&[])).unwrap().alpha.is_none());
    assert_eq!(refusal(&file(&[(4, 3)])), Malformed::GridCells.into());
}

/// A row of three tiles, items 2 to 4, whose data is given.
fn row_of(tiles: [Item; 3]) -> TestFile {
    let mut items = vec![Item::new(1, GRID, &grid(1, 3, 192, 64)).with(ispe(192, 64), false)];
    items.extend(tiles);
    TestFile {
        items,
        references: Vec::new(),
    }
    .refer(DIMG, 1, &[2, 3, 4])
}

#[test]
fn items_with_the_same_data_are_one_image() {
    let tile = |id, data: &[u8]| Item::av1(id, data, 64, 64);
    // More than the file has, if it were counted for each.
    let long = [b'a'; 4000];
    let mut file = row_of([tile(2, &long), tile(3, b"x"), tile(4, b"another")]).build();
    share_data(&mut file, 3, 2, 0);
    let color = read(&file).unwrap().color;
    assert_eq!((color.coded.len(), &color.cells[..]), (2, &[0, 0, 1][..]));
    assert_eq!(joined(&color.coded[0]), long);
    assert_eq!(joined(&color.coded[1]), b"another");

    // In pieces too.
    let split = |id, data: [&[u8]; 2]| Item {
        extents: data.map(<[u8]>::to_vec).to_vec(),
        ..tile(id, &[])
    };
    let tiles = [
        split(2, [&long, b"end"]),
        split(3, [b"x", b"y"]),
        split(4, [b"z", b""]),
    ];
    let mut file = row_of(tiles).build();
    share_data(&mut file, 3, 2, 0);
    share_data(&mut file, 4, 2, 0);
    let color = read(&file).unwrap().color;
    assert_eq!((color.coded.len(), &color.cells[..]), (1, &[0; 3][..]));

    // The same bytes in two places, or described in two ways, are not one.
    let file = row_of([2, 3, 4].map(|id| tile(id, b"same"))).build();
    assert_eq!(read(&file).unwrap().color.coded.len(), 3);
    let deep = tile(3, b"x").with(pixi(&[10]), false);
    let mut file = row_of([tile(2, b"same"), deep, tile(4, b"x")]).build();
    share_data(&mut file, 3, 2, 0);
    let color = read(&file).unwrap().color;
    assert_eq!(color.cells, [0, 1, 2]);
    assert_eq!(color.coded[1].depths, [10]);
}

#[test]
fn tiles_that_overlap_are_held_to_the_size_of_the_file() {
    let tile = |id, data: &[u8]| Item::av1(id, data, 64, 64);
    let mut file = row_of([tile(2, &[b'a'; 4000]), tile(3, b"x"), tile(4, b"x")]).build();
    assert!(read(&file).is_ok(), "nothing is shared");
    // Each starts two bytes further on in the same run.
    share_data(&mut file, 3, 2, 2);
    share_data(&mut file, 4, 2, 4);
    assert_eq!(refusal(&file), Malformed::ItemData(3).into());

    // A start in common, as of a sequence header, is no reason to refuse.
    let split = |id, first: &[u8]| Item {
        extents: vec![first.to_vec(), vec![id as u8]],
        ..tile(id, &[])
    };
    let header = [b'h'; 40];
    let mut file = row_of([split(2, &header), split(3, b""), split(4, b"")]).build();
    let first = extents_of(&file, 2).start;
    let shared = file[first..first + 8].to_vec();
    for item in [3, 4] {
        let first = extents_of(&file, item).start;
        file[first..first + 8].copy_from_slice(&shared);
    }
    let color = read(&file).unwrap().color;
    assert_eq!(color.coded.len(), 3);
    let expected = [&header[..], &[4]].concat();
    assert_eq!(joined(&color.coded[2]), expected);
}

/// What an item is an auxiliary of is found once for the item, whether that is
/// alpha or not.
#[test]
fn repeated_references_change_nothing() {
    let unknown = full(AUXC, 0, &[b'u'; 1 << 16]);
    let mut file = TestFile {
        items: vec![
            picture(),
            Item::av1(8, b"depth", 40, 30).with(unknown, true),
            Item::av1(9, b"alpha", 40, 30).with(alpha_type(), true),
        ],
        references: Vec::new(),
    };
    for _ in 0..60_000 {
        file = file.refer(AUXL, 8, &[7]);
    }
    assert!(read(&file.build()).unwrap().alpha.is_none());
    for _ in 0..3 {
        file = file.refer(AUXL, 9, &[7]);
    }
    let file = file.build();
    let alpha = read(&file).unwrap().alpha.unwrap();
    assert_eq!(joined(&alpha.coded[0]), b"alpha");
}
