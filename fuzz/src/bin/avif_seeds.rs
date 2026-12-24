//! Writes the first inputs of the `decode_avif` target into a directory.

use std::{env, error::Error, fs, path::Path};

use avif_turbo::{EncodeOptions, decode, encode_rgba8};

fn main() -> Result<(), Box<dyn Error>> {
    let directory = env::args_os().nth(1).ok_or("usage: avif_seeds DIRECTORY")?;
    let directory = Path::new(&directory);
    fs::create_dir_all(directory)?;
    let options = EncodeOptions::new(10, 40);
    let tiff = b"II\x2A\0\x08\0\0\0\0\0\0\0\0\0";
    let opaque = encode_rgba8(card(64, 64, false), 64, 64, &options)?;
    let alpha = encode_rgba8(card(20, 12, true), 20, 12, &options)?;
    let exif = encode_rgba8(card(9, 7, true), 9, 7, &options.with_exif(tiff))?;
    let grid = grid(color_item(&opaque)?);
    let shown = decode(&grid, 1 << 16)?;
    assert_eq!((shown.width(), shown.height()), (40, 60));
    fs::write(directory.join("grid"), grid)?;
    fs::write(directory.join("opaque"), opaque)?;
    fs::write(directory.join("alpha"), alpha)?;
    fs::write(directory.join("exif"), exif)?;
    Ok(())
}

fn card(width: usize, height: usize, translucent: bool) -> Vec<u8> {
    (0..width * height)
        .flat_map(|at| {
            let (x, y) = (at % width, at / width);
            let alpha = if translucent { x * 13 + y } else { 255 };
            [x * 4, y * 4, x ^ y, alpha].map(|value| value as u8)
        })
        .collect()
}

/// The AV1 data of an opaque file: all of its last box.
fn color_item(file: &[u8]) -> Result<&[u8], Box<dyn Error>> {
    let at = file.windows(4).position(|kind| kind == b"mdat");
    Ok(&file[at.ok_or("the file has no mdat box")? + 4..])
}

fn boxed(kind: &[u8; 4], parts: &[&[u8]]) -> Vec<u8> {
    let body = parts.concat();
    [&(body.len() as u32 + 8).to_be_bytes()[..], kind, &body].concat()
}

/// A 100x64 grid that shows one 64x64 tile twice, cropped to 60x40, turned
/// and mirrored. The grid is described in `idat`, the tile lies in `mdat`.
fn grid(tile: &[u8]) -> Vec<u8> {
    const FULL: &[u8] = &[0; 4];
    let be = |values: &[u32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_be_bytes()).collect() };
    let entry = |id: u8, kind: &[u8; 4]| boxed(b"infe", &[&[2, 0, 0, 0, 0, id, 0, 0], kind, &[0]]);
    let file = |tile_at: u32| {
        let locations = [
            // Version 1; 32-bit offsets and lengths; two items.
            &[1, 0, 0, 0, 0x44, 0, 0, 2][..],
            // The grid: from `idat`, one extent.
            &[0, 1, 0, 1, 0, 0, 0, 1],
            &be(&[0, 8]),
            // The tile: from the file, one extent.
            &[0, 2, 0, 0, 0, 0, 0, 1],
            &be(&[tile_at, tile.len() as u32]),
        ]
        .concat();
        let properties = [
            boxed(b"ispe", &[FULL, &be(&[100, 64])]),
            boxed(b"ispe", &[FULL, &be(&[64, 64])]),
            boxed(b"av1C", &[&[0x81, 0x3F, 0, 0]]),
            boxed(b"clap", &[&be(&[60, 1, 40, 1, 0, 1, 0, 1])]),
            boxed(b"irot", &[&[1]]),
            boxed(b"imir", &[&[1]]),
        ]
        .concat();
        // Item 1 has properties 1, 4, 5 and 6; item 2 has 2 and 3.
        let associations: &[u8] = &[0, 0, 0, 2, 0, 1, 4, 1, 0x84, 0x85, 0x86, 0, 2, 2, 2, 0x83];
        let meta = [
            boxed(b"pitm", &[FULL, &[0, 1]]),
            boxed(b"iloc", &[&locations]),
            boxed(
                b"iinf",
                &[FULL, &[0, 2], &entry(1, b"grid"), &entry(2, b"av01")],
            ),
            boxed(
                b"iref",
                &[FULL, &boxed(b"dimg", &[&[0, 1, 0, 2, 0, 2, 0, 2]])],
            ),
            boxed(
                b"iprp",
                &[
                    &boxed(b"ipco", &[&properties]),
                    &boxed(b"ipma", &[FULL, associations]),
                ],
            ),
            boxed(b"idat", &[&[0, 0, 0, 1, 0, 100, 0, 64]]),
        ]
        .concat();
        [
            boxed(b"ftyp", &[b"avif\0\0\0\0mif1miaf"]),
            boxed(b"meta", &[FULL, &meta]),
            boxed(b"mdat", &[tile]),
        ]
        .concat()
    };
    file((file(0).len() - tile.len()) as u32)
}
