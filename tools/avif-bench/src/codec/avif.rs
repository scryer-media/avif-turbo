//! Finds the AV1 data of an AVIF file's primary image and of its alpha: enough
//! of a reader to hand the file to a decoder that takes AV1 only, and to tell
//! the AV1 data from its container. Written from ISO/IEC 14496-12 and ISO/IEC
//! 23008-12. Grids and image properties are left alone.

use std::{fmt, ops::Range};

use super::Av1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// A box or a field runs past the end of what holds it.
    Truncated,
    /// The file has no `meta` box, or that lacks this box.
    Missing(&'static str),
    /// This box has a version or field size the standard does not define.
    Malformed(&'static str),
    /// An image is not an AV1 picture but, say, a grid of them.
    NotAv1,
    /// An image's data is in another file or another item.
    NotInFile,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Truncated => f.write_str("it is truncated"),
            Error::Missing(name) => write!(f, "it has no {name} box"),
            Error::Malformed(name) => write!(f, "its {name} box is malformed"),
            Error::NotAv1 => f.write_str("an image in it is not a single AV1 picture"),
            Error::NotInFile => f.write_str("an image in it is stored elsewhere"),
        }
    }
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, length: usize) -> Result<&'a [u8], Error> {
        let (taken, rest) = self.0.split_at_checked(length).ok_or(Error::Truncated)?;
        self.0 = rest;
        Ok(taken)
    }

    /// A big-endian number of up to 8 bytes; 0 when it has none.
    fn number(&mut self, bytes: usize) -> Result<u64, Error> {
        let bytes = self.take(bytes)?;
        Ok(bytes
            .iter()
            .fold(0, |number, &byte| number << 8 | u64::from(byte)))
    }

    /// The version of a full box; its flags are skipped.
    fn version(&mut self) -> Result<u64, Error> {
        let version = self.number(1)?;
        self.take(3)?;
        Ok(version)
    }

    /// The type and the content of the next box.
    fn next_box(&mut self) -> Result<([u8; 4], &'a [u8]), Error> {
        let size = self.number(4)?;
        let kind = self.take(4)?;
        let kind = [kind[0], kind[1], kind[2], kind[3]];
        let content = match size {
            0 => self.0.len() as u64,
            1 => self.number(8)?.checked_sub(16).ok_or(Error::Truncated)?,
            _ => size.checked_sub(8).ok_or(Error::Truncated)?,
        };
        let content = usize::try_from(content).map_err(|_| Error::Truncated)?;
        Ok((kind, self.take(content)?))
    }

    /// The content of the first box of a type.
    fn find(&self, name: &'static str) -> Result<&'a [u8], Error> {
        let mut boxes = Reader(self.0);
        while !boxes.0.is_empty() {
            let (kind, content) = boxes.next_box()?;
            if kind == name.as_bytes() {
                return Ok(content);
            }
        }
        Err(Error::Missing(name))
    }
}

/// The AV1 data of the primary image, and of the image that refers to it as an
/// auxiliary one, which is taken for its alpha.
pub fn read(file: &[u8]) -> Result<Av1, Error> {
    let mut meta = Reader(Reader(file).find("meta")?);
    meta.version()?;
    let primary = primary_id(meta.find("pitm")?)?;
    let alpha = match meta.find("iref") {
        Ok(iref) => auxiliary_id(iref, primary)?,
        Err(Error::Missing(_)) => None,
        Err(error) => return Err(error),
    };
    Ok(Av1 {
        color: item_data(file, &meta, primary)?,
        alpha: alpha.map(|id| item_data(file, &meta, id)).transpose()?,
    })
}

/// The AV1 data of an item, its extents joined.
fn item_data(file: &[u8], meta: &Reader<'_>, id: u64) -> Result<Vec<u8>, Error> {
    if item_type(meta.find("iinf")?, id)? != *b"av01" {
        return Err(Error::NotAv1);
    }
    let location = item_location(meta.find("iloc")?, id)?;
    let source = match location.method {
        0 => file,
        1 => meta.find("idat")?,
        _ => return Err(Error::NotInFile),
    };
    let mut data = Vec::new();
    for extent in location.extents {
        // No length is the rest of the source.
        let extent = match extent {
            Range { start, end } if start == end => source.get(start..),
            extent => source.get(extent),
        };
        let extent = extent.ok_or(Error::Truncated)?;
        // Extents that overlap could otherwise add up to any size.
        if extent.len() > file.len() - data.len() {
            return Err(Error::Malformed("iloc"));
        }
        data.extend_from_slice(extent);
    }
    Ok(data)
}

fn primary_id(pitm: &[u8]) -> Result<u64, Error> {
    let mut pitm = Reader(pitm);
    match pitm.version()? {
        0 => pitm.number(2),
        1 => pitm.number(4),
        _ => Err(Error::Malformed("pitm")),
    }
}

/// The first item that is an auxiliary image of `id`.
fn auxiliary_id(iref: &[u8], id: u64) -> Result<Option<u64>, Error> {
    let mut iref = Reader(iref);
    let id_bytes = match iref.version()? {
        0 => 2,
        1 => 4,
        _ => return Err(Error::Malformed("iref")),
    };
    while !iref.0.is_empty() {
        let (kind, content) = iref.next_box()?;
        if kind != *b"auxl" {
            continue;
        }
        let mut reference = Reader(content);
        let from = reference.number(id_bytes)?;
        for _ in 0..reference.number(2)? {
            if reference.number(id_bytes)? == id {
                return Ok(Some(from));
            }
        }
    }
    Ok(None)
}

fn item_type(iinf: &[u8], id: u64) -> Result<[u8; 4], Error> {
    let mut iinf = Reader(iinf);
    let count_bytes = if iinf.version()? == 0 { 2 } else { 4 };
    // Each item takes bytes of the box, so a false count ends in an error.
    for _ in 0..iinf.number(count_bytes)? {
        let (kind, content) = iinf.next_box()?;
        if kind != *b"infe" {
            continue;
        }
        let mut item = Reader(content);
        let id_bytes = match item.version()? {
            2 => 2,
            3 => 4,
            // Older entries have no type.
            _ => continue,
        };
        if item.number(id_bytes)? == id {
            item.take(2)?;
            let kind = item.take(4)?;
            return Ok([kind[0], kind[1], kind[2], kind[3]]);
        }
    }
    Err(Error::Malformed("iinf"))
}

struct Location {
    method: u64,
    /// Where the data is in the file or in `idat`. An empty range starts
    /// there and has no length given.
    extents: Vec<Range<usize>>,
}

fn item_location(iloc: &[u8], id: u64) -> Result<Location, Error> {
    let mut iloc = Reader(iloc);
    let version = iloc.version()?;
    if version > 2 {
        return Err(Error::Malformed("iloc"));
    }
    let sizes = iloc.number(2)?;
    let field = |shift: u32| match sizes >> shift & 15 {
        size @ (0 | 4 | 8) => Ok(size as usize),
        _ => Err(Error::Malformed("iloc")),
    };
    let (offset_bytes, length_bytes, base_bytes) = (field(12)?, field(8)?, field(4)?);
    let index_bytes = if version == 0 { 0 } else { field(0)? };
    let id_bytes = if version < 2 { 2 } else { 4 };
    for _ in 0..iloc.number(id_bytes)? {
        let item = iloc.number(id_bytes)?;
        let method = if version == 0 {
            0
        } else {
            iloc.number(2)? & 15
        };
        let elsewhere = iloc.number(2)? != 0;
        let base = iloc.number(base_bytes)?;
        let count = iloc.number(2)?;
        if item != id {
            let extent = index_bytes + offset_bytes + length_bytes;
            iloc.take(count as usize * extent)?;
            continue;
        }
        if elsewhere {
            return Err(Error::NotInFile);
        }
        let mut extents = Vec::new();
        for _ in 0..count {
            iloc.take(index_bytes)?;
            let offset = iloc.number(offset_bytes)?;
            let length = iloc.number(length_bytes)?;
            let start = base.checked_add(offset).ok_or(Error::Truncated)?;
            let end = start.checked_add(length).ok_or(Error::Truncated)?;
            let position = |at: u64| usize::try_from(at).map_err(|_| Error::Truncated);
            extents.push(position(start)?..position(end)?);
        }
        return Ok(Location { method, extents });
    }
    Err(Error::Malformed("iloc"))
}

#[cfg(test)]
pub mod tests {
    use super::*;

    fn boxed(kind: &[u8; 4], content: &[u8]) -> Vec<u8> {
        let size = (content.len() + 8) as u32;
        [&size.to_be_bytes(), &kind[..], content].concat()
    }

    /// A file whose primary image, item 7, has the type and `iloc` given.
    fn file_with(kind: &[u8; 4], iloc: &[u8], data: &[u8]) -> Vec<u8> {
        let infe = boxed(
            b"infe",
            &[&[2, 0, 0, 0, 0, 7, 0, 0], &kind[..], &[0]].concat(),
        );
        let meta = [
            vec![0; 4],
            boxed(b"pitm", &[0, 0, 0, 0, 0, 7]),
            boxed(b"iinf", &[&[0, 0, 0, 0, 0, 1], &infe[..]].concat()),
            boxed(b"iloc", iloc),
            boxed(b"idat", data),
        ];
        let ftyp = boxed(b"ftyp", b"avif\0\0\0\0avif");
        [ftyp, boxed(b"meta", &meta.concat())].concat()
    }

    /// An `iloc` of version 1 with 4-byte fields, for data in `idat`.
    fn in_idat(extents: &[(u32, u32)]) -> Vec<u8> {
        let mut iloc = vec![1, 0, 0, 0, 0x44, 0, 0, 1, 0, 7, 0, 1, 0, 0];
        iloc.extend((extents.len() as u16).to_be_bytes());
        for (offset, length) in extents {
            iloc.extend(offset.to_be_bytes());
            iloc.extend(length.to_be_bytes());
        }
        iloc
    }

    /// The smallest file [`read`] reads. It lacks the properties an
    /// AVIF file has to have.
    pub fn file(av1: &[u8]) -> Vec<u8> {
        file_with(b"av01", &in_idat(&[(0, av1.len() as u32)]), av1)
    }

    #[test]
    fn joins_the_extents() {
        let data = b"0123456789";
        let read = |extents: &[(u32, u32)]| {
            let read = read(&file_with(b"av01", &in_idat(extents), data));
            read.map(|av1| av1.color)
        };
        assert_eq!(read(&[(0, 10)]), Ok(data.to_vec()));
        assert_eq!(read(&[(6, 2), (1, 3)]), Ok(b"67123".to_vec()));
        assert_eq!(read(&[(4, 0)]), Ok(b"456789".to_vec()));
        assert_eq!(read(&[(4, 7)]), Err(Error::Truncated));
        assert_eq!(read(&[(u32::MAX, u32::MAX)]), Err(Error::Truncated));
        assert_eq!(read(&[(0, 10); 100]), Err(Error::Malformed("iloc")));
    }

    #[test]
    fn reads_data_in_the_file() {
        // Version 0: the only construction method is an offset in the file.
        let iloc = |offset: u8| {
            let start = [0, 0, 0, 0, 0x44, 0, 0, 1, 0, 7, 0, 0, 0, 1];
            [&start[..], &[0, 0, 0, offset, 0, 0, 0, 4]].concat()
        };
        assert_eq!(
            read(&file_with(b"av01", &iloc(4), b"")),
            Ok(Av1 {
                color: b"ftyp".to_vec(),
                alpha: None
            })
        );
    }

    #[test]
    fn finds_the_auxiliary_image() {
        let reference = |kind: &[u8; 4], from: u8, to: u8| boxed(kind, &[0, from, 0, 1, 0, to]);
        let iref = [
            vec![0; 4],
            reference(b"cdsc", 2, 7),
            reference(b"auxl", 3, 8),
            reference(b"auxl", 4, 7),
        ]
        .concat();
        assert_eq!(auxiliary_id(&iref, 7), Ok(Some(4)));
        assert_eq!(auxiliary_id(&iref, 9), Ok(None));
        assert_eq!(
            auxiliary_id(&iref[..iref.len() - 1], 7),
            Err(Error::Truncated)
        );
    }

    #[test]
    fn refuses_what_it_cannot_read() {
        let grid = file_with(b"grid", &in_idat(&[(0, 1)]), b"x");
        assert_eq!(read(&grid), Err(Error::NotAv1));
        let mut elsewhere = in_idat(&[(0, 1)]);
        elsewhere[13] = 1;
        let elsewhere = file_with(b"av01", &elsewhere, b"x");
        assert_eq!(read(&elsewhere), Err(Error::NotInFile));
        assert_eq!(read(b""), Err(Error::Missing("meta")));

        let whole = file(b"0123456789");
        for length in 0..whole.len() {
            assert!(read(&whole[..length]).is_err(), "{length} bytes");
        }
    }
}
