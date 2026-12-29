//! Builds the inputs the encoder does not write itself: AV1 stills of any
//! depth, layout and colour description, and AVIF files box by box.

use crate::av1::enc::prelude::*;

use crate::{container::*, error::FourCc};

/// An AV1 still to make for a test.
#[derive(Clone, Copy)]
pub(crate) struct Still {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
    pub layout: ChromaSampling,
    pub range: PixelRange,
    pub matrix: MatrixCoefficients,
}

impl Still {
    /// Encodes near-losslessly. `sample` gives the Y, Cb and Cr at a luma
    /// position; subsampled chroma takes the sample at each block's corner.
    pub fn encode(self, sample: impl Fn(usize, usize) -> [u16; 3]) -> Vec<u8> {
        self.encode_at(8, sample)
    }

    /// Encodes with a quantizer from 1, the finest, to 255.
    pub fn encode_at(self, quantizer: u8, sample: impl Fn(usize, usize) -> [u16; 3]) -> Vec<u8> {
        if self.depth == 8 {
            self.encode_as::<u8>(quantizer, sample)
        } else {
            self.encode_as::<u16>(quantizer, sample)
        }
    }

    fn encode_as<T: Pixel>(
        self,
        quantizer: u8,
        sample: impl Fn(usize, usize) -> [u16; 3],
    ) -> Vec<u8> {
        let config = Config::new().with_encoder_config(EncoderConfig {
            width: self.width,
            height: self.height,
            bit_depth: self.depth,
            chroma_sampling: self.layout,
            pixel_range: self.range,
            color_description: Some(ColorDescription {
                color_primaries: ColorPrimaries::BT709,
                transfer_characteristics: TransferCharacteristics::SRGB,
                matrix_coefficients: self.matrix,
            }),
            quantizer: quantizer.into(),
            ..EncoderConfig::with_speed_preset(8)
        });
        let mut ctx: Context<T> = config.new_context().expect("the test configuration");
        let mut frame = ctx.new_frame();
        let planes = if self.layout == ChromaSampling::Cs400 {
            1
        } else {
            3
        };
        for (channel, plane) in frame.planes.iter_mut().enumerate().take(planes) {
            let (shift_x, shift_y) = (plane.cfg.xdec, plane.cfg.ydec);
            let width = self.width.div_ceil(1 << shift_x);
            let height = self.height.div_ceil(1 << shift_y);
            let mut slice = plane.mut_slice(Default::default());
            for (y, row) in slice.rows_iter_mut().enumerate().take(height) {
                for (x, out) in row.iter_mut().enumerate().take(width) {
                    *out = T::cast_from(sample(x << shift_x, y << shift_y)[channel]);
                }
            }
        }
        ctx.send_frame(frame).expect("the frame is taken");
        ctx.flush();
        let mut av1 = Vec::new();
        loop {
            match ctx.receive_packet() {
                Ok(mut packet) => av1.append(&mut packet.data),
                Err(EncoderStatus::LimitReached) => return av1,
                Err(error) => panic!("test encode failed: {error}"),
            }
        }
    }
}

/// A box, whole.
pub(crate) fn boxed(kind: FourCc, body: &[u8]) -> Vec<u8> {
    let mut out = (body.len() as u32 + 8).to_be_bytes().to_vec();
    out.extend_from_slice(&kind.0);
    out.extend_from_slice(body);
    out
}

/// A full box, whole.
pub(crate) fn full(kind: FourCc, version: u8, body: &[u8]) -> Vec<u8> {
    boxed(kind, &[&[version, 0, 0, 0], body].concat())
}

pub(crate) fn be32(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_be_bytes()).collect()
}

pub(crate) fn ispe(width: u32, height: u32) -> Vec<u8> {
    full(ISPE, 0, &be32(&[width, height]))
}

pub(crate) fn av1c() -> Vec<u8> {
    boxed(AV1C, &[0x81, 0, 0, 0])
}

pub(crate) fn pixi(depths: &[u8]) -> Vec<u8> {
    full(PIXI, 0, &[&[depths.len() as u8], depths].concat())
}

pub(crate) fn nclx(matrix: u8, full_range: bool) -> Vec<u8> {
    let range = u8::from(full_range) << 7;
    boxed(
        COLR,
        &[b"nclx", &[0, 1, 0, 13, 0, matrix, range][..]].concat(),
    )
}

pub(crate) fn alpha_type() -> Vec<u8> {
    full(AUXC, 0, &[ALPHA_URN, &[0]].concat())
}

/// A `grid` item's data with 16-bit sizes.
pub(crate) fn grid(rows: u8, columns: u8, width: u16, height: u16) -> Vec<u8> {
    let [w0, w1] = width.to_be_bytes();
    let [h0, h1] = height.to_be_bytes();
    vec![0, 0, rows - 1, columns - 1, w0, w1, h0, h1]
}

/// One item of a [`TestFile`].
#[derive(Clone)]
pub(crate) struct Item {
    pub id: u32,
    pub kind: FourCc,
    /// The item's bytes, one entry for each extent.
    pub extents: Vec<Vec<u8>>,
    pub in_idat: bool,
    pub content_type: &'static [u8],
    /// Whole property boxes, and whether each is essential.
    pub properties: Vec<(Vec<u8>, bool)>,
}

impl Item {
    pub fn new(id: u32, kind: FourCc, data: &[u8]) -> Self {
        Self {
            id,
            kind,
            extents: vec![data.to_vec()],
            in_idat: false,
            content_type: &[],
            properties: Vec::new(),
        }
    }

    pub fn with(mut self, property: Vec<u8>, essential: bool) -> Self {
        self.properties.push((property, essential));
        self
    }

    /// A coded image with the properties it must have.
    pub fn av1(id: u32, data: &[u8], width: u32, height: u32) -> Self {
        Self::new(id, AV01, data)
            .with(ispe(width, height), false)
            .with(av1c(), true)
    }
}

/// An AVIF file put together from its parts. The first item is the primary
/// one.
#[derive(Clone, Default)]
pub(crate) struct TestFile {
    pub items: Vec<Item>,
    pub references: Vec<(FourCc, u32, Vec<u32>)>,
}

impl TestFile {
    pub fn single(item: Item) -> Self {
        Self {
            items: vec![item],
            references: Vec::new(),
        }
    }

    pub fn refer(mut self, kind: FourCc, from: u32, to: &[u32]) -> Self {
        self.references.push((kind, from, to.to_vec()));
        self
    }

    /// ftyp, meta (32-bit ids throughout) and mdat.
    pub fn build(&self) -> Vec<u8> {
        let ftyp = boxed(FTYP, b"avif\0\0\0\0mif1miaf");
        let meta_len = self.meta(0).len();
        let mut out = ftyp;
        let mdat_start = out.len() + meta_len + 8;
        out.extend(self.meta(mdat_start as u32));
        let payload: Vec<u8> = self
            .items
            .iter()
            .filter(|item| !item.in_idat)
            .flat_map(|item| item.extents.concat())
            .collect();
        out.extend(boxed(MDAT, &payload));
        out
    }

    fn meta(&self, mdat_start: u32) -> Vec<u8> {
        let count = self.items.len() as u32;
        let mut iloc = vec![0x44, 0];
        iloc.extend(be32(&[count]));
        let mut iinf = be32(&[count]);
        let mut ipco = Vec::new();
        let mut ipma = be32(&[count]);
        let mut idat = Vec::new();
        let mut next_property = 1u16;
        let mut next = mdat_start;
        for item in &self.items {
            iloc.extend(be32(&[item.id]));
            iloc.extend([0, u8::from(item.in_idat), 0, 0]);
            iloc.extend((item.extents.len() as u16).to_be_bytes());
            for extent in &item.extents {
                let len = extent.len() as u32;
                if item.in_idat {
                    iloc.extend(be32(&[idat.len() as u32, len]));
                    idat.extend_from_slice(extent);
                } else {
                    iloc.extend(be32(&[next, len]));
                    next += len;
                }
            }
            let mut infe = be32(&[item.id]);
            infe.extend([0, 0]);
            infe.extend(item.kind.0);
            infe.push(0);
            infe.extend(item.content_type);
            infe.push(0);
            iinf.extend(full(INFE, 3, &infe));
            ipma.extend(be32(&[item.id]));
            ipma.push(item.properties.len() as u8);
            for (property, essential) in &item.properties {
                ipco.extend_from_slice(property);
                ipma.extend((next_property | u16::from(*essential) << 15).to_be_bytes());
                next_property += 1;
            }
        }
        let mut iref = Vec::new();
        for (kind, from, to) in &self.references {
            let mut body = be32(&[*from]);
            body.extend((to.len() as u16).to_be_bytes());
            body.extend(be32(to));
            iref.extend(boxed(*kind, &body));
        }
        // ipma version 1 (32-bit ids) with flag 1 (15-bit indices).
        let ipma = boxed(IPMA, &[&[1, 0, 0, 1], &ipma[..]].concat());
        let primary = self.items.first().map_or(0, |item| item.id);
        let parts = [
            full(PITM, 1, &be32(&[primary])),
            full(ILOC, 2, &iloc),
            full(IINF, 1, &iinf),
            full(IREF, 1, &iref),
            boxed(IPRP, &[boxed(IPCO, &ipco), ipma].concat()),
            boxed(IDAT, &idat),
        ];
        full(META, 0, &parts.concat())
    }
}

/// Where the extents of `item` are written in a file that [`TestFile`] built,
/// eight bytes each.
pub(crate) fn extents_of(file: &[u8], item: u32) -> std::ops::Range<usize> {
    let word = |at: usize| u32::from_be_bytes(file[at..at + 4].try_into().unwrap());
    let iloc = file.windows(4).position(|kind| kind == ILOC.0).unwrap();
    // Past the type, the version, the field widths and the count.
    let mut at = iloc + 14;
    loop {
        let count = usize::from(u16::from_be_bytes([file[at + 8], file[at + 9]]));
        let extents = at + 10..at + 10 + count * 8;
        if word(at) == item {
            return extents;
        }
        at = extents.end;
    }
}

/// Has `item` take its data from where `source` has it, less the first `skip`
/// bytes of the first extent. Both have as many extents.
pub(crate) fn share_data(file: &mut [u8], item: u32, source: u32, skip: u32) {
    let mut extents = file[extents_of(file, source)].to_vec();
    let (words, _) = extents.as_chunks_mut::<4>();
    words[0] = (u32::from_be_bytes(words[0]) + skip).to_be_bytes();
    words[1] = (u32::from_be_bytes(words[1]) - skip).to_be_bytes();
    let to = extents_of(file, item);
    file[to].copy_from_slice(&extents);
}
