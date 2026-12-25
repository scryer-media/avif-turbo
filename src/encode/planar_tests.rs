//! Planes through the encoder and back, and what is refused.

use super::*;
use crate::{
    Channel, Layout, Samples, container,
    decode::{CodedPlanes, decode},
};

const LAYOUTS: [Layout; 4] = [Layout::I400, Layout::I420, Layout::I422, Layout::I444];

/// The samples of one plane, with rows `stride` apart. What is between the
/// rows is larger than any bit depth but 8 allows.
fn plane(width: usize, height: usize, stride: usize, depth: u8, salt: usize) -> Vec<u16> {
    let filler = if depth == 8 { 255 } else { u16::MAX };
    let mut out = vec![filler; stride * height];
    for (y, row) in out.chunks_mut(stride).enumerate() {
        for (x, sample) in row.iter_mut().enumerate().take(width) {
            let step = if (x / 9 + y / 6 + salt).is_multiple_of(4) {
                60
            } else {
                0
            };
            let level = 40 + (x + 2 * y + 31 * salt) % 128 + step;
            *sample = ((level << (depth - 8)) + x % (1 << (depth - 8))) as u16;
        }
    }
    out
}

/// A picture's planes, colour then alpha, which outlive the views of them.
struct Source {
    width: u32,
    height: u32,
    layout: Layout,
    depth: u8,
    strides: Vec<usize>,
    wide: Vec<Vec<u16>>,
    narrow: Vec<Vec<u8>>,
}

impl Source {
    fn new(width: u32, height: u32, layout: Layout, depth: u8) -> Self {
        let channels = layout.channels().iter().chain(&[Channel::Alpha]);
        let (strides, wide): (Vec<_>, Vec<_>) = channels
            .enumerate()
            .map(|(salt, &channel)| {
                let (w, h) = layout.plane_size(channel, width, height).unwrap();
                let stride = w as usize + 5 * salt;
                (stride, plane(w as usize, h as usize, stride, depth, salt))
            })
            .unzip();
        let narrow = wide
            .iter()
            .map(|plane| plane.iter().map(|&v| v as u8).collect())
            .collect();
        Self {
            width,
            height,
            layout,
            depth,
            strides,
            wide,
            narrow,
        }
    }

    fn planes(&self) -> Vec<InputPlane<'_>> {
        (0..self.wide.len())
            .map(|at| {
                let samples = if self.depth == 8 {
                    Samples::U8(&self.narrow[at])
                } else {
                    Samples::U16(&self.wide[at])
                };
                InputPlane::new(samples, self.strides[at])
            })
            .collect()
    }

    fn encode(&self, cicp: Cicp, with_alpha: bool, options: &EncodeOptions<'_>) -> Vec<u8> {
        let planes = self.planes();
        let (alpha, color) = planes.split_last().unwrap();
        let mut image = PlanarImage::new(
            self.width,
            self.height,
            self.layout,
            self.depth,
            cicp,
            color,
        );
        if with_alpha {
            image = image.with_alpha(*alpha);
        }
        encode_planes(&image, options).expect("encode")
    }

    /// Holds decoded planes to the source, whose first of them is `first`,
    /// and to dav1d's exactly, where there is a dav1d.
    fn compare(&self, decoded: &CodedPlanes<'_>, first: usize, av1: &[u8], case: &str) {
        assert_eq!(decoded.bit_depth(), self.depth, "{case}");
        #[cfg(all(repository, not(target_family = "wasm")))]
        let dav1d = dav1d_oracle::decode(av1, &Default::default()).expect(case);
        #[cfg(all(repository, not(target_family = "wasm")))]
        assert_eq!(dav1d.bit_depth(), i32::from(self.depth), "{case}");
        #[cfg(not(all(repository, not(target_family = "wasm"))))]
        assert!(!av1.is_empty(), "{case}");
        for (index, plane) in decoded.planes().iter().enumerate() {
            let (mut off, mut count) = (0u64, 0u64);
            #[cfg(all(repository, not(target_family = "wasm")))]
            let reference = dav1d.plane(index).expect(case);
            for y in 0..plane.height() {
                let mut row = Vec::new();
                let mut bytes = Vec::new();
                for part in plane.row(y) {
                    match part {
                        Samples::U8(part) => {
                            row.extend(part.iter().map(|&v| u16::from(v)));
                            bytes.extend_from_slice(part);
                        }
                        Samples::U16(part) => {
                            row.extend_from_slice(part);
                            bytes.extend(part.iter().flat_map(|v| v.to_ne_bytes()));
                        }
                    }
                }
                #[cfg(all(repository, not(target_family = "wasm")))]
                assert!(
                    reference.row(y) == Some(&bytes[..]),
                    "{case}: plane {index}, row {y} is not dav1d's"
                );
                let source = &self.wide[first + index][y * self.strides[first + index]..];
                off += row
                    .iter()
                    .zip(source)
                    .map(|(a, b)| u64::from(a.abs_diff(*b)))
                    .sum::<u64>();
                count += row.len() as u64;
            }
            // In units of 8-bit steps.
            let mean = off as f64 / count as f64 / f64::from(1 << (self.depth - 8));
            assert!(mean < 3.0, "{case}: plane {index} off by {mean:.2}");
        }
    }
}

fn coded(image: &container::Image<'_>) -> Vec<u8> {
    image.coded[0].data.joined().unwrap().into_owned()
}

/// The contents of each `av1C` box, in the order written.
fn configurations(file: &[u8]) -> Vec<[u8; 4]> {
    file.windows(8)
        .filter(|w| w.starts_with(b"av1C"))
        .map(|w| [w[4], w[5], w[6], w[7]])
        .collect()
}

#[test]
fn planes_of_every_depth_and_layout_come_back() {
    // Profile and level, then the flags for depth, one plane and chroma,
    // as the AV1 container specification lays them out.
    let cases = [
        (8, Layout::I400, [0x1F, 0x1C]),
        (8, Layout::I420, [0x1F, 0x0C]),
        (8, Layout::I422, [0x5F, 0x08]),
        (8, Layout::I444, [0x3F, 0x00]),
        (10, Layout::I400, [0x1F, 0x5C]),
        (10, Layout::I420, [0x1F, 0x4C]),
        (10, Layout::I422, [0x5F, 0x48]),
        (10, Layout::I444, [0x3F, 0x40]),
        (12, Layout::I400, [0x5F, 0x7C]),
        (12, Layout::I420, [0x5F, 0x6C]),
        (12, Layout::I422, [0x5F, 0x68]),
        (12, Layout::I444, [0x5F, 0x60]),
    ];
    for (depth, layout, flags) in cases {
        for with_alpha in [false, true] {
            let case = format!("{depth}-bit {layout:?}, alpha {with_alpha}");
            // Odd sizes cut the last chroma sample.
            let source = Source::new(75, 67, layout, depth);
            // BT.2020 with PQ in limited range, and P3 with BT.709's matrix.
            let cicp = if with_alpha {
                Cicp::new(12, 13, 1, true)
            } else {
                Cicp::new(9, 16, 9, false)
            };
            let file = source.encode(cicp, with_alpha, &EncodeOptions::new(6, 95));
            let read = container::read(&file).expect(&case);
            assert_eq!(read.cicp, Some(cicp), "{case}");
            let channels = layout.channels().len();
            assert_eq!(read.color.coded[0].depths, vec![depth; channels], "{case}");
            let mut expected = vec![[0x81, flags[0], flags[1], 0]];
            if with_alpha {
                let alpha = cases.iter().find(|c| (c.0, c.1) == (depth, Layout::I400));
                let flags = alpha.unwrap().2;
                expected.push([0x81, flags[0], flags[1], 0]);
            }
            assert_eq!(configurations(&file), expected, "{case}");

            let picture = decode(&file, 75 * 67).expect(&case);
            assert_eq!((picture.width(), picture.height()), (75, 67), "{case}");
            assert_eq!(picture.cicp(), cicp, "{case}");
            let planes = picture.color_planes().expect(&case);
            assert_eq!(planes.layout(), layout, "{case}");
            assert_eq!(planes.is_full_range(), cicp.full_range, "{case}");
            source.compare(&planes, 0, &coded(&read.color), &case);
            let alpha = picture.alpha_plane().expect(&case);
            assert_eq!(alpha.is_some(), with_alpha, "{case}");
            if let (Some(planes), Some(image)) = (alpha, &read.alpha) {
                assert!(planes.is_full_range(), "{case}");
                assert_eq!(image.coded[0].depths, [depth], "{case}");
                source.compare(&planes, channels, &coded(image), &case);
            }
            let mut out = vec![0; picture.rgba_len()];
            picture
                .write_rgba16(&mut out, crate::AlphaOutput::Straight)
                .expect(&case);
        }
    }
}

/// The colour description is in the AV1 data as well as the container.
#[test]
fn every_colour_description_av1_has_is_written_twice() {
    let source = Source::new(8, 8, Layout::I444, 10);
    let written = |cicp: Cicp| {
        let file = source.encode(cicp, false, &EncodeOptions::new(10, 50));
        let read = container::read(&file).unwrap();
        assert_eq!(read.cicp, Some(cicp));
        let header = SequenceHeader::find(&coded(&read.color)).unwrap();
        assert_eq!(header.cicp, cicp);
    };
    for primaries in [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 22] {
        written(Cicp::new(primaries, 1, 1, false));
    }
    for transfer in [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18] {
        written(Cicp::new(9, transfer, 9, true));
    }
    for matrix in [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14] {
        written(Cicp::new(1, 1, matrix, false));
    }
    written(Cicp::new(1, 13, 0, true));
}

#[test]
fn metadata_goes_with_planes_and_with_rgba() {
    let tiff = b"MM\0\x2A\0\0\0\x08\0\0\0\0\0\0";
    let options = EncodeOptions::new(10, 50)
        .with_icc_profile(b"a profile")
        .with_exif(tiff)
        .with_xmp(b"<x:xmpmeta/>");
    let source = Source::new(20, 10, Layout::I420, 10);
    let planes = source.encode(Cicp::new(9, 16, 9, true), true, &options);
    let rgba = encode_rgba8(vec![90; 20 * 10 * 4], 20, 10, &options).unwrap();
    for file in [planes, rgba] {
        let picture = decode(&file, 200).unwrap();
        assert!(picture.has_alpha());
        assert_eq!(picture.icc_profile(), Some(&b"a profile"[..]));
        assert_eq!(picture.exif(), Some(&tiff[..]));
        assert_eq!(picture.xmp(), Some(&b"<x:xmpmeta/>"[..]));
    }
}

/// Each kind of metadata, when empty, leaves the file as it is without it,
/// also when it was given before.
#[test]
fn empty_metadata_is_left_out() {
    let plain = EncodeOptions::new(10, 50);
    let source = Source::new(20, 10, Layout::I420, 8);
    let files = |options: &EncodeOptions<'_>| {
        [
            encode_rgba8(vec![90; 16], 2, 2, options).unwrap(),
            source.encode(Cicp::new(1, 13, 6, true), true, options),
        ]
    };
    let expected = files(&plain);
    let empty = [
        ("ICC", plain.with_icc_profile(b"")),
        ("Exif", plain.with_exif(b"")),
        ("XMP", plain.with_xmp(b"")),
        (
            "a second ICC",
            plain.with_icc_profile(b"a").with_icc_profile(b""),
        ),
        ("a second Exif", plain.with_exif(b"a").with_exif(b"")),
        ("a second XMP", plain.with_xmp(b"a").with_xmp(b"")),
    ];
    for (kind, options) in empty {
        assert!(files(&options) == expected, "{kind}");
    }
    for file in &expected {
        let picture = decode(file, 200).unwrap();
        assert_eq!(picture.icc_profile(), None);
        assert_eq!((picture.exif(), picture.xmp()), (None, None));
    }
}

#[test]
fn what_does_not_fit_the_picture_is_refused() {
    let source = Source::new(9, 7, Layout::I420, 10);
    let planes = source.planes();
    let (alpha, color) = planes.split_last().unwrap();
    let cicp = Cicp::new(1, 13, 6, true);
    let options = EncodeOptions::new(10, 50);
    let refusal = |image: PlanarImage<'_>| encode_planes(&image, &options).expect_err("refused");
    fn image<'a>(planes: &'a [InputPlane<'a>]) -> PlanarImage<'a> {
        PlanarImage::new(9, 7, Layout::I420, 10, Cicp::new(1, 13, 6, true), planes)
    }
    assert!(encode_planes(&image(color), &options).is_ok());

    for (width, height) in [(0, 7), (9, 0), (65_537, 1), (20_000, 20_000)] {
        assert_eq!(
            refusal(PlanarImage::new(
                width,
                height,
                Layout::I420,
                10,
                cicp,
                color
            )),
            EncodeError::Dimensions { width, height }
        );
    }
    for (options, error) in [
        (EncodeOptions::new(0, 50), EncodeError::Speed(0)),
        (EncodeOptions::new(6, 101), EncodeError::Quality(101)),
    ] {
        assert_eq!(encode_planes(&image(color), &options), Err(error));
    }
    for depth in [0, 7, 9, 11, 16] {
        assert_eq!(
            refusal(PlanarImage::new(9, 7, Layout::I420, depth, cicp, color)),
            EncodeError::BitDepth(depth)
        );
    }
    for actual in [0, 1, 2, 4] {
        assert_eq!(
            refusal(image(&planes[..actual])),
            EncodeError::PlaneCount {
                expected: 3,
                actual
            }
        );
    }
    let bytes = [0u8; 100];
    let narrow = InputPlane::new(Samples::U8(&bytes), 9);
    assert_eq!(
        refusal(image(&[color[0], narrow, color[2]])),
        EncodeError::SampleType { plane: Channel::Cb }
    );
    assert_eq!(
        refusal(image(color).with_alpha(narrow)),
        EncodeError::SampleType {
            plane: Channel::Alpha
        }
    );
    assert_eq!(
        refusal(PlanarImage::new(9, 7, Layout::I400, 8, cicp, &[*alpha])),
        EncodeError::SampleType {
            plane: Channel::Luma
        }
    );
    let samples = [0u16; 100];
    let of = |len: usize, stride| InputPlane::new(Samples::U16(&samples[..len]), stride);
    assert_eq!(
        refusal(image(&[color[0], color[1], of(100, 4)])),
        EncodeError::PlaneStride {
            plane: Channel::Cr,
            width: 5,
            stride: 4
        }
    );
    // Seven rows of nine, twelve apart, the last without its padding.
    assert!(encode_planes(&image(color).with_alpha(of(81, 12)), &options).is_ok());
    assert_eq!(
        refusal(image(color).with_alpha(of(80, 12))),
        EncodeError::PlaneLength {
            plane: Channel::Alpha,
            expected: 81,
            actual: 80
        }
    );
    assert_eq!(
        refusal(image(color).with_alpha(of(80, usize::MAX))),
        EncodeError::PlaneLength {
            plane: Channel::Alpha,
            expected: usize::MAX,
            actual: 80
        }
    );
    for (depth, most) in [(10, 1023u16), (12, 4095)] {
        let mut samples = [most; 63];
        let try_with = |samples: &[u16]| {
            let planes = [InputPlane::new(Samples::U16(samples), 9)];
            let image = PlanarImage::new(9, 7, Layout::I400, depth, cicp, &planes);
            encode_planes(&image, &options).map(|_| ())
        };
        assert_eq!(try_with(&samples), Ok(()));
        samples[62] = most + 1;
        let plane = Channel::Luma;
        assert_eq!(try_with(&samples), Err(EncodeError::SampleValue { plane }));
    }
}

#[test]
fn colour_descriptions_av1_does_not_have_are_refused() {
    let options = EncodeOptions::new(10, 50);
    let refusal = |layout, cicp| {
        let source = Source::new(8, 8, layout, 10);
        let planes = source.planes();
        let image = PlanarImage::new(8, 8, layout, 10, cicp, &planes[..planes.len() - 1]);
        encode_planes(&image, &options).expect_err("refused")
    };
    let full = |primaries, transfer, matrix| Cicp::new(primaries, transfer, matrix, true);
    for code in [0, 3, 13, 21, 23, 255, 257, u16::MAX] {
        let error = EncodeError::Primaries(code);
        assert_eq!(refusal(Layout::I444, full(code, 13, 6)), error);
    }
    for code in [0, 3, 19, 255, 269, u16::MAX] {
        let error = EncodeError::Transfer(code);
        assert_eq!(refusal(Layout::I444, full(1, code, 6)), error);
    }
    for code in [3, 15, 16, 17, 255, 256, u16::MAX] {
        let error = EncodeError::Matrix(code);
        assert_eq!(refusal(Layout::I444, full(1, 13, code)), error);
    }
    for layout in LAYOUTS.into_iter().filter(|l| *l != Layout::I444) {
        let error = EncodeError::IdentitySubsampled;
        assert_eq!(refusal(layout, full(1, 13, 0)), error, "{layout:?}");
    }
    assert_eq!(
        refusal(Layout::I444, Cicp::new(1, 13, 0, false)),
        EncodeError::SrgbLimitedRange
    );
}
