// This whole module was originally copied from https://github.com/rust-av/dav1d-rs/
// (specifically https://github.com/rust-av/dav1d-rs/blob/94b1deaa1e25bf29c77bb5cc8a08ddaf7663eede/src/lib.rs)
// with modifications.
// `dav1d-rs` is under the MIT license, replicated here:
//
// MIT License
//
// Copyright (c) 2018 Luca Barbato
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

use std::ffi::c_int;
use std::fmt;
use std::fmt::{Debug, Formatter};
use std::ops::Range;
use std::sync::Arc;

pub use av_data::pixel;

use crate::av1::dec::bitdepth::BitDepth8;
use crate::av1::dec::data::Data;
use crate::av1::dec::decode::HeldRows;
use crate::av1::dec::error::Rav1dError;
pub use crate::av1::dec::headers::{
    Rav1dContentLightLevel as ContentLightLevel, Rav1dMasteringDisplay as MasteringDisplay,
    Rav1dPixelLayout as PixelLayout,
};
use crate::av1::dec::in_range::InRange;
use crate::av1::dec::internal::{Rav1dContext, Rav1dState, Rav1dTaskContext};
use crate::av1::dec::picture::Rav1dPicture;
pub use crate::av1::dec::picture::RAV1D_PICTURE_ALIGNMENT as PICTURE_ALIGNMENT;
use crate::av1::dec::settings::Rav1dSettings;
use crate::av1::dec::{
    rav1d_decode_picture, rav1d_decode_rows, rav1d_flush, rav1d_get_picture, rav1d_open,
    rav1d_send_data, Rav1dRowDecoder,
};

/// Settings for creating a new [`Decoder`] instance.
#[derive(Default)]
pub struct Settings {
    pub(crate) inner: Rav1dSettings,
}

const fn assert_send_sync<T: Send + Sync>() {}

const _: () = assert_send_sync::<Settings>();

impl Settings {
    /// Creates a new [`Settings`] instance with default settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets how many threads decode a frame, one of which is the calling one.
    ///
    /// The default is 1, 0 is one per logical processor, and 256 is the most.
    /// A frame never uses more than two on top of one for each tile.
    ///
    /// Returns [`Rav1dError::InvalidArgument`], and changes nothing, for more than 256.
    pub fn set_n_threads(&mut self, n_threads: u32) -> Result<(), Rav1dError> {
        self.inner.n_threads = u16::try_from(n_threads)
            .ok()
            .and_then(InRange::new)
            .ok_or(Rav1dError::InvalidArgument)?;
        Ok(())
    }

    pub fn get_n_threads(&self) -> u32 {
        self.inner.n_threads.get() as u32
    }

    pub fn set_apply_grain(&mut self, apply_grain: bool) {
        self.inner.apply_grain = apply_grain;
    }

    pub fn get_apply_grain(&self) -> bool {
        self.inner.apply_grain
    }

    pub fn set_frame_size_limit(&mut self, frame_size_limit: u32) {
        self.inner.frame_size_limit = frame_size_limit;
    }

    pub fn get_frame_size_limit(&self) -> u32 {
        self.inner.frame_size_limit
    }

    /// Sets the width and height a frame must have, as [`Picture::width`] and
    /// [`Picture::height`] give them. 0, the default, is for any.
    ///
    /// A frame of another size gives [`Rav1dError::OutOfRange`] at its header,
    /// before memory is taken for its samples.
    pub fn set_frame_size(&mut self, width: u32, height: u32) {
        self.inner.frame_size = [width, height];
    }
}

/// A `rav1d` decoder instance.
pub struct Decoder {
    ctx: Rav1dContext,
    state: Rav1dState<'static>,
    pending_data: Option<Data<'static>>,
}

impl Decoder {
    /// Creates a new [`Decoder`] instance with given [`Settings`].
    pub fn with_settings(settings: &Settings) -> Result<Self, Rav1dError> {
        Ok(Self {
            ctx: rav1d_open(&settings.inner),
            state: Rav1dState::default(),
            pending_data: None,
        })
    }

    /// Creates a new [`Decoder`] instance with the default settings.
    pub fn new() -> Result<Self, Rav1dError> {
        Self::with_settings(&Settings::default())
    }

    /// Flush the decoder.
    ///
    /// This drops the headers, data and frames that the decoder holds,
    /// so that a new stream can be sent to it.
    pub fn flush(&mut self) {
        rav1d_flush(&mut self.state);
    }

    /// Send new AV1 data to the decoder.
    ///
    /// After this returned `Ok(())` or `Err(`[`Rav1dError::TryAgain`]`)` there might be decoded frames
    /// available via [`Decoder::get_picture`].
    ///
    /// If a previous call returned [`Rav1dError::TryAgain`] then this must not be called again until
    /// [`Decoder::send_pending_data`] has returned `Ok(())`. Until then it returns
    /// [`Rav1dError::InvalidArgument`] and drops `buf`.
    pub fn send_data(&mut self, buf: Box<[u8]>) -> Result<(), Rav1dError> {
        if self.pending_data.is_some() {
            return Err(Rav1dError::InvalidArgument);
        }

        self.pending_data = Some(buf.into());
        self.send_pending_data()
    }

    /// Sends any pending data to the decoder.
    ///
    /// This has to be called after [`Decoder::send_data`] has returned `Err(`[`Rav1dError::TryAgain`]`)` to
    /// consume any futher pending data.
    ///
    /// After this returned `Ok(())` or `Err(`[`Rav1dError::TryAgain`]`)` there might be decoded frames
    /// available via [`Decoder::get_picture`].
    pub fn send_pending_data(&mut self) -> Result<(), Rav1dError> {
        if self.pending_data.is_none() {
            return Ok(());
        }
        rav1d_send_data(&self.ctx, &mut self.state, &mut self.pending_data).inspect_err(|err| {
            if *err != Rav1dError::TryAgain {
                self.pending_data = None;
            }
        })
    }

    /// Get the next decoded frame from the decoder.
    ///
    /// If this returns `Err(`[`Rav1dError::TryAgain`]`)` then further data has to be sent to the decoder
    /// before further decoded frames become available.
    pub fn get_picture(&mut self) -> Result<Picture, Rav1dError> {
        let pic = rav1d_get_picture(&self.ctx, &mut self.state)?;

        Ok(Picture {
            inner: Arc::new(pic),
        })
    }
}

const _: () = assert_send_sync::<Decoder>();

/// Decodes the first picture of `data`, which is read where it is.
///
/// Returns [`Rav1dError::TryAgain`] when there is no picture in it.
pub fn decode_picture(data: &[u8], settings: &Settings) -> Result<Picture, Rav1dError> {
    let pic = rav1d_decode_picture(&rav1d_open(&settings.inner), data.into())?;

    Ok(Picture {
        inner: Arc::new(pic),
    })
}

/// Takes rows of a picture that are finished. Returns whether to go on.
pub(crate) type RowSink<'a> = dyn FnMut(&Rows<'_>) -> bool + 'a;

/// Decodes the first picture of `data` and gives its rows to `sink`,
/// from the top down, each of them once.
///
/// On one thread the decoder keeps no more rows than it needs, so this takes
/// much less memory than [`decode_picture`]. On several it keeps the rows of
/// one or two rows of tiles, or the whole picture if that is no larger.
/// Only a picture with intra block copy is held whole on any number of threads.
/// Film grain is applied to the rows on their way to `sink`.
/// `sink` is called on the calling thread.
///
/// When `sink` returns `false` it is not called again,
/// and this returns [`Rav1dError::Stopped`].
/// An error can also come after some of the rows.
/// Returns [`Rav1dError::TryAgain`] when there is no picture in `data`.
pub fn decode_rows(
    data: &[u8],
    settings: &Settings,
    sink: &mut dyn FnMut(&Rows<'_>) -> bool,
) -> Result<(), Rav1dError> {
    rav1d_decode_rows(&rav1d_open(&settings.inner), data.into(), sink)
}

/// Decodes the first picture of its data one superblock row at a time, on the thread
/// that calls [`Self::step`]. So one thread can take turns between several pictures,
/// and several threads can have some each. It gives the rows [`decode_rows`] does on
/// one thread, and holds no more of them.
pub struct RowDecoder<'a>(Rav1dRowDecoder<'a>);

/// What a thread needs to decode besides what is kept for each picture, with room for the
/// samples of a superblock row. Any [`RowDecoder`] can use it for a step.
pub struct Scratch {
    task: Box<Rav1dTaskContext>,
    held: HeldRows,
}

const _: () = assert_send_sync::<RowDecoder<'_>>();

impl Scratch {
    pub fn new() -> Result<Self, Rav1dError> {
        Ok(Self {
            task: Rav1dTaskContext::new()?,
            held: HeldRows::default(),
        })
    }
}

impl<'a> RowDecoder<'a> {
    /// Reads the headers in `data`. Threads in `settings` do not matter.
    /// Returns [`Rav1dError::TryAgain`] when there is no picture in `data`.
    pub fn new(data: &'a [u8], settings: &Settings) -> Result<Self, Rav1dError> {
        Rav1dRowDecoder::new(&settings.inner, data.into()).map(Self)
    }

    /// Whether rows are given away as they are finished, and not all of them at the end.
    pub fn gives_parts(&self) -> bool {
        self.0.frame().gives_rows
    }

    /// How many tiles the picture has: how many threads can do most of the work of
    /// [`decode_rows`] at the same time.
    pub fn n_tiles(&self) -> usize {
        let tiling = &self.0.frame().frame_hdr().tiling;
        tiling.cols as usize * tiling.rows as usize
    }

    /// Decodes the next superblock row and gives the rows that are finished then to `sink`,
    /// if there are any. Returns whether there is more to decode.
    ///
    /// When `sink` returns `false` it is not called again,
    /// and this returns [`Rav1dError::Stopped`].
    ///
    /// # Panics
    ///
    /// May panic if it is called again after it returned `false` or an error.
    pub fn step(
        &mut self,
        scratch: &mut Scratch,
        sink: &mut dyn FnMut(&Rows<'_>) -> bool,
    ) -> Result<bool, Rav1dError> {
        (self.0).step(&mut scratch.task, &mut scratch.held, sink)
    }
}

/// Some rows of a picture that is being decoded.
pub struct Rows<'a> {
    pub(crate) picture: &'a Rav1dPicture,
    /// The rows of luma.
    pub(crate) rows: Range<c_int>,
    /// The row that is first in the luma plane.
    pub(crate) top: c_int,
}

impl<'a> Rows<'a> {
    /// The decoder must not write to `rows` of `picture` while this exists.
    /// `rows.start` is even, and so is `rows.end` unless it is the height.
    pub(crate) fn new(picture: &'a Rav1dPicture, rows: Range<c_int>, top: c_int) -> Self {
        Self { picture, rows, top }
    }

    /// Width of the picture.
    pub fn width(&self) -> u32 {
        self.picture.p.w.try_into().unwrap()
    }

    /// Height of the picture.
    pub fn height(&self) -> u32 {
        self.picture.p.h.try_into().unwrap()
    }

    /// Bits per sample: 8, 10 or 12.
    pub fn bit_depth(&self) -> usize {
        self.picture.p.bpc.into()
    }

    /// Pixel layout of the picture.
    pub fn pixel_layout(&self) -> PixelLayout {
        self.picture.p.layout
    }

    /// The rows of luma there are. The range starts at an even row,
    /// and ends before an even row or at the height of the picture.
    pub fn rows(&self) -> Range<u32> {
        self.rows.start.try_into().unwrap()..self.rows.end.try_into().unwrap()
    }

    /// Stride in bytes of the `component`.
    pub fn stride(&self, component: PlanarImageComponent) -> u32 {
        self.picture.stride[(component != PlanarImageComponent::Y) as usize]
            .try_into()
            .unwrap()
    }

    /// The samples of the `component` in [`Self::rows`], and nothing above or below them.
    /// It is empty when the picture does not have the `component`.
    pub fn plane(&self, component: PlanarImageComponent) -> &[u8] {
        let is_chroma = component != PlanarImageComponent::Y;
        let ss_ver = (is_chroma && self.pixel_layout() == PixelLayout::I420) as c_int;
        let top = self.top >> ss_ver;
        let start = (self.rows.start >> ss_ver) - top;
        let end = (self.rows.end + ss_ver >> ss_ver) - top;
        let stride = self.stride(component) as usize;
        let data = &self.picture.data.as_ref().unwrap().data[component.as_index()];
        let guard = data.slice::<BitDepth8, _>(start as usize * stride..end as usize * stride);
        // SAFETY: `Self` is only made after the last write to its rows, by the
        // thread that decodes the frame. The caller has it by reference for the length of one
        // call, and only after it returns can other rows take their place in the planes.
        // Until then other threads write to other rows, which are not in the slice.
        // So nothing writes to the slice as long as it is borrowed from `self`,
        // and there is no safe public way to have a `&mut` to it.
        unsafe { guard.get_unchecked() }
    }
}

/// A decoded frame.
#[derive(Clone)]
pub struct Picture {
    inner: Arc<Rav1dPicture>,
}

/// Frame component.
#[derive(Eq, PartialEq, Copy, Clone, Debug)]
pub enum PlanarImageComponent {
    /// Y component (Luminance).
    Y,
    /// U component (Chrominance).
    U,
    /// V component (Chrominance).
    V,
}

impl TryFrom<usize> for PlanarImageComponent {
    type Error = Rav1dError;
    fn try_from(index: usize) -> Result<Self, Self::Error> {
        match index {
            0 => Ok(Self::Y),
            1 => Ok(Self::U),
            2 => Ok(Self::V),
            _ => Err(Rav1dError::InvalidArgument),
        }
    }
}

impl PlanarImageComponent {
    pub const fn as_index(&self) -> usize {
        match self {
            Self::Y => 0,
            Self::U => 1,
            Self::V => 2,
        }
    }
}

/// Number of bits per component.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BitsPerComponent(pub u8);

impl BitsPerComponent {
    /// Get the number of bits per component from the high bit depth flag
    pub fn from_hbd(hbd: u8) -> Result<Self, Rav1dError> {
        match hbd {
            0 => Ok(Self(8)),
            1 => Ok(Self(10)),
            2 => Ok(Self(12)),
            _ => Err(Rav1dError::InvalidArgument),
        }
    }
}

impl Picture {
    /// Stride in bytes of the `component` for the decoded frame.
    pub fn stride(&self, component: PlanarImageComponent) -> u32 {
        let s = match component {
            PlanarImageComponent::Y => 0,
            _ => 1,
        };
        self.inner.stride[s].try_into().unwrap()
    }

    /// Plane data of the `component` for the decoded frame.
    pub fn plane<'a>(&'a self, component: PlanarImageComponent) -> &'a [u8] {
        let data = &self.inner.data.as_ref().unwrap().data;
        let component = &data[component.as_index()];
        let guard = component.slice::<BitDepth8, _>(..);
        // SAFETY: [`Picture`] is only created after decoding is complete
        // (in [`Decoder::get_picture`], which calls [`rav1d_get_picture`]).
        // Thus, the decoder no longer writes to this data,
        // and there are no other safe public ways to have a `&mut` to this data.
        unsafe { guard.get_unchecked() }
    }

    /// Bit depth of the plane data.
    ///
    /// This returns 8 or 16 for the underlying integer type used for the plane data.
    ///
    /// Check [`Picture::bits_per_component`] for the number of bits that are used.
    pub fn bit_depth(&self) -> usize {
        self.inner.p.bpc.into()
    }

    /// Bits used per component of the plane data.
    ///
    /// Check [`Picture::bit_depth`] for the number of storage bits.
    pub fn bits_per_component(&self) -> Option<BitsPerComponent> {
        BitsPerComponent::from_hbd(self.inner.seq_hdr.as_ref().unwrap().hbd).ok()
    }

    /// Width of the frame.
    pub fn width(&self) -> u32 {
        self.inner.p.w.try_into().unwrap()
    }

    /// Height of the frame.
    pub fn height(&self) -> u32 {
        self.inner.p.h.try_into().unwrap()
    }

    /// Pixel layout of the frame.
    pub fn pixel_layout(&self) -> PixelLayout {
        self.inner.p.layout
    }

    /// How bright the content is, when the stream says so.
    pub fn content_light(&self) -> Option<&ContentLightLevel> {
        self.inner.content_light.as_deref()
    }

    /// The display the content was mastered on, when the stream says so.
    pub fn mastering_display(&self) -> Option<&MasteringDisplay> {
        self.inner.mastering_display.as_deref()
    }

    /// Chromaticity coordinates of the source colour primaries.
    pub fn color_primaries(&self) -> pixel::ColorPrimaries {
        self.inner.seq_hdr.as_ref().unwrap().pri.into()
    }

    /// Transfer characteristics function.
    pub fn transfer_characteristic(&self) -> pixel::TransferCharacteristic {
        self.inner.seq_hdr.as_ref().unwrap().trc.into()
    }

    /// Matrix coefficients used in deriving luma and chroma signals from the
    /// green, blue and red or X, Y and Z primaries.
    pub fn matrix_coefficients(&self) -> pixel::MatrixCoefficients {
        self.inner
            .seq_hdr
            .as_ref()
            .unwrap()
            .mtrx
            .try_into()
            .unwrap()
    }

    /// YUV color range.
    pub fn color_range(&self) -> pixel::YUVRange {
        self.inner.seq_hdr.as_ref().unwrap().color_range.into()
    }

    /// Sample position for subsampled chroma.
    pub fn chroma_location(&self) -> Option<pixel::ChromaLocation> {
        self.inner.seq_hdr.as_ref().unwrap().chr.try_into().ok()
    }
}

impl Debug for Picture {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        f.debug_struct("Picture")
            .field("width", &self.width())
            .field("height", &self.height())
            .field("bit_depth", &self.bit_depth())
            .field("pixel_layout", &self.pixel_layout())
            .field("color_primaries", &self.color_primaries())
            .field("transfer_characteristic", &self.transfer_characteristic())
            .field("matrix_coefficients", &self.matrix_coefficients())
            .field("color_range", &self.color_range())
            .field("chroma_location", &self.chroma_location())
            .finish()
    }
}

#[test]
fn settings_out_of_range_are_refused() {
    let mut settings = Settings::new();
    settings.set_n_threads(256).unwrap();
    for n_threads in [257, 1 << 16, u32::MAX] {
        assert_eq!(
            settings.set_n_threads(n_threads),
            Err(Rav1dError::InvalidArgument)
        );
    }
    assert_eq!(settings.get_n_threads(), 256);
}
