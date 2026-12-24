#![deny(unsafe_op_in_unsafe_fn)]

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::ffi::c_int;
use std::hint::assert_unchecked;
use std::ptr::NonNull;
use std::sync::Arc;
use std::{array, mem};

use zerocopy::{AsBytes, FromBytes, FromZeroes};

use crate::av1::dec::bitdepth::BitDepth;
use crate::av1::dec::disjoint_mut::{
    AsMutPtr, DisjointImmutGuard, DisjointMut, DisjointMutGuard, SliceBounds,
};
use crate::av1::dec::error::{Rav1dError, Rav1dResult};
use crate::av1::dec::ffi_safe::FFISafe;
use crate::av1::dec::headers::{
    Rav1dContentLightLevel, Rav1dFrameHeader, Rav1dMasteringDisplay, Rav1dPixelLayout,
    Rav1dSequenceHeader,
};
use crate::av1::dec::pixels::Pixels;
use crate::av1::dec::strided::Strided;
use crate::av1::dec::with_offset::WithOffset;

/// Number of bytes to align AND pad picture memory buffers by, so that SIMD
/// implementations can over-read by a few bytes, and use aligned read/write
/// instructions.
pub const RAV1D_PICTURE_ALIGNMENT: usize = 64;

// TODO(kkysen) Eventually the [`impl Default`] might not be needed.
#[derive(Clone, Default)]
pub struct Rav1dPictureParameters {
    pub w: c_int,
    pub h: c_int,
    pub layout: Rav1dPixelLayout,
    pub bpc: u8,
}

impl Rav1dPictureParameters {
    /// The bytes from one row to the next, for luma and for chroma.
    ///
    /// Rows are a multiple of 128 pixels wide. `None` when a stride does not
    /// fit its type.
    pub(crate) fn strides(&self) -> Option<[isize; 2]> {
        // A stride that is a multiple of 1024 puts the pixels of a column in
        // few cache sets.
        let unaliased = |stride: isize| match stride & 1023 {
            0 => stride.checked_add(RAV1D_PICTURE_ALIGNMENT as isize),
            _ => Some(stride),
        };
        let aligned_w = isize::try_from(self.w).ok()?.checked_add(127)? & !127;
        let y_stride = aligned_w.checked_mul(if self.bpc > 8 { 2 } else { 1 })?;
        let uv_stride = match self.layout {
            Rav1dPixelLayout::I400 => 0,
            Rav1dPixelLayout::I420 | Rav1dPixelLayout::I422 => unaliased(y_stride >> 1)?,
            Rav1dPixelLayout::I444 => unaliased(y_stride)?,
        };
        Some([unaliased(y_stride)?, uv_stride])
    }

    /// The rows of luma a whole picture takes. They are a multiple of 128, as
    /// blocks at the bottom edge reach past the last row that is shown.
    fn whole_rows(&self) -> Option<usize> {
        Some(usize::try_from(self.h).ok()?.checked_add(127)? & !127)
    }

    /// The bytes in a luma plane of `rows` rows, which is an even number,
    /// and in a chroma plane that goes with it.
    ///
    /// `None` when a plane does not fit the address space.
    fn pic_len(&self, strides: [isize; 2], rows: usize) -> Option<[usize; 2]> {
        let uv_h = match self.layout {
            Rav1dPixelLayout::I420 => rows >> 1,
            _ => rows,
        };
        let [y_stride, uv_stride] = strides.map(isize::unsigned_abs);
        Some([y_stride.checked_mul(rows)?, uv_stride.checked_mul(uv_h)?])
    }

    /// The bytes that planes of these sizes take in one buffer.
    ///
    /// `None` when they do not fit the address space.
    fn buf_len([y_len, uv_len]: [usize; 2]) -> Option<usize> {
        uv_len
            .checked_mul(2)?
            .checked_add(y_len)?
            // SIMD code may read and write this much past the last row.
            .checked_add(RAV1D_PICTURE_ALIGNMENT)
    }

    /// The bytes that [`Rav1dPicture::new`] takes for the samples of such a picture.
    ///
    /// `None` when they do not fit the address space.
    pub fn memory(&self, held_rows: Option<usize>) -> Option<usize> {
        let rows = held_rows.or_else(|| self.whole_rows())?;
        Self::buf_len(self.pic_len(self.strides()?, rows)?)
    }
}

#[derive(Clone, FromZeroes, FromBytes, AsBytes)]
#[repr(C, align(64))]
pub struct AlignedPixelChunk([u8; RAV1D_PICTURE_ALIGNMENT]);

const _: () = assert!(mem::align_of::<AlignedPixelChunk>() == RAV1D_PICTURE_ALIGNMENT);
const _: () = assert!(mem::size_of::<AlignedPixelChunk>() == RAV1D_PICTURE_ALIGNMENT);

/// The guaranteed length multiple of [`Rav1dPictureDataComponentInner`]s.
/// This is checked and [`assume`]d.
const RAV1D_PICTURE_GUARANTEED_MULTIPLE: usize = 64;

pub struct Rav1dPictureDataComponentInner {
    /// A ptr to the start of this slice of [`BitDepth::Pixel`]s.
    ///
    /// It is aligned to [`RAV1D_PICTURE_ALIGNMENT`].
    ptr: NonNull<u8>,

    /// The length of [`Self::ptr`] in [`u8`] bytes.
    ///
    /// It is a multiple of [`RAV1D_PICTURE_GUARANTEED_MULTIPLE`].
    len: usize,

    /// The stride of [`Self::ptr`] in [`u8`] bytes.
    stride: isize,
}

// SAFETY: `ptr` and `len` stand for a `&mut [u8]`, which is `Send`:
// nothing else reads or writes the bytes while a `Self` is in use.
unsafe impl Send for Rav1dPictureDataComponentInner {}

// SAFETY: A `&Self` gives out the pointer but does not access the bytes.
// `DisjointMut` does, and that needs its callers to keep to bytes of their own.
unsafe impl Sync for Rav1dPictureDataComponentInner {}

impl Rav1dPictureDataComponentInner {
    /// This is safe because `buf` is a `&mut` and thus unique,
    /// so it is sound to further subdivide it into disjoint `&mut`s.
    pub fn wrap_buf<BD: BitDepth>(buf: &mut [BD::Pixel], stride: usize) -> Self {
        let buf = AsBytes::as_bytes_mut(buf);
        let ptr = NonNull::new(buf.as_mut_ptr()).unwrap();
        assert!(ptr.cast::<AlignedPixelChunk>().is_aligned());
        let len = buf.len();
        assert!(len % RAV1D_PICTURE_GUARANTEED_MULTIPLE == 0);
        let stride = (stride * mem::size_of::<BD::Pixel>()) as isize;
        Self { ptr, len, stride }
    }
}

// SAFETY: We only store the raw pointer, so we never materialize a `&mut`.
unsafe impl AsMutPtr for Rav1dPictureDataComponentInner {
    type Target = u8;

    #[inline] // Inline so callers can see the assume.
    unsafe fn as_mut_ptr(ptr: *mut Self) -> *mut Self::Target {
        // SAFETY: Safe to dereference by unsafe preconditions.
        // Since we don't store any `&mut`s, just a raw ptr, we can have a `&Self`.
        let this = unsafe { &*ptr };

        // Assume this so that the compiler knows `ptr` is aligned.
        // Normally we'd store this as a slice so the compiler would know,
        // but since it's a ptr due to `DisjointMut`, we explicitly assume it here.
        // SAFETY: Checked by everything that creates a `Self`.
        unsafe { assert_unchecked(this.ptr.cast::<AlignedPixelChunk>().is_aligned()) };

        this.ptr.as_ptr()
    }

    #[inline] // Inline so callers can see the assume.
    fn len(&self) -> usize {
        // SAFETY: Checked by everything that creates a `Self`.
        unsafe { assert_unchecked(self.len % RAV1D_PICTURE_GUARANTEED_MULTIPLE == 0) };
        self.len
    }
}

pub struct Rav1dPictureDataComponent(DisjointMut<Rav1dPictureDataComponentInner>);

impl Pixels for Rav1dPictureDataComponent {
    fn byte_len(&self) -> usize {
        self.0.len()
    }

    fn as_byte_mut_ptr(&self) -> *mut u8 {
        self.0.as_mut_ptr()
    }
}

impl Strided for Rav1dPictureDataComponent {
    fn stride(&self) -> isize {
        // SAFETY: We're only accessing the `stride` fields, not `ptr`.
        unsafe { (*self.0.inner()).stride }
    }
}

impl Rav1dPictureDataComponent {
    pub fn wrap_buf<BD: BitDepth>(buf: &mut [BD::Pixel], stride: usize) -> Self {
        Self(DisjointMut::new(
            Rav1dPictureDataComponentInner::wrap_buf::<BD>(buf, stride),
        ))
    }

    pub fn with_offset<BD: BitDepth>(&self) -> Rav1dPictureDataComponentOffset<'_> {
        Rav1dPictureDataComponentOffset {
            data: self,
            offset: 0,
        }
    }

    /// Copies `n` rows of `src` that start at row `from` to row `to`.
    /// Both have the same stride.
    pub fn copy_rows(&self, to: usize, src: &Self, from: usize, n: usize) {
        assert_eq!(self.stride(), src.stride());
        let stride = self.stride().unsigned_abs();
        let dst = &mut *self.0.index_mut(to * stride..(to + n) * stride);
        let src = &*src.0.index(from * stride..(from + n) * stride);
        dst.copy_from_slice(src);
    }

    /// For borrows that give no access.
    #[cfg(debug_assertions)]
    pub(crate) fn samples(&self) -> &DisjointMut<Rav1dPictureDataComponentInner> {
        &self.0
    }

    #[inline] // Inline to see bounds checks in order to potentially elide them.
    #[cfg_attr(debug_assertions, track_caller)]
    pub fn index<'a, BD: BitDepth>(
        &'a self,
        index: usize,
    ) -> DisjointImmutGuard<'a, Rav1dPictureDataComponentInner, BD::Pixel> {
        self.0.element_as(index)
    }

    #[inline] // Inline to see bounds checks in order to potentially elide them.
    #[cfg_attr(debug_assertions, track_caller)]
    pub fn index_mut<'a, BD: BitDepth>(
        &'a self,
        index: usize,
    ) -> DisjointMutGuard<'a, Rav1dPictureDataComponentInner, BD::Pixel> {
        self.0.mut_element_as(index)
    }

    #[inline] // Inline to see bounds checks in order to potentially elide them.
    #[cfg_attr(debug_assertions, track_caller)]
    pub fn slice<'a, BD, I>(
        &'a self,
        index: I,
    ) -> DisjointImmutGuard<'a, Rav1dPictureDataComponentInner, [BD::Pixel]>
    where
        BD: BitDepth,
        I: SliceBounds,
    {
        self.0.slice_as(index)
    }

    #[inline] // Inline to see bounds checks in order to potentially elide them.
    #[cfg_attr(debug_assertions, track_caller)]
    pub fn slice_mut<'a, BD, I>(
        &'a self,
        index: I,
    ) -> DisjointMutGuard<'a, Rav1dPictureDataComponentInner, [BD::Pixel]>
    where
        BD: BitDepth,
        I: SliceBounds,
    {
        self.0.mut_slice_as(index)
    }
}

pub type Rav1dPictureDataComponentOffset<'a> = WithOffset<&'a Rav1dPictureDataComponent>;
pub type FFISafeRav1dPictureDataComponentOffset<'a> =
    WithOffset<*const FFISafe<'a, Rav1dPictureDataComponent>>;

impl<'a> Rav1dPictureDataComponentOffset<'a> {
    #[inline] // Inline to see bounds checks in order to potentially elide them.
    #[cfg_attr(debug_assertions, track_caller)]
    pub fn index<BD: BitDepth>(
        &self,
    ) -> DisjointImmutGuard<'a, Rav1dPictureDataComponentInner, BD::Pixel> {
        self.data.index::<BD>(self.offset)
    }

    #[inline] // Inline to see bounds checks in order to potentially elide them.
    #[cfg_attr(debug_assertions, track_caller)]
    pub fn index_mut<BD: BitDepth>(
        &self,
    ) -> DisjointMutGuard<'a, Rav1dPictureDataComponentInner, BD::Pixel> {
        self.data.index_mut::<BD>(self.offset)
    }

    #[inline] // Inline to see bounds checks in order to potentially elide them.
    #[cfg_attr(debug_assertions, track_caller)]
    pub fn slice<BD: BitDepth>(
        &self,
        len: usize,
    ) -> DisjointImmutGuard<'a, Rav1dPictureDataComponentInner, [BD::Pixel]> {
        self.data.slice::<BD, _>((self.offset.., ..len))
    }

    #[inline] // Inline to see bounds checks in order to potentially elide them.
    #[cfg_attr(debug_assertions, track_caller)]
    pub fn slice_mut<BD: BitDepth>(
        &self,
        len: usize,
    ) -> DisjointMutGuard<'a, Rav1dPictureDataComponentInner, [BD::Pixel]> {
        self.data.slice_mut::<BD, _>((self.offset.., ..len))
    }
}

/// Zeroed memory for the planes of one picture, aligned to [`RAV1D_PICTURE_ALIGNMENT`].
struct PictureBuf {
    ptr: NonNull<u8>,
    layout: Layout,
}

impl PictureBuf {
    fn new(len: usize) -> Rav1dResult<Self> {
        assert!(len != 0);
        let layout = Layout::from_size_align(len, RAV1D_PICTURE_ALIGNMENT)
            .map_err(|_| Rav1dError::OutOfMemory)?;
        // SAFETY: The size of `layout` is not 0, as `len` is not.
        let ptr = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(ptr).ok_or(Rav1dError::OutOfMemory)?;
        Ok(Self { ptr, layout })
    }
}

impl Drop for PictureBuf {
    fn drop(&mut self) {
        // SAFETY: `Self::new` got `ptr` from `alloc_zeroed` with this `layout`,
        // and nothing else frees it.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) }
    }
}

// SAFETY: `PictureBuf` owns the memory it points to and only frees it.
unsafe impl Send for PictureBuf {}

// SAFETY: A `&PictureBuf` gives no access to the memory.
unsafe impl Sync for PictureBuf {}

pub struct Rav1dPictureData {
    pub data: [Rav1dPictureDataComponent; 3],
    /// The memory [`Self::data`] points into.
    _buf: PictureBuf,
}

impl Rav1dPictureData {
    fn new(p: &Rav1dPictureParameters, strides: [isize; 2], rows: usize) -> Rav1dResult<Self> {
        let [y_len, uv_len] = p.pic_len(strides, rows).ok_or(Rav1dError::OutOfMemory)?;
        let len = Rav1dPictureParameters::buf_len([y_len, uv_len]);
        let len = len.ok_or(Rav1dError::OutOfMemory)?;
        let buf = PictureBuf::new(len)?;
        let component = |start: usize, len: usize, stride: isize| {
            assert!(start % RAV1D_PICTURE_ALIGNMENT == 0);
            assert!(len % RAV1D_PICTURE_GUARANTEED_MULTIPLE == 0);
            // SAFETY: `start` is one of the three offsets below, all of which
            // are at most the length of `buf`.
            let ptr = unsafe { buf.ptr.add(start) };
            // The planes do not overlap, so each has its bytes to itself.
            Rav1dPictureDataComponent(DisjointMut::new(Rav1dPictureDataComponentInner {
                ptr,
                len,
                stride,
            }))
        };
        let [y_stride, uv_stride] = strides;
        Ok(Self {
            data: [
                component(0, y_len, y_stride),
                component(y_len, uv_len, uv_stride),
                component(y_len + uv_len, uv_len, uv_stride),
            ],
            _buf: buf,
        })
    }
}

// TODO(kkysen) Eventually the [`impl Default`] might not be needed.
// It's needed currently for a [`mem::take`] that simulates a move,
// but once everything is Rusty, we may not need to clear the `dst` anymore.
// This also applies to the `#[derive(Default)]`
// on [`Rav1dPictureParameters`] and [`Rav1dPixelLayout`].
#[derive(Clone, Default)]
pub struct Rav1dPicture {
    pub seq_hdr: Option<Arc<Rav1dSequenceHeader>>,
    pub frame_hdr: Option<Arc<Rav1dFrameHeader>>,
    pub data: Option<Arc<Rav1dPictureData>>,
    pub stride: [isize; 2],
    pub p: Rav1dPictureParameters,
    pub content_light: Option<Arc<Rav1dContentLightLevel>>,
    pub mastering_display: Option<Arc<Rav1dMasteringDisplay>>,
}

impl Rav1dPicture {
    /// A picture with samples of its own: those of the whole picture,
    /// or with `held_rows` of only so many rows of luma, an even number.
    /// With 0 of them it has none until [`Self::take_samples`].
    pub fn new(
        w: c_int,
        h: c_int,
        held_rows: Option<usize>,
        bpc: u8,
        seq_hdr: Arc<Rav1dSequenceHeader>,
        frame_hdr: Option<Arc<Rav1dFrameHeader>>,
        content_light: Option<Arc<Rav1dContentLightLevel>>,
        mastering_display: Option<Arc<Rav1dMasteringDisplay>>,
    ) -> Rav1dResult<Self> {
        let p = Rav1dPictureParameters {
            w,
            h,
            layout: seq_hdr.layout,
            bpc,
        };
        let stride = p.strides().ok_or(Rav1dError::OutOfMemory)?;
        let rows = held_rows
            .or_else(|| p.whole_rows())
            .ok_or(Rav1dError::OutOfMemory)?;
        let data = match rows {
            0 => None,
            _ => Some(Arc::new(Rav1dPictureData::new(&p, stride, rows)?)),
        };
        Ok(Self {
            data,
            stride,
            p,
            seq_hdr: Some(seq_hdr),
            frame_hdr,
            content_light,
            mastering_display,
        })
    }

    /// Has the picture use the samples in `held`, which it takes, for `rows` rows of luma, an
    /// even number. What they are does not matter. If there are none, or not for planes like
    /// those of this picture, it gets samples of its own.
    pub fn take_samples(
        &mut self,
        held: &mut Option<Arc<Rav1dPictureData>>,
        rows: usize,
    ) -> Rav1dResult {
        let [y_len, uv_len] = (self.p.pic_len(self.stride, rows)).ok_or(Rav1dError::OutOfMemory)?;
        let [y_stride, uv_stride] = self.stride;
        let shape = [(y_len, y_stride), (uv_len, uv_stride), (uv_len, uv_stride)];
        let fits = |held: &Arc<Rav1dPictureData>| {
            let planes = held.data.iter();
            (planes.map(|plane| (plane.byte_len(), plane.stride()))).eq(shape)
        };
        self.data = Some(match held.take().filter(fits) {
            Some(held) => held,
            None => Arc::new(Rav1dPictureData::new(&self.p, self.stride, rows)?),
        });
        Ok(())
    }

    /// A picture like this one but `w` pixels wide, with samples of its own.
    pub fn new_like(&self, w: c_int) -> Rav1dResult<Self> {
        self.with_samples(w, None)
    }

    /// A picture like this one, with samples of its own for only `held_rows` rows of luma,
    /// an even number.
    pub fn new_like_with_rows(&self, held_rows: usize) -> Rav1dResult<Self> {
        self.with_samples(self.p.w, Some(held_rows))
    }

    /// A picture like this one but `w` pixels wide, with samples of its own: those of the
    /// whole picture, or with `held_rows` of only so many rows of luma, an even number.
    pub fn with_samples(&self, w: c_int, held_rows: Option<usize>) -> Rav1dResult<Self> {
        Self::new(
            w,
            self.p.h,
            held_rows,
            self.p.bpc,
            self.seq_hdr.clone().unwrap(),
            self.frame_hdr.clone(),
            self.content_light.clone(),
            self.mastering_display.clone(),
        )
    }

    /// Copies `n` rows of luma of `src`, which is as wide and of the same layout, that start
    /// at row `from` to row `to`, and the rows of chroma that go with them. `to` and `from`
    /// are even, and so is `n` unless these are the last rows of the picture.
    pub fn copy_rows(&self, to: usize, src: &Self, from: usize, n: usize) {
        let layout = self.p.layout;
        let [dst, src] = [self, src].map(|picture| &picture.data.as_ref().unwrap().data);
        dst[0].copy_rows(to, &src[0], from, n);
        if layout != Rav1dPixelLayout::I400 {
            let ss_ver = (layout == Rav1dPixelLayout::I420) as usize;
            for i in 1..3 {
                dst[i].copy_rows(to >> ss_ver, &src[i], from >> ss_ver, n + ss_ver >> ss_ver);
            }
        }
    }

    /// Moves `n` rows of luma that start at row `from` to the top of the plane,
    /// and the rows of chroma that go with them. Both numbers are even,
    /// and `from` is not less than `n`.
    pub fn move_rows_to_top(&self, from: usize, n: usize) {
        let layout = self.p.layout;
        let n_planes = if layout == Rav1dPixelLayout::I400 {
            1
        } else {
            3
        };
        for (i, plane) in self.data.as_ref().unwrap().data[..n_planes]
            .iter()
            .enumerate()
        {
            let ss_ver = (layout == Rav1dPixelLayout::I420 && i != 0) as u8;
            let stride = plane.stride().unsigned_abs();
            let [from, n] = [from, n].map(|rows| (rows >> ss_ver) * stride);
            // Other threads may be using the rest of the plane.
            plane
                .0
                .index_mut(..n)
                .copy_from_slice(&plane.0.index(from..from + n));
        }
    }

    pub fn lf_offsets<BD: BitDepth>(&self, y: c_int) -> [Rav1dPictureDataComponentOffset<'_>; 3] {
        // Init loopfilter offsets. Point the chroma offsets in 4:0:0 to the luma
        // plane here to avoid having additional in-loop branches in various places.
        // We never use those values, so it doesn't really matter what they point
        // at, as long as the offsets are valid.
        let layout = self.p.layout;
        let has_chroma = layout != Rav1dPixelLayout::I400;
        let data = &self.data.as_ref().unwrap().data;
        array::from_fn(|i| {
            let data = &data[has_chroma as usize * i];
            let ss_ver = layout == Rav1dPixelLayout::I420 && i != 0;
            data.with_offset::<BD>() + (y as isize * data.pixel_stride::<BD>() >> ss_ver as u8)
        })
    }
}
