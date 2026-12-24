#![deny(unsafe_op_in_unsafe_fn)]

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::ffi::c_int;
use std::hint::assert_unchecked;
use std::ptr::NonNull;
use std::sync::atomic::AtomicU32;
use std::sync::Arc;
use std::{array, mem};

use zerocopy::{AsBytes, FromBytes, FromZeroes};

use crate::bitdepth::BitDepth;
use crate::disjoint_mut::{
    AsMutPtr, DisjointImmutGuard, DisjointMut, DisjointMutGuard, SliceBounds,
};
use crate::error::{Rav1dError, Rav1dResult};
use crate::ffi_safe::FFISafe;
use crate::headers::{
    Rav1dContentLightLevel, Rav1dFrameHeader, Rav1dMasteringDisplay, Rav1dPixelLayout,
    Rav1dSequenceHeader,
};
use crate::internal::{Rav1dFrameContext, Rav1dFrameData};
use crate::pixels::Pixels;
use crate::strided::Strided;
use crate::with_offset::WithOffset;

/// Number of bytes to align AND pad picture memory buffers by, so that SIMD
/// implementations can over-read by a few bytes, and use aligned read/write
/// instructions.
pub const RAV1D_PICTURE_ALIGNMENT: usize = 64;

// TODO(kkysen) Eventually the [`impl Default`] might not be needed.
#[derive(Clone, Default)]
#[repr(C)]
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
    fn strides(&self) -> Option<[isize; 2]> {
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

    /// The bytes in the luma plane and in a chroma plane.
    ///
    /// Planes are a multiple of 128 rows high, of 64 when the chroma is
    /// subsampled. `None` when a plane does not fit the address space.
    pub fn pic_len(&self, strides: [isize; 2]) -> Option<[usize; 2]> {
        let aligned_h = usize::try_from(self.h).ok()?.checked_add(127)? & !127;
        let uv_h = match self.layout {
            Rav1dPixelLayout::I420 => aligned_h >> 1,
            _ => aligned_h,
        };
        let [y_stride, uv_stride] = strides.map(isize::unsigned_abs);
        Some([
            y_stride.checked_mul(aligned_h)?,
            uv_stride.checked_mul(uv_h)?,
        ])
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

    pub fn copy_from(&self, src: &Self) {
        let dst = &mut *self.0.index_mut(..);
        let src = &*src.0.index(..);
        dst.clone_from_slice(src);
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
    fn new(p: &Rav1dPictureParameters, strides: [isize; 2]) -> Rav1dResult<Self> {
        let [y_len, uv_len] = p.pic_len(strides).ok_or(Rav1dError::OutOfMemory)?;
        let len = uv_len
            .checked_mul(2)
            .and_then(|uv_len| uv_len.checked_add(y_len))
            // SIMD code may read and write this much past the last row.
            .and_then(|len| len.checked_add(RAV1D_PICTURE_ALIGNMENT))
            .ok_or(Rav1dError::OutOfMemory)?;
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
#[repr(C)]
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
    fn new(
        w: c_int,
        h: c_int,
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
        Ok(Self {
            data: Some(Arc::new(Rav1dPictureData::new(&p, stride)?)),
            stride,
            p,
            seq_hdr: Some(seq_hdr),
            frame_hdr,
            content_light,
            mastering_display,
        })
    }

    /// A picture like this one but `w` pixels wide, with samples of its own.
    pub fn new_like(&self, w: c_int) -> Rav1dResult<Self> {
        Self::new(
            w,
            self.p.h,
            self.p.bpc,
            self.seq_hdr.clone().unwrap(),
            self.frame_hdr.clone(),
            self.content_light.clone(),
            self.mastering_display.clone(),
        )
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

#[derive(Clone, Default)]
#[repr(C)]
pub(crate) struct Rav1dThreadPicture {
    pub p: Rav1dPicture,
    pub visible: bool,
    /// This can be set for inter frames, non-key intra frames,
    /// or for invisible keyframes that have not yet been made visible
    /// using the show-existing-frame mechanism.
    pub showable: bool,
    /// This is the first frame after a temporal delimiter.
    pub new_temporal_unit: bool,
    /// `[0]`: block data (including segmentation map and motion vectors)
    /// `[1]`: pixel data
    pub progress: Option<Arc<[AtomicU32; 2]>>,
}

pub(crate) fn rav1d_thread_picture_alloc(
    fc: &Box<[Rav1dFrameContext]>,
    content_light: Option<Arc<Rav1dContentLightLevel>>,
    mastering_display: Option<Arc<Rav1dMasteringDisplay>>,
    new_temporal_unit: &mut bool,
    f: &mut Rav1dFrameData,
    bpc: u8,
) -> Rav1dResult {
    let have_frame_mt = fc.len() > 1;
    let frame_hdr = &**f.frame_hdr.as_ref().unwrap();
    f.sr_cur = Rav1dThreadPicture {
        p: Rav1dPicture::new(
            frame_hdr.size.width[1],
            frame_hdr.size.height,
            bpc,
            f.seq_hdr.clone().unwrap(),
            f.frame_hdr.clone(),
            content_light,
            mastering_display,
        )?,
        visible: frame_hdr.show_frame != 0,
        showable: frame_hdr.showable_frame != 0,
        new_temporal_unit: mem::take(new_temporal_unit),
        progress: have_frame_mt.then(Default::default),
    };
    Ok(())
}
