use std::alloc::{alloc, Layout};
use std::array;
use std::ffi::{c_int, c_uint};
use std::mem;
use std::ops::{Deref, Range};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use atomig::Atom;
use strum::FromRepr;
use zerocopy::{AsBytes, FromBytes, FromZeroes};

use crate::av1::dec::align::{Align16, Align64, AlignedVec2, AlignedVec64};
use crate::av1::dec::bitdepth::{BitDepth, BitDepth16, BitDepth8, BPC};
use crate::av1::dec::cdef::Rav1dCdefDSPContext;
use crate::av1::dec::cdf::CdfContext;
use crate::av1::dec::cpu::{rav1d_get_cpu_flags, CpuFlags};
use crate::av1::dec::data::Data;
use crate::av1::dec::decode::FrameSteps;
use crate::av1::dec::disjoint_mut::DisjointMut;
use crate::av1::dec::env::BlockContext;
use crate::av1::dec::error::{Rav1dError, Rav1dResult};
use crate::av1::dec::filmgrain::{Rav1dFilmGrainDSPContext, GRAIN_HEIGHT, GRAIN_WIDTH};
use crate::av1::dec::headers::{
    Rav1dContentLightLevel, Rav1dFrameHeader, Rav1dMasteringDisplay, Rav1dPixelLayout,
    Rav1dSequenceHeader,
};
use crate::av1::dec::ipred::Rav1dIntraPredDSPContext;
use crate::av1::dec::itx::Rav1dInvTxfmDSPContext;
use crate::av1::dec::levels::{SegmentId, TxfmType};
use crate::av1::dec::lf_mask::{Av1Filter, Av1FilterLUT, Av1Restoration, Av1RestorationUnit};
use crate::av1::dec::loopfilter::Rav1dLoopFilterDSPContext;
use crate::av1::dec::looprestoration::Rav1dLoopRestorationDSPContext;
use crate::av1::dec::lr_apply::LrRestorePlanes;
use crate::av1::dec::mc::Rav1dMCDSPContext;
use crate::av1::dec::msac::{MsacContext, Rav1dMsacDSPContext};
use crate::av1::dec::pal::Rav1dPalDSPContext;
use crate::av1::dec::picture::Rav1dPicture;
use crate::av1::dec::recon::{
    rav1d_backup_ipred_edge, rav1d_copy_pal_block_uv, rav1d_copy_pal_block_y, rav1d_filter_sbrow,
    rav1d_filter_sbrow_deblock_cols, rav1d_filter_sbrow_deblock_rows, rav1d_read_pal_plane,
    rav1d_read_pal_uv, rav1d_recon_b_inter, rav1d_recon_b_intra, BackupIpredEdgeFn, CopyPalBlockFn,
    FilterSbrowFn, ReadPalPlaneFn, ReadPalUVFn, ReconBInterFn, ReconBIntraFn,
};
use crate::av1::dec::refmvs::{RefMvsFrame, RefmvsTile};
use crate::av1::dec::relaxed_atomic::RelaxedAtomic;

#[derive(Default)]
pub struct Rav1dDSPContext {
    pub pal: Rav1dPalDSPContext,
    pub msac: Rav1dMsacDSPContext,
}

impl Rav1dDSPContext {
    pub const fn default() -> Self {
        Self {
            pal: Rav1dPalDSPContext::default(),
            msac: Rav1dMsacDSPContext::default(),
        }
    }

    pub const fn new(flags: CpuFlags) -> Self {
        Self {
            pal: Rav1dPalDSPContext::new(flags),
            msac: Rav1dMsacDSPContext::new(flags),
        }
    }

    pub fn get() -> &'static Self {
        static DSP: OnceLock<Rav1dDSPContext> = OnceLock::new();
        DSP.get_or_init(|| {
            let flags = rav1d_get_cpu_flags();
            Self::new(flags)
        })
    }
}

impl Default for &'static Rav1dDSPContext {
    fn default() -> Self {
        Rav1dDSPContext::get()
    }
}

pub(crate) struct Rav1dBitDepthDSPContext {
    pub fg: Rav1dFilmGrainDSPContext,
    pub ipred: Rav1dIntraPredDSPContext,
    pub mc: Rav1dMCDSPContext,
    pub itx: Rav1dInvTxfmDSPContext,
    pub lf: Rav1dLoopFilterDSPContext,
    pub cdef: Rav1dCdefDSPContext,
    pub lr: Rav1dLoopRestorationDSPContext,
}

impl Rav1dBitDepthDSPContext {
    pub const fn _default<BD: BitDepth>() -> Self {
        Self {
            fg: Rav1dFilmGrainDSPContext::default::<BD>(),
            ipred: Rav1dIntraPredDSPContext::default::<BD>(),
            mc: Rav1dMCDSPContext::default::<BD>(),
            itx: Rav1dInvTxfmDSPContext::default::<BD>(),
            lf: Rav1dLoopFilterDSPContext::default::<BD>(),
            cdef: Rav1dCdefDSPContext::default::<BD>(),
            lr: Rav1dLoopRestorationDSPContext::default::<BD>(),
        }
    }

    pub const fn new<BD: BitDepth>(flags: CpuFlags, bpc: u8) -> Self {
        Self {
            fg: Rav1dFilmGrainDSPContext::new::<BD>(flags),
            ipred: Rav1dIntraPredDSPContext::new::<BD>(flags),
            mc: Rav1dMCDSPContext::new::<BD>(flags),
            itx: Rav1dInvTxfmDSPContext::new::<BD>(flags, bpc),
            lf: Rav1dLoopFilterDSPContext::new::<BD>(flags),
            cdef: Rav1dCdefDSPContext::new::<BD>(flags),
            lr: Rav1dLoopRestorationDSPContext::new::<BD>(flags, bpc),
        }
    }

    pub fn get(bpc: u8) -> Option<&'static Self> {
        static BPC8: OnceLock<Rav1dBitDepthDSPContext> = OnceLock::new();
        static BPC10: OnceLock<Rav1dBitDepthDSPContext> = OnceLock::new();
        static BPC12: OnceLock<Rav1dBitDepthDSPContext> = OnceLock::new();
        Some(match bpc {
            8 => BPC8.get_or_init(|| {
                let flags = rav1d_get_cpu_flags();
                Self::new::<BitDepth8>(flags, bpc)
            }),
            10 => BPC10.get_or_init(|| {
                let flags = rav1d_get_cpu_flags();
                Self::new::<BitDepth16>(flags, bpc)
            }),
            12 => BPC12.get_or_init(|| {
                let flags = rav1d_get_cpu_flags();
                Self::new::<BitDepth16>(flags, bpc)
            }),
            _ => return None,
        })
    }
}

impl Default for &'static Rav1dBitDepthDSPContext {
    fn default() -> Self {
        // Just need to choose one for default initialization, not an actual default,
        // but it doesn't hurt to initialize this slightly early.
        Rav1dBitDepthDSPContext::get(8).unwrap()
    }
}

#[derive(Clone, Default)]
pub(crate) struct Rav1dTileGroupHeader {
    pub start: c_int,
    pub end: c_int,
}

#[derive(Clone)]
pub(crate) struct Rav1dTileGroup<'a> {
    pub data: Data<'a>,
    pub hdr: Rav1dTileGroupHeader,
}

pub type GrainLut<Entry> = [[Entry; GRAIN_WIDTH]; GRAIN_HEIGHT + 1];

/// The fields are in this order, with bytes after them, for the x86 grain
/// kernels: they load four bytes from one before the entry of `scaling` they
/// want, so the entry is the high byte of a word. The first entry's load starts
/// in `grain_lut` and the last entry's ends in `_after`. Left to choose, the
/// compiler puts `scaling` first, and the load then starts before a boxed
/// `GrainBD`, on a page that need not be there.
#[repr(C)]
pub struct GrainBD<BD: BitDepth> {
    pub grain_lut: Align16<[GrainLut<BD::Entry>; 3]>,
    // TODO(kkysen) can use `BD::SCALING_LEN` directly with `#![feature(generic_const_exprs)]` when stabilized
    pub scaling: Align64<[BD::Scaling; 3]>,
    _after: [u8; 8],
}

// Implemented manually since we don't require `BD: Default`.
impl<BD: BitDepth> Default for GrainBD<BD> {
    fn default() -> Self {
        Self {
            grain_lut: Default::default(),
            scaling: Default::default(),
            _after: [0; 8],
        }
    }
}

/// What a decoder keeps between calls.
#[derive(Default)]
pub(crate) struct Rav1dState<'a> {
    /// The tiles of the frame whose header is in [`Self::frame_hdr`].
    /// It is decoded once all of them are there.
    pub tiles: Vec<Rav1dTileGroup<'a>>,
    pub n_tiles: c_int,
    pub seq_hdr: Option<Arc<Rav1dSequenceHeader>>,
    pub frame_hdr: Option<Arc<Rav1dFrameHeader>>,
    pub content_light: Option<Arc<Rav1dContentLightLevel>>,
    pub mastering_display: Option<Arc<Rav1dMasteringDisplay>>,

    /// Data that is still to be parsed.
    pub in_0: Option<Data<'a>>,
    /// The decoded picture that the caller has not taken yet.
    pub out: Option<Rav1dPicture>,
    /// The rows of [`Self::out`] were given away while it was decoded.
    pub rows_given: bool,
    /// Do not decode the first frame, but leave it in [`Self::frame`].
    pub stop_at_frame: bool,
    /// Do not even make the first frame, but leave its headers in [`Self::headers`].
    pub stop_at_headers: bool,
    pub headers: Option<(Arc<Rav1dSequenceHeader>, Arc<Rav1dFrameHeader>)>,
    pub frame: Option<FrameSteps<'a>>,

    /// The layers of the first operating point. OBUs of others are skipped.
    pub operating_point_idc: c_uint,
}

/// What does not change while a decoder lives.
pub(crate) struct Rav1dContext {
    pub dsp: &'static Rav1dDSPContext,

    /// The most threads that decode a frame. At least 1.
    pub n_threads: u16,
    pub apply_grain: bool,
    pub frame_size_limit: c_uint,
    /// The width and height a frame must have. 0 for any.
    pub frame_size: [c_uint; 2],
}

pub(crate) struct Rav1dFrameContextBdFn {
    pub recon_b_intra: ReconBIntraFn,
    pub recon_b_inter: ReconBInterFn,
    pub deblock_cols: FilterSbrowFn,
    pub deblock_rows: FilterSbrowFn,
    pub filter_sbrow: FilterSbrowFn,
    pub backup_ipred_edge: BackupIpredEdgeFn,
    pub copy_pal_block_y: CopyPalBlockFn,
    pub copy_pal_block_uv: CopyPalBlockFn,
    pub read_pal_plane: ReadPalPlaneFn,
    pub read_pal_uv: ReadPalUVFn,
}

impl Rav1dFrameContextBdFn {
    pub const fn new<BD: BitDepth>() -> Self {
        Self {
            recon_b_inter: rav1d_recon_b_inter::<BD>,
            recon_b_intra: rav1d_recon_b_intra::<BD>,
            deblock_cols: rav1d_filter_sbrow_deblock_cols::<BD>,
            deblock_rows: rav1d_filter_sbrow_deblock_rows::<BD>,
            filter_sbrow: rav1d_filter_sbrow::<BD>,
            backup_ipred_edge: rav1d_backup_ipred_edge::<BD>,
            copy_pal_block_y: rav1d_copy_pal_block_y::<BD>,
            copy_pal_block_uv: rav1d_copy_pal_block_uv::<BD>,
            read_pal_plane: rav1d_read_pal_plane::<BD>,
            read_pal_uv: rav1d_read_pal_uv::<BD>,
        }
    }

    pub const fn get(bpc: BPC) -> &'static Self {
        const BPC8: Rav1dFrameContextBdFn = Rav1dFrameContextBdFn::new::<BitDepth8>();
        const BPC16: Rav1dFrameContextBdFn = Rav1dFrameContextBdFn::new::<BitDepth16>();
        match bpc {
            BPC::BPC8 => &BPC8,
            BPC::BPC16 => &BPC16,
        }
    }
}

#[derive(Default)]
pub(crate) struct TxLpfRightEdge {
    /// `.len() = h * 2`
    inner: DisjointMut<Vec<u8>>,
}

impl TxLpfRightEdge {
    pub fn try_resize(&mut self, right_edge_size: usize, value: u8) -> Rav1dResult {
        self.inner.try_resize(right_edge_size * 32 * 2, value)
    }

    pub fn get<'a>(
        &'a self,
        index_y: Range<usize>,
        index_uv: Range<usize>,
    ) -> (
        impl 'a + Deref<Target = [u8]>,
        impl 'a + Deref<Target = [u8]>,
    ) {
        let mid = self.inner.len() / 2;
        assert!(index_y.end <= mid);
        let (uv_start, uv_end) = (index_uv.start + mid, index_uv.end + mid);
        (
            self.inner.index(index_y),
            self.inner.index(uv_start..uv_end),
        )
    }

    pub fn copy_from_slice_y(&self, index: Range<usize>, src: &[u8]) {
        #[allow(unused_mut)]
        let mut slice_mut = self.inner.index_mut(index);
        slice_mut.copy_from_slice(src);
    }

    pub fn copy_from_slice_uv(&self, index: Range<usize>, src: &[u8]) {
        let mid = self.inner.len() / 2;
        #[allow(unused_mut)]
        let mut slice_mut = self.inner.index_mut(index.start + mid..index.end + mid);
        slice_mut.copy_from_slice(src);
    }
}

/// loopfilter
#[derive(Default)]
pub struct Rav1dFrameContextLf {
    /// The filter levels of each 4x4 block, luma and chroma: see [`Rav1dFrameData::level_row`].
    /// With [`Self::by_sbrow`] or [`Self::same_levels`] they are for one superblock
    /// row and the row above it, which comes first.
    pub level: DisjointMut<AlignedVec2<u8>>,
    /// [`Self::level`] is the same for all blocks, and is not written for each of them.
    pub same_levels: bool,
    /// The first 4x4 row [`Self::level`] is for, not counting the row above it.
    /// It has no meaning with [`Self::same_levels`].
    pub level_start: c_int,
    /// See [`Rav1dFrameData::mask_row`]. With [`Self::by_sbrow`] this is for two rows of
    /// 128x128 blocks, and with [`Rav1dFrameData::ring`] for as many as that says.
    /// Otherwise it is for the whole frame.
    pub mask: Vec<Av1Filter>,
    /// Superblock rows are decoded and filtered in turn.
    pub by_sbrow: bool,
    pub lr_mask: Vec<Av1Restoration>,
    pub lim_lut: Align16<Av1FilterLUT>,
    pub lvl: [[u8; 4]; SegmentId::COUNT], /* [8 seg_id][4 dir] */
    pub tx_lpf_right_edge: TxLpfRightEdge,
    // cdef_line_buf was originally aligned to 32 bytes, but we need to pass
    // both cdef_line_buf and lr_line_buf as the same parameter type to
    // backup2lines.
    pub cdef_line_buf: DisjointMut<AlignedVec64<u8>>, /* AlignedVec32<DynPixel> */
    pub lr_line_buf: DisjointMut<AlignedVec64<u8>>,
    /// See [`Rav1dFrameData::cdef_lines`].
    pub cdef_line: [usize; 3], /* [3 plane] */
    /// For how many superblock rows [`Self::cdef_line_buf`] and [`Self::lr_line_buf`] have
    /// room, a power of two. With more than one, any number of them go through the filters
    /// that come after the loop filter at the same time.
    pub filter_sbrows: c_int,
    /// See [`Rav1dFrameData::lr_lines`].
    pub lr_lpf_line: [usize; 3], /* plane */

    // in-loop filter per-frame state keeping
    pub start_of_tile_row: Vec<u8>,
    pub restore_planes: LrRestorePlanes,
}

#[derive(Default)]
pub(crate) struct Rav1dFrameData<'a> {
    pub seq_hdr: Option<Arc<Rav1dSequenceHeader>>,
    pub frame_hdr: Option<Arc<Rav1dFrameHeader>>,
    // during block coding / reconstruction
    pub cur: Rav1dPicture,
    /// How many threads decode this frame.
    pub n_threads: usize,
    /// The rows of [`Self::cur`] are given away as they are finished.
    pub gives_rows: bool,
    /// The planes of [`Self::cur`] have room for one superblock row and the 8
    /// rows of luma above it, which the filters still change. Finished rows are
    /// given away before the next superblock row takes their place.
    pub windowed: bool,
    /// The row of the picture that is first in the luma plane of [`Self::cur`].
    /// It is 0 unless [`Self::windowed`] is set, and negative for the first
    /// superblock row, which has nothing above it.
    pub top: c_int,
    /// With several threads, the planes of [`Self::cur`] may have room for only this
    /// many superblock rows, a power of two, which they take in turn. Above the
    /// first of them, 8 rows of luma are left for those that end the last one.
    pub ring: Option<c_int>,
    /// Which bits of a 4x4 row count in [`Self::plane_row`]:
    /// all of them unless there is a [`Self::ring`].
    pub row_mask: c_int,
    // after super-resolution upscaling
    pub sr_cur: Rav1dPicture,
    /// The segment of each 4x4 block, when the frame has segmentation.
    pub cur_segmap: DisjointMut<Vec<SegmentId>>,
    pub tiles: Vec<Rav1dTileGroup<'a>>,

    // for super-resolution
    pub resize_step: [c_int; 2],  /* y, uv */
    pub resize_start: [c_int; 2], /* y, uv */

    /// The tiles that are being decoded: all of the frame,
    /// or those of one tile row when one thread decodes them.
    pub ts: Vec<Rav1dTileState<'a>>,
    pub dsp: &'static Rav1dBitDepthDSPContext,

    // `ipred_edge` contains 3 arrays of size `ipred_edge_off`. Use `index *
    // ipred_edge_off` to access one of the sub-arrays. Note that `ipred_edge_off`
    // is in pixel units (not bytes), so use `slice_as`/`mut_slice_as` and an offset
    // in pixel units when slicing.
    pub ipred_edge: DisjointMut<AlignedVec64<u8>>, // DynPixel
    pub ipred_edge_off: usize,
    /// How many rows each sub-array has: one, which all tile rows use in turn,
    /// or one for each tile row.
    pub ipred_edge_rows: usize,

    pub b4_stride: isize,
    pub w4: c_int,
    pub h4: c_int,
    pub bw: c_int,
    pub bh: c_int,
    pub sb128w: c_int,
    pub sb128h: c_int,
    pub sbh: c_int,
    pub sb_shift: c_int,
    pub sb_step: c_int,
    pub sr_sb128w: c_int,
    pub dq: [[[RelaxedAtomic<u16>; 2]; 3]; SegmentId::COUNT], /* [SegmentId::COUNT][3 plane][2 dc/ac] */
    pub qm: [[Option<&'static [u8]>; 3]; 19],                 /* [3 plane][19] */
    pub a: Vec<BlockContext>,                                 /* len = w*tile_rows */
    pub rf: RefMvsFrame,
    pub bitdepth_max: c_int,

    pub lf: Rav1dFrameContextLf,
}

impl Rav1dFrameHeader {
    pub fn has_deblocking(&self) -> bool {
        self.loopfilter.level_y != [0; 2]
    }

    /// Whether a CDEF strength that blocks can have is not 0.
    pub fn has_cdef_strength(&self) -> bool {
        let n_strengths = 1 << self.cdef.n_bits;
        [&self.cdef.y_strength, &self.cdef.uv_strength]
            .iter()
            .any(|strengths| strengths[..n_strengths].iter().any(|&s| s != 0))
    }
}

impl Rav1dFrameData<'_> {
    pub fn bd_fn(&self) -> &'static Rav1dFrameContextBdFn {
        let bpc = BPC::from_bitdepth_max(self.bitdepth_max);
        Rav1dFrameContextBdFn::get(bpc)
    }

    /// Offset in [`Self::ipred_edge`], in pixels, of the row of plane `pl` with
    /// the unfiltered pixels above the superblock row a tile is decoding.
    pub fn ipred_edge_row(&self, pl: usize, ts: &Rav1dTileState) -> usize {
        let row = if self.ipred_edge_rows == 1 {
            0
        } else {
            ts.tiling.row as usize
        };
        self.ipred_edge_off * pl + self.sb128w as usize * 128 * row
    }

    /// The row in the planes of [`Self::cur`] where the 4x4 row `by` starts,
    /// in luma or in a plane that is subsampled by `ss_ver`.
    #[inline(always)]
    pub fn plane_row(&self, by: c_int, ss_ver: c_int) -> isize {
        (4 * ((by & self.row_mask) >> ss_ver) - (self.top >> ss_ver)) as isize
    }

    /// The row of [`Rav1dFrameContextLf::level`] for the 4x4 row `by` of luma,
    /// or of a chroma plane that is subsampled by `ss_ver`.
    pub fn level_row(&self, by: c_int, ss_ver: c_int) -> usize {
        if self.lf.same_levels {
            return 1 + ((by & self.sb_step - 1) >> ss_ver) as usize;
        }
        let lead = self.lf.by_sbrow as c_int;
        (lead + (by >> ss_ver) - (self.lf.level_start >> ss_ver)) as usize
    }

    /// Index in [`Rav1dFrameContextLf::mask`] of the first block of the row
    /// `sb128y` of 128x128 blocks.
    pub fn mask_row(&self, sb128y: c_int) -> c_int {
        let row = match self.ring {
            _ if self.lf.by_sbrow => sb128y & 1,
            Some(ring) => sb128y & ring - 1,
            None => sb128y,
        };
        row * self.sb128w
    }

    /// Clears the masks of the last superblock row that can be decoded once `sby` is given away.
    ///
    /// With a [`Self::ring`] there are as many rows of masks as it has superblock rows.
    /// No thread uses these masks at that time: the row they were for before is at least
    /// as far up as `sby - 1`, whose masks the filters read last for `sby`.
    pub fn clear_next_masks(&self, sby: c_int) {
        let Some(ring) = self.ring else { return };
        let by = sby + ring - 1 << self.sb_shift;
        if by & 31 == 0 && by < self.bh {
            let start = self.mask_row(by >> 5) as usize;
            for mask in &self.lf.mask[start..][..self.sb128w as usize] {
                mask.clear();
            }
        }
    }

    /// Offsets in [`Rav1dFrameContextLf::cdef_line_buf`], in pixels, of two rows of each
    /// plane as they were before CDEF. Superblock row `sby` has two such sets, which take
    /// turns as the rows above the blocks being filtered. If it is filtered at the same
    /// time as the superblock row below, set 2 has the first two rows that go with that one.
    pub fn cdef_lines<BD: BitDepth>(&self, sby: c_int, set: usize) -> [usize; 3] {
        let slot = (sby & self.lf.filter_sbrows - 1) as usize;
        let rows = 2 * (slot * self.cdef_sets() + set);
        array::from_fn(|pl| {
            let stride = BD::pxstride(self.cur.stride[(pl != 0) as usize]).unsigned_abs();
            self.lf.cdef_line[pl] + rows * stride
        })
    }

    /// How many sets of rows [`Self::cdef_lines`] has for each superblock row.
    pub fn cdef_sets(&self) -> usize {
        2 + (self.lf.filter_sbrows > 1) as usize
    }

    /// Offset in [`Rav1dFrameContextLf::lr_line_buf`], in pixels, of the rows of plane `pl`
    /// that loop restoration of superblock row `sby` needs as they were before CDEF.
    /// These are 4 rows for the line where its first stripe starts, 2 on each side,
    /// and then 4 for each line where one of its stripes ends.
    pub fn lr_lines<BD: BitDepth>(&self, sby: c_int, pl: usize) -> usize {
        let slot = (sby & self.lf.filter_sbrows - 1) as usize;
        let stride = BD::pxstride(self.sr_cur.stride[(pl != 0) as usize]).unsigned_abs();
        self.lf.lr_lpf_line[pl] + slot * self.lr_rows() * stride
    }

    /// How many rows [`Self::lr_lines`] has for each superblock row.
    pub fn lr_rows(&self) -> usize {
        4 + (4 << self.seq_hdr().sb128)
    }

    /// Makes room for superblock row `sby`, which is decoded next,
    /// when [`Rav1dFrameContextLf::by_sbrow`] is set.
    pub fn begin_sbrow(&mut self, sby: c_int) {
        let by = sby << self.sb_shift;
        if self.windowed {
            if sby != 0 {
                self.cur.move_rows_to_top(4 * self.sb_step as usize, 8);
            }
            self.top = 4 * by - 8;
        }
        if by & 31 == 0 {
            // The masks collect bits, so they start from none.
            let start = self.mask_row(by >> 5) as usize;
            self.lf.mask[start..][..self.sb128w as usize].fill_with(Default::default);
        }
        if self.has_deblocking() {
            self.lf.level_start = by;
            if sby != 0 && !self.lf.same_levels {
                self.keep_last_levels();
            }
        }
    }

    /// Moves the levels of the last 4x4 row of a superblock row, which the
    /// edges below it are filtered with, above those of the next one.
    fn keep_last_levels(&mut self) {
        let stride = 4 * self.b4_stride as usize;
        let ss_ver = (self.cur.p.layout == Rav1dPixelLayout::I420) as c_int;
        let level = self.lf.level.get_mut().as_mut_slice();
        let (above, rows) = level.split_at_mut(stride);
        let last_row = |ss_ver| &rows[((self.sb_step >> ss_ver) - 1) as usize * stride..][..stride];
        let (luma, chroma) = (last_row(0), last_row(ss_ver));
        for ((above, luma), chroma) in above
            .chunks_exact_mut(4)
            .zip(luma.chunks_exact(4))
            .zip(chroma.chunks_exact(4))
        {
            above[..2].copy_from_slice(&luma[..2]);
            above[2..].copy_from_slice(&chroma[2..]);
        }
    }

    pub fn has_deblocking(&self) -> bool {
        self.frame_hdr().has_deblocking()
    }

    /// Whether any block may have a CDEF strength other than 0.
    pub fn has_cdef(&self) -> bool {
        self.seq_hdr().cdef != 0 && self.frame_hdr().has_cdef_strength()
    }

    pub fn frame_hdr(&self) -> &Rav1dFrameHeader {
        self.frame_hdr.as_ref().unwrap()
    }

    pub fn seq_hdr(&self) -> &Rav1dSequenceHeader {
        self.seq_hdr.as_ref().unwrap()
    }
}

#[derive(Default)]
pub struct Rav1dTileStateTiling {
    // in 4px units
    pub col_start: i32,
    pub col_end: i32,
    pub row_start: i32,
    pub row_end: i32,

    // in tile units
    pub col: i32,
    pub row: i32,
}

#[derive(Default)]
#[repr(C, align(32))]
pub struct Rav1dTileStateContext<'a> {
    pub cdf: CdfContext,
    pub msac: MsacContext<'a>,
}

#[derive(Default)]
#[repr(C, align(32))]
pub struct Rav1dTileState<'a> {
    pub context: Mutex<Rav1dTileStateContext<'a>>,

    pub tiling: Rav1dTileStateTiling,

    pub dqmem: [[[RelaxedAtomic<u16>; 2]; 3]; SegmentId::COUNT], /* [SegmentId::COUNT][3 plane][2 dc/ac] */
    pub dq: RelaxedAtomic<TileStateRef>,
    pub last_qidx: RelaxedAtomic<u8>,
    pub last_delta_lf: RelaxedAtomic<[i8; 4]>,
    pub lflvlmem: RwLock<[[u8; 4]; SegmentId::COUNT]>, /* [8 seg_id][4 dir] */
    pub lflvl: RelaxedAtomic<TileStateRef>,

    pub lr_ref: RwLock<[Av1RestorationUnit; 3]>,
}

#[derive(Clone, Copy, Default, FromRepr)]
#[repr(u8)]
pub enum TileStateRef {
    #[default]
    Frame,
    Local,
}

impl Atom for TileStateRef {
    type Repr = u8;

    fn pack(self) -> Self::Repr {
        self as u8
    }

    fn unpack(src: Self::Repr) -> Self {
        Self::from_repr(src).unwrap_or_default()
    }
}

pub const CF_LEN: usize = 32 * 32;

/// Array of 32 * 32 coef elements (either `i16` or `i32`).
#[derive(FromZeroes)]
#[repr(align(64))]
pub struct Cf([i32; CF_LEN]);

impl Cf {
    pub fn select_mut<BD: BitDepth>(&mut self) -> &mut [BD::Coef; CF_LEN] {
        FromBytes::mut_from_prefix(AsBytes::as_bytes_mut(&mut self.0)).unwrap()
    }
}

/// 4D array of pixel elements (either `u8` or `u16`).
///
/// Indices are `[2 a/l][32 bx/y4][3 plane][8 palette_idx]`.
#[derive(FromZeroes)]
pub struct AlPal([u16; 8 * 3 * 32 * 2]);

impl AlPal {
    pub fn select_mut<BD: BitDepth>(&mut self) -> &mut [[[[BD::Pixel; 8]; 3]; 32]; 2] {
        FromBytes::mut_from_prefix(AsBytes::as_bytes_mut(&mut self.0)).unwrap()
    }
}

/// The stride of [`ScratchEmuEdge`], in pixels.
pub const EMU_EDGE_STRIDE: usize = 192;
pub const EMU_EDGE_LEN: usize = EMU_EDGE_STRIDE * (128 + 7);

/// Source pixels of an intra block copy that reads past the edge of the frame.
#[derive(FromZeroes, FromBytes, AsBytes)]
#[repr(C, align(64))]
pub struct ScratchEmuEdge([u8; EMU_EDGE_LEN * 2]);

impl ScratchEmuEdge {
    pub fn buf_mut<BD: BitDepth>(&mut self) -> &mut [BD::Pixel; EMU_EDGE_LEN] {
        FromBytes::mut_from_prefix(&mut self.0).unwrap()
    }
}

/// The levels of the coefficients of a block, with a border.
#[derive(FromZeroes, FromBytes, AsBytes)]
#[repr(C, align(64))]
pub struct ScratchLevels(pub [u8; 32 * 34]);

pub const SCRATCH_EDGE_LEN: usize = 257;

#[derive(Clone, Copy, FromZeroes, FromBytes, AsBytes)]
#[repr(C, align(64))]
pub struct ScratchEdgeBuf([u8; SCRATCH_EDGE_LEN * 2 + 62]); // 257 Pixel elements + 62 padding bytes

impl ScratchEdgeBuf {
    pub fn buf_mut<BD: BitDepth>(&mut self) -> &mut [BD::Pixel; SCRATCH_EDGE_LEN] {
        FromBytes::mut_from_prefix(&mut self.0).unwrap()
    }
}

#[derive(Clone, Copy, FromZeroes, FromBytes, AsBytes)]
#[repr(C, align(16))] // Over-aligned for 8bpc (needs to be `align(8)` for 8bpc, `align(16)` for 16bpc).
pub struct ScratchPalBuf([u8; 8 * 3 * 2]); /* [3 plane][8 palette_idx] */

impl ScratchPalBuf {
    pub fn buf<BD: BitDepth>(&self) -> &[[BD::Pixel; 8]; 3] {
        FromBytes::ref_from_prefix(&self.0).unwrap()
    }

    pub fn buf_mut<BD: BitDepth>(&mut self) -> &mut [[BD::Pixel; 8]; 3] {
        FromBytes::mut_from_prefix(&mut self.0).unwrap()
    }
}

pub const SCRATCH_AC_TXTP_LEN: usize = 32 * 32;

#[derive(Clone, Copy, FromZeroes, FromBytes, AsBytes)]
#[repr(C, align(64))]
pub struct ScratchAcTxtpMap([u8; SCRATCH_AC_TXTP_LEN * 2]);

impl ScratchAcTxtpMap {
    pub fn ac_mut(&mut self) -> &mut [i16; SCRATCH_AC_TXTP_LEN] {
        FromBytes::mut_from_prefix(&mut self.0).unwrap()
    }

    pub fn txtp_map(&self) -> &[TxfmType; SCRATCH_AC_TXTP_LEN] {
        FromBytes::ref_from_prefix(&self.0).unwrap()
    }

    pub fn txtp_map_mut(&mut self) -> &mut [TxfmType; SCRATCH_AC_TXTP_LEN] {
        FromBytes::mut_from_prefix(&mut self.0).unwrap()
    }
}

#[derive(FromZeroes)]
pub struct TaskContextScratch {
    pub levels: ScratchLevels,
    pub ac_txtp_map: ScratchAcTxtpMap,
    pub pal_idx_y: [u8; 32 * 64],
    pub pal_idx_uv: [u8; 64 * 64], // also used as pre-pack scratch buffer
    pub edge: ScratchEdgeBuf,
    pub pal: ScratchPalBuf,
    pub emu_edge: ScratchEmuEdge,
}

#[derive(Clone, Copy, Default)]
pub struct Bxy {
    pub x: c_int,
    pub y: c_int,
}

pub(crate) struct Rav1dTaskContext {
    pub ts: usize, // Index into `f.ts`
    pub b: Bxy,
    pub l: BlockContext,
    pub a: usize, // Offset into `f.a`
    pub rt: RefmvsTile,
    pub cf: Cf,
    pub al_pal: AlPal,
    pub pal_sz_uv: [[u8; 32]; 2], /* [2 a/l][32 bx4/by4] */
    pub scratch: TaskContextScratch,

    /// Index into the relevant `Rav1dFrameData::lf.mask` array.
    pub lf_mask: Option<usize>,
    pub cur_sb_cdef_idx: usize, // index into `Rav1dFrameData::lf.mask.cdef_idx`
}

impl Rav1dTaskContext {
    pub fn new() -> Rav1dResult<Box<Self>> {
        let this = Self {
            ts: Default::default(),
            b: Default::default(),
            l: Default::default(),
            a: Default::default(),
            rt: Default::default(),
            cf: FromZeroes::new_zeroed(),
            al_pal: FromZeroes::new_zeroed(),
            pal_sz_uv: Default::default(),
            scratch: FromZeroes::new_zeroed(),
            lf_mask: Default::default(),
            cur_sb_cdef_idx: Default::default(),
        };
        const { assert!(mem::size_of::<Rav1dTaskContext>() != 0) };
        // SAFETY: The size of the layout is not 0.
        let ptr = unsafe { alloc(Layout::new::<Self>()) }.cast::<Self>();
        if ptr.is_null() {
            return Err(Rav1dError::OutOfMemory);
        }
        // SAFETY: `ptr` is not null, it is from the global allocator with the layout of `Self`,
        // and it is initialized before the `Box` is made.
        Ok(unsafe {
            ptr.write(this);
            Box::from_raw(ptr)
        })
    }
}
