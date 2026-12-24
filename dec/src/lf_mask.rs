use std::cmp;
use std::ffi::c_int;
use std::sync::RwLock;

use zerocopy::FromBytes;

use crate::align::{AlignedVec2, ArrayDefault};
use crate::ctx::CaseSet;
use crate::disjoint_mut::DisjointMut;
use crate::headers::{Rav1dFrameHeader, Rav1dPixelLayout, Rav1dRestorationType};
use crate::internal::Bxy;
use crate::intops::{clip, iclip};
use crate::levels::{BlockSize, SegmentId, TxfmSize};
use crate::relaxed_atomic::RelaxedAtomic;
use crate::tables::DAV1D_TXFM_DIMENSIONS;

#[repr(C)]
pub struct Av1FilterLUT {
    pub e: [u8; 64],
    pub i: [u8; 64],
    pub sharp: [u64; 2],
}

impl Default for Av1FilterLUT {
    fn default() -> Self {
        Self {
            e: [0; 64],
            i: [0; 64],
            sharp: Default::default(),
        }
    }
}

impl ArrayDefault for Av1FilterLUT {
    fn default() -> Self {
        Default::default()
    }
}

#[derive(Clone, Copy, Default)]
pub struct Av1RestorationUnit {
    /// SGR: type = DAV1D_RESTORATION_SGRPROJ + sgr_idx
    pub r#type: Rav1dRestorationType,
    pub filter_h: [i8; 3],
    pub filter_v: [i8; 3],
    pub sgr_weights: [i8; 2],
}

/// each struct describes one 128x128 area (1 or 4 SBs), pre-superres-scaling
#[derive(Default)]
pub struct Av1Filter {
    // each bit is 1 col
    pub filter_y: [[[[RelaxedAtomic<u16>; 2]; 3]; 32]; 2], // 0=col, 1=row
    pub filter_uv: [[[[RelaxedAtomic<u16>; 2]; 2]; 32]; 2], // 0=col, 1=row
    /// -1 means "unset"
    pub cdef_idx: [RelaxedAtomic<i8>; 4],
    /// for 8x8 blocks, but stored on a 4x8 basis
    pub noskip_mask: [[RelaxedAtomic<u16>; 2]; 16],
}

/// each struct describes one 128x128 area (1 or 4 SBs), post-superres-scaling
#[derive(Default)]
pub struct Av1Restoration {
    pub lr: [[RwLock<Av1RestorationUnit>; 4]; 3],
}

/// Adds `bits` to a mask of `2 * half` bits, which is stored in two halves.
#[inline]
fn add_to_mask(mask: &[RelaxedAtomic<u16>; 2], bits: u32, half: usize) {
    let halves = [bits & ((1 << half) - 1), bits >> half];
    for (mask, bits) in mask.iter().zip(halves) {
        if bits != 0 {
            mask.update(|it| it | bits as u16);
        }
    }
}

/// The masks of an edge from bit `start` on, one for each filter size.
///
/// The size is that of the smaller transform next to the edge,
/// `tx` on one side and `neighbors` on the other.
#[inline]
fn edge_masks<const N: usize>(neighbors: &[u8], tx: u8, start: usize) -> [u32; N] {
    let tx = cmp::min(tx, N as u8 - 1);
    let mut masks = [0; N];
    for (i, &neighbor) in neighbors.iter().enumerate() {
        // Every mask is written, not only the one for this size, so that the masks stay in
        // registers: reading back what was just stored a part at a time is slow.
        let size = cmp::min(tx, neighbor);
        for (mask_size, mask) in masks.iter_mut().enumerate() {
            *mask |= u32::from(size == mask_size as u8) << (start + i);
        }
    }
    masks
}

#[inline]
fn mask_edges_intra(
    masks: &[[[[RelaxedAtomic<u16>; 2]; 3]; 32]; 2],
    by4: usize,
    bx4: usize,
    w4: usize,
    h4: usize,
    tx: TxfmSize,
    a: &mut [u8],
    l: &mut [u8],
) {
    let t_dim = &DAV1D_TXFM_DIMENSIONS[tx as usize];
    let twl4 = t_dim.lw;
    let thl4 = t_dim.lh;
    let twl4c = cmp::min(2, twl4);
    let thl4c = cmp::min(2, thl4);

    // left block edge
    let edge = edge_masks::<3>(&l[..h4], twl4c, by4);
    for (mask, edge) in masks[0][bx4].iter().zip(edge) {
        add_to_mask(mask, edge, 16);
    }

    // top block edge
    let edge = edge_masks::<3>(&a[..w4], thl4c, bx4);
    for (mask, edge) in masks[1][by4].iter().zip(edge) {
        add_to_mask(mask, edge, 16);
    }

    // inner (tx) left|right edges
    let hstep = t_dim.w as usize;
    let t = 1u32 << by4;
    let inner = (((t as u64) << h4) - (t as u64)) as u32;
    for x in (hstep..w4).step_by(hstep) {
        add_to_mask(&masks[0][bx4 + x][twl4c as usize], inner, 16);
    }

    //            top
    // inner (tx) --- edges
    //           bottom
    let vstep = t_dim.h as usize;
    let t = 1u32 << bx4;
    let inner = (((t as u64) << w4) - (t as u64)) as u32;
    for y in (vstep..h4).step_by(vstep) {
        add_to_mask(&masks[1][by4 + y][thl4c as usize], inner, 16);
    }

    CaseSet::<32, true>::many(
        [(a, thl4c), (l, twl4c)],
        [w4 as usize, h4 as usize],
        [0, 0],
        |case, (dir, tl4c)| {
            case.set(dir, tl4c);
        },
    );
}

fn mask_edges_chroma(
    masks: &[[[[RelaxedAtomic<u16>; 2]; 2]; 32]; 2],
    cby4: usize,
    cbx4: usize,
    cw4: usize,
    ch4: usize,
    tx: TxfmSize,
    a: &mut [u8],
    l: &mut [u8],
    ss_hor: usize,
    ss_ver: usize,
) {
    let t_dim = &DAV1D_TXFM_DIMENSIONS[tx as usize];
    let twl4 = t_dim.lw;
    let thl4 = t_dim.lh;
    let twl4c = (twl4 != 0) as u8;
    let thl4c = (thl4 != 0) as u8;
    let vhalf = 16 >> ss_ver;
    let hhalf = 16 >> ss_hor;

    // left block edge
    let edge = edge_masks::<2>(&l[..ch4], twl4c, cby4);
    for (mask, edge) in masks[0][cbx4].iter().zip(edge) {
        add_to_mask(mask, edge, vhalf);
    }

    // top block edge
    let edge = edge_masks::<2>(&a[..cw4], thl4c, cbx4);
    for (mask, edge) in masks[1][cby4].iter().zip(edge) {
        add_to_mask(mask, edge, hhalf);
    }

    // inner (tx) left|right edges
    let hstep = t_dim.w as usize;
    let t = 1u32 << cby4;
    let inner = (((t as u64) << ch4) - (t as u64)) as u32;
    for x in (hstep..cw4).step_by(hstep) {
        add_to_mask(&masks[0][cbx4 + x][twl4c as usize], inner, vhalf);
    }

    //            top
    // inner (tx) --- edges
    //           bottom
    let vstep = t_dim.h as usize;
    let t = 1u32 << cbx4;
    let inner = (((t as u64) << cw4) - (t as u64)) as u32;
    for y in (vstep..ch4).step_by(vstep) {
        add_to_mask(&masks[1][cby4 + y][thl4c as usize], inner, hhalf);
    }

    CaseSet::<32, true>::many(
        [(a, thl4c), (l, twl4c)],
        [cw4 as usize, ch4 as usize],
        [0, 0],
        |case, (dir, tl4c)| {
            case.set(dir, tl4c);
        },
    );
}

/// The filter level of a block and where it goes.
pub(crate) struct BlockLevels<'a> {
    pub cache: &'a DisjointMut<AlignedVec2<u8>>,
    /// The rows of `cache` that are for the first row of the block, in luma and in chroma.
    pub rows: [usize; 2],
    pub b4_stride: usize,
    pub level: [u8; 4],
}

// not inline in C, and inlining in Rust doesn't seem to improve performance
#[inline(never)]
pub(crate) fn rav1d_create_lf_mask_intra(
    lflvl: &Av1Filter,
    // `None` if the levels are there already.
    levels: Option<BlockLevels>,
    b: Bxy,
    iw: c_int,
    ih: c_int,
    bs: BlockSize,
    ytx: TxfmSize,
    uvtx: TxfmSize,
    layout: Rav1dPixelLayout,
    ay: &mut [u8],
    ly: &mut [u8],
    aluv: Option<(&mut [u8], &mut [u8])>,
) {
    let [bx, by, iw, ih] = [b.x, b.y, iw, ih].map(|it| it as usize);

    let b_dim = bs.dimensions();
    let b_dim = b_dim.map(|it| it as usize);
    let bw4 = cmp::min(iw - bx, b_dim[0]);
    let bh4 = cmp::min(ih - by, b_dim[1]);
    let bx4 = bx & 31;
    let by4 = by & 31;

    // Without subsampling, luma and chroma use the same entries of `level_cache`,
    // and these belong to this block alone, so they can be written a row at a time.
    // Otherwise the chroma levels are among the luma levels of other blocks,
    // which another thread may be writing.
    let is_subsampled = matches!(layout, Rav1dPixelLayout::I420 | Rav1dPixelLayout::I422);

    if bw4 != 0 && bh4 != 0 {
        if let Some(levels) = &levels {
            let [y0, y1, ..] = levels.level;
            let level_y = u16::from_ne_bytes([y0, y1]);
            let mut level_cache_off = levels.rows[0] * levels.b4_stride + bx;
            for _y in 0..bh4 {
                if is_subsampled {
                    for x in 0..bw4 {
                        let idx = 4 * (level_cache_off + x);
                        // `0.., ..2` is for Y
                        let lvl = &mut *levels.cache.index_mut((idx + 0.., ..2));
                        *u16::mut_from(lvl).unwrap() = level_y;
                    }
                } else {
                    let row = &mut *levels.cache.index_mut((4 * level_cache_off.., ..4 * bw4));
                    <[u8; 4]>::mut_slice_from(row).unwrap().fill(levels.level);
                }
                level_cache_off += levels.b4_stride;
            }
        }

        mask_edges_intra(&lflvl.filter_y, by4, bx4, bw4, bh4, ytx, ay, ly);
    }

    let (auv, luv) = match aluv {
        None => return,
        Some(aluv) => aluv,
    };

    let ss_ver = (layout == Rav1dPixelLayout::I420) as usize;
    let ss_hor = (layout != Rav1dPixelLayout::I444) as usize;
    let cbw4 = cmp::min(
        (iw + ss_hor >> ss_hor) - (bx >> ss_hor),
        (b_dim[0] + ss_hor) >> ss_hor,
    );
    let cbh4 = cmp::min(
        (ih + ss_ver >> ss_ver) - (by >> ss_ver),
        (b_dim[1] + ss_ver) >> ss_ver,
    );

    if cbw4 == 0 || cbh4 == 0 {
        return;
    }

    let cbx4 = bx4 >> ss_hor;
    let cby4 = by4 >> ss_ver;

    if let Some(levels) = levels.filter(|_| is_subsampled) {
        let [.., uv0, uv1] = levels.level;
        let level_uv = u16::from_ne_bytes([uv0, uv1]);
        let mut level_cache_off = levels.rows[1] * levels.b4_stride + (bx >> ss_hor);
        for _y in 0..cbh4 {
            for x in 0..cbw4 {
                let idx = 4 * (level_cache_off + x);
                // `2.., ..2` is for UV
                let lvl = &mut *levels.cache.index_mut((idx + 2.., ..2));
                *u16::mut_from(lvl).unwrap() = level_uv;
            }
            level_cache_off += levels.b4_stride;
        }
    }

    mask_edges_chroma(
        &lflvl.filter_uv,
        cby4,
        cbx4,
        cbw4,
        cbh4,
        uvtx,
        auv,
        luv,
        ss_hor,
        ss_ver,
    );
}

pub fn rav1d_calc_eih(lim_lut: &mut Av1FilterLUT, filter_sharpness: u8) {
    // set E/I/H values from loopfilter level
    let sharp = filter_sharpness;
    for level in 0..64 {
        let mut limit = level;

        if sharp > 0 {
            limit >>= sharp + 3 >> 2;
            limit = cmp::min(limit, 9 - sharp);
        }
        limit = cmp::max(limit, 1);

        lim_lut.i[level as usize] = limit;
        lim_lut.e[level as usize] = 2 * (level + 2) + limit;
    }
    let sharp = sharp as u64;
    lim_lut.sharp[0] = sharp + 3 >> 2;
    lim_lut.sharp[1] = if sharp != 0 { 9 - sharp } else { 0xff };
}

/// The filter level of one direction or plane.
///
/// `mode_ref_delta` is set if the frame adjusts levels by how a block was predicted.
/// In an intra frame that is always the adjustment for intra blocks.
fn calc_lf_value(base_lvl: u8, lf_delta: i8, seg_delta: i8, mode_ref_delta: Option<i8>) -> u8 {
    let base = iclip(
        iclip(base_lvl as c_int + lf_delta as c_int, 0, 63) + seg_delta as c_int,
        0,
        63,
    );
    let sh = (base >= 32) as c_int;
    let delta = mode_ref_delta.map_or(0, |delta| delta as c_int * (1 << sh));
    clip(base + delta, 0, 63)
}

pub(crate) fn rav1d_calc_lf_values(
    lflvl_values: &mut [[u8; 4]; SegmentId::COUNT],
    hdr: &Rav1dFrameHeader,
    lf_delta: &[i8; 4],
) {
    let n_seg = if hdr.segmentation.enabled {
        SegmentId::COUNT
    } else {
        1
    };

    let lf = &hdr.loopfilter;
    if lf.level_y == [0; 2] {
        lflvl_values[..n_seg].fill([0; 4]);
        return;
    }

    let mode_ref_delta = lf.mode_ref_delta_enabled.then_some(lf.intra_delta);
    let lf_delta = if hdr.delta.lf.multi != 0 {
        *lf_delta
    } else {
        [lf_delta[0]; 4]
    };
    for (values, segd) in lflvl_values[..n_seg]
        .iter_mut()
        .zip(&hdr.segmentation.seg_data.d)
    {
        // The segment data is zeroed if segmentation is disabled.
        let chroma = |base_lvl, lf_delta, seg_delta| match base_lvl {
            0 => 0,
            _ => calc_lf_value(base_lvl, lf_delta, seg_delta, mode_ref_delta),
        };
        *values = [
            calc_lf_value(
                lf.level_y[0],
                lf_delta[0],
                segd.delta_lf_y_v,
                mode_ref_delta,
            ),
            calc_lf_value(
                lf.level_y[1],
                lf_delta[1],
                segd.delta_lf_y_h,
                mode_ref_delta,
            ),
            chroma(lf.level_u, lf_delta[2], segd.delta_lf_u),
            chroma(lf.level_v, lf_delta[3], segd.delta_lf_v),
        ];
    }
}
