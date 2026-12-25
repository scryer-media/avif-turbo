use std::cmp::Reverse;
use std::collections::VecDeque;
use std::ffi::{c_int, c_uint};
use std::ops::Range;
use std::sync::Arc;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::{array, cmp, mem, thread};

use strum::EnumCount;

use crate::av1::dec::bitdepth::BPC;
use crate::av1::dec::cdf::CdfContext;
use crate::av1::dec::cdf::CdfMvComponent;
use crate::av1::dec::ctx::CaseSet;
use crate::av1::dec::data::Data;
use crate::av1::dec::dequant_tables::DAV1D_DQ_TBL;
use crate::av1::dec::enum_map::DefaultValue as _;
use crate::av1::dec::env::{
    gather_left_partition_prob, gather_top_partition_prob, get_cur_frame_segid, get_partition_ctx,
    get_tx_ctx, BlockContext,
};
use crate::av1::dec::error::{Rav1dError, Rav1dResult};
use crate::av1::dec::fallible::try_resize_with;
use crate::av1::dec::headers::{
    Rav1dFrameHeader, Rav1dFrameHeaderTiling, Rav1dPixelLayout, Rav1dRestorationType,
    Rav1dSequenceHeader, Rav1dTxfmMode, SgrIdx,
};
use crate::av1::dec::internal::{
    Rav1dBitDepthDSPContext, Rav1dContext, Rav1dFrameContextLf, Rav1dFrameData, Rav1dState,
    Rav1dTaskContext, Rav1dTileGroup, Rav1dTileState, Rav1dTileStateContext, TileStateRef,
};
use crate::av1::dec::intops::{clip, clip_u8};
use crate::av1::dec::intra_edge::{EdgeFlags, EdgeIndex, IntraEdges};
use crate::av1::dec::levels::{
    Av1Block, Av1BlockInter, Av1BlockIntra, BlockLevel, BlockPartition, BlockSize, MVJoint, Mv,
    SegmentId, TxfmSize, CFL_PRED, DC_PRED, FILTER_PRED, N_INTRA_PRED_MODES, N_UV_INTRA_PRED_MODES,
    VERT_LEFT_PRED, VERT_PRED,
};
use crate::av1::dec::lf_mask::{
    rav1d_calc_eih, rav1d_calc_lf_values, rav1d_create_lf_mask_intra, Av1RestorationUnit,
    BlockLevels,
};
use crate::av1::dec::lr_apply::LrRestorePlanes;
use crate::av1::dec::msac::{
    rav1d_msac_decode_bool, rav1d_msac_decode_bool_adapt, rav1d_msac_decode_bool_equi,
    rav1d_msac_decode_bools, rav1d_msac_decode_subexp, rav1d_msac_decode_symbol_adapt16,
    rav1d_msac_decode_symbol_adapt4, rav1d_msac_decode_symbol_adapt8, rav1d_msac_decode_uniform,
    MsacContext, Reader,
};
use crate::av1::dec::pal::Rav1dPalDSPContext;
use crate::av1::dec::picture::{Rav1dPicture, Rav1dPictureData};
use crate::av1::dec::qm::DAV1D_QM_TBL;
use crate::av1::dec::refmvs::{
    rav1d_refmvs_find, rav1d_refmvs_init_frame, rav1d_refmvs_splat, rav1d_refmvs_tile_sbrow_init,
    RefMvsBlock,
};
use crate::av1::dec::relaxed_atomic::RelaxedAtomic;
use crate::av1::dec::rust_api::{RowSink, Rows};
use crate::av1::dec::tables::{
    CFL_ALLOWED_MASK, DAV1D_AL_PART_CTX, DAV1D_BLOCK_SIZES, DAV1D_INTRA_MODE_CONTEXT,
    DAV1D_MAX_TXFM_SIZE_FOR_BS, DAV1D_PARTITION_TYPE_COUNT, DAV1D_SGR_PARAMS,
    DAV1D_TXFM_DIMENSIONS,
};

fn init_quant_tables(
    seq_hdr: &Rav1dSequenceHeader,
    frame_hdr: &Rav1dFrameHeader,
    qidx: u8,
    dq: &[[[RelaxedAtomic<u16>; 2]; 3]; SegmentId::COUNT],
) {
    let tbl = &DAV1D_DQ_TBL[seq_hdr.hbd as usize];

    let segmentation_is_enabled = frame_hdr.segmentation.enabled;
    let len = if segmentation_is_enabled {
        SegmentId::COUNT
    } else {
        1
    };
    for i in 0..len {
        let yac = if segmentation_is_enabled {
            clip_u8(qidx as c_int + frame_hdr.segmentation.seg_data.d[i].delta_q as c_int)
        } else {
            qidx
        } as i16;
        let ydc = clip_u8(yac + frame_hdr.quant.ydc_delta as i16);
        let uac = clip_u8(yac + frame_hdr.quant.uac_delta as i16);
        let udc = clip_u8(yac + frame_hdr.quant.udc_delta as i16);
        let vac = clip_u8(yac + frame_hdr.quant.vac_delta as i16);
        let vdc = clip_u8(yac + frame_hdr.quant.vdc_delta as i16);

        let dq = &dq[i];
        dq[0][0].set(tbl[ydc as usize][0]);
        dq[0][1].set(tbl[yac as usize][1]);
        dq[1][0].set(tbl[udc as usize][0]);
        dq[1][1].set(tbl[uac as usize][1]);
        dq[2][0].set(tbl[vdc as usize][0]);
        dq[2][1].set(tbl[vac as usize][1]);
    }
}

fn read_mv_component_diff(msac: &mut MsacContext, mv_comp: &mut CdfMvComponent) -> c_int {
    let sign = rav1d_msac_decode_bool_adapt(msac, &mut mv_comp.sign.0);
    let cl = rav1d_msac_decode_symbol_adapt16(msac, &mut mv_comp.classes.0, 10);

    let up = if cl == 0 {
        rav1d_msac_decode_bool_adapt(msac, &mut mv_comp.class_0.0) as c_int
    } else {
        // `cl` is in the range `0..=10`, so `up` is a `u10`.
        let mut up = 1 << cl;
        for n in 0..cl as usize {
            up |= (rav1d_msac_decode_bool_adapt(msac, &mut mv_comp.class_n[n]) as c_int) << n;
        }
        up
    };

    // Block vectors are whole pixels, in units of 1/8 pixel.
    let diff = (up + 1) << 3;

    if sign {
        -diff
    } else {
        diff
    }
}

fn read_mv_residual(ts_c: &mut Rav1dTileStateContext, ref_mv: &mut Mv) {
    let mv_cdf = &mut ts_c.cdf.mv;
    let mv_joint = MVJoint::from_bits_truncate(rav1d_msac_decode_symbol_adapt4(
        &mut ts_c.msac,
        &mut mv_cdf.joint.0,
        MVJoint::all().bits(),
    ) as u8);

    if mv_joint.contains(MVJoint::V) {
        ref_mv.y = ref_mv
            .y
            .wrapping_add(read_mv_component_diff(&mut ts_c.msac, &mut mv_cdf.comp[0]) as i16);
    }
    if mv_joint.contains(MVJoint::H) {
        ref_mv.x = ref_mv
            .x
            .wrapping_add(read_mv_component_diff(&mut ts_c.msac, &mut mv_cdf.comp[1]) as i16);
    }
}

fn read_tx_tree(
    t: &mut Rav1dTaskContext,
    f: &Rav1dFrameData,
    ts_c: &mut Rav1dTileStateContext,
    from: TxfmSize,
    depth: c_int,
    masks: &mut [u16; 2],
    x_off: usize,
    y_off: usize,
) {
    let bx4 = t.b.x & 31;
    let by4 = t.b.y & 31;
    let t_dim = &DAV1D_TXFM_DIMENSIONS[from as usize];
    let txw = t_dim.lw;
    let txh = t_dim.lh;
    let is_split;

    if depth < 2 && from > TxfmSize::S4x4 {
        let cat = 2 * (TxfmSize::S64x64 as c_int - t_dim.max as c_int) - depth;
        let a = ((*f.a[t.a].tx.index(bx4 as usize) as u8) < txw) as c_int;
        let l = ((*t.l.tx.index(by4 as usize) as u8) < txh) as c_int;

        is_split = rav1d_msac_decode_bool_adapt(
            &mut ts_c.msac,
            &mut ts_c.cdf.m.txpart[cat as usize][(a + l) as usize],
        );
        if is_split {
            masks[depth as usize] |= 1 << (y_off * 4 + x_off);
        }
    } else {
        is_split = false;
    }
    if is_split && t_dim.max > TxfmSize::S8x8 as _ {
        let sub = t_dim.sub;
        let sub_t_dim = &DAV1D_TXFM_DIMENSIONS[sub as usize];
        let txsw = sub_t_dim.w as c_int;
        let txsh = sub_t_dim.h as c_int;

        read_tx_tree(
            t,
            f,
            ts_c,
            sub,
            depth + 1,
            masks,
            x_off * 2 + 0,
            y_off * 2 + 0,
        );
        t.b.x += txsw;
        if txw >= txh && t.b.x < f.bw {
            read_tx_tree(
                t,
                f,
                ts_c,
                sub,
                depth + 1,
                masks,
                x_off * 2 + 1,
                y_off * 2 + 0,
            );
        }
        t.b.x -= txsw;
        t.b.y += txsh;
        if txh >= txw && t.b.y < f.bh {
            read_tx_tree(
                t,
                f,
                ts_c,
                sub,
                depth + 1,
                masks,
                x_off * 2 + 0,
                y_off * 2 + 1,
            );
            t.b.x += txsw;
            if txw >= txh && t.b.x < f.bw {
                read_tx_tree(
                    t,
                    f,
                    ts_c,
                    sub,
                    depth + 1,
                    masks,
                    x_off * 2 + 1,
                    y_off * 2 + 1,
                );
            }
            t.b.x -= txsw;
        }
        t.b.y -= txsh;
    } else {
        CaseSet::<16, false>::many(
            [(&t.l, txh), (&f.a[t.a], txw)],
            [t_dim.h as usize, t_dim.w as usize],
            [by4 as usize, bx4 as usize],
            |case, (dir, val)| {
                let tx = if is_split {
                    TxfmSize::S4x4
                } else {
                    // TODO check unwrap is optimized out
                    TxfmSize::from_repr(val as _).unwrap()
                };
                case.set_disjoint(&dir.tx, tx);
            },
        );
    };
}

fn neg_deinterleave(diff: u8, r#ref: SegmentId, max: u8) -> u8 {
    let r#ref = r#ref.get() as u8;
    if r#ref == 0 {
        diff
    } else if r#ref + 1 >= max {
        // The C code returns a signed integer which is immediately cast to `uint8_t`
        max.wrapping_sub(diff + 1)
    } else if 2 * r#ref < max {
        if diff <= 2 * r#ref {
            if diff & 1 != 0 {
                r#ref + (diff + 1 >> 1)
            } else {
                r#ref - (diff >> 1)
            }
        } else {
            diff
        }
    } else {
        if diff <= 2 * (max - r#ref - 1) {
            if diff & 1 != 0 {
                r#ref + (diff + 1 >> 1)
            } else {
                r#ref - (diff >> 1)
            }
        } else {
            // The C code returns a signed integer which is immediately cast to `uint8_t`
            max.wrapping_sub(diff + 1)
        }
    }
}

/// For the indices above (`t`), to the left (`l`) and above to the left (`tl`) of a pixel,
/// at `t << 6 | l << 3 | tl`: the order in which the symbols of its colour map name the
/// indices, 3 bits for each from the lowest on, and above these 24 bits the context.
static PALETTE_ORDERS: [u32; 512] = {
    let mut orders = [0; 512];
    let mut at = 0;
    while at < orders.len() {
        let (t, l, tl) = (at >> 6, at >> 3 & 7, at & 7);
        // Those that are near come first, and then the others from the lowest on.
        let (ctx, near) = if t == l && t == tl {
            (4, [t, t, t])
        } else if t == l {
            (3, [t, tl, tl])
        } else if t == tl {
            (2, [tl, l, l])
        } else if l == tl {
            (2, [tl, t, t])
        } else if t < l {
            (1, [t, l, tl])
        } else {
            (1, [l, t, tl])
        };
        let mut order = ctx << 24;
        let (mut named, mut n, mut i) = (0, 0, 0);
        while i < near.len() + 8 {
            let index = if i < near.len() {
                near[i]
            } else {
                i - near.len()
            };
            if named & 1 << index == 0 {
                named |= 1 << index;
                order |= (index as u32) << (3 * n);
                n += 1;
            }
            i += 1;
        }
        orders[at] = order;
        at += 1;
    }
    orders
};

/// Reads the colour map of a block, all but its first index, for a palette of `N` colours.
///
/// The rows of `idx` are `stride` apart, and `w` by `h` of it are read.
#[inline(never)]
fn read_color_map<const N: usize>(
    msac: &mut Reader<'_>,
    cdf: &mut [[u16; 8]; 5],
    idx: &mut [u8],
    stride: usize,
    w: usize,
    h: usize,
) {
    // By value, so that it is in registers.
    let mut reader = *msac;
    let mut read = |ctx: usize, order: u32| {
        let cdf = &mut cdf[ctx];
        let symbol = match N {
            2 => reader.bool_adapt(cdf.first_chunk_mut().unwrap()) as u8,
            3 => reader.symbol3(cdf.first_chunk_mut().unwrap()),
            4 => reader.symbol4(cdf.first_chunk_mut().unwrap()),
            5 => reader.symbol::<5>(cdf),
            6 => reader.symbol::<6>(cdf),
            7 => reader.symbol::<7>(cdf),
            _ => reader.symbol::<8>(cdf),
        };
        (order >> (3 * symbol) & 7) as u8
    };
    let order = |t: u8, l: u8, tl: u8| {
        PALETTE_ORDERS[(t as usize & 7) << 6 | (l as usize & 7) << 3 | tl as usize & 7]
    };
    let idx = &mut idx[..stride * h];
    // top/left-to-bottom/right diagonals ("wave-front")
    for i in 1..w + h - 1 {
        let first = cmp::min(i, w - 1);
        let last = (i + 1).saturating_sub(h);
        let mut at = (i - first) * stride + first;
        let mut inner = first + 1 - cmp::max(last, 1);
        if first == i {
            let l = idx[at - 1];
            idx[at] = read(0, order(l, l, l));
            at += stride - 1;
            inner -= 1;
        }
        for _ in 0..inner {
            let order = order(idx[at - stride], idx[at - 1], idx[at - stride - 1]);
            idx[at] = read((order >> 24) as usize, order);
            at += stride - 1;
        }
        if last == 0 {
            let t = idx[at - stride];
            idx[at] = read(0, order(t, t, t));
        }
    }
    *msac = reader;
}

fn read_pal_indices(
    ts_c: &mut Rav1dTileStateContext,
    pal_dsp: &Rav1dPalDSPContext,
    pal_tmp: &mut [u8],
    pal_idx: Option<&mut [u8]>, // if None, use pal_tmp instead of pal_idx
    pal_sz: u8,
    pl: bool,
    w4: c_int,
    h4: c_int,
    bw4: c_int,
    bh4: c_int,
) {
    let [w4, h4, bw4, bh4] = [w4, h4, bw4, bh4].map(|n| usize::try_from(n).unwrap());
    let pli = pl as usize;

    let stride = bw4 * 4;
    pal_tmp[0] = rav1d_msac_decode_uniform(&mut ts_c.msac, pal_sz as c_uint) as u8;
    let cdf = &mut ts_c.cdf.m.color_map[pli][pal_sz as usize - 2];
    let mut reader = ts_c.msac.reader();
    let read = match pal_sz {
        2 => read_color_map::<2>,
        3 => read_color_map::<3>,
        4 => read_color_map::<4>,
        5 => read_color_map::<5>,
        6 => read_color_map::<6>,
        7 => read_color_map::<7>,
        _ => read_color_map::<8>,
    };
    read(&mut reader, cdf, pal_tmp, stride, 4 * w4, 4 * h4);
    let end = reader.end();
    ts_c.msac.resume(end);
    // fill invisible edges and pack to 4-bit (2 pixels per byte)
    if bw4 > w4 {
        for y in 0..4 * h4 {
            let offset = y * stride + (4 * w4);
            let len = 4 * (bw4 - w4);
            let filler = pal_tmp[offset - 1];
            pal_tmp[offset..][..len].fill(filler);
        }
    }

    pal_dsp
        .pal_idx_finish
        .call(pal_idx, pal_tmp, bw4 * 4, bh4 * 4, w4 * 4, h4 * 4);
}

struct VarTx {
    uvtx: TxfmSize,
    max_ytx: TxfmSize,
    tx_split0: u8,
    tx_split1: u16,
}

// not inlined in C and inlining in Rust degrades performance slightly
#[inline(never)]
fn read_vartx_tree(
    t: &mut Rav1dTaskContext,
    f: &Rav1dFrameData,
    ts_c: &mut Rav1dTileStateContext,
    b: &Av1Block,
    bs: BlockSize,
    bx4: c_int,
    by4: c_int,
) -> VarTx {
    let b_dim = bs.dimensions();
    let bw4 = b_dim[0] as usize;
    let bh4 = b_dim[1] as usize;

    // var-tx tree coding
    let mut tx_split = [0u16; 2];
    let mut max_ytx = DAV1D_MAX_TXFM_SIZE_FOR_BS[bs as usize][0];
    let frame_hdr = &**f.frame_hdr.as_ref().unwrap();
    let txfm_mode = frame_hdr.txfm_mode;
    let uvtx;
    if b.skip == 0 && (frame_hdr.segmentation.lossless[b.seg_id.get()] || max_ytx == TxfmSize::S4x4)
    {
        uvtx = TxfmSize::S4x4;
        max_ytx = uvtx;
        if txfm_mode == Rav1dTxfmMode::Switchable {
            CaseSet::<32, false>::many(
                [&t.l, &f.a[t.a]],
                [bh4 as usize, bw4 as usize],
                [by4 as usize, bx4 as usize],
                |case, dir| {
                    case.set_disjoint(&dir.tx, TxfmSize::S4x4);
                },
            );
        }
    } else if txfm_mode != Rav1dTxfmMode::Switchable || b.skip != 0 {
        if txfm_mode == Rav1dTxfmMode::Switchable {
            CaseSet::<32, false>::many(
                [(&t.l, 1), (&f.a[t.a], 0)],
                [bh4 as usize, bw4 as usize],
                [by4 as usize, bx4 as usize],
                |case, (dir, dir_index)| {
                    // TODO check unwrap is optimized out
                    let tx = TxfmSize::from_repr(b_dim[2 + dir_index] as _).unwrap();
                    case.set_disjoint(&dir.tx, tx);
                },
            );
        }
        uvtx = DAV1D_MAX_TXFM_SIZE_FOR_BS[bs as usize][f.cur.p.layout as usize];
    } else {
        assert!(bw4 <= 16 || bh4 <= 16 || max_ytx == TxfmSize::S64x64);
        let ytx = &DAV1D_TXFM_DIMENSIONS[max_ytx as usize];
        let h = ytx.h as usize;
        let w = ytx.w as usize;
        debug_assert_eq!(bh4 % h, 0);
        debug_assert_eq!(bw4 % w, 0);
        for y_off in 0..bh4 / h {
            for x_off in 0..bw4 / w {
                read_tx_tree(t, f, ts_c, max_ytx, 0, &mut tx_split, x_off, y_off);
                // contexts are updated inside read_tx_tree()
                t.b.x += w as c_int;
            }
            t.b.x -= bw4 as c_int;
            t.b.y += h as c_int;
        }
        t.b.y -= bh4 as c_int;
        uvtx = DAV1D_MAX_TXFM_SIZE_FOR_BS[bs as usize][f.cur.p.layout as usize];
    }
    assert!(tx_split[0] & !0x33 == 0);
    let tx_split0 = tx_split[0] as u8;
    let tx_split1 = tx_split[1];

    VarTx {
        uvtx,
        max_ytx,
        tx_split0,
        tx_split1,
    }
}

/// Predicts the segment id of the block at `t.b` from its neighbours
/// and gives the context to read the coded one with.
fn pred_seg_id(
    t: &Rav1dTaskContext,
    f: &Rav1dFrameData,
    have_top: bool,
    have_left: bool,
) -> (SegmentId, u8) {
    get_cur_frame_segid(
        t.b,
        have_top,
        have_left,
        &f.cur_segmap,
        f.b4_stride as usize,
    )
}

fn read_seg_id(
    ts_c: &mut Rav1dTileStateContext,
    frame_hdr: &Rav1dFrameHeader,
    pred_seg_id: SegmentId,
    seg_ctx: u8,
) -> SegmentId {
    let diff = rav1d_msac_decode_symbol_adapt8(
        &mut ts_c.msac,
        &mut ts_c.cdf.m.seg_id[seg_ctx as usize],
        SegmentId::COUNT as u8 - 1,
    );
    let last_active_seg_id_plus1 = (frame_hdr.segmentation.seg_data.last_active_segid + 1) as u8;
    let seg_id = neg_deinterleave(diff as u8, pred_seg_id, last_active_seg_id_plus1);
    if seg_id >= last_active_seg_id_plus1 {
        return Default::default(); // error?
    }
    SegmentId::new(seg_id).unwrap_or_default() // error?
}

fn decode_b(
    c: &Rav1dContext,
    t: &mut Rav1dTaskContext,
    f: &Rav1dFrameData,
    ts_c: &mut Rav1dTileStateContext,
    bs: BlockSize,
    intra_edge_flags: EdgeFlags,
) -> Result<(), ()> {
    let seq_hdr = &**f.seq_hdr.as_ref().unwrap();

    let b = &mut Av1Block::default();

    let ts = &f.ts[t.ts];
    let ta = &f.a[t.a];
    let bd_fn = f.bd_fn();
    let b_dim = bs.dimensions();
    let bx4 = t.b.x & 31;
    let by4 = t.b.y & 31;
    let ss_ver = (f.cur.p.layout == Rav1dPixelLayout::I420) as c_int;
    let ss_hor = (f.cur.p.layout != Rav1dPixelLayout::I444) as c_int;
    let cbx4 = bx4 >> ss_hor;
    let cby4 = by4 >> ss_ver;
    let bw4 = b_dim[0] as c_int;
    let bh4 = b_dim[1] as c_int;
    let w4 = cmp::min(bw4, f.bw - t.b.x);
    let h4 = cmp::min(bh4, f.bh - t.b.y);
    let cbw4 = bw4 + ss_hor >> ss_hor;
    let cbh4 = bh4 + ss_ver >> ss_ver;
    let have_left = t.b.x > ts.tiling.col_start;
    let have_top = t.b.y > ts.tiling.row_start;
    let has_chroma = f.cur.p.layout != Rav1dPixelLayout::I400
        && (bw4 > ss_hor || t.b.x & 1 != 0)
        && (bh4 > ss_ver || t.b.y & 1 != 0);

    let cw4 = w4 + ss_hor >> ss_hor;
    let ch4 = h4 + ss_ver >> ss_ver;

    // segment_id (if seg_feature for skip/ref/gmv is enabled)
    let frame_hdr: &Rav1dFrameHeader = &f.frame_hdr.as_ref().unwrap();
    let segmentation = &frame_hdr.segmentation;
    let preskip = segmentation.seg_data.preskip != 0;
    b.seg_id = if segmentation.enabled && preskip {
        let (pred_seg_id, seg_ctx) = pred_seg_id(t, f, have_top, have_left);
        read_seg_id(ts_c, frame_hdr, pred_seg_id, seg_ctx)
    } else {
        Default::default()
    };

    // skip
    if segmentation.enabled && preskip && segmentation.seg_data.d[b.seg_id.get()].skip != 0 {
        b.skip = 1;
    } else {
        let sctx = *ta.skip.index(bx4 as usize) + *t.l.skip.index(by4 as usize);
        b.skip =
            rav1d_msac_decode_bool_adapt(&mut ts_c.msac, &mut ts_c.cdf.m.skip[sctx as usize]) as u8;
    }

    // segment_id
    if segmentation.enabled && !preskip {
        let (pred_seg_id, seg_ctx) = pred_seg_id(t, f, have_top, have_left);
        b.seg_id = if b.skip != 0 {
            pred_seg_id
        } else {
            read_seg_id(ts_c, frame_hdr, pred_seg_id, seg_ctx)
        };
    }

    // cdef index
    if b.skip == 0 {
        let idx = if seq_hdr.sb128 != 0 {
            ((t.b.x & 16) >> 4) + ((t.b.y & 16) >> 3)
        } else {
            0
        } as usize;
        let cdef_idx = &f.lf.mask[t.lf_mask.unwrap()].cdef_idx;
        let cur_idx = t.cur_sb_cdef_idx + idx;
        if cdef_idx[cur_idx].get() == -1 {
            let v = rav1d_msac_decode_bools(&mut ts_c.msac, frame_hdr.cdef.n_bits) as i8;
            cdef_idx[cur_idx].set(v);
            if bw4 > 16 {
                cdef_idx[cur_idx + 1].set(v)
            }
            if bh4 > 16 {
                cdef_idx[cur_idx + 2].set(v)
            }
            if bw4 == 32 && bh4 == 32 {
                cdef_idx[cur_idx + 3].set(v)
            }
        }
    }

    // delta-q/lf
    let not_sb128 = (seq_hdr.sb128 == 0) as c_int;
    if t.b.x & (31 >> not_sb128) == 0 && t.b.y & (31 >> not_sb128) == 0 {
        let prev_qidx = ts.last_qidx.get();
        let have_delta_q = frame_hdr.delta.q.present != 0
            && (bs
                != (if seq_hdr.sb128 != 0 {
                    BlockSize::Bs128x128
                } else {
                    BlockSize::Bs64x64
                })
                || b.skip == 0);

        let prev_delta_lf = ts.last_delta_lf.get();

        if have_delta_q {
            let mut delta_q =
                rav1d_msac_decode_symbol_adapt4(&mut ts_c.msac, &mut ts_c.cdf.m.delta_q.0, 3)
                    as c_int;
            if delta_q == 3 {
                let n_bits = 1 + rav1d_msac_decode_bools(&mut ts_c.msac, 3) as u8;
                delta_q =
                    (rav1d_msac_decode_bools(&mut ts_c.msac, n_bits) + 1 + (1 << n_bits)) as c_int;
            }
            if delta_q != 0 {
                if rav1d_msac_decode_bool_equi(&mut ts_c.msac) {
                    delta_q = -delta_q;
                }
                delta_q *= 1 << frame_hdr.delta.q.res_log2;
            }
            let last_qidx = clip(ts.last_qidx.get() as c_int + delta_q, 1, 255);
            ts.last_qidx.set(last_qidx);

            if frame_hdr.delta.lf.present != 0 {
                let n_lfs = if frame_hdr.delta.lf.multi != 0 {
                    if f.cur.p.layout != Rav1dPixelLayout::I400 {
                        4
                    } else {
                        2
                    }
                } else {
                    1
                };

                let mut last_delta_lf = ts.last_delta_lf.get();
                for i in 0..n_lfs as usize {
                    let delta_lf_index = i + frame_hdr.delta.lf.multi as usize;
                    let mut delta_lf = rav1d_msac_decode_symbol_adapt4(
                        &mut ts_c.msac,
                        &mut ts_c.cdf.m.delta_lf[delta_lf_index],
                        3,
                    ) as c_int;
                    if delta_lf == 3 {
                        let n_bits = 1 + rav1d_msac_decode_bools(&mut ts_c.msac, 3) as u8;
                        delta_lf = (rav1d_msac_decode_bools(&mut ts_c.msac, n_bits)
                            + 1
                            + (1 << n_bits)) as c_int;
                    }
                    if delta_lf != 0 {
                        if rav1d_msac_decode_bool_equi(&mut ts_c.msac) {
                            delta_lf = -delta_lf;
                        }
                        delta_lf *= 1 << frame_hdr.delta.lf.res_log2;
                    }
                    last_delta_lf[i] = clip(last_delta_lf[i] as c_int + delta_lf, -63, 63);
                }
                ts.last_delta_lf.set(last_delta_lf);
            }
        }
        let last_qidx = ts.last_qidx.get();
        if last_qidx == frame_hdr.quant.yac {
            // assign frame-wide q values to this sb
            ts.dq.set(TileStateRef::Frame);
        } else if last_qidx != prev_qidx {
            // find sb-specific quant parameters
            init_quant_tables(seq_hdr, frame_hdr, last_qidx, &ts.dqmem);
            ts.dq.set(TileStateRef::Local);
        }
        let last_delta_lf = ts.last_delta_lf.get();
        if last_delta_lf == [0, 0, 0, 0] {
            // assign frame-wide lf values to this sb
            ts.lflvl.set(TileStateRef::Frame);
        } else if last_delta_lf != prev_delta_lf {
            // find sb-specific lf lvl parameters
            rav1d_calc_lf_values(
                &mut (*ts.lflvlmem.try_write().unwrap()),
                frame_hdr,
                &last_delta_lf,
            );
            ts.lflvl.set(TileStateRef::Local);
        }
    }

    let intra = !frame_hdr.allow_intrabc
        || !rav1d_msac_decode_bool_adapt(&mut ts_c.msac, &mut ts_c.cdf.m.intrabc.0);

    if intra {
        let ymode_cdf = &mut ts_c.cdf.kfym
            [DAV1D_INTRA_MODE_CONTEXT[*ta.mode.index(bx4 as usize) as usize] as usize]
            [DAV1D_INTRA_MODE_CONTEXT[*t.l.mode.index(by4 as usize) as usize] as usize];
        let y_mode = rav1d_msac_decode_symbol_adapt16(
            &mut ts_c.msac,
            ymode_cdf,
            N_INTRA_PRED_MODES as u8 - 1,
        );

        // angle delta
        let y_angle = if b_dim[2] + b_dim[3] >= 2 && y_mode >= VERT_PRED && y_mode <= VERT_LEFT_PRED
        {
            let acdf = &mut ts_c.cdf.m.angle_delta[y_mode as usize - VERT_PRED as usize];
            let angle = rav1d_msac_decode_symbol_adapt8(&mut ts_c.msac, acdf, 6);
            angle as i8 - 3
        } else {
            0
        };

        let uv_mode;
        let uv_angle;
        let cfl_alpha;
        if has_chroma {
            let cfl_allowed = if frame_hdr.segmentation.lossless[b.seg_id.get()] {
                cbw4 == 1 && cbh4 == 1
            } else {
                (CFL_ALLOWED_MASK & (1 << bs as u8)) != 0
            };
            let uvmode_cdf = &mut ts_c.cdf.m.uv_mode[cfl_allowed as usize][y_mode as usize];
            uv_mode = rav1d_msac_decode_symbol_adapt16(
                &mut ts_c.msac,
                uvmode_cdf,
                (N_UV_INTRA_PRED_MODES as u8) - 1 - (!cfl_allowed as u8),
            );

            if uv_mode == CFL_PRED {
                let sign =
                    rav1d_msac_decode_symbol_adapt8(&mut ts_c.msac, &mut ts_c.cdf.m.cfl_sign.0, 7)
                        + 1;
                let sign_u = (sign as u16 * 0x56 >> 8) as u8;
                let sign_v = sign - sign_u * 3;
                assert!(sign_u == sign / 3);
                let sign_uv = [sign_u, sign_v];
                cfl_alpha = array::from_fn(|i| {
                    if sign_uv[i] == 0 {
                        return 0;
                    }
                    let ctx = (sign_uv[i] == 2) as usize * 3 + sign_uv[1 - i] as usize;
                    let cfl_alpha = rav1d_msac_decode_symbol_adapt16(
                        &mut ts_c.msac,
                        &mut ts_c.cdf.m.cfl_alpha[ctx],
                        15,
                    ) as i8
                        + 1;
                    if sign_uv[i] == 1 {
                        -cfl_alpha
                    } else {
                        cfl_alpha
                    }
                });
                uv_angle = 0;
            } else if b_dim[2] + b_dim[3] >= 2 && uv_mode >= VERT_PRED && uv_mode <= VERT_LEFT_PRED
            {
                let acdf = &mut ts_c.cdf.m.angle_delta[uv_mode as usize - VERT_PRED as usize];
                let angle = rav1d_msac_decode_symbol_adapt8(&mut ts_c.msac, acdf, 6);
                uv_angle = angle as i8 - 3;
                cfl_alpha = Default::default();
            } else {
                uv_angle = 0;
                cfl_alpha = Default::default();
            }
        } else {
            uv_mode = Default::default();
            uv_angle = Default::default();
            cfl_alpha = Default::default();
        }

        let mut pal_sz = [0; 2];
        if frame_hdr.allow_screen_content_tools && cmp::max(bw4, bh4) <= 16 && bw4 + bh4 >= 4 {
            let sz_ctx = b_dim[2] + b_dim[3] - 2;
            if y_mode == DC_PRED {
                let pal_ctx = (*ta.pal_sz.index(bx4 as usize) > 0) as usize
                    + (*t.l.pal_sz.index(by4 as usize) > 0) as usize;
                let use_y_pal = rav1d_msac_decode_bool_adapt(
                    &mut ts_c.msac,
                    &mut ts_c.cdf.m.pal_y[sz_ctx as usize][pal_ctx],
                );
                if use_y_pal {
                    pal_sz[0] = (bd_fn.read_pal_plane)(
                        t,
                        f,
                        ts_c,
                        false,
                        sz_ctx,
                        bx4 as usize,
                        by4 as usize,
                    );
                }
            }

            if has_chroma && uv_mode == DC_PRED {
                let pal_ctx = pal_sz[0] > 0;
                let use_uv_pal = rav1d_msac_decode_bool_adapt(
                    &mut ts_c.msac,
                    &mut ts_c.cdf.m.pal_uv[pal_ctx as usize],
                );
                if use_uv_pal {
                    // see aomedia bug 2183 for why we use luma coordinates
                    pal_sz[1] = (bd_fn.read_pal_uv)(t, f, ts_c, sz_ctx, bx4 as usize, by4 as usize);
                }
            }
        }
        let pal_sz = pal_sz;

        let mut y_mode = y_mode;
        let mut y_angle = y_angle;
        let seq_hdr = f.seq_hdr();
        if y_mode == DC_PRED
            && pal_sz[0] == 0
            && cmp::max(b_dim[2], b_dim[3]) <= 3
            && seq_hdr.filter_intra != 0
        {
            let is_filter = rav1d_msac_decode_bool_adapt(
                &mut ts_c.msac,
                &mut ts_c.cdf.m.use_filter_intra[bs as usize],
            );
            if is_filter {
                y_mode = FILTER_PRED as u8;
                y_angle = rav1d_msac_decode_symbol_adapt8(
                    &mut ts_c.msac,
                    &mut ts_c.cdf.m.filter_intra.0,
                    4,
                ) as i8;
            }
        }
        let y_mode = y_mode;
        let y_angle = y_angle;

        if pal_sz[0] != 0 {
            let scratch = &mut t.scratch;
            read_pal_indices(
                ts_c,
                &c.dsp.pal,
                &mut scratch.pal_idx_uv,
                Some(&mut scratch.pal_idx_y),
                pal_sz[0],
                false,
                w4,
                h4,
                bw4,
                bh4,
            );
        }

        if has_chroma && pal_sz[1] != 0 {
            let scratch = &mut t.scratch;
            read_pal_indices(
                ts_c,
                &c.dsp.pal,
                &mut scratch.pal_idx_uv,
                None,
                pal_sz[1],
                true,
                cw4,
                ch4,
                cbw4,
                cbh4,
            );
        }

        let frame_hdr = f.frame_hdr();

        let tx = if frame_hdr.segmentation.lossless[b.seg_id.get()] {
            b.uvtx = TxfmSize::S4x4;
            b.uvtx
        } else {
            let mut tx = DAV1D_MAX_TXFM_SIZE_FOR_BS[bs as usize][0];
            b.uvtx = DAV1D_MAX_TXFM_SIZE_FOR_BS[bs as usize][f.cur.p.layout as usize];
            let mut t_dim = &DAV1D_TXFM_DIMENSIONS[tx as usize];
            if frame_hdr.txfm_mode == Rav1dTxfmMode::Switchable && t_dim.max > TxfmSize::S4x4 as _ {
                let tctx = get_tx_ctx(ta, &t.l, t_dim, by4, bx4);
                let tx_cdf = &mut ts_c.cdf.m.txsz[(t_dim.max - 1) as usize][tctx as usize];
                let depth =
                    rav1d_msac_decode_symbol_adapt4(&mut ts_c.msac, tx_cdf, cmp::min(t_dim.max, 2))
                        as c_int;

                for _ in 0..depth {
                    tx = t_dim.sub;
                    t_dim = &DAV1D_TXFM_DIMENSIONS[tx as usize];
                }
            }
            tx
        };
        let t_dim = &DAV1D_TXFM_DIMENSIONS[tx as usize];

        let intra = Av1BlockIntra {
            y_mode,
            uv_mode,
            tx,
            pal_sz,
            y_angle,
            uv_angle,
            cfl_alpha,
        };

        // reconstruction
        (bd_fn.recon_b_intra)(f, t, ts_c, bs, intra_edge_flags, b, &intra);

        if f.has_deblocking() {
            let lflvl = match ts.lflvl.get() {
                TileStateRef::Frame => &f.lf.lvl,
                TileStateRef::Local => &*ts.lflvlmem.try_read().unwrap(),
            };
            let mut a_uv_guard;
            let mut l_uv_guard;
            rav1d_create_lf_mask_intra(
                &f.lf.mask[t.lf_mask.unwrap()],
                (!f.lf.same_levels).then(|| BlockLevels {
                    cache: &f.lf.level,
                    rows: [f.level_row(t.b.y, 0), f.level_row(t.b.y, ss_ver)],
                    b4_stride: f.b4_stride as usize,
                    level: lflvl[b.seg_id.get()],
                }),
                t.b,
                f.w4,
                f.h4,
                bs,
                tx,
                b.uvtx,
                f.cur.p.layout,
                &mut ta.tx_lpf_y.index_mut((bx4 as usize.., ..bw4 as usize)),
                &mut t.l.tx_lpf_y.index_mut((by4 as usize.., ..bh4 as usize)),
                if has_chroma {
                    a_uv_guard = ta.tx_lpf_uv.index_mut((cbx4 as usize.., ..cbw4 as usize));
                    l_uv_guard = t.l.tx_lpf_uv.index_mut((cby4 as usize.., ..cbh4 as usize));
                    Some((&mut a_uv_guard, &mut l_uv_guard))
                } else {
                    None
                },
            );
        }

        // update contexts
        let y_mode_nofilt = if y_mode == FILTER_PRED {
            DC_PRED
        } else {
            y_mode
        };
        CaseSet::<32, false>::many(
            [(&t.l, t_dim.lh, 1), (ta, t_dim.lw, 0)],
            [bh4 as usize, bw4 as usize],
            [by4 as usize, bx4 as usize],
            |case, (dir, lw_lh, dir_index)| {
                case.set_disjoint(&dir.tx_intra, lw_lh as i8);
                // TODO check unwrap is optimized out
                case.set_disjoint(&dir.tx, TxfmSize::from_repr(lw_lh as _).unwrap());
                case.set_disjoint(&dir.mode, y_mode_nofilt);
                case.set_disjoint(&dir.pal_sz, pal_sz[0]);
                case.set_disjoint(&dir.skip, b.skip);
                // see aomedia bug 2183 for why we use luma coordinates here
                case.set(
                    &mut t.pal_sz_uv[dir_index],
                    if has_chroma { pal_sz[1] } else { 0 },
                );
            },
        );
        if pal_sz[0] != 0 {
            (bd_fn.copy_pal_block_y)(t, bx4 as usize, by4 as usize, bw4 as usize, bh4 as usize);
        }
        if has_chroma {
            CaseSet::<32, false>::many(
                [&t.l, ta],
                [cbh4 as usize, cbw4 as usize],
                [cby4 as usize, cbx4 as usize],
                |case, dir| {
                    case.set_disjoint(&dir.uvmode, uv_mode);
                },
            );
            if pal_sz[1] != 0 {
                (bd_fn.copy_pal_block_uv)(
                    t,
                    bx4 as usize,
                    by4 as usize,
                    bw4 as usize,
                    bh4 as usize,
                );
            }
        }
        if f.frame_hdr().allow_intrabc {
            let block = RefMvsBlock {
                mv: Mv::INVALID,
                bs,
            };
            rav1d_refmvs_splat(&t.rt, &f.rf, block, t.b, bw4 as usize, bh4 as usize);
        }
    } else {
        // intra block copy
        let mv_preds = rav1d_refmvs_find(&t.rt, &f.rf, bs, intra_edge_flags, t.b);

        let mut r#ref = if mv_preds[0] != Mv::ZERO {
            mv_preds[0]
        } else if mv_preds[1] != Mv::ZERO {
            mv_preds[1]
        } else if t.b.y - (16 << seq_hdr.sb128) < ts.tiling.row_start {
            Mv {
                y: 0,
                x: (-(512 << seq_hdr.sb128) - 2048) as i16,
            }
        } else {
            Mv {
                y: -(512 << seq_hdr.sb128) as i16,
                x: 0,
            }
        };

        read_mv_residual(ts_c, &mut r#ref);

        // clip intrabc motion vector to decoded parts of current tile
        let mut border_left = ts.tiling.col_start * 4;
        let mut border_top = ts.tiling.row_start * 4;
        if has_chroma {
            if bw4 < 2 && ss_hor != 0 {
                border_left += 4;
            }
            if bh4 < 2 && ss_ver != 0 {
                border_top += 4;
            }
        }
        let mut src_left = t.b.x * 4 + (r#ref.x as c_int >> 3);
        let mut src_top = t.b.y * 4 + (r#ref.y as c_int >> 3);
        let mut src_right = src_left + bw4 * 4;
        let mut src_bottom = src_top + bh4 * 4;
        let border_right = (ts.tiling.col_end + (bw4 - 1) & !(bw4 - 1)) * 4;

        // check against left or right tile boundary and adjust if necessary
        if src_left < border_left {
            src_right += border_left - src_left;
            src_left += border_left - src_left;
        } else if src_right > border_right {
            src_left -= src_right - border_right;
            src_right -= src_right - border_right;
        }
        // check against top tile boundary and adjust if necessary
        if src_top < border_top {
            src_bottom += border_top - src_top;
            src_top += border_top - src_top;
        }

        let sbx = t.b.x >> 4 + seq_hdr.sb128 << 6 + seq_hdr.sb128;
        let sby = t.b.y >> 4 + seq_hdr.sb128 << 6 + seq_hdr.sb128;
        let sb_size = 1 << 6 + seq_hdr.sb128;
        // check for overlap with current superblock
        if src_bottom > sby && src_right > sbx {
            if src_top - border_top >= src_bottom - sby {
                // if possible move src up into the previous suberblock row
                src_top -= src_bottom - sby;
                src_bottom -= src_bottom - sby;
            } else if src_left - border_left >= src_right - sbx {
                // if possible move src left into the previous suberblock
                src_left -= src_right - sbx;
                src_right -= src_right - sbx;
            }
        }
        // move src up if it is below current superblock row
        if src_bottom > sby + sb_size {
            src_top -= src_bottom - (sby + sb_size);
            src_bottom -= src_bottom - (sby + sb_size);
        }
        // error out if mv still overlaps with the current superblock
        if src_bottom > sby && src_right > sbx {
            return Err(());
        }

        let r#ref = Mv {
            x: i16::try_from((src_left - t.b.x * 4) * 8).map_err(|_| ())?,
            y: i16::try_from((src_top - t.b.y * 4) * 8).map_err(|_| ())?,
        };

        let VarTx {
            uvtx,
            max_ytx,
            tx_split0,
            tx_split1,
        } = read_vartx_tree(t, f, ts_c, b, bs, bx4, by4);

        b.uvtx = uvtx;
        let inter = Av1BlockInter {
            mv: r#ref,
            max_ytx,
            tx_split0,
            tx_split1,
        };

        // reconstruction
        (bd_fn.recon_b_inter)(f, t, ts_c, bs, b, &inter);

        let block = RefMvsBlock { mv: r#ref, bs };
        rav1d_refmvs_splat(&t.rt, &f.rf, block, t.b, bw4 as usize, bh4 as usize);

        CaseSet::<32, false>::many(
            [(&t.l, 1), (ta, 0)],
            [bh4 as usize, bw4 as usize],
            [by4 as usize, bx4 as usize],
            |case, (dir, dir_index)| {
                case.set_disjoint(&dir.tx_intra, b_dim[2 + dir_index] as i8);
                case.set_disjoint(&dir.mode, DC_PRED);
                case.set_disjoint(&dir.pal_sz, 0);
                // see aomedia bug 2183 for why this is outside `if has_chroma {}`
                case.set(&mut t.pal_sz_uv[dir_index], 0);
                case.set_disjoint(&dir.skip, b.skip);
            },
        );
        if has_chroma {
            CaseSet::<32, false>::many(
                [&t.l, ta],
                [cbh4 as usize, cbw4 as usize],
                [cby4 as usize, cbx4 as usize],
                |case, dir| {
                    case.set_disjoint(&dir.uvmode, DC_PRED);
                },
            );
        }
    }

    // update contexts
    let frame_hdr = &**f.frame_hdr.as_ref().unwrap();
    if frame_hdr.segmentation.enabled {
        // Need checked casts here because we're using `from_raw_parts_mut` and an overflow would be UB.
        let [by, bx, bh4, bw4] = [t.b.y, t.b.x, bh4, bw4].map(|it| usize::try_from(it).unwrap());
        let b4_stride = usize::try_from(f.b4_stride).unwrap();
        let cur_segmap = &f.cur_segmap;
        let offset = by * b4_stride + bx;
        CaseSet::<32, false>::one((), bw4, 0, |case, ()| {
            for i in 0..bh4 {
                let i = offset + i * b4_stride;
                case.set(&mut cur_segmap.index_mut((i.., ..bw4)), b.seg_id);
            }
        });
    }
    if b.skip == 0 {
        let mask = !0u32 >> 32 - bw4 << (bx4 & 15);
        let bx_idx = (bx4 & 16) >> 4;
        for noskip_mask in &f.lf.mask[t.lf_mask.unwrap()].noskip_mask[by4 as usize >> 1..]
            [..(bh4 as usize + 1) / 2]
        {
            noskip_mask[bx_idx as usize].update(|it| it | mask as u16);
            if bw4 == 32 {
                // this should be mask >> 16, but it's 0xffffffff anyway
                noskip_mask[1].update(|it| it | mask as u16);
            }
        }
    }

    Ok(())
}

fn decode_sb(
    c: &Rav1dContext,
    t: &mut Rav1dTaskContext,
    f: &Rav1dFrameData,
    ts_c: &mut Rav1dTileStateContext,
    bl: BlockLevel,
    edge_index: EdgeIndex,
) -> Result<(), ()> {
    let hsz = 16 >> bl as u8;
    let have_h_split = f.bw > t.b.x + hsz;
    let have_v_split = f.bh > t.b.y + hsz;

    let sb128 = f.seq_hdr().sb128 != 0;
    let intra_edge = &IntraEdges::DEFAULT;

    if !have_h_split && !have_v_split {
        let next_bl = bl
            .decrease()
            .expect("BlockLevel::BL_8X8 should never make it here");

        return decode_sb(
            c,
            t,
            f,
            ts_c,
            next_bl,
            intra_edge.branch(sb128, edge_index).split[0],
        );
    }

    let bp;
    let bx8 = (t.b.x & 31) >> 1;
    let by8 = (t.b.y & 31) >> 1;
    let ctx = get_partition_ctx(&f.a[t.a], &t.l, bl, by8, bx8);

    if have_h_split && have_v_split {
        let pc = &mut ts_c.cdf.m.partition[bl as usize][ctx as usize];
        bp = BlockPartition::from_repr(rav1d_msac_decode_symbol_adapt16(
            &mut ts_c.msac,
            pc,
            DAV1D_PARTITION_TYPE_COUNT[bl as usize].into(),
        ) as usize)
        .expect("valid variant");
        if f.cur.p.layout == Rav1dPixelLayout::I422
            && matches!(
                bp,
                BlockPartition::V
                    | BlockPartition::V4
                    | BlockPartition::LeftSplit
                    | BlockPartition::RightSplit
            )
        {
            return Err(());
        }
        let b = &DAV1D_BLOCK_SIZES[bl as usize][bp as usize];

        match bp {
            BlockPartition::None => {
                let node = intra_edge.node(sb128, edge_index);
                decode_b(c, t, f, ts_c, b[0], node.o)?;
            }
            BlockPartition::H => {
                let node = intra_edge.node(sb128, edge_index);
                decode_b(c, t, f, ts_c, b[0], node.h[0])?;
                t.b.y += hsz;
                decode_b(c, t, f, ts_c, b[0], node.h[1])?;
                t.b.y -= hsz;
            }
            BlockPartition::V => {
                let node = intra_edge.node(sb128, edge_index);
                decode_b(c, t, f, ts_c, b[0], node.v[0])?;
                t.b.x += hsz;
                decode_b(c, t, f, ts_c, b[0], node.v[1])?;
                t.b.x -= hsz;
            }
            BlockPartition::Split => match bl.decrease() {
                None => {
                    let tip = intra_edge.tip(sb128, edge_index);
                    assert!(hsz == 1);
                    decode_b(c, t, f, ts_c, BlockSize::Bs4x4, EdgeFlags::ALL_TR_AND_BL)?;
                    t.b.x += 1;
                    decode_b(c, t, f, ts_c, BlockSize::Bs4x4, tip.split[0])?;
                    t.b.x -= 1;
                    t.b.y += 1;
                    decode_b(c, t, f, ts_c, BlockSize::Bs4x4, tip.split[1])?;
                    t.b.x += 1;
                    decode_b(c, t, f, ts_c, BlockSize::Bs4x4, tip.split[2])?;
                    t.b.x -= 1;
                    t.b.y -= 1;
                }
                Some(next_bl) => {
                    let branch = intra_edge.branch(sb128, edge_index);
                    decode_sb(c, t, f, ts_c, next_bl, branch.split[0])?;
                    t.b.x += hsz;
                    decode_sb(c, t, f, ts_c, next_bl, branch.split[1])?;
                    t.b.x -= hsz;
                    t.b.y += hsz;
                    decode_sb(c, t, f, ts_c, next_bl, branch.split[2])?;
                    t.b.x += hsz;
                    decode_sb(c, t, f, ts_c, next_bl, branch.split[3])?;
                    t.b.x -= hsz;
                    t.b.y -= hsz;
                }
            },
            BlockPartition::TopSplit => {
                let node = intra_edge.node(sb128, edge_index);
                decode_b(c, t, f, ts_c, b[0], EdgeFlags::ALL_TR_AND_BL)?;
                t.b.x += hsz;
                decode_b(c, t, f, ts_c, b[0], node.v[1])?;
                t.b.x -= hsz;
                t.b.y += hsz;
                decode_b(c, t, f, ts_c, b[1], node.h[1])?;
                t.b.y -= hsz;
            }
            BlockPartition::BottomSplit => {
                let node = intra_edge.node(sb128, edge_index);
                decode_b(c, t, f, ts_c, b[0], node.h[0])?;
                t.b.y += hsz;
                decode_b(c, t, f, ts_c, b[1], node.v[0])?;
                t.b.x += hsz;
                decode_b(c, t, f, ts_c, b[1], EdgeFlags::empty())?;
                t.b.x -= hsz;
                t.b.y -= hsz;
            }
            BlockPartition::LeftSplit => {
                let node = intra_edge.node(sb128, edge_index);
                decode_b(c, t, f, ts_c, b[0], EdgeFlags::ALL_TR_AND_BL)?;
                t.b.y += hsz;
                decode_b(c, t, f, ts_c, b[0], node.h[1])?;
                t.b.y -= hsz;
                t.b.x += hsz;
                decode_b(c, t, f, ts_c, b[1], node.v[1])?;
                t.b.x -= hsz;
            }
            BlockPartition::RightSplit => {
                let node = intra_edge.node(sb128, edge_index);
                decode_b(c, t, f, ts_c, b[0], node.v[0])?;
                t.b.x += hsz;
                decode_b(c, t, f, ts_c, b[1], node.h[0])?;
                t.b.y += hsz;
                decode_b(c, t, f, ts_c, b[1], EdgeFlags::empty())?;
                t.b.y -= hsz;
                t.b.x -= hsz;
            }
            BlockPartition::H4 => {
                let branch = intra_edge.branch(sb128, edge_index);
                let node = &branch.node;
                decode_b(c, t, f, ts_c, b[0], node.h[0])?;
                t.b.y += hsz >> 1;
                decode_b(c, t, f, ts_c, b[0], branch.h4)?;
                t.b.y += hsz >> 1;
                decode_b(c, t, f, ts_c, b[0], EdgeFlags::ALL_LEFT_HAS_BOTTOM)?;
                t.b.y += hsz >> 1;
                if t.b.y < f.bh {
                    decode_b(c, t, f, ts_c, b[0], node.h[1])?;
                }
                t.b.y -= hsz * 3 >> 1;
            }
            BlockPartition::V4 => {
                let branch = intra_edge.branch(sb128, edge_index);
                let node = &branch.node;
                decode_b(c, t, f, ts_c, b[0], node.v[0])?;
                t.b.x += hsz >> 1;
                decode_b(c, t, f, ts_c, b[0], branch.v4)?;
                t.b.x += hsz >> 1;
                decode_b(c, t, f, ts_c, b[0], EdgeFlags::ALL_TOP_HAS_RIGHT)?;
                t.b.x += hsz >> 1;
                if t.b.x < f.bw {
                    decode_b(c, t, f, ts_c, b[0], node.v[1])?;
                }
                t.b.x -= hsz * 3 >> 1;
            }
        }
    } else if have_h_split {
        let pc = &mut ts_c.cdf.m.partition[bl as usize][ctx as usize];
        let is_split = rav1d_msac_decode_bool(&mut ts_c.msac, gather_top_partition_prob(pc, bl));

        let next_bl = bl
            .decrease()
            .expect("BlockLevel::BL_8X8 should never make it here");

        if is_split {
            let branch = intra_edge.branch(sb128, edge_index);
            bp = BlockPartition::Split;
            decode_sb(c, t, f, ts_c, next_bl, branch.split[0])?;
            t.b.x += hsz;
            decode_sb(c, t, f, ts_c, next_bl, branch.split[1])?;
            t.b.x -= hsz;
        } else {
            let node = intra_edge.node(sb128, edge_index);
            bp = BlockPartition::H;
            decode_b(
                c,
                t,
                f,
                ts_c,
                DAV1D_BLOCK_SIZES[bl as usize][bp as usize][0],
                node.h[0],
            )?;
        }
    } else {
        assert!(have_v_split);
        let pc = &mut ts_c.cdf.m.partition[bl as usize][ctx as usize];
        let is_split = rav1d_msac_decode_bool(&mut ts_c.msac, gather_left_partition_prob(pc, bl));
        if f.cur.p.layout == Rav1dPixelLayout::I422 && !is_split {
            return Err(());
        }

        let next_bl = bl
            .decrease()
            .expect("BlockLevel::BL_8X8 should never make it here");

        if is_split {
            let branch = intra_edge.branch(sb128, edge_index);
            bp = BlockPartition::Split;
            decode_sb(c, t, f, ts_c, next_bl, branch.split[0])?;
            t.b.y += hsz;
            decode_sb(c, t, f, ts_c, next_bl, branch.split[2])?;
            t.b.y -= hsz;
        } else {
            let node = intra_edge.node(sb128, edge_index);
            bp = BlockPartition::V;
            decode_b(
                c,
                t,
                f,
                ts_c,
                DAV1D_BLOCK_SIZES[bl as usize][bp as usize][0],
                node.v[0],
            )?;
        }
    }

    if bp != BlockPartition::Split || bl == BlockLevel::Bl8x8 {
        CaseSet::<16, false>::many(
            [(&f.a[t.a], 0), (&t.l, 1)],
            [hsz as usize; 2],
            [bx8 as usize, by8 as usize],
            |case, (dir, dir_index)| {
                case.set_disjoint(
                    &dir.partition,
                    DAV1D_AL_PART_CTX[dir_index][bl as usize][bp as usize],
                );
            },
        );
    }

    Ok(())
}

fn reset_context(ctx: &mut BlockContext) {
    ctx.uvmode.get_mut().0.fill(DC_PRED);
    ctx.mode.get_mut().0.fill(DC_PRED);

    ctx.partition.get_mut().0.fill(0);
    ctx.skip.get_mut().0.fill(0);
    ctx.tx_lpf_y.get_mut().0.fill(2);
    ctx.tx_lpf_uv.get_mut().0.fill(1);
    ctx.tx_intra.get_mut().0.fill(-1);
    ctx.tx.get_mut().0.fill(TxfmSize::S64x64);
    ctx.lcoef.get_mut().0.fill(0x40);
    for ccoef in &mut ctx.ccoef {
        ccoef.get_mut().0.fill(0x40);
    }
    ctx.pal_sz.get_mut().0.fill(0);
}

fn setup_tile<'a>(
    c: &Rav1dContext,
    ts: &mut Rav1dTileState<'a>,
    seq_hdr: &Rav1dSequenceHeader,
    frame_hdr: &Rav1dFrameHeader,
    sb_shift: i32,
    cur: &Rav1dPicture,
    bw: i32,
    bh: i32,
    sr_sb128w: i32,
    sb128w: i32,
    lf: &mut Rav1dFrameContextLf,
    in_cdf: &CdfContext,
    data: Data<'a>,
    tile_row: usize,
    tile_col: usize,
) {
    let col_sb_start = frame_hdr.tiling.col_start_sb[tile_col] as c_int;
    let col_sb128_start = col_sb_start >> (seq_hdr.sb128 == 0) as c_int;
    let col_sb_end = frame_hdr.tiling.col_start_sb[tile_col + 1] as c_int;
    let row_sb_start = frame_hdr.tiling.row_start_sb[tile_row] as c_int;
    let row_sb_end = frame_hdr.tiling.row_start_sb[tile_row + 1] as c_int;

    let ts_c = ts.context.get_mut().unwrap();
    ts_c.cdf = in_cdf.clone();
    ts.last_qidx = frame_hdr.quant.yac.into();
    ts.last_delta_lf = Default::default();
    // The state may have been that of another tile.
    ts.dq = TileStateRef::Frame.into();
    ts.lflvl = TileStateRef::Frame.into();
    *ts.lr_ref.get_mut().unwrap() = Default::default();

    ts_c.msac = MsacContext::new(data, frame_hdr.disable_cdf_update, &c.dsp.msac);

    ts.tiling.row = tile_row as i32;
    ts.tiling.col = tile_col as i32;
    ts.tiling.col_start = col_sb_start << sb_shift;
    ts.tiling.col_end = cmp::min(col_sb_end << sb_shift, bw);
    ts.tiling.row_start = row_sb_start << sb_shift;
    ts.tiling.row_end = cmp::min(row_sb_end << sb_shift, bh);
    let diff_width = frame_hdr.size.width[0] != frame_hdr.size.width[1];

    // Reference Restoration Unit (used for exp coding)
    let (sb_idx, unit_idx) = if diff_width {
        // vertical components only
        (
            (ts.tiling.row_start >> 5) * sr_sb128w,
            (ts.tiling.row_start & 16) >> 3,
        )
    } else {
        (
            (ts.tiling.row_start >> 5) * sb128w + col_sb128_start,
            ((ts.tiling.row_start & 16) >> 3) + ((ts.tiling.col_start & 16) >> 4),
        )
    };
    for p in 0..3 {
        if !((lf.restore_planes.bits() >> p) & 1 != 0) {
            continue;
        }

        let lr_ref = if diff_width {
            let ss_hor = (p != 0 && cur.p.layout != Rav1dPixelLayout::I444) as u8;
            let d = frame_hdr.size.super_res.width_scale_denominator as c_int;
            let unit_size_log2 = frame_hdr.restoration.unit_size[(p != 0) as usize];
            let rnd = (8 << unit_size_log2) - 1;
            let shift = unit_size_log2 + 3;
            let x = (4 * ts.tiling.col_start * d >> ss_hor) + rnd >> shift;
            let px_x = x << unit_size_log2 + ss_hor;
            let u_idx = unit_idx + ((px_x & 64) >> 6);
            let sb128x = px_x >> 7;
            if sb128x >= sr_sb128w {
                continue;
            }
            &mut lf.lr_mask[(sb_idx + sb128x) as usize].lr[p][u_idx as usize]
        } else {
            &mut lf.lr_mask[sb_idx as usize].lr[p][unit_idx as usize]
        };

        let lr = lr_ref.get_mut().unwrap();
        *lr = Av1RestorationUnit {
            filter_v: [3, -7, 15],
            filter_h: [3, -7, 15],
            sgr_weights: [-32, 31],
            ..*lr
        };
        ts.lr_ref.get_mut().unwrap()[p] = *lr;
    }
}

fn read_restoration_info(
    ts: &Rav1dTileState,
    lr: &mut Av1RestorationUnit,
    p: usize,
    frame_type: Rav1dRestorationType,
) {
    let ts_c = &mut *ts.context.try_lock().unwrap();
    let lr_ref = ts.lr_ref.try_read().unwrap()[p];

    if frame_type == Rav1dRestorationType::Switchable {
        let filter = rav1d_msac_decode_symbol_adapt4(
            &mut ts_c.msac,
            &mut ts_c.cdf.m.restore_switchable.0,
            2,
        );
        lr.r#type = if filter != 0 {
            if filter == 2 {
                Rav1dRestorationType::SgrProj(SgrIdx::I0)
            } else {
                Rav1dRestorationType::Wiener
            }
        } else {
            Rav1dRestorationType::None
        };
    } else {
        let r#type = rav1d_msac_decode_bool_adapt(
            &mut ts_c.msac,
            if frame_type == Rav1dRestorationType::Wiener {
                &mut ts_c.cdf.m.restore_wiener.0
            } else {
                &mut ts_c.cdf.m.restore_sgrproj.0
            },
        );
        lr.r#type = if r#type {
            frame_type
        } else {
            Rav1dRestorationType::None
        };
    }

    fn msac_decode_lr_subexp(
        ts_c: &mut Rav1dTileStateContext,
        r#ref: i8,
        k: u8,
        adjustment: i8,
    ) -> i8 {
        (rav1d_msac_decode_subexp(&mut ts_c.msac, (r#ref + adjustment) as c_uint, 8 << k, k)
            - adjustment as c_int) as i8
    }

    match lr.r#type {
        Rav1dRestorationType::Wiener => {
            lr.filter_v[0] = if p != 0 {
                0
            } else {
                msac_decode_lr_subexp(ts_c, lr_ref.filter_v[0], 1, 5)
            };
            lr.filter_v[1] = msac_decode_lr_subexp(ts_c, lr_ref.filter_v[1], 2, 23);
            lr.filter_v[2] = msac_decode_lr_subexp(ts_c, lr_ref.filter_v[2], 3, 17);

            lr.filter_h[0] = if p != 0 {
                0
            } else {
                msac_decode_lr_subexp(ts_c, lr_ref.filter_h[0], 1, 5)
            };
            lr.filter_h[1] = msac_decode_lr_subexp(ts_c, lr_ref.filter_h[1], 2, 23);
            lr.filter_h[2] = msac_decode_lr_subexp(ts_c, lr_ref.filter_h[2], 3, 17);
            lr.sgr_weights = lr_ref.sgr_weights;
            ts.lr_ref.try_write().unwrap()[p] = *lr;
        }
        Rav1dRestorationType::SgrProj(_) => {
            let sgr_idx =
                SgrIdx::from_repr(rav1d_msac_decode_bools(&mut ts_c.msac, 4) as usize).unwrap();
            let sgr_params = &DAV1D_SGR_PARAMS[sgr_idx as usize];
            lr.r#type = Rav1dRestorationType::SgrProj(sgr_idx);
            lr.sgr_weights[0] = if sgr_params[0] != 0 {
                msac_decode_lr_subexp(ts_c, lr_ref.sgr_weights[0], 4, 96)
            } else {
                0
            };
            lr.sgr_weights[1] = if sgr_params[1] != 0 {
                msac_decode_lr_subexp(ts_c, lr_ref.sgr_weights[1], 4, 32)
            } else {
                95
            };
            lr.filter_v = lr_ref.filter_v;
            lr.filter_h = lr_ref.filter_h;
            ts.lr_ref.try_write().unwrap()[p] = *lr;
        }
        _ => {}
    }
}

fn rav1d_decode_tile_sbrow(
    c: &Rav1dContext,
    t: &mut Rav1dTaskContext,
    f: &Rav1dFrameData,
) -> Result<(), ()> {
    let seq_hdr = &**f.seq_hdr.as_ref().unwrap();
    let root_bl = if seq_hdr.sb128 != 0 {
        BlockLevel::Bl128x128
    } else {
        BlockLevel::Bl64x64
    };
    let ts = &f.ts[t.ts];
    let sb_step = f.sb_step;
    let tile_row = ts.tiling.row;
    let tile_col = ts.tiling.col;
    let frame_hdr = &**f.frame_hdr.as_ref().unwrap();
    let col_sb_start = frame_hdr.tiling.col_start_sb[tile_col as usize] as c_int;
    let col_sb128_start = col_sb_start >> (seq_hdr.sb128 == 0) as c_int;

    if frame_hdr.allow_intrabc {
        t.rt = rav1d_refmvs_tile_sbrow_init(
            &f.rf,
            ts.tiling.col_start,
            ts.tiling.col_end,
            ts.tiling.row_start,
            ts.tiling.row_end,
            t.b.y >> f.sb_shift,
            ts.tiling.row,
        );
    }

    reset_context(&mut t.l);
    t.pal_sz_uv[1] = Default::default();
    let sb128y = t.b.y >> 5;
    t.a = (col_sb128_start + tile_row * f.sb128w) as usize;
    t.lf_mask = Some((f.mask_row(sb128y) + col_sb128_start) as usize);
    for bx in (ts.tiling.col_start..ts.tiling.col_end).step_by(sb_step as usize) {
        t.b.x = bx;
        let cdef_idx = &f.lf.mask[t.lf_mask.unwrap()].cdef_idx;
        if root_bl == BlockLevel::Bl128x128 {
            for cdef_idx in cdef_idx {
                cdef_idx.set(-1);
            }
            t.cur_sb_cdef_idx = 0;
        } else {
            t.cur_sb_cdef_idx = (((t.b.x & 16) >> 4) + ((t.b.y & 16) >> 3)) as usize;
            let cdef_idx = &cdef_idx[t.cur_sb_cdef_idx..];
            cdef_idx[0].set(-1);
        }
        let frame_hdr = &**f.frame_hdr.as_ref().unwrap();
        // Restoration filter
        for p in 0..3 {
            if (f.lf.restore_planes.bits() >> p) & 1 == 0 {
                continue;
            }

            let ss_ver = (p != 0 && f.cur.p.layout == Rav1dPixelLayout::I420) as c_int;
            let ss_hor = (p != 0 && f.cur.p.layout != Rav1dPixelLayout::I444) as c_int;
            let unit_size_log2 = frame_hdr.restoration.unit_size[(p != 0) as usize];
            let y = t.b.y * 4 >> ss_ver;
            let h = f.cur.p.h + ss_ver >> ss_ver;

            let unit_size = 1 << unit_size_log2;
            let mask = (unit_size - 1) as c_uint;
            if y as c_uint & mask != 0 {
                continue;
            }
            let half_unit = unit_size >> 1;
            // Round half up at frame boundaries,
            // if there's more than one restoration unit.
            if y != 0 && y + half_unit > h {
                continue;
            }

            let frame_type = frame_hdr.restoration.r#type[p as usize];

            if frame_hdr.size.width[0] != frame_hdr.size.width[1] {
                let w = f.sr_cur.p.w + ss_hor >> ss_hor;
                let n_units = cmp::max(1, w + half_unit >> unit_size_log2);

                let d = frame_hdr.size.super_res.width_scale_denominator as c_int;
                let rnd = unit_size * 8 - 1;
                let shift = unit_size_log2 + 3;
                let x0 = (4 * t.b.x * d >> ss_hor) + rnd >> shift;
                let x1 = (4 * (t.b.x + sb_step) * d >> ss_hor) + rnd >> shift;

                for x in x0..cmp::min(x1, n_units) {
                    let px_x = x << unit_size_log2 + ss_hor as u8;
                    let sb_idx = (t.b.y >> 5) * f.sr_sb128w + (px_x >> 7);
                    let unit_idx = ((t.b.y & 16) >> 3) + ((px_x & 64) >> 6);
                    let mut lr = f.lf.lr_mask[sb_idx as usize].lr[p][unit_idx as usize]
                        .try_write()
                        .unwrap();

                    read_restoration_info(ts, &mut lr, p, frame_type);
                }
            } else {
                let x = 4 * t.b.x >> ss_hor;
                if x as c_uint & mask != 0 {
                    continue;
                }
                let w = f.cur.p.w + ss_hor >> ss_hor;
                // Round half up at frame boundaries,
                // if there's more than one restoration unit.
                if x != 0 && x + half_unit > w {
                    continue;
                }
                let sb_idx = (t.b.y >> 5) * f.sr_sb128w + (t.b.x >> 5);
                let unit_idx = ((t.b.y & 16) >> 3) + ((t.b.x & 16) >> 4);
                let mut lr = f.lf.lr_mask[sb_idx as usize].lr[p][unit_idx as usize]
                    .try_write()
                    .unwrap();

                read_restoration_info(ts, &mut lr, p, frame_type);
            }
        }
        decode_sb(
            c,
            t,
            f,
            &mut ts.context.try_lock().unwrap(),
            root_bl,
            EdgeIndex::root(),
        )?;
        if t.b.x & 16 != 0 || f.seq_hdr().sb128 != 0 {
            t.a += 1;
            t.lf_mask = t.lf_mask.map(|i| i + 1);
        }
    }

    // backup pre-loopfilter pixels for intra prediction of the next sbrow
    (f.bd_fn().backup_ipred_edge)(f, t);

    // backup t->a/l.tx_lpf_y/uv at tile boundaries to use them to "fix"
    // up the initial value in neighbour tiles when running the loopfilter
    if f.has_deblocking() && tile_col + 1 < frame_hdr.tiling.cols.into() {
        let mut align_h = f.bh + 31 & !31;
        let start_y = (align_h * tile_col + t.b.y) as usize;
        let len_y = sb_step as usize;
        let start_lpf_y = (t.b.y & 16) as usize;
        f.lf.tx_lpf_right_edge.copy_from_slice_y(
            start_y..start_y + len_y,
            &t.l.tx_lpf_y.index(start_lpf_y..start_lpf_y + len_y),
        );
        let ss_ver = (f.cur.p.layout == Rav1dPixelLayout::I420) as c_int;
        align_h >>= ss_ver;
        let start_uv = (align_h * tile_col + (t.b.y >> ss_ver)) as usize;
        let len_uv = (sb_step >> ss_ver) as usize;
        let lpf_uv_start = ((t.b.y & 16) >> ss_ver) as usize;
        f.lf.tx_lpf_right_edge.copy_from_slice_uv(
            start_uv..start_uv + len_uv,
            &t.l.tx_lpf_uv.index(lpf_uv_start..lpf_uv_start + len_uv),
        );
    }

    // error out on symbol decoder overread
    if ts.context.try_lock().unwrap().msac.cnt <= -15 {
        return Err(());
    }

    Ok(())
}

/// How many threads decode a frame of `sbh` superblock rows:
/// at most one for each tile, one for the filters and one that gives rows away.
pub(crate) fn n_frame_threads(max_threads: u16, n_tiles: usize, sbh: c_int) -> usize {
    if n_tiles == 1 && sbh == 1 {
        return 1;
    }
    cmp::min(max_threads.into(), n_tiles + 2)
}

/// The least superblock rows the planes need for several threads: see [`Schedule`].
pub(crate) fn ring_len(tiling: &Rav1dFrameHeaderTiling) -> c_int {
    if tiling.cols == 1 && tiling.rows == 1 {
        return 4;
    }
    let tallest = tiling.row_start_sb[..=tiling.rows as usize]
        .windows(2)
        .map(|rows| rows[1] - rows[0])
        .max();
    (u32::from(tallest.unwrap_or(0)) + 2).next_power_of_two() as c_int
}

fn rav1d_decode_frame_init(f: &mut Rav1dFrameData) -> Rav1dResult {
    try_resize_with(&mut f.lf.start_of_tile_row, f.sbh as usize, || 0)?;

    let frame_hdr = &**f.frame_hdr.as_ref().unwrap();
    let mut sby = 0;
    for tile_row in 0..frame_hdr.tiling.rows {
        f.lf.start_of_tile_row[sby as usize] = tile_row;
        sby += 1;
        while sby < frame_hdr.tiling.row_start_sb[(tile_row + 1) as usize] as c_int {
            f.lf.start_of_tile_row[sby as usize] = 0;
            sby += 1;
        }
    }

    // One thread takes the tiles of a tile row in turn, one superblock row after the
    // other, and starts the next tile row when they are done.
    let n_ts = if f.n_threads == 1 {
        frame_hdr.tiling.cols.into()
    } else {
        frame_hdr.tiling.cols as usize * frame_hdr.tiling.rows as usize
    };
    try_resize_with(&mut f.ts, n_ts, Default::default)?;

    let a_sz = f.sb128w * frame_hdr.tiling.rows as c_int;
    try_resize_with(&mut f.a, a_sz as usize, Default::default)?;
    for ctx in &mut f.a {
        reset_context(ctx);
    }

    let num_sb128 = f.sb128w * f.sb128h;
    let seq_hdr = &**f.seq_hdr.as_ref().unwrap();

    let bpc = BPC::from_bitdepth_max(f.bitdepth_max);
    let has_chroma = f.cur.p.layout != Rav1dPixelLayout::I400;

    // Several threads decode tiles far ahead of the filters.
    f.lf.by_sbrow = f.n_threads == 1;
    let num_masks = match f.ring {
        _ if f.lf.by_sbrow => 2 * f.sb128w,
        Some(ring) => cmp::min(ring * f.sb128w, num_sb128),
        None => num_sb128,
    };
    try_resize_with(&mut f.lf.mask, num_masks as usize, Default::default)?;
    // Without segments and changes from block to block there is one level for all blocks.
    f.lf.same_levels = !frame_hdr.segmentation.enabled && frame_hdr.delta.lf.present == 0;
    if f.has_deblocking() {
        let level_rows = if f.lf.by_sbrow || f.lf.same_levels {
            1 + f.sb_step
        } else {
            f.sb128h * 32
        };
        // over-allocate by 3 bytes since some of the SIMD implementations
        // index this from the level type and can thus over-read by up to 3 bytes.
        f.lf.level
            .try_resize(4 * f.b4_stride as usize * level_rows as usize + 3, 0)?;
        // Right edges of all tile columns but the last one.
        let n_edges = f.sb128h as usize * (frame_hdr.tiling.cols as usize - 1);
        f.lf.tx_lpf_right_edge.try_resize(n_edges, 0)?;
        rav1d_calc_eih(&mut f.lf.lim_lut.0, frame_hdr.loopfilter.sharpness);
    }
    rav1d_calc_lf_values(&mut f.lf.lvl, &frame_hdr, &[0, 0, 0, 0]);
    if f.lf.same_levels {
        for level in f.lf.level.get_mut().as_mut_slice().chunks_exact_mut(4) {
            level.copy_from_slice(&f.lf.lvl[0]);
        }
    }

    f.sr_sb128w = f.sr_cur.p.w + 127 >> 7;
    f.lf.restore_planes = LrRestorePlanes::from_bits_truncate(
        frame_hdr
            .restoration
            .r#type
            .iter()
            .enumerate()
            .map(|(i, &r#type)| ((r#type != Rav1dRestorationType::None) as u8) << i)
            .sum::<u8>(),
    );
    f.lf.filter_sbrows = if f.n_threads == 1 {
        1
    } else {
        // More would only wait for the rows above them.
        let sbrows = f
            .ring
            .unwrap_or_else(|| (f.sbh as u32).next_power_of_two() as c_int);
        cmp::min(sbrows, 8)
    };
    let filter_sbrows = f.lf.filter_sbrows as usize;
    if f.has_cdef() {
        // Pre-CDEF rows: see `Rav1dFrameData::cdef_lines`.
        let rows = 2 * f.cdef_sets() * filter_sbrows;
        let [y_stride, uv_stride] = f.cur.stride.map(|stride| stride.unsigned_abs());
        f.lf.cdef_line_buf
            .try_resize(64 + (y_stride + 2 * uv_stride) * rows, 0)?;
        let [y_stride, uv_stride] = [y_stride, uv_stride].map(|stride| bpc.pxstride(stride));
        let y = bpc.pxstride(32usize);
        let uv = y + y_stride * rows;
        f.lf.cdef_line = [y, uv, uv + uv_stride * rows];
    }
    if !f.lf.restore_planes.is_empty() {
        let lr_mask_sz = f.sr_sb128w * f.sb128h;
        try_resize_with(&mut f.lf.lr_mask, lr_mask_sz as usize, Default::default)?;

        // Rows before restoration, for each plane that has it: see `Rav1dFrameData::lr_lines`.
        // lr simd may overread the input, so slightly over-allocate the lpf buffer
        let rows = f.lr_rows() * filter_sbrows;
        let mut len = 64;
        for pl in 0..3 {
            f.lf.lr_lpf_line[pl] = bpc.pxstride(len);
            if f.lf.restore_planes.bits() >> pl & 1 != 0 {
                len += f.sr_cur.stride[(pl != 0) as usize].unsigned_abs() * rows;
            }
        }
        f.lf.lr_line_buf.try_resize(len + 64, 0)?;
    }

    // One row of pixels for each tile row that may be decoded at the same time.
    f.ipred_edge_rows = if f.n_threads > 1 {
        frame_hdr.tiling.rows.into()
    } else {
        1
    };
    let ipred_edge_sz = (f.sb128w as usize * 128 * f.ipred_edge_rows) << (seq_hdr.hbd != 0) as u8;
    f.ipred_edge
        .try_resize(ipred_edge_sz * if has_chroma { 3 } else { 1 }, 0)?;
    f.ipred_edge_off = bpc.pxstride(ipred_edge_sz);

    // init ref mvs
    if frame_hdr.allow_intrabc {
        rav1d_refmvs_init_frame(&mut f.rf, seq_hdr, frame_hdr, f.n_threads)?;
    }

    // setup dequant tables
    init_quant_tables(&seq_hdr, &frame_hdr, frame_hdr.quant.yac, &f.dq);
    if frame_hdr.quant.qm != 0 {
        for i in 0..TxfmSize::COUNT {
            f.qm[i][0] = DAV1D_QM_TBL[frame_hdr.quant.qm_y as usize][0][i];
            f.qm[i][1] = DAV1D_QM_TBL[frame_hdr.quant.qm_u as usize][1][i];
            f.qm[i][2] = DAV1D_QM_TBL[frame_hdr.quant.qm_v as usize][1][i];
        }
    } else {
        f.qm = Default::default();
    }
    Ok(())
}

/// The size of a tile, which its data starts with less one. There is none past
/// the address space, as four bytes can say where `usize` has 32 bits.
fn tile_size(bytes: &[u8]) -> Option<usize> {
    let less_one = bytes
        .iter()
        .rev()
        .fold(0, |size, &byte| size << 8 | usize::from(byte));
    less_one.checked_add(1)
}

/// The data of each tile of a frame.
fn split_tiles<'a>(
    tiling: &Rav1dFrameHeaderTiling,
    groups: &[Rav1dTileGroup<'a>],
) -> Rav1dResult<Vec<Data<'a>>> {
    let n_bytes = tiling.n_bytes.try_into().unwrap();
    let n_tiles = tiling.cols as usize * tiling.rows as usize;
    let mut tiles = Vec::new();
    tiles.try_reserve_exact(n_tiles)?;

    // parse individual tiles per tile group
    for group in groups {
        let start: usize = group.hdr.start.try_into().unwrap();
        let end = group.hdr.end.try_into().unwrap();

        let mut data = group.data.clone();
        for j in start..=end {
            let tile_sz = if j == end {
                data.len()
            } else {
                if n_bytes > data.len() {
                    return Err(Rav1dError::InvalidArgument);
                }
                let (cur_data, rest_data) = data.split_at(n_bytes);
                let tile_sz = tile_size(&cur_data).ok_or(Rav1dError::InvalidArgument)?;
                data = rest_data;
                if tile_sz > data.len() {
                    return Err(Rav1dError::InvalidArgument);
                }
                tile_sz
            };

            let (cur_data, rest_data) = data.split_at(tile_sz);
            tiles.push(cur_data);
            data = rest_data;
        }
    }

    if tiles.len() != n_tiles {
        return Err(Rav1dError::InvalidArgument);
    }
    Ok(tiles)
}

/// Makes [`Rav1dFrameData::ts`] the state before the first block of `tiles`,
/// which are in order and start with the first tile of row `tile_row`.
fn start_tiles<'a>(
    c: &Rav1dContext,
    f: &mut Rav1dFrameData<'a>,
    in_cdf: &CdfContext,
    tiles: &[Data<'a>],
    tile_row: usize,
) {
    let frame_hdr = &**f.frame_hdr.as_ref().unwrap();
    let cols = frame_hdr.tiling.cols as usize;
    for (i, (ts, data)) in f.ts.iter_mut().zip(tiles).enumerate() {
        setup_tile(
            c,
            ts,
            f.seq_hdr.as_ref().unwrap(),
            frame_hdr,
            f.sb_shift,
            &f.cur,
            f.bw,
            f.bh,
            f.sr_sb128w,
            f.sb128w,
            &mut f.lf,
            in_cdf,
            data.clone(),
            tile_row + i / cols,
            i % cols,
        );
    }
}

/// What several threads that decode a frame have done and what is left.
///
/// Each superblock row goes through the same steps:
///
/// 1. All tiles that cross it decode it, each after the superblock row above.
///    Intra prediction takes the unfiltered pixels above from `f.ipred_edge`,
///    and a frame that uses intra block copy has no filters, so this
///    does not wait for them.
/// 2. One thread filters the vertical edges once the superblock row above is decoded too:
///    see [`ScheduleState::decoded_by_a_tile`]. That is the thread that decodes the last
///    of these, unless there is one that has nothing to do.
/// 3. One thread filters the horizontal edges, after those of the superblock row above.
/// 4. One thread runs the other filters. Several do it at the same time, each for a
///    superblock row of its own: see [`Rav1dFrameContextLf::filter_sbrows`].
/// 5. The calling thread gives the rows away, in order.
///
/// With [`Rav1dFrameData::ring`], a superblock row is decoded where an earlier one was,
/// so tiles wait until that one is given away, and also the one below it,
/// with which the last 8 rows go. This always ends: the superblock row after
/// those given away fits, and so does the one after it.
///
/// A tile belongs to no thread. Whichever is free decodes the next superblock row
/// of the tile that is furthest behind, so none is held up by a thread that has
/// gone on to filter, or that would have to wait for the ring with a tile of its own.
struct Schedule {
    state: Mutex<ScheduleState>,
    changed: Condvar,
}

struct ScheduleState {
    /// All tiles, in order, and how many at the start are decoded.
    tiles: Vec<TileRows>,
    tiles_done: usize,
    /// How many tiles are not decoded to their end.
    tiles_left: usize,
    /// How many tiles have decoded each superblock row.
    decoded: Vec<u16>,
    /// Whether the vertical edges of each superblock row are filtered.
    cols_done: Vec<bool>,
    /// A thread is at step 3.
    deblocking: bool,
    /// The superblock rows that no thread has taken for step 2 yet though they are ready.
    cols_ready: VecDeque<c_int>,
    /// How many superblock rows are through step 3.
    deblocked: c_int,
    /// The first superblock row that no thread has taken for step 4.
    next_filter: c_int,
    /// Which superblock rows are through step 4, and how many are with all above them.
    filter_done: Vec<bool>,
    filtered: c_int,
    /// How many superblock rows are through step 5.
    given: c_int,
    /// How many threads have nothing to do at the moment.
    idle: usize,
    /// A tile is broken, no more rows are wanted, or a thread has panicked.
    stopped: bool,
}

impl ScheduleState {
    /// Notes that one more of the `cols` tiles across superblock row `sby` has decoded it.
    /// Gives the rows whose vertical edges can be filtered now and could not before.
    ///
    /// The rule for these: all tiles have decoded the row *and the row above it*.
    /// The row alone is not enough. Where a row of tiles starts, the filter reads
    /// from `f.a` the transform sizes that the tiles above have left there,
    /// and tiles above and below are decoded at the same time, in any order.
    ///
    /// So a row can be whole and still wait. The thread that makes the row above it whole
    /// then has both to filter. Either way it is the last tile to touch the two rows
    /// that gets the lower one, under the lock, so each row is given exactly once.
    fn decoded_by_a_tile(&mut self, sby: c_int, cols: u16) -> Range<c_int> {
        let sby = sby as usize;
        self.decoded[sby] += 1;
        let whole = |sby: usize| self.decoded.get(sby) == Some(&cols);
        if !whole(sby) {
            return 0..0;
        }
        let start = sby + usize::from(sby != 0 && !whole(sby - 1));
        let end = sby + 1 + usize::from(whole(sby + 1));
        start as c_int..end as c_int
    }

    /// The tile to go on with, if there is one that no thread is at and whose
    /// next superblock row has room in the `ring`.
    ///
    /// It is one that is furthest behind, as the filters and the ring wait for that,
    /// and of these the one that has the most left.
    fn next_tile(&self, ring: Option<c_int>) -> Option<usize> {
        let has_room = |sby| ring.is_none_or(|ring| sby + 2 <= self.given + ring);
        (self.tiles.iter().enumerate().skip(self.tiles_done))
            // The tiles after these start no higher.
            .take_while(|(_, tile)| has_room(tile.top))
            .filter(|(_, tile)| !tile.taken && !tile.rows.is_empty() && has_room(tile.rows.start))
            .min_by_key(|(_, tile)| (tile.rows.start, Reverse(tile.bytes * tile.rows.len())))
            .map(|(n, _)| n)
    }
}

/// The superblock rows of a tile.
pub(crate) struct TileRows {
    /// The first of them, and those that are still to be decoded.
    top: c_int,
    rows: Range<c_int>,
    /// A thread decodes the first of `rows`.
    taken: bool,
    /// How many bytes the tile has for each of its superblock rows.
    bytes: usize,
}

impl TileRows {
    fn new(f: &Rav1dFrameData, tile: usize, data: &[u8]) -> Self {
        let tile_row = f.ts[tile].tiling.row as usize;
        let row_start_sb = &f.frame_hdr().tiling.row_start_sb;
        let top = row_start_sb[tile_row] as c_int;
        let end = cmp::min(row_start_sb[tile_row + 1] as c_int, f.sbh);
        Self {
            top,
            rows: top..end,
            taken: false,
            bytes: data.len() / cmp::max(end - top, 1) as usize,
        }
    }
}

/// Lets the other threads end when one panics.
struct StopOnPanic<'a>(&'a Schedule);

impl Drop for StopOnPanic<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.stop();
        }
    }
}

impl Schedule {
    fn new(sbh: usize, tiles: Vec<TileRows>) -> Rav1dResult<Self> {
        let (mut decoded, mut cols_done, mut filter_done) = (Vec::new(), Vec::new(), Vec::new());
        try_resize_with(&mut decoded, sbh, || 0)?;
        try_resize_with(&mut cols_done, sbh, || false)?;
        try_resize_with(&mut filter_done, sbh, || false)?;
        let mut cols_ready = VecDeque::new();
        cols_ready
            .try_reserve_exact(sbh)
            .map_err(|_| Rav1dError::OutOfMemory)?;
        Ok(Self {
            state: Mutex::new(ScheduleState {
                tiles_left: tiles.len(),
                tiles,
                tiles_done: 0,
                decoded,
                cols_done,
                deblocking: false,
                cols_ready,
                deblocked: 0,
                next_filter: 0,
                filter_done,
                filtered: 0,
                given: 0,
                idle: 0,
                stopped: false,
            }),
            changed: Condvar::new(),
        })
    }

    fn lock(&self) -> MutexGuard<'_, ScheduleState> {
        // No step runs with the lock held, so the state is never half changed.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn stop(&self) {
        self.lock().stopped = true;
        self.changed.notify_all();
    }

    /// Takes steps until the frame is done. Only the thread that has the `sink`
    /// takes step 5. The others end sooner, when there is nothing left for them.
    fn run(
        &self,
        c: &Rav1dContext,
        t: &mut Rav1dTaskContext,
        f: &Rav1dFrameData,
        mut sink: Option<Option<&mut RowSink<'_>>>,
    ) -> Rav1dResult {
        let _stop = StopOnPanic(self);
        let bd_fn = f.bd_fn();
        let cols = f.frame_hdr().tiling.cols.into();
        let mut state = self.lock();
        loop {
            if state.stopped {
                return Err(Rav1dError::InvalidArgument);
            }

            if let Some(sink) = &mut sink {
                if state.given == f.sbh {
                    return Ok(());
                }
                if state.given < state.filtered {
                    let sby = state.given;
                    if state.idle != 0 && state.next_tile(f.ring).is_some() {
                        // This thread has just left it, to take a while with the rows.
                        self.changed.notify_one();
                    }
                    drop(state);
                    if let Err(error) = give_rows(f, sby, sink) {
                        self.stop();
                        return Err(error);
                    }
                    f.clear_next_masks(sby);
                    state = self.lock();
                    state.given += 1;
                    self.changed.notify_all();
                    continue;
                }
            } else if state.filtered == f.sbh {
                return Ok(());
            }

            // A thread that can go on with a tile leaves the filters to one that has nothing to do.
            // With fewer tiles than threads it goes on with it even if there is none,
            // as what takes longest is to come to the end of the tiles.
            let next_tile = state.next_tile(f.ring);
            let few_tiles = state.tiles_left < f.n_threads as usize;
            let may_filter = next_tile.is_none() || state.idle == 0 && !few_tiles;
            if may_filter
                && state.next_filter < state.deblocked
                && (f.lf.filter_sbrows > 1 || state.next_filter == state.filtered)
            {
                let sby = state.next_filter;
                state.next_filter += 1;
                drop(state);
                (bd_fn.filter_sbrow)(f, sby);
                state = self.lock();
                state.filter_done[sby as usize] = true;
                while state.filter_done.get(state.filtered as usize) == Some(&true) {
                    state.filtered += 1;
                }
                self.changed.notify_all();
                continue;
            }
            if may_filter
                && !state.deblocking
                // It keeps rows for step 4 where those of an earlier superblock row were.
                && (f.lf.filter_sbrows == 1
                    || state.deblocked + 2 <= state.filtered + f.lf.filter_sbrows)
                && state.cols_done.get(state.deblocked as usize) == Some(&true)
            {
                let sby = state.deblocked;
                state.deblocking = true;
                drop(state);
                if f.ring.is_some_and(|ring| sby != 0 && sby & ring - 1 == 0) {
                    f.cur.move_rows_to_top(4 * (f.row_mask + 1) as usize, 8);
                }
                (bd_fn.deblock_rows)(f, sby);
                state = self.lock();
                state.deblocking = false;
                state.deblocked += 1;
                self.changed.notify_all();
                continue;
            }
            if may_filter {
                if let Some(sby) = state.cols_ready.pop_front() {
                    drop(state);
                    (bd_fn.deblock_cols)(f, sby);
                    state = self.lock();
                    state.cols_done[sby as usize] = true;
                    self.changed.notify_all();
                    continue;
                }
            }

            if let Some(n) = next_tile {
                let sby = state.tiles[n].rows.start;
                state.tiles[n].taken = true;
                drop(state);
                t.ts = n;
                t.b.y = sby << f.sb_shift;
                if rav1d_decode_tile_sbrow(c, t, f).is_err() {
                    self.stop();
                    return Err(Rav1dError::InvalidArgument);
                }
                state = self.lock();
                state.tiles[n].rows.start += 1;
                state.tiles[n].taken = false;
                state.tiles_left -= usize::from(state.tiles[n].rows.is_empty());
                while (state.tiles.get(state.tiles_done)).is_some_and(|tile| tile.rows.is_empty()) {
                    state.tiles_done += 1;
                }
                let ready = state.decoded_by_a_tile(sby, cols);
                if !ready.is_empty() {
                    state.cols_ready.extend(ready);
                    self.changed.notify_all();
                }
                continue;
            }

            state.idle += 1;
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
            state.idle -= 1;
        }
    }
}

/// Decodes a frame on [`Rav1dFrameData::n_threads`] threads, one of which is the calling one.
fn decode_frame_on_threads(
    c: &Rav1dContext,
    t: &mut Rav1dTaskContext,
    f: &Rav1dFrameData,
    tiles: &[Data<'_>],
    sink: Option<&mut RowSink<'_>>,
) -> Rav1dResult {
    let mut rows = Vec::new();
    rows.try_reserve_exact(tiles.len())?;
    rows.extend(
        tiles
            .iter()
            .enumerate()
            .map(|(n, data)| TileRows::new(f, n, data)),
    );
    let schedule = &Schedule::new(f.sbh as usize, rows)?;
    thread::scope(|scope| {
        for n in 1..f.n_threads {
            // Without the memory or the thread to help, the others do all of it.
            let Ok(mut t) = Rav1dTaskContext::new() else {
                break;
            };
            let worker = thread::Builder::new()
                .name(format!("rav1d-worker-{n}"))
                .spawn_scoped(scope, move || {
                    // What went wrong is up to the calling thread.
                    let _ = schedule.run(c, &mut t, f, None);
                });
            if worker.is_err() {
                break;
            }
        }
        schedule.run(c, t, f, Some(sink))
    })
}

/// Gives the rows that are finished with superblock row `sby` to `sink`,
/// if there is one that takes them in parts.
fn give_rows(f: &Rav1dFrameData, sby: c_int, sink: &mut Option<&mut RowSink<'_>>) -> Rav1dResult {
    let Some(sink) = sink.as_deref_mut().filter(|_| f.gives_rows) else {
        return Ok(());
    };
    // The next superblock row still changes the last 8 rows.
    let start = cmp::max(4 * sby * f.sb_step - 8, 0);
    let end = if sby + 1 < f.sbh {
        4 * (sby + 1) * f.sb_step - 8
    } else {
        f.cur.p.h
    };
    let top = 4 * sby * f.sb_step - f.plane_row(sby * f.sb_step, 0) as c_int;
    if !sink(&Rows::new(&f.sr_cur, start..end, top)) {
        return Err(Rav1dError::Stopped);
    }
    Ok(())
}

/// The samples of a superblock row and of the 8 rows above it: those before
/// super-resolution, if there is any, and the others.
/// Frames that are decoded in turns use the same ones, each for a step.
#[derive(Default)]
pub(crate) struct HeldRows {
    cur: Option<Arc<Rav1dPictureData>>,
    sr_cur: Option<Arc<Rav1dPictureData>>,
}

/// A frame that one thread decodes, one superblock row after the other.
pub(crate) struct FrameSteps<'a> {
    f: Rav1dFrameData<'a>,
    tiles: Vec<Data<'a>>,
    /// The next superblock row, and the first of its tile row.
    sby: c_int,
    tile_row: usize,
    /// The last 8 rows of the superblock row before, while another frame has the
    /// [`HeldRows`]. The filters still change them.
    last_rows: Option<Rav1dPicture>,
}

impl<'a> FrameSteps<'a> {
    pub fn new(mut f: Rav1dFrameData<'a>) -> Rav1dResult<Self> {
        rav1d_decode_frame_init(&mut f)?;
        Ok(Self {
            tiles: split_tiles(&f.frame_hdr().tiling, &f.tiles)?,
            f,
            sby: 0,
            tile_row: 0,
            last_rows: None,
        })
    }

    pub fn frame(&self) -> &Rav1dFrameData<'a> {
        &self.f
    }

    pub fn into_frame(self) -> Rav1dFrameData<'a> {
        self.f
    }

    /// Does a [`Self::step`] with the samples in `held` if the frame is windowed. It must have
    /// been made for that, see [`Rav1dState::stop_at_frame`].
    pub fn step_with(
        &mut self,
        c: &Rav1dContext,
        t: &mut Rav1dTaskContext,
        held: &mut HeldRows,
        sink: &mut RowSink<'_>,
    ) -> Rav1dResult<bool> {
        if !self.f.windowed {
            return self.step(c, t, &mut Some(sink));
        }
        let f = &mut self.f;
        let end = 4 * f.sb_step as usize;
        f.sr_cur.take_samples(&mut held.sr_cur, 8 + end)?;
        let is_resized = f.cur.p.w != f.sr_cur.p.w;
        if is_resized {
            f.cur.take_samples(&mut held.cur, 8 + end)?;
        } else {
            f.cur.data = f.sr_cur.data.clone();
        }
        if let Some(last_rows) = &self.last_rows {
            f.cur.copy_rows(end, last_rows, 0, 8);
        }

        let more = self.step(c, t, &mut Some(sink));

        let f = &mut self.f;
        if let Ok(true) = more {
            let last_rows = match &mut self.last_rows {
                Some(rows) => rows,
                None => (self.last_rows).insert(f.cur.new_like_with_rows(8)?),
            };
            last_rows.copy_rows(0, &f.cur, end, 8);
        }
        held.sr_cur = f.sr_cur.data.take();
        if is_resized {
            held.cur = f.cur.data.take();
        } else {
            f.cur.data = None;
        }
        more
    }

    /// Decodes and filters the next superblock row and gives away the rows that are finished
    /// then. Returns whether there are more. This is not called again after an error or
    /// when there are none.
    pub fn step(
        &mut self,
        c: &Rav1dContext,
        t: &mut Rav1dTaskContext,
        sink: &mut Option<&mut RowSink<'_>>,
    ) -> Rav1dResult<bool> {
        let (f, sby) = (&mut self.f, self.sby);
        let tiling = &f.frame_hdr().tiling;
        let cols = tiling.cols as usize;
        if sby == tiling.row_start_sb[self.tile_row] as c_int {
            let in_cdf = &CdfContext::new(f.frame_hdr().quant.yac);
            let tiles = &self.tiles[self.tile_row * cols..][..cols];
            start_tiles(c, f, in_cdf, tiles, self.tile_row);
        }
        let bd_fn = f.bd_fn();
        f.begin_sbrow(sby);
        t.b.y = sby << f.sb_shift;
        for col in 0..cols {
            t.ts = col;
            rav1d_decode_tile_sbrow(c, t, f).map_err(|()| Rav1dError::InvalidArgument)?;
        }
        // loopfilter + cdef + restoration
        (bd_fn.deblock_cols)(f, sby);
        (bd_fn.deblock_rows)(f, sby);
        (bd_fn.filter_sbrow)(f, sby);
        give_rows(f, sby, sink)?;

        self.sby += 1;
        let tiling = &f.frame_hdr().tiling;
        if self.sby == tiling.row_start_sb[self.tile_row + 1] as c_int {
            self.tile_row += 1;
        }
        Ok(self.sby < f.sbh && self.tile_row < tiling.rows as usize)
    }
}

fn rav1d_decode_frame<'a>(
    c: &Rav1dContext,
    mut f: Rav1dFrameData<'a>,
    mut sink: Option<&mut RowSink<'_>>,
) -> Rav1dResult<Rav1dFrameData<'a>> {
    let t = &mut *Rav1dTaskContext::new()?;
    if f.n_threads == 1 {
        let mut steps = FrameSteps::new(f)?;
        while steps.step(c, t, &mut sink)? {}
        return Ok(steps.into_frame());
    }
    rav1d_decode_frame_init(&mut f)?;
    let tiles = split_tiles(&f.frame_hdr().tiling, &f.tiles)?;
    let in_cdf = &CdfContext::new(f.frame_hdr().quant.yac);
    start_tiles(c, &mut f, in_cdf, &tiles, 0);
    decode_frame_on_threads(c, t, &f, &tiles, sink)?;
    Ok(f)
}

fn get_upscale_x0(in_w: c_int, out_w: c_int, step: c_int) -> c_int {
    let err = out_w * step - (in_w << 14);
    let x0 = (-(out_w - in_w << 13) + (out_w >> 1)) / out_w + 128 - err / 2;
    x0 & 0x3fff
}

/// Whether the rows of a frame can be given away as they are finished.
pub(crate) fn can_give_rows(frame_hdr: &Rav1dFrameHeader) -> bool {
    // Blocks are copied from anywhere above, so the planes hold the whole frame.
    !frame_hdr.allow_intrabc
}

/// Decodes the frame whose header and tiles are in `state` to [`Rav1dState::out`].
///
/// With a `sink` its rows go there instead when they can be given away one
/// superblock row at a time, which [`Rav1dState::rows_given`] then says.
/// With [`Rav1dState::stop_at_frame`] the frame is not decoded, but is left there.
/// What this and [`rav1d_decode_frame_init`] allocate is counted in `memory.rs` too.
pub fn rav1d_submit_frame(
    c: &Rav1dContext,
    state: &mut Rav1dState,
    sink: Option<&mut RowSink<'_>>,
) -> Rav1dResult {
    let mut f = Rav1dFrameData {
        tiles: mem::take(&mut state.tiles),
        ..Default::default()
    };
    let seq_hdr = state.seq_hdr.clone().ok_or(Rav1dError::InvalidArgument)?;
    let frame_hdr = state.frame_hdr.take().ok_or(Rav1dError::InvalidArgument)?;
    if state.stop_at_headers {
        state.headers = Some((seq_hdr, frame_hdr));
        return Ok(());
    }
    f.seq_hdr = Some(seq_hdr.clone());
    f.frame_hdr = Some(frame_hdr.clone());

    let bpc = 8 + 2 * seq_hdr.hbd;
    f.dsp = Rav1dBitDepthDSPContext::get(bpc).ok_or(Rav1dError::UnsupportedBitstream)?;

    fn scale_fac(ref_sz: i32, this_sz: i32) -> i32 {
        ((ref_sz << 14) + (this_sz >> 1)) / this_sz
    }

    f.bh = (frame_hdr.size.height + 7 >> 3) << 1;
    f.sb_shift = 4 + seq_hdr.sb128 as c_int;
    f.sb_step = 16 << seq_hdr.sb128;
    f.sbh = f.bh + f.sb_step - 1 >> f.sb_shift;
    let n_tiles = frame_hdr.tiling.cols as usize * frame_hdr.tiling.rows as usize;
    f.n_threads = n_frame_threads(c.n_threads, n_tiles, f.sbh);

    // allocate frame
    f.gives_rows = (sink.is_some() || state.stop_at_frame) && can_give_rows(&frame_hdr);
    f.windowed = f.gives_rows && f.n_threads == 1;
    f.ring = (f.gives_rows && f.n_threads > 1)
        .then(|| ring_len(&frame_hdr.tiling))
        .filter(|&ring| ring < f.sbh);
    f.row_mask = f.ring.map_or(-1, |ring| ring * f.sb_step - 1);
    let held_rows = if f.windowed && state.stop_at_frame {
        // Each step brings them.
        Some(0)
    } else if f.windowed {
        Some(8 + 4 * f.sb_step as usize)
    } else if let Some(ring) = f.ring {
        f.top = -8;
        Some(8 + 4 * (ring * f.sb_step) as usize)
    } else {
        None
    };
    f.sr_cur = Rav1dPicture::new(
        frame_hdr.size.width[1],
        frame_hdr.size.height,
        held_rows,
        bpc,
        seq_hdr.clone(),
        Some(frame_hdr.clone()),
        state.content_light.clone(),
        state.mastering_display.clone(),
    )?;
    f.cur = if frame_hdr.size.width[0] != frame_hdr.size.width[1] {
        f.sr_cur.with_samples(frame_hdr.size.width[0], held_rows)?
    } else {
        f.sr_cur.clone()
    };
    if frame_hdr.size.width[0] != frame_hdr.size.width[1] {
        f.resize_step[0] = scale_fac(f.cur.p.w, f.sr_cur.p.w);
        let ss_hor = (f.cur.p.layout != Rav1dPixelLayout::I444) as c_int;
        let in_cw = f.cur.p.w + ss_hor >> ss_hor;
        let out_cw = f.sr_cur.p.w + ss_hor >> ss_hor;
        f.resize_step[1] = scale_fac(in_cw, out_cw);
        f.resize_start[0] = get_upscale_x0(f.cur.p.w, f.sr_cur.p.w, f.resize_step[0]);
        f.resize_start[1] = get_upscale_x0(in_cw, out_cw, f.resize_step[1]);
    }

    f.w4 = frame_hdr.size.width[0] + 3 >> 2;
    f.h4 = frame_hdr.size.height + 3 >> 2;
    f.bw = (frame_hdr.size.width[0] + 7 >> 3) << 1;
    f.sb128w = f.bw + 31 >> 5;
    f.sb128h = f.bh + 31 >> 5;
    f.b4_stride = (f.bw + 31 & !31) as isize;
    f.bitdepth_max = (1 << f.cur.p.bpc) - 1;

    // segmap
    if frame_hdr.segmentation.enabled {
        let segmap_size = f.b4_stride as usize * 32 * f.sb128h as usize;
        f.cur_segmap.try_resize(segmap_size, Default::default())?;
    }

    if state.stop_at_frame {
        state.frame = Some(FrameSteps::new(f)?);
        return Ok(());
    }
    let f = rav1d_decode_frame(c, f, sink)?;

    state.rows_given = f.gives_rows;
    state.out = Some(f.sr_cur);
    Ok(())
}

/// Two rows of two tiles, three and two superblock rows high.
#[test]
fn the_tile_furthest_behind_is_next() {
    let tile = |rows: Range<c_int>, bytes| TileRows {
        top: rows.start,
        rows,
        taken: false,
        bytes,
    };
    let tiles = vec![tile(0..3, 5), tile(0..3, 9), tile(3..5, 7), tile(3..5, 7)];
    let schedule = Schedule::new(5, tiles).unwrap();
    let mut state = schedule.state.into_inner().unwrap();
    let decode = |state: &mut ScheduleState, n: usize| state.tiles[n].rows.start += 1;

    // The one with more left, then the other one.
    assert_eq!(state.next_tile(Some(4)), Some(1));
    state.tiles[1].taken = true;
    assert_eq!(state.next_tile(Some(4)), Some(0));
    decode(&mut state, 0);
    // The upper tiles go on while there is room, and the lower ones start then.
    assert_eq!(state.next_tile(Some(4)), Some(0));
    state.tiles[1].taken = false;
    assert_eq!(state.next_tile(Some(4)), Some(1));
    for n in [0, 0, 1, 1, 1] {
        decode(&mut state, n);
    }
    state.tiles_done = 2;
    assert_eq!(state.next_tile(Some(4)), None);
    assert_eq!(state.next_tile(None), Some(2));
    state.given = 1;
    assert_eq!(state.next_tile(Some(4)), Some(2));
    decode(&mut state, 2);
    assert_eq!(state.next_tile(Some(4)), Some(3));
    decode(&mut state, 3);
    assert_eq!(state.next_tile(Some(4)), None);
    state.given = 2;
    decode(&mut state, 2);
    assert_eq!(state.next_tile(Some(4)), Some(3));
    decode(&mut state, 3);
    assert_eq!(state.next_tile(None), None);
}

/// Two rows of two tiles, the upper ones two superblock rows high and the lower ones one,
/// decode their rows in every order there is.
#[test]
fn vertical_edges_wait_for_the_row_above() {
    fn go_on(decoded: Vec<u16>, given: Vec<c_int>, tiles: [Range<c_int>; 4], orders: &mut u32) {
        if tiles.iter().all(Range::is_empty) {
            assert_eq!(given.len(), 3);
            *orders += 1;
        }
        for n in 0..4 {
            let mut tiles = tiles.clone();
            let Some(sby) = tiles[n].next() else { continue };
            let mut state = Schedule::new(3, Vec::new())
                .unwrap()
                .state
                .into_inner()
                .unwrap();
            state.decoded = decoded.clone();
            let mut given = given.clone();
            given.extend(state.decoded_by_a_tile(sby, 2));

            let whole = |sby: c_int| state.decoded[sby as usize] == 2;
            let expected = (0..3).filter(|&sby| whole(sby) && (sby == 0 || whole(sby - 1)));
            let mut sorted = given.clone();
            sorted.sort();
            assert!(sorted.into_iter().eq(expected), "{:?}", state.decoded);
            go_on(state.decoded, given, tiles, orders);
        }
    }
    let mut orders = 0;
    go_on(
        vec![0; 3],
        Vec::new(),
        [0..2, 0..2, 2..3, 2..3],
        &mut orders,
    );
    assert_eq!(orders, 180);
}

#[test]
fn a_tile_size_past_the_address_space_is_none() {
    assert_eq!(tile_size(&[0x34]), Some(0x35));
    assert_eq!(tile_size(&[0x34, 0x12]), Some(0x1235));
    assert_eq!(tile_size(&[0xff, 0xff, 0xff]), Some(0x100_0000));
    assert_eq!(tile_size(&[0xff; 4]), 0xffff_ffff_usize.checked_add(1));
}

/// The largest size, for a tile that is not there.
#[test]
fn a_tile_larger_than_the_data_is_refused() {
    let tiling = Rav1dFrameHeaderTiling {
        n_bytes: 4,
        cols: 2,
        rows: 1,
        ..Default::default()
    };
    let group = Rav1dTileGroup {
        hdr: crate::av1::dec::internal::Rav1dTileGroupHeader { start: 0, end: 1 },
        data: (&[0xff, 0xff, 0xff, 0xff, 1, 2, 3][..]).into(),
    };
    let result = split_tiles(&tiling, &[group]);
    assert_eq!(result.err(), Some(Rav1dError::InvalidArgument));
}
