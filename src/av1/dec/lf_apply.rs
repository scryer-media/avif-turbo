#![deny(unsafe_op_in_unsafe_fn)]

use std::cmp;
use std::ffi::{c_int, c_uint};

use crate::av1::dec::align::{AlignedVec2, AlignedVec64};
use crate::av1::dec::bitdepth::BitDepth;
use crate::av1::dec::disjoint_mut::DisjointMut;
use crate::av1::dec::headers::{Rav1dFrameHeader, Rav1dPixelLayout};
use crate::av1::dec::internal::{Rav1dBitDepthDSPContext, Rav1dFrameData};
use crate::av1::dec::loopfilter::{HV, YUV};
use crate::av1::dec::picture::Rav1dPictureDataComponentOffset;
use crate::av1::dec::relaxed_atomic::RelaxedAtomic;
use crate::av1::dec::strided::{Strided as _, WithStride};
use crate::av1::dec::with_offset::WithOffset;

/// Keeps the rows of one plane that loop restoration of a superblock row needs as they are
/// before CDEF: see [`Rav1dFrameData::lr_lines`].
///
/// `dst` is where these rows go, and `above` where those of the superblock row above are.
/// `src` is the row of the plane at which the first stripe starts.
fn backup_lpf<BD: BitDepth>(
    mut dst: WithOffset<WithStride<&DisjointMut<AlignedVec64<u8>>>>,
    above: usize,
    mut src: Rav1dPictureDataComponentOffset,
    ss_ver: c_int,
    sb128: u8,
    mut row: c_int,
    row_h: c_int,
    src_w: c_int,
    h: c_int,
    ss_hor: c_int,
    frame_hdr: &Rav1dFrameHeader,
    dsp: &Rav1dBitDepthDSPContext,
    resize_step: [c_int; 2],
    resize_start: [c_int; 2],
    bd: BD,
) {
    let src_w = src_w as usize;
    let resized = frame_hdr.size.width[0] != frame_hdr.size.width[1];
    let dst_w = if resized {
        (frame_hdr.size.width[1] + ss_hor) as usize >> ss_hor
    } else {
        src_w
    };
    let stride = dst.pixel_stride::<BD>();
    let buf = dst.data.buf;
    let copy = |to: usize, from: usize| {
        BD::pixel_copy(
            &mut buf.mut_slice_as((to.., ..dst_w)),
            &buf.slice_as((from.., ..dst_w)),
            dst_w,
        );
    };

    // The first stripe of the frame is shorter by 8 luma pixel rows.
    let mut stripe_h = 64 - 8 * (row == 0) as c_int >> ss_ver;
    src += (stripe_h - 2) as isize * src.pixel_stride::<BD>();
    if row != 0 {
        // The last line in the superblock row above is the first one here.
        let last = above + (4 << sb128) * stride as usize;
        for i in 0..4 {
            copy(dst.offset + i * stride as usize, last + i * stride as usize);
        }
    }
    dst += 4 * stride;
    while row + stripe_h <= row_h {
        // The last row of the picture is there twice if only one is below the line.
        let n_lines = 4 - (row + stripe_h + 1 == h) as usize;
        if resized {
            dsp.mc.resize.call::<BD>(
                WithOffset::buf(dst),
                src,
                dst_w,
                n_lines,
                src_w,
                resize_step[ss_hor as usize],
                resize_start[ss_hor as usize],
                bd,
            );
        } else {
            for i in 0..n_lines as isize {
                BD::pixel_copy(
                    &mut dst
                        .data
                        .buf
                        .mut_slice_as(((dst + i * stride).offset.., ..src_w)),
                    &(src + i * src.pixel_stride::<BD>()).slice::<BD>(src_w),
                    src_w,
                );
            }
        }
        if n_lines == 3 {
            let last = dst + 3 * stride;
            copy(last.offset, (last - stride).offset);
        }
        dst += 4 * stride;
        row += stripe_h; // unmodified stripe_h for the 1st stripe
        stripe_h = 64 >> ss_ver;
        src += stripe_h as isize * src.pixel_stride::<BD>();
    }
}

/// Keeps the rows of superblock row `sby` that loop restoration needs as they are before
/// CDEF. This is done in order, as soon as they are deblocked. `src` is where it starts.
pub(crate) fn rav1d_copy_lpf<BD: BitDepth>(
    f: &Rav1dFrameData,
    src: [Rav1dPictureDataComponentOffset; 3],
    sby: c_int,
) {
    let bd = BD::from_c(f.bitdepth_max);

    let frame_hdr = &**f.frame_hdr.as_ref().unwrap();
    let offset_y = 8 * (sby != 0) as c_int;
    let seq_hdr = &**f.seq_hdr.as_ref().unwrap();

    // TODO Also check block level restore type to reduce copying.
    for pl in 0..3 {
        if f.lf.restore_planes.bits() >> pl & 1 == 0 {
            continue;
        }
        let ss_ver = (pl != 0 && f.sr_cur.p.layout == Rav1dPixelLayout::I420) as c_int;
        let ss_hor = (pl != 0 && f.sr_cur.p.layout != Rav1dPixelLayout::I444) as c_int;
        let h = f.cur.p.h + ss_ver >> ss_ver;
        let w = f.bw << 2 - ss_hor;
        let sb_log2 = 6 - ss_ver + seq_hdr.sb128 as c_int;
        let row_h = cmp::min((sby + 1) << sb_log2, h - 1);
        let offset = offset_y >> ss_ver;
        let stripe = (sby << sb_log2) - offset;
        backup_lpf::<BD>(
            WithOffset {
                data: WithStride {
                    buf: &f.lf.lr_line_buf,
                    stride: f.sr_cur.stride[(pl != 0) as usize],
                },
                offset: f.lr_lines::<BD>(sby, pl),
            },
            f.lr_lines::<BD>(sby - 1, pl),
            src[pl] - (offset as isize * src[pl].pixel_stride::<BD>()),
            ss_ver,
            seq_hdr.sb128,
            stripe,
            row_h,
            w,
            h,
            ss_hor,
            frame_hdr,
            f.dsp,
            f.resize_step,
            f.resize_start,
            bd,
        );
    }
}

#[inline]
fn filter_plane_cols_y<BD: BitDepth>(
    f: &Rav1dFrameData,
    have_left: bool,
    lvl: WithOffset<&DisjointMut<AlignedVec2<u8>>>,
    mask: &[[[RelaxedAtomic<u16>; 2]; 3]; 32],
    y_dst: Rav1dPictureDataComponentOffset,
    w: usize,
    starty4: usize,
    endy4: usize,
) {
    // filter edges between columns (e.g. block1 | block2)
    let lf_sb = &f.dsp.lf.loop_filter_sb;
    let len = endy4 - starty4;
    let y_dst = |x| y_dst + x * 4;
    y_dst(w).as_ptr::<BD>(); // Bounds check
    let mask = &mask[..w];
    for x in 0..w {
        if !have_left && x == 0 {
            continue;
        }
        let mask = &mask[x];
        let hmask = if starty4 == 0 {
            if endy4 > 16 {
                mask.each_ref()
                    .map(|[a, b]| a.get() as u32 | ((b.get() as u32) << 16))
            } else {
                mask.each_ref().map(|[a, _]| a.get() as u32)
            }
        } else {
            mask.each_ref().map(|[_, b]| b.get() as u32)
        };
        if hmask == [0; 3] {
            continue;
        }
        let lvl = |y| lvl + (4 * x + y);
        lf_sb
            .y
            .h
            .call::<BD, { HV::H as usize }, { YUV::Y as usize }>(f, y_dst(x), &hmask, lvl(0), len);
    }
}

#[inline]
fn filter_plane_rows_y<BD: BitDepth>(
    f: &Rav1dFrameData,
    have_top: bool,
    lvl: WithOffset<&DisjointMut<AlignedVec2<u8>>>,
    b4_stride: usize,
    mask: &[[[RelaxedAtomic<u16>; 2]; 3]; 32],
    y_dst: Rav1dPictureDataComponentOffset,
    w: usize,
    starty4: usize,
    endy4: usize,
) {
    //                                 block1
    // filter edges between rows (e.g. ------)
    //                                 block2
    let lf_sb = &f.dsp.lf.loop_filter_sb;
    let len = endy4 - starty4;
    let y_dst = |i| y_dst + (i as isize * 4 * y_dst.pixel_stride::<BD>());
    y_dst(len - 1).as_ptr::<BD>(); // Bounds check
    for i in 0..len {
        let y = i + starty4;
        if !have_top && y == 0 {
            continue;
        }
        let vmask = mask[y % mask.len()] // To elide the bounds check.
            .each_ref()
            .map(|[a, b]| a.get() as u32 | ((b.get() as u32) << 16));
        if vmask == [0; 3] {
            continue;
        }
        let lvl = |y| lvl + (4 * i * b4_stride + y);
        lf_sb
            .y
            .v
            .call::<BD, { HV::V as usize }, { YUV::Y as usize }>(f, y_dst(i), &vmask, lvl(1), w);
    }
}

#[inline]
fn filter_plane_cols_uv<BD: BitDepth>(
    f: &Rav1dFrameData,
    have_left: bool,
    lvl: WithOffset<&DisjointMut<AlignedVec2<u8>>>,
    mask: &[[[RelaxedAtomic<u16>; 2]; 2]; 32],
    u_dst: Rav1dPictureDataComponentOffset,
    v_dst: Rav1dPictureDataComponentOffset,
    w: usize,
    starty4: usize,
    endy4: usize,
    ss_ver: c_int,
) {
    // filter edges between columns (e.g. block1 | block2)
    let lf_sb = &f.dsp.lf.loop_filter_sb;
    let len = endy4 - starty4;
    let u_dst = |x| u_dst + x * 4;
    let v_dst = |x| v_dst + x * 4;
    u_dst(w).as_ptr::<BD>(); // Bounds check
    v_dst(w).as_ptr::<BD>(); // Bounds check
    let mask = &mask[..w];
    for x in 0..w {
        if !have_left && x == 0 {
            continue;
        }
        let mask = &mask[x];
        let hmask = if starty4 == 0 {
            if endy4 > 16 >> ss_ver {
                mask.each_ref()
                    .map(|[a, b]| a.get() as u32 | ((b.get() as u32) << (16 >> ss_ver)))
            } else {
                mask.each_ref().map(|[a, _]| a.get() as u32)
            }
        } else {
            mask.each_ref().map(|[_, b]| b.get() as u32)
        };
        if hmask == [0; 2] {
            continue;
        }
        let hmask = [hmask[0], hmask[1], 0];
        let lvl = |y| lvl + (4 * x + y);
        lf_sb
            .uv
            .h
            .call::<BD, { HV::H as usize }, { YUV::UV as usize }>(f, u_dst(x), &hmask, lvl(2), len);
        lf_sb
            .uv
            .h
            .call::<BD, { HV::H as usize }, { YUV::UV as usize }>(f, v_dst(x), &hmask, lvl(3), len);
    }
}

#[inline]
fn filter_plane_rows_uv<BD: BitDepth>(
    f: &Rav1dFrameData,
    have_top: bool,
    lvl: WithOffset<&DisjointMut<AlignedVec2<u8>>>,
    b4_stride: usize,
    mask: &[[[RelaxedAtomic<u16>; 2]; 2]; 32],
    u_dst: Rav1dPictureDataComponentOffset,
    v_dst: Rav1dPictureDataComponentOffset,
    w: usize,
    starty4: usize,
    endy4: usize,
    ss_hor: c_int,
) {
    //                                 block1
    // filter edges between rows (e.g. ------)
    //                                 block2
    let lf_sb = &f.dsp.lf.loop_filter_sb;
    let len = endy4 - starty4;
    let u_dst = |i| u_dst + (i as isize * 4 * u_dst.pixel_stride::<BD>());
    let v_dst = |i| v_dst + (i as isize * 4 * v_dst.pixel_stride::<BD>());
    u_dst(len - 1).as_ptr::<BD>(); // Bounds check
    v_dst(len - 1).as_ptr::<BD>(); // Bounds check
    for i in 0..len {
        let y = i + starty4;
        if !have_top && y == 0 {
            continue;
        }
        let vmask = mask[y % mask.len()] // To elide the bounds check.
            .each_ref()
            .map(|[a, b]| a.get() as u32 | ((b.get() as u32) << (16 >> ss_hor)));
        if vmask == [0; 2] {
            continue;
        }
        let vmask = [vmask[0], vmask[1], 0];
        let lvl = |y| lvl + (4 * i * b4_stride + y);
        lf_sb
            .uv
            .v
            .call::<BD, { HV::V as usize }, { YUV::UV as usize }>(f, u_dst(i), &vmask, lvl(2), w);
        lf_sb
            .uv
            .v
            .call::<BD, { HV::V as usize }, { YUV::UV as usize }>(f, v_dst(i), &vmask, lvl(3), w);
    }
}

pub(crate) fn rav1d_loopfilter_sbrow_cols<BD: BitDepth>(
    f: &Rav1dFrameData,
    [py, pu, pv]: [Rav1dPictureDataComponentOffset; 3],
    lflvl_offset: usize,
    sby: c_int,
    start_of_tile_row: c_int,
) {
    let lflvl = &f.lf.mask[lflvl_offset..];
    let mut have_left; // Don't filter outside the frame
    let seq_hdr = &**f.seq_hdr.as_ref().unwrap();
    let is_sb64 = (seq_hdr.sb128 == 0) as c_int;
    let starty4 = ((sby & is_sb64) as u32) << 4;
    let sbsz = 32 >> is_sb64;
    let sbl2 = 5 - is_sb64;
    let halign = (f.bh + 31 & !31) as usize;
    let ss_ver = (f.cur.p.layout == Rav1dPixelLayout::I420) as c_int;
    let ss_hor = (f.cur.p.layout != Rav1dPixelLayout::I444) as c_int;
    let vmask = 16 >> ss_ver;
    let hmask = 16 >> ss_hor;
    let vmax = (1 as c_uint) << vmask;
    let hmax = (1 as c_uint) << hmask;
    let endy4 = starty4 + cmp::min(f.h4 - sby * sbsz, sbsz) as u32;
    let uv_endy4 = (endy4 + ss_ver as u32) >> ss_ver;
    let mut lpf_y_idx = (sby << sbl2) as usize;
    let mut lpf_uv_idx = (sby << sbl2 - ss_ver) as usize;
    let frame_hdr = &**f.frame_hdr.as_ref().unwrap();

    // fix lpf strength at tile col boundaries
    let mut tile_col = 1;
    loop {
        let mut x = frame_hdr.tiling.col_start_sb[tile_col as usize] as c_int;
        if x << sbl2 >= f.bw {
            break;
        }
        let bx4: c_int = if x & is_sb64 != 0 { 16 } else { 0 };
        let cbx4 = bx4 >> ss_hor;
        x >>= is_sb64;
        let y_hmask = &lflvl[x as usize].filter_y[0][bx4 as usize];
        let (lpf_y, lpf_uv) = f.lf.tx_lpf_right_edge.get(
            lpf_y_idx..lpf_y_idx + (endy4 - starty4) as usize,
            lpf_uv_idx..lpf_uv_idx + (uv_endy4 - (starty4 >> ss_ver)) as usize,
        );
        for y in starty4..endy4 {
            let mask: u32 = 1 << y;
            let sidx = (mask >= 0x10000) as usize;
            let smask = (mask >> (sidx << 4)) as u16;
            let idx = 2 * (y_hmask[2][sidx].get() & smask != 0) as usize
                + (y_hmask[1][sidx].get() & smask != 0) as usize;
            y_hmask[2][sidx].update(|it| it & !smask);
            y_hmask[1][sidx].update(|it| it & !smask);
            y_hmask[0][sidx].update(|it| it & !smask);
            y_hmask[cmp::min(idx, lpf_y[(y - starty4) as usize] as usize)][sidx]
                .update(|it| it | smask);
        }
        if f.cur.p.layout != Rav1dPixelLayout::I400 {
            let uv_hmask = &lflvl[x as usize].filter_uv[0][cbx4 as usize];
            for y in starty4 >> ss_ver..uv_endy4 {
                let uv_mask: u32 = 1 << y;
                let sidx = (uv_mask >= vmax) as usize;
                let smask = (uv_mask >> (sidx << 4 - ss_ver)) as u16;
                let idx = (uv_hmask[1][sidx].get() & smask != 0) as usize;
                uv_hmask[1][sidx].update(|it| it & !smask);
                uv_hmask[0][sidx].update(|it| it & !smask);
                uv_hmask[cmp::min(idx, lpf_uv[(y - (starty4 >> ss_ver)) as usize] as usize)][sidx]
                    .update(|it| it | smask);
            }
        }
        lpf_y_idx += halign;
        lpf_uv_idx += halign >> ss_ver;
        tile_col += 1;
    }

    // fix lpf strength at tile row boundaries
    if start_of_tile_row != 0 {
        let mut a = &f.a[(f.sb128w * (start_of_tile_row - 1)) as usize..];
        for x in 0..f.sb128w {
            let y_vmask = &lflvl[x as usize].filter_y[1][starty4 as usize];
            let w = cmp::min(32, f.w4 - (x << 5)) as u32;
            for i in 0..w {
                let mask: u32 = 1 << i;
                let sidx = (mask >= 0x10000) as usize;
                let smask = (mask >> (sidx << 4)) as u16;
                let idx = 2 * (y_vmask[2][sidx].get() & smask != 0) as usize
                    + (y_vmask[1][sidx].get() & smask != 0) as usize;
                y_vmask[2][sidx].update(|it| it & !smask);
                y_vmask[1][sidx].update(|it| it & !smask);
                y_vmask[0][sidx].update(|it| it & !smask);
                y_vmask[cmp::min(idx, *a[0].tx_lpf_y.index(i as usize) as usize)][sidx]
                    .update(|it| it | smask);
            }
            if f.cur.p.layout != Rav1dPixelLayout::I400 {
                let cw: c_uint = w.wrapping_add(ss_hor as c_uint) >> ss_hor;
                let uv_vmask = &lflvl[x as usize].filter_uv[1][(starty4 >> ss_ver) as usize];
                for i in 0..cw {
                    let uv_mask: u32 = 1 << i;
                    let sidx = (uv_mask >= hmax) as usize;
                    let smask = (uv_mask >> (sidx << 4 - ss_hor)) as u16;
                    let idx = (uv_vmask[1][sidx].get() & smask != 0) as usize;
                    uv_vmask[1][sidx].update(|it| it & !smask);
                    uv_vmask[0][sidx].update(|it| it & !smask);
                    uv_vmask[cmp::min(idx, *a[0].tx_lpf_uv.index(i as usize) as usize)][sidx]
                        .update(|it| it | smask);
                }
            }
            a = &a[1..];
        }
    }
    let lflvl = &f.lf.mask[lflvl_offset..];
    let lvl = WithOffset {
        data: &f.lf.level,
        offset: 4 * f.b4_stride as usize * f.level_row(sby * sbsz, 0),
    };
    have_left = false;
    for x in 0..f.sb128w as usize {
        filter_plane_cols_y::<BD>(
            f,
            have_left,
            lvl + 4 * x * 32,
            &lflvl[x].filter_y[0],
            py + x * 128,
            cmp::min(32, f.w4 - x as c_int * 32) as usize,
            starty4 as usize,
            endy4 as usize,
        );
        have_left = true;
    }
    if frame_hdr.loopfilter.level_u == 0 && frame_hdr.loopfilter.level_v == 0 {
        return;
    }
    let lvl = WithOffset {
        data: &f.lf.level,
        offset: 4 * f.b4_stride as usize * f.level_row(sby * sbsz, ss_ver),
    };
    have_left = false;
    for x in 0..f.sb128w as usize {
        filter_plane_cols_uv::<BD>(
            f,
            have_left,
            lvl + 4 * x * (32 >> ss_hor),
            &lflvl[x].filter_uv[0],
            pu + x * (128 >> ss_hor),
            pv + x * (128 >> ss_hor),
            (cmp::min(32, f.w4 - x as c_int * 32) + ss_hor >> ss_hor) as usize,
            starty4 as usize >> ss_ver,
            uv_endy4 as usize,
            ss_ver,
        );
        have_left = true;
    }
}

pub(crate) fn rav1d_loopfilter_sbrow_rows<BD: BitDepth>(
    f: &Rav1dFrameData,
    p: [Rav1dPictureDataComponentOffset; 3],
    lflvl_offset: usize,
    sby: c_int,
) {
    let lflvl = &f.lf.mask[lflvl_offset..];

    // Don't filter outside the frame
    let have_top = sby > 0;
    let seq_hdr = &**f.seq_hdr.as_ref().unwrap();
    let is_sb64 = (seq_hdr.sb128 == 0) as c_int;
    let starty4 = (sby & is_sb64) << 4;
    let sbsz = 32 >> is_sb64;
    let ss_ver = (f.cur.p.layout == Rav1dPixelLayout::I420) as c_int;
    let ss_hor = (f.cur.p.layout != Rav1dPixelLayout::I444) as c_int;
    let endy4: c_uint = (starty4 + cmp::min(f.h4 - sby * sbsz, sbsz)) as c_uint;
    let uv_endy4: c_uint = endy4.wrapping_add(ss_ver as c_uint) >> ss_ver;

    let lvl = WithOffset {
        data: &f.lf.level,
        offset: 4 * f.b4_stride as usize * f.level_row(sby * sbsz, 0),
    };
    for x in 0..f.sb128w as usize {
        filter_plane_rows_y::<BD>(
            f,
            have_top,
            lvl + 4 * x * 32,
            f.b4_stride as usize,
            &lflvl[x].filter_y[1],
            p[0] + 128 * x,
            cmp::min(32, f.w4 - x as c_int * 32) as usize,
            starty4 as usize,
            endy4 as usize,
        );
    }

    let frame_hdr = &**f.frame_hdr.as_ref().unwrap();
    if frame_hdr.loopfilter.level_u == 0 && frame_hdr.loopfilter.level_v == 0 {
        return;
    }

    let lvl = WithOffset {
        data: &f.lf.level,
        offset: 4 * f.b4_stride as usize * f.level_row(sby * sbsz, ss_ver),
    };
    let [_, pu, pv] = p;
    for x in 0..f.sb128w as usize {
        filter_plane_rows_uv::<BD>(
            f,
            have_top,
            lvl + 4 * x * (32 >> ss_hor),
            f.b4_stride as usize,
            &lflvl[x].filter_uv[1],
            pu + (x * 128 >> ss_hor),
            pv + (x * 128 >> ss_hor),
            (cmp::min(32 as c_int, f.w4 - x as c_int * 32) + ss_hor >> ss_hor) as usize,
            starty4 as usize >> ss_ver,
            uv_endy4 as usize,
            ss_hor,
        );
    }
}
