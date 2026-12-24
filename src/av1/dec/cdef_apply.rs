#![deny(unsafe_code)]

use std::ffi::{c_int, c_uint};
use std::hint::select_unpredictable;
use std::{array, cmp};

use bitflags::bitflags;

use crate::av1::dec::align::{Align16, AlignedVec64};
use crate::av1::dec::bitdepth::{BitDepth, BPC};
use crate::av1::dec::cdef::{CdefBottom, CdefEdgeFlags};
use crate::av1::dec::disjoint_mut::DisjointMut;
use crate::av1::dec::headers::Rav1dPixelLayout;
use crate::av1::dec::internal::Rav1dFrameData;
use crate::av1::dec::intops::ulog2;
use crate::av1::dec::picture::Rav1dPictureDataComponentOffset;
use crate::av1::dec::strided::{Strided as _, WithStride};
use crate::av1::dec::with_offset::WithOffset;

bitflags! {
    #[derive(Clone, Copy)]
    struct Backup2x8Flags: u8 {
        const Y = 1 << 0;
        const UV = 1 << 1;
    }
}

impl Backup2x8Flags {
    pub const fn select(&self, select: bool) -> Self {
        if select {
            *self
        } else {
            Self::empty()
        }
    }
}

/// Keeps the last two rows of the 8 that `src` starts, or the two after them if `below` is set.
///
/// `dst_buf` is a buffer of [`BitDepth::Pixel`] elements.
fn backup2lines<BD: BitDepth>(
    dst_buf: &DisjointMut<AlignedVec64<u8>>,
    dst_off: [usize; 3],
    src: [Rav1dPictureDataComponentOffset; 3],
    layout: Rav1dPixelLayout,
    below: bool,
) {
    let below = 2 * below as isize;
    let y_stride = src[0].pixel_stride::<BD>();
    let y_len = 2 * y_stride.unsigned_abs();
    let y_strides = if y_stride < 0 { 1 } else { 0 };
    let y_src = src[0] + (6 + below + y_strides) * y_stride;
    let y_dst_offset = dst_off[0].wrapping_add_signed(y_strides * y_stride);
    BD::pixel_copy(
        &mut dst_buf.mut_slice_as((y_dst_offset.., ..y_len)),
        &y_src.slice::<BD>(y_len),
        y_len,
    );

    if layout == Rav1dPixelLayout::I400 {
        return;
    }

    for pl in 1..3 {
        let uv_stride = src[pl].pixel_stride::<BD>();
        let uv_len = 2 * uv_stride.unsigned_abs();
        let uv_strides = if uv_stride < 0 { 1 } else { 0 };
        let uv_src_strides = match layout {
            Rav1dPixelLayout::I420 => 2,
            _ => 6,
        };
        let uv_src = src[pl] + (uv_src_strides + below + uv_strides) * uv_stride;
        let uv_dst_offset = dst_off[pl].wrapping_add_signed(uv_strides * uv_stride);
        BD::pixel_copy(
            &mut dst_buf.mut_slice_as((uv_dst_offset.., ..uv_len)),
            &uv_src.slice::<BD>(uv_len),
            uv_len,
        );
    }
}

/// Keeps the 2 pixels left of `src` on each of `rows` rows.
#[inline(always)]
fn backup_left<BD: BitDepth>(
    dst: &mut [[BD::Pixel; 2]; 8],
    src: Rav1dPictureDataComponentOffset,
    rows: usize,
) {
    // The rows are taken as one slice, so that they are checked together.
    let stride = src.pixel_stride::<BD>() as usize;
    let src = (src - 2usize).slice::<BD>((rows - 1) * stride + 2);
    for (y, dst) in dst[..rows].iter_mut().enumerate() {
        *dst = [src[y * stride], src[y * stride + 1]];
    }
}

#[inline(always)]
fn backup2x8<BD: BitDepth>(
    dst: &mut [[[BD::Pixel; 2]; 8]; 3],
    src: &[Rav1dPictureDataComponentOffset; 3],
    x_off: usize,
    layout: Rav1dPixelLayout,
    flag: Backup2x8Flags,
) {
    if flag.contains(Backup2x8Flags::Y) {
        backup_left::<BD>(&mut dst[0], src[0] + x_off, 8);
    }

    if layout == Rav1dPixelLayout::I400 || !flag.contains(Backup2x8Flags::UV) {
        return;
    }

    let ss_ver = (layout == Rav1dPixelLayout::I420) as usize;
    let ss_hor = (layout != Rav1dPixelLayout::I444) as usize;
    for pl in 1..3 {
        backup_left::<BD>(&mut dst[pl], src[pl] + (x_off >> ss_hor), 8 >> ss_ver);
    }
}

fn adjust_strength(strength: u8, var: c_uint) -> c_int {
    // The variance is different for each block, and a branch on it is hard to predict.
    let i = cmp::min(ulog2(var >> 6 | 1), 12);
    select_unpredictable(var == 0, 0, strength as c_int * (4 + i) + 8 >> 4)
}

/// Keeps the rows on both sides of the line, 8 rows above the end of superblock row `sby`,
/// up to which CDEF goes with it. `p` is where the superblock row ends.
///
/// This is done as soon as these rows are deblocked, and it is all that CDEF on `sby` and on
/// the superblock row below need of each other.
pub(crate) fn rav1d_cdef_keep_rows<BD: BitDepth>(
    f: &Rav1dFrameData,
    p: [Rav1dPictureDataComponentOffset; 3],
    sby: c_int,
) {
    let layout = f.cur.p.layout;
    let ptrs = array::from_fn(|i| {
        let ss_ver = (layout == Rav1dPixelLayout::I420 && i != 0) as u8;
        p[i] - ((16 * p[i].pixel_stride::<BD>()) >> ss_ver)
    });
    let buf = &f.lf.cdef_line_buf;
    // CDEF on the superblock row below starts with these above it.
    backup2lines::<BD>(buf, f.cdef_lines::<BD>(sby + 1, 1), ptrs, layout, false);
    backup2lines::<BD>(buf, f.cdef_lines::<BD>(sby, 2), ptrs, layout, true);
}

/// Runs CDEF on the 4x4 rows `by_start..by_end`, which start at `p`, with superblock row `sby`.
pub(crate) fn rav1d_cdef_brow<'a, BD: BitDepth>(
    f: &'a Rav1dFrameData,
    p: [Rav1dPictureDataComponentOffset<'a>; 3],
    sby: c_int,
    lflvl_offset: i32,
    by_start: c_int,
    by_end: c_int,
) {
    let bd = BD::from_c(f.bitdepth_max);

    let bitdepth_min_8 = match BD::BPC {
        BPC::BPC8 => 0,
        BPC::BPC16 => f.cur.p.bpc - 8,
    };
    let mut edges: CdefEdgeFlags = if by_start > 0 {
        CdefEdgeFlags::HAVE_BOTTOM | CdefEdgeFlags::HAVE_TOP
    } else {
        CdefEdgeFlags::HAVE_BOTTOM
    };
    let mut ptrs = p;
    let sbsz = 16;
    let sb64w = f.sb128w << 1;
    let frame_hdr = &**f.frame_hdr.as_ref().unwrap();
    let damping = frame_hdr.cdef.damping + bitdepth_min_8;
    let layout: Rav1dPixelLayout = f.cur.p.layout;
    let uv_idx = (Rav1dPixelLayout::I444 as c_uint).wrapping_sub(layout as c_uint) as c_int;
    let ss_ver = (layout == Rav1dPixelLayout::I420) as c_int;
    let ss_hor = (layout != Rav1dPixelLayout::I444) as c_int;

    static UV_DIRS: [[u8; 8]; 2] = [[0, 1, 2, 3, 4, 5, 6, 7], [7, 0, 2, 4, 5, 6, 6, 6]];
    let uv_dir: &[u8; 8] = &UV_DIRS[(layout == Rav1dPixelLayout::I422) as usize];

    let mut bit = false;

    // In C, this is declared uninitialized inside the loop,
    // so it doesn't matter what it is initialized to in Rust as long as it is initialized,
    // which means we can hoist it out of the loop to safely avoid re-initializing it.
    let mut lr_bak = Align16([[[[0.into(); 2 /* x */]; 8 /* y */]; 3 /* plane */ ]; 2 /* idx */]);

    for by in (by_start..by_end).step_by(2) {
        // The two sets of rows take turns.
        let tf = by & 2 != 0;
        let top_rows = f.cdef_lines::<BD>(sby, tf as usize);
        let by_idx = (by & 30) >> 1;
        if by + 2 >= f.bh {
            edges.remove(CdefEdgeFlags::HAVE_BOTTOM);
        }

        // Another thread may be filtering the rows below these. The last superblock row has
        // none below it, and filters its own rows to the end.
        let bottom_rows = (f.lf.filter_sbrows > 1
            && sby + 1 < f.sbh
            && by + 2 == sby * f.sb_step + f.sb_step - 2
            && edges.contains(CdefEdgeFlags::HAVE_BOTTOM))
        .then(|| f.cdef_lines::<BD>(sby, 2));
        if edges.contains(CdefEdgeFlags::HAVE_BOTTOM) && bottom_rows.is_none() {
            // backup pre-filter data for next iteration
            let cdef_top_bak = f.cdef_lines::<BD>(sby, !tf as usize);
            backup2lines::<BD>(&f.lf.cdef_line_buf, cdef_top_bak, ptrs, layout, false);
        }
        let bottom = |pl: usize, x: usize, dst: Rav1dPictureDataComponentOffset<'a>| {
            let rows = if pl != 0 { 8 >> ss_ver } else { 8 };
            let stride = dst.pixel_stride::<BD>();
            match bottom_rows {
                Some(rows) => CdefBottom::buf(WithOffset {
                    data: WithStride {
                        buf: &f.lf.cdef_line_buf,
                        stride: dst.stride(),
                    },
                    offset: rows[pl] + x,
                }),
                None => CdefBottom::pic(dst + rows * stride),
            }
        };

        let mut iptrs = ptrs;
        edges.remove(CdefEdgeFlags::HAVE_LEFT);
        edges.insert(CdefEdgeFlags::HAVE_RIGHT);
        let mut prev_flag = Backup2x8Flags::empty();
        let mut last_skip = true;
        for sbx in 0..sb64w {
            let sb128x = sbx >> 1;
            let sb64_idx = ((by & sbsz) >> 3) + (sbx & 1);
            let cdef_idx = f.lf.mask[(lflvl_offset + sb128x) as usize].cdef_idx[sb64_idx as usize]
                .get() as c_int;
            if cdef_idx == -1
                || frame_hdr.cdef.y_strength[cdef_idx as usize] == 0
                    && frame_hdr.cdef.uv_strength[cdef_idx as usize] == 0
            {
                last_skip = true;
            } else {
                // Create a complete 32-bit mask for the sb row ahead of time.
                let noskip_row =
                    &f.lf.mask[(lflvl_offset + sb128x) as usize].noskip_mask[by_idx as usize];
                let noskip_mask = (noskip_row[1].get() as u32) << 16 | noskip_row[0].get() as u32;

                let y_lvl = frame_hdr.cdef.y_strength[cdef_idx as usize];
                let uv_lvl = frame_hdr.cdef.uv_strength[cdef_idx as usize];
                let flag =
                    Backup2x8Flags::Y.select(y_lvl != 0) | Backup2x8Flags::UV.select(uv_lvl != 0);

                let y_pri_lvl = (y_lvl >> 2) << bitdepth_min_8;
                let mut y_sec_lvl = y_lvl & 3;
                y_sec_lvl += (y_sec_lvl == 3) as u8;
                y_sec_lvl <<= bitdepth_min_8;

                let uv_pri_lvl = (uv_lvl >> 2) << bitdepth_min_8;
                let mut uv_sec_lvl = uv_lvl & 3;
                uv_sec_lvl += (uv_sec_lvl == 3) as u8;
                uv_sec_lvl <<= bitdepth_min_8;

                let mut bptrs = iptrs;
                for bx in (sbx * sbsz..cmp::min((sbx + 1) * sbsz, f.bw)).step_by(2) {
                    if bx + 2 >= f.bw {
                        edges.remove(CdefEdgeFlags::HAVE_RIGHT);
                    }

                    // check if this 8x8 block had any coded coefficients; if not, go to the next block
                    let bx_mask: u32 = 3 << (bx & 30);
                    if noskip_mask & bx_mask == 0 {
                        last_skip = true;
                    } else {
                        let do_left = if last_skip {
                            flag
                        } else {
                            (prev_flag ^ flag) & flag
                        };
                        prev_flag = flag;
                        if !do_left.is_empty() && edges.contains(CdefEdgeFlags::HAVE_LEFT) {
                            // we didn't backup the prefilter data because it wasn't
                            // there, so do it here instead
                            backup2x8::<BD>(&mut lr_bak[bit as usize], &bptrs, 0, layout, do_left);
                        }
                        if edges.contains(CdefEdgeFlags::HAVE_RIGHT) {
                            // backup pre-filter data for next iteration
                            backup2x8::<BD>(&mut lr_bak[!bit as usize], &bptrs, 8, layout, flag);
                        }

                        let mut variance = 0;
                        let dir = if y_pri_lvl != 0 || uv_pri_lvl != 0 {
                            f.dsp.cdef.dir.call::<BD>(bptrs[0], &mut variance, bd)
                        } else {
                            0
                        };

                        let top = WithOffset {
                            data: &f.lf.cdef_line_buf,
                            offset: top_rows[0],
                        } + (bx * 4) as isize;
                        let bot = bottom(0, bx as usize * 4, bptrs[0]);

                        if y_pri_lvl != 0 {
                            let adj_y_pri_lvl = adjust_strength(y_pri_lvl, variance);
                            if adj_y_pri_lvl != 0 || y_sec_lvl != 0 {
                                f.dsp.cdef.filter::<BD>(
                                    0,
                                    bptrs[0],
                                    &lr_bak[bit as usize][0],
                                    top,
                                    bot,
                                    adj_y_pri_lvl,
                                    y_sec_lvl,
                                    dir,
                                    damping,
                                    edges,
                                    bd,
                                );
                            }
                        } else if y_sec_lvl != 0 {
                            f.dsp.cdef.filter::<BD>(
                                0,
                                bptrs[0],
                                &lr_bak[bit as usize][0],
                                top,
                                bot,
                                0,
                                y_sec_lvl,
                                0,
                                damping,
                                edges,
                                bd,
                            );
                        }
                        if uv_lvl != 0 {
                            if !(layout != Rav1dPixelLayout::I400) {
                                unreachable!();
                            }
                            let uvdir = if uv_pri_lvl != 0 {
                                uv_dir[dir as usize] as c_int
                            } else {
                                0
                            };
                            for pl in 1..=2 {
                                let top = WithOffset {
                                    data: &f.lf.cdef_line_buf,
                                    offset: top_rows[pl],
                                } + (bx * 4 >> ss_hor) as isize;
                                let bot = bottom(pl, bx as usize * 4 >> ss_hor, bptrs[pl]);

                                f.dsp.cdef.filter::<BD>(
                                    uv_idx as usize,
                                    bptrs[pl],
                                    &lr_bak[bit as usize][pl],
                                    top,
                                    bot,
                                    uv_pri_lvl.into(),
                                    uv_sec_lvl,
                                    uvdir,
                                    damping - 1,
                                    edges,
                                    bd,
                                );
                            }
                        }
                        bit = !bit;
                        last_skip = false;
                    }
                    bptrs[0] += 8usize;
                    bptrs[1] += 8usize >> ss_hor;
                    bptrs[2] += 8usize >> ss_hor;
                    edges.insert(CdefEdgeFlags::HAVE_LEFT);
                }
            }
            iptrs[0] += sbsz as usize * 4;
            iptrs[1] += sbsz as usize * 4 >> ss_hor;
            iptrs[2] += sbsz as usize * 4 >> ss_hor;
            edges.insert(CdefEdgeFlags::HAVE_LEFT);
        }
        ptrs[0] += 8 * ptrs[0].pixel_stride::<BD>();
        ptrs[1] += 8 * (ptrs[1].pixel_stride::<BD>() >> ss_ver);
        ptrs[2] += 8 * (ptrs[2].pixel_stride::<BD>() >> ss_ver);
        edges.insert(CdefEdgeFlags::HAVE_TOP);
    }
}
