//! Motion vector prediction for intra block copy.
//!
//! An intra frame has no reference frames, so the only candidates are the
//! block vectors of already decoded neighbours in the same tile.

use std::cmp;

use zerocopy::FromZeroes;

use crate::av1::dec::align::AlignedVec64;
use crate::av1::dec::disjoint_mut::DisjointMut;
use crate::av1::dec::error::Rav1dResult;
use crate::av1::dec::headers::{Rav1dFrameHeader, Rav1dSequenceHeader};
use crate::av1::dec::internal::Bxy;
use crate::av1::dec::intops::iclip;
use crate::av1::dec::intra_edge::EdgeFlags;
use crate::av1::dec::levels::{BlockSize, Mv};

#[derive(Clone, Copy, FromZeroes)]
pub struct RefMvsBlock {
    /// [`Mv::INVALID`] for a block that is not coded with intra block copy.
    pub mv: Mv,
    pub bs: BlockSize,
}

#[derive(Default)]
pub struct RefMvsFrame {
    iw4: i32,
    ih4: i32,
    sbsz: i32,
    /// Number of [`RefMvsBlock`]s in a row of [`Self::r`].
    r_stride: usize,
    r: DisjointMut<AlignedVec64<RefMvsBlock>>,
    n_threads: usize,
}

#[derive(Default)]
struct RefmvsTileRange {
    start: i32,
    end: i32,
}

pub struct RefmvsTile {
    /// Start of each row of blocks in [`RefMvsFrame::r`]:
    /// 5 rows above the superblock row, then the superblock row.
    /// Rows that are never read are [`Self::NO_ROW`].
    r: [usize; 37],
    tile_col: RefmvsTileRange,
    tile_row: RefmvsTileRange,
}

impl RefmvsTile {
    const NO_ROW: usize = usize::MAX;
}

impl Default for RefmvsTile {
    fn default() -> Self {
        Self {
            r: [Self::NO_ROW; 37],
            tile_col: Default::default(),
            tile_row: Default::default(),
        }
    }
}

#[derive(Copy, Clone, Default)]
struct Candidate {
    mv: Mv,
    weight: i32,
}

#[derive(Default)]
struct Candidates {
    stack: [Candidate; 8],
    len: usize,
}

impl Candidates {
    fn add(&mut self, weight: i32, b: RefMvsBlock) {
        if b.mv.is_invalid() {
            // intra block, no intrabc
            return;
        }
        if let Some(cand) = self.stack[..self.len].iter_mut().find(|c| c.mv == b.mv) {
            cand.weight += weight;
        } else if let Some(cand) = self.stack.get_mut(self.len) {
            *cand = Candidate { mv: b.mv, weight };
            self.len += 1;
        }
    }

    /// Adds the neighbours along one edge of a block.
    ///
    /// * `at` gives the neighbour at an offset along the edge.
    /// * `dir` is the index of the edge's length in [`BlockSize::dimensions`].
    /// * `b4` is the length of the edge and `max4` its length inside the tile.
    /// * `max_depth` is how many 8x8 units deep a neighbour may count for.
    ///
    /// Returns how many 8x8 units deep the scan reached.
    fn scan_edge(
        &mut self,
        at: impl Fn(usize) -> RefMvsBlock,
        dir: usize,
        b4: i32,
        max4: i32,
        max_depth: i32,
        step: i32,
    ) -> u32 {
        let mut cand = at(0);
        let dim = cand.bs.dimensions();
        let mut cand_b4 = dim[dir] as i32;
        let mut len = cmp::max(step, cmp::min(b4, cand_b4));

        if b4 <= cand_b4 {
            let weight = if b4 == 1 {
                2
            } else {
                cmp::max(2, cmp::min(2 * max_depth, dim[1 - dir] as i32))
            };
            self.add(len * weight, cand);
            return weight as u32 >> 1;
        }

        let mut pos = 0;
        loop {
            self.add(len * 2, cand);
            pos += len;
            if pos >= max4 {
                return 1;
            }
            cand = at(pos as usize);
            cand_b4 = cand.bs.dimensions()[dir] as i32;
            len = cmp::max(step, cand_b4);
        }
    }
}

/// Finds the two best block vector predictors for the block at `b`.
/// Missing predictors are [`Mv::ZERO`].
///
/// [`RefMvsFrame::r`] holds one superblock row (32 blocks high, whole frame
/// wide) of blocks. [`RefmvsTile::r`] keeps the start of 37 (32 + 5 above)
/// rows in it, and each superblock row, the bottom rows (y=27/29/31) are
/// exchanged with the top (-5/-3/-1) rows by calling
/// [`rav1d_refmvs_tile_sbrow_init`] at the start of each tile/sbrow.
pub(crate) fn rav1d_refmvs_find(
    rt: &RefmvsTile,
    rf: &RefMvsFrame,
    bs: BlockSize,
    edge_flags: EdgeFlags,
    b: Bxy,
) -> [Mv; 2] {
    let Bxy { x: bx4, y: by4 } = b;
    let b_dim = bs.dimensions();
    let bw4 = b_dim[0] as i32;
    let w4 = cmp::min(cmp::min(bw4, 16), rt.tile_col.end - bx4);
    let bh4 = b_dim[1] as i32;
    let h4 = cmp::min(cmp::min(bh4, 16), rt.tile_row.end - by4);

    let row = |y: i32| rt.r[(y + 5) as usize];
    let at = |i: usize| *rf.r.index(i);
    let y = by4 & 31;

    let mut cands = Candidates::default();

    // top
    let have_top = by4 > rt.tile_row.start;
    let mut max_rows = 0;
    let mut n_rows = u32::MAX;
    if have_top {
        max_rows = cmp::min(by4 - rt.tile_row.start + 1 >> 1, 2 + (bh4 > 1) as i32) as u32;
        let top = row(y - 1) + bx4 as usize;
        n_rows = cands.scan_edge(
            |x| at(top + x),
            0,
            bw4,
            w4,
            max_rows as i32,
            if bw4 >= 16 { 4 } else { 1 },
        );
    }

    // left
    let have_left = bx4 > rt.tile_col.start;
    let mut max_cols = 0;
    let mut n_cols = u32::MAX;
    if have_left {
        max_cols = cmp::min(bx4 - rt.tile_col.start + 1 >> 1, 2 + (bw4 > 1) as i32) as u32;
        n_cols = cands.scan_edge(
            |dy| at(row(y + dy as i32) + bx4 as usize - 1),
            1,
            bh4,
            h4,
            max_cols as i32,
            if bh4 >= 16 { 4 } else { 1 },
        );
    }

    // top/right
    if have_top
        && edge_flags.contains(EdgeFlags::I444_TOP_HAS_RIGHT)
        && cmp::max(bw4, bh4) <= 16
        && bw4 + bx4 < rt.tile_col.end
    {
        cands.add(4, at(row(y - 1) + (bx4 + bw4) as usize));
    }

    let nearest_len = cands.len;

    // top/left (which, confusingly, is part of "secondary" references)
    if have_top && have_left {
        cands.add(4, at(row(y - 1) + bx4 as usize - 1));
    }

    // "secondary" (non-direct neighbour) top & left edges
    // what is different about secondary is that everything is now in 8x8 resolution
    for n in 2..=3 {
        if have_top && n > n_rows && n <= max_rows {
            let top = row(y - 2 * n as i32 + 1 | 1) + (bx4 as usize | 1);
            n_rows += cands.scan_edge(
                |x| at(top + x),
                0,
                bw4,
                w4,
                (1 + max_rows - n) as i32,
                if bw4 >= 16 { 4 } else { 2 },
            );
        }
        if have_left && n > n_cols && n <= max_cols {
            let x = (bx4 - 2 * n as i32 + 1 | 1) as usize;
            n_cols += cands.scan_edge(
                |dy| at(row((y | 1) + dy as i32) + x),
                1,
                bh4,
                h4,
                (1 + max_cols - n) as i32,
                if bh4 >= 16 { 4 } else { 2 },
            );
        }
    }

    // The nearest candidates come before the "secondary" ones
    // whatever their weights are. Both sorts have to be stable.
    let (nearest, secondary) = cands.stack[..cands.len].split_at_mut(nearest_len);
    nearest.sort_by_key(|cand| -cand.weight);
    secondary.sort_by_key(|cand| -cand.weight);

    let left = -(bx4 + bw4 + 4) * 4 * 8;
    let right = (rf.iw4 - bx4 + 4) * 4 * 8;
    let top = -(by4 + bh4 + 4) * 4 * 8;
    let bottom = (rf.ih4 - by4 + 4) * 4 * 8;
    // Entries past `cands.len` are zero, which clamping keeps.
    [cands.stack[0], cands.stack[1]].map(|cand| Mv {
        x: iclip(cand.mv.x as i32, left, right) as i16,
        y: iclip(cand.mv.y as i32, top, bottom) as i16,
    })
}

/// Records `block` for the `bw4` by `bh4` area at `b`.
pub(crate) fn rav1d_refmvs_splat(
    rt: &RefmvsTile,
    rf: &RefMvsFrame,
    block: RefMvsBlock,
    b: Bxy,
    bw4: usize,
    bh4: usize,
) {
    for &r in &rt.r[(b.y as usize & 31) + 5..][..bh4] {
        if r != RefmvsTile::NO_ROW {
            rf.r.index_mut((r + b.x as usize.., ..bw4)).fill(block);
        }
    }
}

pub(crate) fn rav1d_refmvs_tile_sbrow_init(
    rf: &RefMvsFrame,
    tile_col_start4: i32,
    tile_col_end4: i32,
    tile_row_start4: i32,
    tile_row_end4: i32,
    sby: i32,
    tile_row_idx: i32,
) -> RefmvsTile {
    // Tile rows only need rows of their own if they are decoded at the same time.
    let tile_row_idx = if rf.n_threads == 1 {
        0
    } else {
        tile_row_idx as usize
    };
    let mut rows = (35 * tile_row_idx..).map(|y| y * rf.r_stride);
    let sbsz = rf.sbsz;
    let off = (sbsz * sby & 16) as usize;
    let sbsz = sbsz as usize;
    let mut r = [RefmvsTile::NO_ROW; 37];
    for (r, row) in r[off + 5..][..sbsz].iter_mut().zip(&mut rows) {
        *r = row;
    }
    for (i, row) in [0, 2, 4].into_iter().zip(rows) {
        r[off + i] = row;
    }
    if sby & 1 != 0 {
        for i in [0, 2, 4] {
            r.swap(off + i, off + sbsz + i);
        }
    }

    RefmvsTile {
        r,
        tile_col: RefmvsTileRange {
            start: tile_col_start4,
            end: cmp::min(tile_col_end4, rf.iw4),
        },
        tile_row: RefmvsTileRange {
            start: tile_row_start4,
            end: cmp::min(tile_row_end4, rf.ih4),
        },
    }
}

pub(crate) fn rav1d_refmvs_init_frame(
    rf: &mut RefMvsFrame,
    seq_hdr: &Rav1dSequenceHeader,
    frm_hdr: &Rav1dFrameHeader,
    n_threads: usize,
) -> Rav1dResult {
    let n_tile_rows = if n_threads > 1 {
        frm_hdr.tiling.rows as usize
    } else {
        1
    };

    rf.sbsz = 16 << seq_hdr.sb128;
    rf.iw4 = (frm_hdr.size.width[0] + 7 >> 3) << 1;
    rf.ih4 = (frm_hdr.size.height + 7 >> 3) << 1;
    rf.r_stride = ((frm_hdr.size.width[0] + 127 & !127) >> 2) as usize;
    rf.n_threads = n_threads;
    rf.r.try_resize(35 * rf.r_stride * n_tile_rows, FromZeroes::new_zeroed())
}
