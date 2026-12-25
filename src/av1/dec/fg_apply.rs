#![deny(unsafe_code)]

use std::ffi::c_int;
use std::{array, cmp};

use crate::av1::dec::align::ArrayDefault;
use crate::av1::dec::bitdepth::{BitDepth, BPC};
use crate::av1::dec::error::Rav1dResult;
use crate::av1::dec::filmgrain::{Rav1dFilmGrainDSPContext, FG_BLOCK_SIZE};
use crate::av1::dec::headers::{Rav1dMatrixCoefficients, Rav1dPixelLayout};
use crate::av1::dec::internal::GrainBD;
use crate::av1::dec::picture::Rav1dPicture;
use crate::av1::dec::rust_api::{RowSink, Rows};
use crate::av1::dec::strided::Strided as _;

fn generate_scaling<BD: BitDepth>(bd: BD, points: &[[u8; 2]]) -> BD::Scaling {
    let mut scaling_array = ArrayDefault::default();

    if points.is_empty() {
        return scaling_array;
    }

    let shift_x = bd.bitdepth() - 8;
    let scaling_size = 1 << bd.bitdepth();
    let scaling = scaling_array.as_mut();

    // Fill up the preceding entries with the initial value
    scaling[..(points[0][0] as usize) << shift_x].fill(points[0][1]);

    // Linearly interpolate the values in the middle
    for ps in points.windows(2) {
        // TODO(kkysen) use array_windows when stabilized
        let [p0, p1] = ps.try_into().unwrap();
        let bx = p0[0] as usize;
        let by = p0[1] as isize;
        let ex = p1[0] as usize;
        let ey = p1[1] as isize;
        let dx = ex - bx;
        let dy = ey - by;
        assert!(dx > 0);
        let delta = dy * ((0x10000 + (dx >> 1)) / dx) as isize;
        let mut d = 0x8000;
        for x in 0..dx {
            scaling[bx + x << shift_x] = (by + (d >> 16)) as u8;
            d += delta;
        }
    }

    // Fill up the remaining entries with the final value
    let n = (points[points.len() - 1][0] as usize) << shift_x;
    scaling[n..][..scaling_size - n].fill(points[points.len() - 1][1]);

    if BD::BPC != BPC::BPC8 {
        let pad = 1 << shift_x;
        let rnd = pad >> 1;
        for ps in points.windows(2) {
            // TODO(kkysen) use array_windows when stabilized
            let [p0, p1] = ps.try_into().unwrap();
            let bx = (p0[0] as usize) << shift_x;
            let ex = (p1[0] as usize) << shift_x;
            let dx = ex - bx;
            for x in (0..dx).step_by(pad) {
                let range = scaling[bx + x + pad] as isize - scaling[(bx + x) as usize] as isize;
                let mut r = rnd as isize;
                for n in 1..pad {
                    r += range;
                    scaling[bx + x + n] = (scaling[bx + x] as isize + (r >> shift_x)) as u8;
                }
            }
        }
    }

    scaling_array
}

/// The grain for a picture like `in`.
fn prep_grain<BD: BitDepth>(dsp: &Rav1dFilmGrainDSPContext, r#in: &Rav1dPicture) -> GrainBD<BD> {
    let mut grain = GrainBD::<BD>::default();
    let GrainBD {
        grain_lut, scaling, ..
    } = &mut grain;
    let frame_hdr = &**r#in.frame_hdr.as_ref().unwrap();
    let data = &frame_hdr.film_grain;
    let bitdepth_max = (1 << r#in.p.bpc) - 1;
    let bd = BD::from_c(bitdepth_max);
    let layout = || r#in.p.layout.try_into().unwrap();

    // Generate grain LUTs as needed
    let [grain_lut_0, grain_lut_1, grain_lut_2] = &mut grain_lut.0;
    dsp.generate_grain_y.call(grain_lut_0, data, bd);
    if data.num_uv_points[0] != 0 || data.chroma_scaling_from_luma {
        dsp.generate_grain_uv[layout()].call(grain_lut_1, grain_lut_0, data, false, bd);
    }
    if data.num_uv_points[1] != 0 || data.chroma_scaling_from_luma {
        dsp.generate_grain_uv[layout()].call(grain_lut_2, grain_lut_0, data, true, bd);
    }

    // Generate scaling LUTs as needed
    let bd = BD::from_c((1 << r#in.p.bpc) - 1);
    scaling[0] = generate_scaling::<BD>(bd, &data.y_points[..data.num_y_points as usize]);
    scaling[1] = generate_scaling::<BD>(bd, &data.uv_points[0][..data.num_uv_points[0] as usize]);
    scaling[2] = generate_scaling::<BD>(bd, &data.uv_points[1][..data.num_uv_points[1] as usize]);

    grain
}

/// Applies the grain to the 32 rows of luma, or as many as are left, from `32 * row` on
/// and to the chroma that goes with them. They are at row `in_top` of the planes of `in`,
/// and go to row `out_top` of those of `out`, which has the same strides.
fn apply_grain_row<BD: BitDepth>(
    dsp: &Rav1dFilmGrainDSPContext,
    out: &Rav1dPicture,
    out_top: usize,
    r#in: &Rav1dPicture,
    in_top: usize,
    grain: &GrainBD<BD>,
    row: usize,
) {
    // Synthesize grain for the affected planes
    let GrainBD {
        grain_lut, scaling, ..
    } = grain;
    let seq_hdr = &**out.seq_hdr.as_ref().unwrap();
    let frame_hdr = &**out.frame_hdr.as_ref().unwrap();
    let data = &frame_hdr.film_grain;
    let in_data = &r#in.data.as_ref().unwrap().data;
    let out_data = &out.data.as_ref().unwrap().data;
    let w = out.p.w as usize;
    let h = out.p.h as usize;

    let ss_y = (r#in.p.layout == Rav1dPixelLayout::I420) as usize;
    let ss_x = (r#in.p.layout != Rav1dPixelLayout::I444) as usize;
    let cpw = w + ss_x >> ss_x;
    let is_id = seq_hdr.mtrx == Rav1dMatrixCoefficients::IDENTITY;
    let bitdepth_max = (1 << out.p.bpc) - 1;
    let bd = BD::from_c(bitdepth_max);

    let [out_rows, in_rows] = [(out_data, out_top), (in_data, in_top)].map(|(data, top)| {
        array::from_fn::<_, 3, _>(|i| {
            let plane = data[i].with_offset::<BD>();
            let top = if i == 0 { top } else { top >> ss_y };
            plane + top as isize * plane.pixel_stride::<BD>()
        })
    });
    let bh = cmp::min(h - row * FG_BLOCK_SIZE, FG_BLOCK_SIZE);

    // Planes without grain are the same.
    if data.num_y_points == 0 {
        out_data[0].copy_rows(out_top, &in_data[0], in_top, bh);
    }
    if r#in.p.layout != Rav1dPixelLayout::I400 && !data.chroma_scaling_from_luma {
        for pl in 0..2 {
            if data.num_uv_points[pl] == 0 {
                let [to, from] = [out_top, in_top].map(|top| top >> ss_y);
                out_data[1 + pl].copy_rows(to, &in_data[1 + pl], from, bh + ss_y >> ss_y);
            }
        }
    }

    if data.num_y_points != 0 {
        dsp.fgy_32x32xn.call(
            out_rows[0],
            in_rows[0],
            data,
            w,
            &scaling[0],
            &grain_lut[0],
            bh,
            row,
            bd,
        );
    }

    if data.num_uv_points[0] == 0 && data.num_uv_points[1] == 0 && !data.chroma_scaling_from_luma {
        return;
    }

    let bh = bh + ss_y >> ss_y;

    // extend padding pixels
    if out.p.w as usize & ss_x != 0 {
        let luma = in_rows[0];
        for y in 0..bh {
            let luma = luma + (y as isize * (luma.pixel_stride::<BD>() << ss_y));
            let padding = &mut *(luma + (out.p.w as usize - 1)).slice_mut::<BD>(2);
            padding[1] = padding[0];
        }
    }

    let layout = r#in.p.layout.try_into().unwrap();
    if data.chroma_scaling_from_luma {
        for pl in 0..2 {
            dsp.fguv_32x32xn[layout].call(
                out_rows[1 + pl],
                in_rows[1 + pl],
                data,
                cpw,
                &scaling[0],
                &grain_lut[1 + pl],
                bh,
                row,
                in_rows[0],
                pl != 0,
                is_id,
                bd,
            );
        }
    } else {
        for pl in 0..2 {
            if data.num_uv_points[pl] != 0 {
                dsp.fguv_32x32xn[layout].call(
                    out_rows[1 + pl],
                    in_rows[1 + pl],
                    data,
                    cpw,
                    &scaling[1 + pl],
                    &grain_lut[1 + pl],
                    bh,
                    row,
                    in_rows[0],
                    pl != 0,
                    is_id,
                    bd,
                );
            }
        }
    }
}

pub(crate) fn rav1d_apply_grain<BD: BitDepth>(
    dsp: &Rav1dFilmGrainDSPContext,
    out: &Rav1dPicture,
    r#in: &Rav1dPicture,
) {
    let grain = prep_grain::<BD>(dsp, r#in);
    for row in 0..(out.p.h as usize).div_ceil(FG_BLOCK_SIZE) {
        let top = row * FG_BLOCK_SIZE;
        apply_grain_row::<BD>(dsp, out, top, r#in, top, &grain, row);
    }
}

/// Applies the grain to a picture that comes some rows at a time.
///
/// It is made for blocks of 32 rows. Where the rows end inside of one,
/// they are held until the others are there.
pub(crate) struct GrainRows<BD: BitDepth> {
    grain: GrainBD<BD>,
    /// The first rows of a block. As many as there are, up to the next one to come.
    held: Rav1dPicture,
    /// A block with its grain.
    out: Rav1dPicture,
}

impl<BD: BitDepth> GrainRows<BD> {
    /// For the picture that `picture` holds rows of.
    pub fn new(dsp: &Rav1dFilmGrainDSPContext, picture: &Rav1dPicture) -> Rav1dResult<Self> {
        Ok(Self {
            grain: prep_grain::<BD>(dsp, picture),
            held: picture.new_like_with_rows(FG_BLOCK_SIZE)?,
            out: picture.new_like_with_rows(FG_BLOCK_SIZE)?,
        })
    }

    /// Takes the next `rows`, and gives those of the blocks that are complete to `sink`.
    /// Returns whether to go on.
    pub fn give(
        &mut self,
        dsp: &Rav1dFilmGrainDSPContext,
        rows: &Rows<'_>,
        sink: &mut RowSink<'_>,
    ) -> bool {
        let picture = rows.picture;
        let h = picture.p.h as usize;
        let [start, end] = [rows.rows.start, rows.rows.end].map(|y| y as usize);
        // The top can be above the picture.
        let in_plane = |y: usize| (y as c_int - rows.top) as usize;
        let mut y = start;
        while y < end {
            let row = y / FG_BLOCK_SIZE;
            let block = row * FG_BLOCK_SIZE..cmp::min((row + 1) * FG_BLOCK_SIZE, h);
            let (from, from_top) = if y == block.start && block.end <= end {
                (picture, in_plane(y))
            } else {
                let n = cmp::min(end, block.end) - y;
                self.held
                    .copy_rows(y - block.start, picture, in_plane(y), n);
                if end < block.end {
                    break;
                }
                (&self.held, 0)
            };
            apply_grain_row::<BD>(dsp, &self.out, 0, from, from_top, &self.grain, row);
            y = block.end;
            let block = block.start as c_int..block.end as c_int;
            let top = block.start;
            if !sink(&Rows::new(&self.out, block, top)) {
                return false;
            }
        }
        true
    }
}
