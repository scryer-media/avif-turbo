#![deny(unsafe_code)]

use std::ffi::{c_int, c_uint};
use std::sync::Arc;
use std::{array, cmp, mem};

use crate::data::Data;
use crate::decode::rav1d_submit_frame;
use crate::error::{Rav1dError, Rav1dResult};
use crate::getbits::GetBits;
use crate::headers::{
    Rav1dAdaptiveBoolean, Rav1dChromaSamplePosition, Rav1dColorPrimaries, Rav1dColorRange,
    Rav1dContentLightLevel, Rav1dFilmGrainData, Rav1dFrameHeader, Rav1dFrameHeaderCdef,
    Rav1dFrameHeaderDelta, Rav1dFrameHeaderDeltaLF, Rav1dFrameHeaderDeltaQ,
    Rav1dFrameHeaderLoopFilter, Rav1dFrameHeaderQuant, Rav1dFrameHeaderRestoration,
    Rav1dFrameHeaderSegmentation, Rav1dFrameHeaderSuperRes, Rav1dFrameHeaderTiling, Rav1dFrameSize,
    Rav1dFrameType, Rav1dMasteringDisplay, Rav1dMatrixCoefficients, Rav1dObuType, Rav1dPixelLayout,
    Rav1dProfile, Rav1dRestorationType, Rav1dSegmentationData, Rav1dSegmentationDataSet,
    Rav1dSequenceHeader, Rav1dSequenceHeaderOperatingPoint, Rav1dTransferCharacteristics,
    Rav1dTxfmMode, RAV1D_MAX_CDEF_STRENGTHS, RAV1D_MAX_OPERATING_POINTS, RAV1D_MAX_TILE_COLS,
    RAV1D_MAX_TILE_ROWS,
};
use crate::internal::{Rav1dContext, Rav1dState, Rav1dTileGroup, Rav1dTileGroupHeader};
use crate::intops::{clip_u8, ulog2};
use crate::levels::ObuMetaType;

fn check_trailing_bits(gb: &mut GetBits, strict_std_compliance: bool) -> Rav1dResult {
    let trailing_one_bit = gb.get_bit();

    if gb.has_error() != 0 {
        return Err(Rav1dError::InvalidArgument);
    }

    if !strict_std_compliance {
        return Ok(());
    }

    if !trailing_one_bit || gb.pending_bits() != 0 {
        return Err(Rav1dError::InvalidArgument);
    }

    gb.bytealign();

    if gb.get_bytes(gb.remaining_len()).iter().any(|&b| b != 0) {
        return Err(Rav1dError::InvalidArgument);
    }

    Ok(())
}

#[inline(never)]
fn parse_seq_hdr(
    gb: &mut GetBits,
    strict_std_compliance: bool,
) -> Rav1dResult<Rav1dSequenceHeader> {
    let profile =
        Rav1dProfile::from_repr(gb.get_bits(3) as usize).ok_or(Rav1dError::InvalidArgument)?;

    let still_picture = gb.get_bit() as u8;
    let reduced_still_picture_header = gb.get_bit() as u8;
    if reduced_still_picture_header != 0 && still_picture == 0 {
        return Err(Rav1dError::InvalidArgument);
    }

    let mut num_operating_points = 1;
    let mut operating_points =
        [Rav1dSequenceHeaderOperatingPoint::default(); RAV1D_MAX_OPERATING_POINTS];
    let mut equal_picture_interval = false;
    let mut decoder_model_info_present = false;
    let mut buffer_removal_delay_length = 0;
    let mut frame_presentation_delay_length = 0;
    if reduced_still_picture_header != 0 {
        gb.get_bits(3); // major level
        gb.get_bits(2); // minor level
    } else {
        let mut buffer_delay_length = 0;
        let timing_info_present = gb.get_bit();
        if timing_info_present {
            let num_units_in_tick = gb.get_bits(32);
            let time_scale = gb.get_bits(32);
            if strict_std_compliance && (num_units_in_tick == 0 || time_scale == 0) {
                return Err(Rav1dError::InvalidArgument);
            }
            equal_picture_interval = gb.get_bit();
            if equal_picture_interval {
                let num_ticks_per_picture_minus_1 = gb.get_vlc();
                if num_ticks_per_picture_minus_1 == 0xffffffff {
                    return Err(Rav1dError::InvalidArgument);
                }
            }

            decoder_model_info_present = gb.get_bit();
            if decoder_model_info_present {
                buffer_delay_length = gb.get_bits(5) as u8 + 1;
                let num_units_in_decoding_tick = gb.get_bits(32);
                if strict_std_compliance && num_units_in_decoding_tick == 0 {
                    return Err(Rav1dError::InvalidArgument);
                }
                buffer_removal_delay_length = gb.get_bits(5) as u8 + 1;
                frame_presentation_delay_length = gb.get_bits(5) as u8 + 1;
            }
        }

        let display_model_info_present = gb.get_bit();
        num_operating_points = gb.get_bits(5) as u8 + 1;
        for op in &mut operating_points[..num_operating_points.into()] {
            op.idc = gb.get_bits(12) as u16;
            if op.idc != 0 && (op.idc & 0xff == 0 || op.idc & 0xf00 == 0) {
                return Err(Rav1dError::InvalidArgument);
            }
            let major_level = 2 + gb.get_bits(3);
            gb.get_bits(2); // minor level
            if major_level > 3 {
                gb.get_bit(); // tier
            }
            if decoder_model_info_present {
                op.decoder_model_param_present = gb.get_bit();
                if op.decoder_model_param_present {
                    gb.get_bits(buffer_delay_length.into()); // decoder buffer delay
                    gb.get_bits(buffer_delay_length.into()); // encoder buffer delay
                    gb.get_bit(); // low delay mode
                }
            }
            if display_model_info_present {
                let display_model_param_present = gb.get_bit();
                if display_model_param_present {
                    gb.get_bits(4); // initial display delay
                }
            }
        }
    }

    let width_n_bits = gb.get_bits(4) as u8 + 1;
    let height_n_bits = gb.get_bits(4) as u8 + 1;
    let max_width = gb.get_bits(width_n_bits.into()) as c_int + 1;
    let max_height = gb.get_bits(height_n_bits.into()) as c_int + 1;
    let frame_id_numbers_present = reduced_still_picture_header == 0 && gb.get_bit();
    let frame_id_n_bits = if frame_id_numbers_present {
        let delta_frame_id_n_bits = gb.get_bits(4) as u8 + 2;
        gb.get_bits(3) as u8 + delta_frame_id_n_bits + 1
    } else {
        0
    };

    let sb128 = gb.get_bit() as u8;
    let filter_intra = gb.get_bit() as u8;
    let intra_edge_filter = gb.get_bit() as u8;
    let mut screen_content_tools = Rav1dAdaptiveBoolean::Adaptive;
    let mut force_integer_mv = Rav1dAdaptiveBoolean::Adaptive;
    let mut order_hint_n_bits = 0;
    if reduced_still_picture_header == 0 {
        // The tools of inter frames: inter-intra, masked compound,
        // warped motion and dual filter.
        gb.get_bits(4);
        let order_hint = gb.get_bit();
        if order_hint {
            // Two more: distance weights and motion vectors of reference frames.
            gb.get_bits(2);
        }
        if !gb.get_bit() {
            screen_content_tools = gb.get_bit().into();
        }
        if screen_content_tools != Rav1dAdaptiveBoolean::Off && !gb.get_bit() {
            force_integer_mv = gb.get_bit().into();
        }
        if order_hint {
            order_hint_n_bits = gb.get_bits(3) as u8 + 1;
        }
    }
    let super_res = gb.get_bit() as u8;
    let cdef = gb.get_bit() as u8;
    let restoration = gb.get_bit() as u8;

    let hbd = {
        let mut hbd = gb.get_bit() as u8;
        if profile == Rav1dProfile::Professional && hbd != 0 {
            hbd += gb.get_bit() as u8;
        }
        hbd
    };
    let monochrome;
    if profile != Rav1dProfile::High {
        monochrome = gb.get_bit() as u8;
    } else {
        // Default initialization.
        monochrome = Default::default();
    }
    let color_description_present = gb.get_bit();
    let pri;
    let trc;
    let mtrx;
    if color_description_present {
        pri = Rav1dColorPrimaries(gb.get_bits(8) as u8);
        trc = Rav1dTransferCharacteristics(gb.get_bits(8) as u8);
        mtrx = Rav1dMatrixCoefficients(gb.get_bits(8) as u8);
    } else {
        pri = Rav1dColorPrimaries::UNKNOWN;
        trc = Rav1dTransferCharacteristics::UNKNOWN;
        mtrx = Rav1dMatrixCoefficients::UNKNOWN;
    }
    let full_color_range;
    let layout;
    let ss_ver;
    let ss_hor;
    let chr;
    if monochrome != 0 {
        full_color_range = gb.get_bit();
        layout = Rav1dPixelLayout::I400;
        ss_ver = 1;
        ss_hor = ss_ver;
        chr = Rav1dChromaSamplePosition::Unknown;
    } else if pri == Rav1dColorPrimaries::BT709
        && trc == Rav1dTransferCharacteristics::SRGB
        && mtrx == Rav1dMatrixCoefficients::IDENTITY
    {
        layout = Rav1dPixelLayout::I444;
        full_color_range = true;
        if profile != Rav1dProfile::High && !(profile == Rav1dProfile::Professional && hbd == 2) {
            return Err(Rav1dError::InvalidArgument);
        }

        // Default initialization.
        ss_hor = Default::default();
        ss_ver = Default::default();
        chr = Rav1dChromaSamplePosition::Unknown;
    } else {
        full_color_range = gb.get_bit();
        match profile {
            Rav1dProfile::Main => {
                layout = Rav1dPixelLayout::I420;
                ss_ver = 1;
                ss_hor = ss_ver;
            }
            Rav1dProfile::High => {
                layout = Rav1dPixelLayout::I444;

                // Default initialization.
                ss_hor = Default::default();
                ss_ver = Default::default();
            }
            Rav1dProfile::Professional => {
                if hbd == 2 {
                    ss_hor = gb.get_bit() as u8;
                    if ss_hor != 0 {
                        ss_ver = gb.get_bit() as u8;
                    } else {
                        // Default initialization.
                        ss_ver = Default::default();
                    }
                } else {
                    ss_hor = 1;

                    // Default initialization.
                    ss_ver = Default::default();
                }
                layout = if ss_hor != 0 {
                    if ss_ver != 0 {
                        Rav1dPixelLayout::I420
                    } else {
                        Rav1dPixelLayout::I422
                    }
                } else {
                    Rav1dPixelLayout::I444
                };
            }
        }
        chr = if ss_hor & ss_ver != 0 {
            Rav1dChromaSamplePosition::from_repr(gb.get_bits(2) as usize).unwrap()
        } else {
            Rav1dChromaSamplePosition::Unknown
        };
    }
    let color_range = Rav1dColorRange::from_is_full(full_color_range);
    if strict_std_compliance
        && mtrx == Rav1dMatrixCoefficients::IDENTITY
        && layout != Rav1dPixelLayout::I444
    {
        return Err(Rav1dError::InvalidArgument);
    }
    let separate_uv_delta_q;
    if monochrome == 0 {
        separate_uv_delta_q = gb.get_bit() as u8;
    } else {
        // Default initialization.
        separate_uv_delta_q = Default::default();
    }

    let film_grain_present = gb.get_bit() as u8;

    // We needn't bother flushing the OBU here: we'll check we didn't
    // overrun in the caller and will then discard gb, so there's no
    // point in setting its position properly.

    check_trailing_bits(gb, strict_std_compliance)?;
    Ok(Rav1dSequenceHeader {
        max_width,
        max_height,
        layout,
        pri,
        trc,
        mtrx,
        chr,
        hbd,
        color_range,
        num_operating_points,
        operating_points,
        reduced_still_picture_header,
        equal_picture_interval,
        decoder_model_info_present,
        buffer_removal_delay_length,
        frame_presentation_delay_length,
        width_n_bits,
        height_n_bits,
        frame_id_numbers_present,
        frame_id_n_bits,
        sb128,
        filter_intra,
        intra_edge_filter,
        screen_content_tools,
        force_integer_mv,
        order_hint_n_bits,
        super_res,
        cdef,
        restoration,
        ss_hor,
        ss_ver,
        monochrome,
        separate_uv_delta_q,
        film_grain_present,
    })
}

fn parse_frame_size(
    seqhdr: &Rav1dSequenceHeader,
    frame_size_override: bool,
    gb: &mut GetBits,
) -> Rav1dFrameSize {
    let width1;
    let height;
    if frame_size_override {
        width1 = gb.get_bits(seqhdr.width_n_bits.into()) as c_int + 1;
        height = gb.get_bits(seqhdr.height_n_bits.into()) as c_int + 1;
    } else {
        width1 = seqhdr.max_width;
        height = seqhdr.max_height;
    }
    let enabled = seqhdr.super_res != 0 && gb.get_bit();
    let width_scale_denominator;
    let width0;
    if enabled {
        width_scale_denominator = 9 + gb.get_bits(3) as u8;
        let d = width_scale_denominator as c_int;
        width0 = cmp::max((width1 * 8 + (d >> 1)) / d, cmp::min(16, width1));
    } else {
        width_scale_denominator = 8;
        width0 = width1;
    }
    // The size to show the picture at.
    if gb.get_bit() {
        gb.get_bits(16);
        gb.get_bits(16);
    }
    let width = [width0, width1];
    Rav1dFrameSize {
        width,
        height,
        super_res: Rav1dFrameHeaderSuperRes {
            enabled,
            width_scale_denominator,
        },
    }
}

#[inline]
fn tile_log2(sz: c_int, tgt: c_int) -> u8 {
    let mut k = 0;
    while sz << k < tgt {
        k += 1;
    }
    k
}

fn parse_tiling(
    seqhdr: &Rav1dSequenceHeader,
    size: &Rav1dFrameSize,
    gb: &mut GetBits,
) -> Rav1dResult<Rav1dFrameHeaderTiling> {
    let uniform = gb.get_bit();
    let sbsz_min1 = ((64) << seqhdr.sb128) - 1;
    let sbsz_log2 = 6 + seqhdr.sb128;
    let sbw = size.width[0] + sbsz_min1 >> sbsz_log2;
    let sbh = size.height + sbsz_min1 >> sbsz_log2;
    let max_tile_width_sb = 4096 >> sbsz_log2;
    let max_tile_area_sb = 4096 * 2304 >> 2 * sbsz_log2;
    let min_log2_cols = tile_log2(max_tile_width_sb, sbw);
    let max_log2_cols = tile_log2(1, cmp::min(sbw, RAV1D_MAX_TILE_COLS as c_int));
    let max_log2_rows = tile_log2(1, cmp::min(sbh, RAV1D_MAX_TILE_ROWS as c_int));
    let min_log2_tiles = cmp::max(tile_log2(max_tile_area_sb, sbw * sbh), min_log2_cols);
    let mut log2_cols;
    let mut cols;
    let mut log2_rows;
    let mut rows;
    let mut col_start_sb = [0; RAV1D_MAX_TILE_COLS + 1];
    let mut row_start_sb = [0; RAV1D_MAX_TILE_ROWS + 1];
    if uniform {
        log2_cols = min_log2_cols;
        while log2_cols < max_log2_cols && gb.get_bit() {
            log2_cols += 1;
        }
        let tile_w = 1 + (sbw - 1 >> log2_cols);
        cols = 0;
        let mut sbx = 0;
        while sbx < sbw {
            col_start_sb[cols as usize] = sbx as u16;
            sbx += tile_w;
            cols += 1;
        }
        let min_log2_rows = min_log2_tiles.saturating_sub(log2_cols);

        log2_rows = min_log2_rows;
        while log2_rows < max_log2_rows && gb.get_bit() {
            log2_rows += 1;
        }
        let tile_h = 1 + (sbh - 1 >> log2_rows);
        rows = 0;
        let mut sby = 0;
        while sby < sbh {
            row_start_sb[rows as usize] = sby as u16;
            sby += tile_h;
            rows += 1;
        }
    } else {
        cols = 0;
        let mut widest_tile = 0;
        let mut max_tile_area_sb = sbw * sbh;
        let mut sbx = 0;
        while sbx < sbw && cols < RAV1D_MAX_TILE_COLS as u8 {
            let tile_width_sb = cmp::min(sbw - sbx, max_tile_width_sb);
            let tile_w = if tile_width_sb > 1 {
                1 + gb.get_uniform(tile_width_sb as c_uint) as c_int
            } else {
                1
            };
            col_start_sb[cols as usize] = sbx as u16;
            sbx += tile_w;
            widest_tile = cmp::max(widest_tile, tile_w);
            cols += 1;
        }
        log2_cols = tile_log2(1, cols.into());
        if min_log2_tiles != 0 {
            max_tile_area_sb >>= min_log2_tiles + 1;
        }
        let max_tile_height_sb = cmp::max(max_tile_area_sb / widest_tile, 1);

        rows = 0;
        let mut sby = 0;
        while sby < sbh && rows < RAV1D_MAX_TILE_ROWS as u8 {
            let tile_height_sb = cmp::min(sbh - sby, max_tile_height_sb);
            let tile_h = if tile_height_sb > 1 {
                1 + gb.get_uniform(tile_height_sb as c_uint) as c_int
            } else {
                1
            };
            row_start_sb[rows as usize] = sby as u16;
            sby += tile_h;
            rows += 1;
        }
        log2_rows = tile_log2(1, rows.into());
    }
    col_start_sb[cols as usize] = sbw as u16;
    row_start_sb[rows as usize] = sbh as u16;
    let n_bytes;
    if log2_cols != 0 || log2_rows != 0 {
        // The tile whose final probabilities a later frame may start from.
        let update = gb.get_bits((log2_cols + log2_rows).into()) as u16;
        if update >= cols as u16 * rows as u16 {
            return Err(Rav1dError::InvalidArgument);
        }
        n_bytes = gb.get_bits(2) as u8 + 1;
    } else {
        n_bytes = 0;
    }
    Ok(Rav1dFrameHeaderTiling {
        n_bytes,
        log2_cols,
        cols,
        log2_rows,
        rows,
        col_start_sb,
        row_start_sb,
    })
}

fn parse_quant(seqhdr: &Rav1dSequenceHeader, gb: &mut GetBits) -> Rav1dFrameHeaderQuant {
    let yac = gb.get_bits(8) as u8;
    let ydc_delta = if gb.get_bit() {
        gb.get_sbits(7) as i8
    } else {
        0
    };
    let udc_delta;
    let uac_delta;
    let vdc_delta;
    let vac_delta;
    if seqhdr.monochrome == 0 {
        // If the sequence header says that delta_q might be different
        // for U, V, we must check whether it actually is for this
        // frame.
        let diff_uv_delta = if seqhdr.separate_uv_delta_q != 0 {
            gb.get_bit() as c_int
        } else {
            0
        };
        udc_delta = if gb.get_bit() {
            gb.get_sbits(7) as i8
        } else {
            0
        };
        uac_delta = if gb.get_bit() {
            gb.get_sbits(7) as i8
        } else {
            0
        };
        if diff_uv_delta != 0 {
            vdc_delta = if gb.get_bit() {
                gb.get_sbits(7) as i8
            } else {
                0
            };
            vac_delta = if gb.get_bit() {
                gb.get_sbits(7) as i8
            } else {
                0
            };
        } else {
            vdc_delta = udc_delta;
            vac_delta = uac_delta;
        }
    } else {
        // Default initialization.
        udc_delta = Default::default();
        uac_delta = Default::default();
        vdc_delta = Default::default();
        vac_delta = Default::default();
    }
    let qm = gb.get_bit() as u8;
    let qm_y;
    let qm_u;
    let qm_v;
    if qm != 0 {
        qm_y = gb.get_bits(4) as u8;
        qm_u = gb.get_bits(4) as u8;
        qm_v = if seqhdr.separate_uv_delta_q != 0 {
            gb.get_bits(4) as u8
        } else {
            qm_u
        };
    } else {
        // Default initialization.
        qm_y = Default::default();
        qm_u = Default::default();
        qm_v = Default::default();
    }
    Rav1dFrameHeaderQuant {
        yac,
        ydc_delta,
        udc_delta,
        uac_delta,
        vdc_delta,
        vac_delta,
        qm,
        qm_y,
        qm_u,
        qm_v,
    }
}

fn parse_seg_data(gb: &mut GetBits) -> Rav1dSegmentationDataSet {
    let mut preskip = 0;
    let mut last_active_segid = -1 as i8;
    let d = array::from_fn(|i| {
        let i = i as i8;
        let delta_q;
        if gb.get_bit() {
            delta_q = gb.get_sbits(9) as i16;
            last_active_segid = i;
        } else {
            delta_q = 0;
        }
        let delta_lf_y_v;
        if gb.get_bit() {
            delta_lf_y_v = gb.get_sbits(7) as i8;
            last_active_segid = i;
        } else {
            delta_lf_y_v = 0;
        }
        let delta_lf_y_h;
        if gb.get_bit() {
            delta_lf_y_h = gb.get_sbits(7) as i8;
            last_active_segid = i;
        } else {
            delta_lf_y_h = 0;
        }
        let delta_lf_u;
        if gb.get_bit() {
            delta_lf_u = gb.get_sbits(7) as i8;
            last_active_segid = i;
        } else {
            delta_lf_u = 0;
        }
        let delta_lf_v;
        if gb.get_bit() {
            delta_lf_v = gb.get_sbits(7) as i8;
            last_active_segid = i;
        } else {
            delta_lf_v = 0;
        }
        // The reference frame to use, which says nothing in an intra frame.
        if gb.get_bit() {
            gb.get_bits(3);
            last_active_segid = i;
            preskip = 1;
        }
        let skip = gb.get_bit() as u8;
        if skip != 0 {
            last_active_segid = i;
            preskip = 1;
        }
        // Whether to use the global motion, which an intra frame has none of.
        if gb.get_bit() {
            last_active_segid = i;
            preskip = 1;
        }
        Rav1dSegmentationData {
            delta_q,
            delta_lf_y_v,
            delta_lf_y_h,
            delta_lf_u,
            delta_lf_v,
            skip,
        }
    });
    Rav1dSegmentationDataSet {
        d,
        preskip,
        last_active_segid,
    }
}

fn parse_segmentation(
    quant: &Rav1dFrameHeaderQuant,
    gb: &mut GetBits,
) -> Rav1dFrameHeaderSegmentation {
    let enabled = gb.get_bit();
    // Without a reference frame, the map and the data are always new.
    let seg_data = if enabled {
        parse_seg_data(gb)
    } else {
        Default::default()
    };

    // derive lossless flags
    let delta_lossless = quant.ydc_delta == 0
        && quant.udc_delta == 0
        && quant.uac_delta == 0
        && quant.vdc_delta == 0
        && quant.vac_delta == 0;
    let qidx = array::from_fn(|i| {
        if enabled {
            clip_u8(quant.yac as c_int + seg_data.d[i].delta_q as c_int)
        } else {
            quant.yac
        }
    });
    let lossless = array::from_fn(|i| qidx[i] == 0 && delta_lossless);
    Rav1dFrameHeaderSegmentation {
        enabled,
        seg_data,
        lossless,
        qidx,
    }
}

fn parse_delta(
    quant: &Rav1dFrameHeaderQuant,
    allow_intrabc: bool,
    gb: &mut GetBits,
) -> Rav1dFrameHeaderDelta {
    let q = {
        let present = if quant.yac != 0 {
            gb.get_bit() as u8
        } else {
            0
        };
        let res_log2 = if present != 0 {
            gb.get_bits(2) as u8
        } else {
            0
        };
        Rav1dFrameHeaderDeltaQ { present, res_log2 }
    };
    let lf = {
        let present = (q.present != 0 && !allow_intrabc && gb.get_bit()) as u8;
        let res_log2 = if present != 0 {
            gb.get_bits(2) as u8
        } else {
            0
        };
        let multi = if present != 0 { gb.get_bit() as u8 } else { 0 };
        Rav1dFrameHeaderDeltaLF {
            present,
            res_log2,
            multi,
        }
    };
    Rav1dFrameHeaderDelta { q, lf }
}

fn parse_loopfilter(
    seqhdr: &Rav1dSequenceHeader,
    all_lossless: bool,
    allow_intrabc: bool,
    gb: &mut GetBits,
) -> Rav1dFrameHeaderLoopFilter {
    let level_y;
    let level_u;
    let level_v;
    let mode_ref_delta_enabled;
    // Intra blocks are the only ones here.
    let mut intra_delta = 1;
    let sharpness;
    if all_lossless || allow_intrabc {
        level_y = [0; 2];
        level_v = 0;
        level_u = level_v;
        sharpness = 0;
        mode_ref_delta_enabled = true;
    } else {
        level_y = [gb.get_bits(6) as u8, gb.get_bits(6) as u8];
        if seqhdr.monochrome == 0 && (level_y[0] != 0 || level_y[1] != 0) {
            level_u = gb.get_bits(6) as u8;
            level_v = gb.get_bits(6) as u8;
        } else {
            // Default initialization.
            level_u = Default::default();
            level_v = Default::default();
        }
        sharpness = gb.get_bits(3) as u8;

        mode_ref_delta_enabled = gb.get_bit();
        if mode_ref_delta_enabled {
            if gb.get_bit() {
                // The first delta is for intra blocks, the next seven for the reference frames.
                for i in 0..8 {
                    if gb.get_bit() {
                        let delta = gb.get_sbits(7) as i8;
                        if i == 0 {
                            intra_delta = delta;
                        }
                    }
                }
                // The deltas of the inter prediction modes.
                for _ in 0..2 {
                    if gb.get_bit() {
                        gb.get_sbits(7);
                    }
                }
            }
        }
    }
    Rav1dFrameHeaderLoopFilter {
        level_y,
        level_u,
        level_v,
        mode_ref_delta_enabled,
        intra_delta,
        sharpness,
    }
}

fn parse_cdef(
    seqhdr: &Rav1dSequenceHeader,
    all_lossless: bool,
    allow_intrabc: bool,
    gb: &mut GetBits,
) -> Rav1dFrameHeaderCdef {
    let damping;
    let n_bits;
    let mut y_strength = [0; RAV1D_MAX_CDEF_STRENGTHS];
    let mut uv_strength = [0; RAV1D_MAX_CDEF_STRENGTHS];
    if !all_lossless && seqhdr.cdef != 0 && !allow_intrabc {
        damping = gb.get_bits(2) as u8 + 3;
        n_bits = gb.get_bits(2) as u8;
        for i in 0..1 << n_bits {
            y_strength[i as usize] = gb.get_bits(6) as u8;
            if seqhdr.monochrome == 0 {
                uv_strength[i as usize] = gb.get_bits(6) as u8;
            }
        }
    } else {
        // Default initialization.
        damping = Default::default();

        n_bits = 0;
        y_strength[0] = 0;
        uv_strength[0] = 0;
    }
    Rav1dFrameHeaderCdef {
        damping,
        n_bits,
        y_strength,
        uv_strength,
    }
}

fn parse_restoration(
    seqhdr: &Rav1dSequenceHeader,
    all_lossless: bool,
    super_res_enabled: bool,
    allow_intrabc: bool,
    gb: &mut GetBits,
) -> Rav1dFrameHeaderRestoration {
    let r#type;
    let unit_size;
    if (!all_lossless || super_res_enabled) && seqhdr.restoration != 0 && !allow_intrabc {
        let type_0 = Rav1dRestorationType::from_repr(gb.get_bits(2) as usize).unwrap();
        r#type = if seqhdr.monochrome == 0 {
            [
                type_0,
                Rav1dRestorationType::from_repr(gb.get_bits(2) as usize).unwrap(),
                Rav1dRestorationType::from_repr(gb.get_bits(2) as usize).unwrap(),
            ]
        } else {
            [
                type_0,
                Rav1dRestorationType::None,
                Rav1dRestorationType::None,
            ]
        };

        unit_size = match r#type {
            [Rav1dRestorationType::None, Rav1dRestorationType::None, Rav1dRestorationType::None] => {
                [8, 0]
            }
            _ => {
                // Log2 of the restoration unit size.
                let mut unit_size_0 = 6 + seqhdr.sb128;
                if gb.get_bit() {
                    unit_size_0 += 1;
                    if seqhdr.sb128 == 0 {
                        unit_size_0 += gb.get_bit() as u8;
                    }
                }

                let unit_size_1 = if (r#type[1] != Rav1dRestorationType::None
                    || r#type[2] != Rav1dRestorationType::None)
                    && seqhdr.ss_hor == 1
                    && seqhdr.ss_ver == 1
                {
                    unit_size_0 - gb.get_bit() as u8
                } else {
                    unit_size_0
                };

                [unit_size_0, unit_size_1]
            }
        };
    } else {
        r#type = [Rav1dRestorationType::None; 3];

        // Default initialization.
        unit_size = Default::default();
    }
    Rav1dFrameHeaderRestoration { r#type, unit_size }
}

fn parse_film_grain_data(
    seqhdr: &Rav1dSequenceHeader,
    seed: c_uint,
    gb: &mut GetBits,
) -> Rav1dResult<Rav1dFilmGrainData> {
    let num_y_points = gb.get_bits(4) as c_int;
    if num_y_points > 14 {
        return Err(Rav1dError::InvalidArgument);
    }

    let mut y_points = [[0; 2]; 14];
    for i in 0..num_y_points {
        y_points[i as usize][0] = gb.get_bits(8) as u8;
        if i != 0 && y_points[(i - 1) as usize][0] as c_int >= y_points[i as usize][0] as c_int {
            return Err(Rav1dError::InvalidArgument);
        }
        y_points[i as usize][1] = gb.get_bits(8) as u8;
    }

    let chroma_scaling_from_luma = seqhdr.monochrome == 0 && gb.get_bit();
    let mut num_uv_points = [0; 2];
    let mut uv_points = [[[0; 2]; 10]; 2];
    if seqhdr.monochrome != 0
        || chroma_scaling_from_luma
        || seqhdr.ss_ver == 1 && seqhdr.ss_hor == 1 && num_y_points == 0
    {
        num_uv_points = [0; 2];
    } else {
        for pl in 0..2 {
            num_uv_points[pl as usize] = gb.get_bits(4) as c_int;
            if num_uv_points[pl as usize] > 10 {
                return Err(Rav1dError::InvalidArgument);
            }
            for i in 0..num_uv_points[pl as usize] {
                uv_points[pl as usize][i as usize][0] = gb.get_bits(8) as u8;
                if i != 0
                    && uv_points[pl as usize][(i - 1) as usize][0] as c_int
                        >= uv_points[pl as usize][i as usize][0] as c_int
                {
                    return Err(Rav1dError::InvalidArgument);
                }
                uv_points[pl as usize][i as usize][1] = gb.get_bits(8) as u8;
            }
        }
    }

    if seqhdr.ss_hor == 1
        && seqhdr.ss_ver == 1
        && (num_uv_points[0] != 0) != (num_uv_points[1] != 0)
    {
        return Err(Rav1dError::InvalidArgument);
    }

    let scaling_shift = gb.get_bits(2) as u8 + 8;
    let ar_coeff_lag = gb.get_bits(2) as c_int;
    let num_y_pos = 2 * ar_coeff_lag * (ar_coeff_lag + 1);
    let mut ar_coeffs_y = [0; 24];
    if num_y_points != 0 {
        for i in 0..num_y_pos {
            ar_coeffs_y[i as usize] = gb.get_bits(8).wrapping_sub(128) as i8;
        }
    }
    let mut ar_coeffs_uv = [[0; 28]; 2];
    for pl in 0..2 {
        if num_uv_points[pl as usize] != 0 || chroma_scaling_from_luma {
            let num_uv_pos = num_y_pos + (num_y_points != 0) as c_int;
            for i in 0..num_uv_pos {
                ar_coeffs_uv[pl as usize][i as usize] = gb.get_bits(8).wrapping_sub(128) as i8;
            }
            if num_y_points == 0 {
                ar_coeffs_uv[pl as usize][num_uv_pos as usize] = 0;
            }
        }
    }
    let ar_coeff_shift = gb.get_bits(2) as u8 + 6;
    let grain_scale_shift = gb.get_bits(2) as u8;
    let mut uv_mult = [0; 2];
    let mut uv_luma_mult = [0; 2];
    let mut uv_offset = [0; 2];
    for pl in 0..2 {
        if num_uv_points[pl as usize] != 0 {
            uv_mult[pl as usize] = gb.get_bits(8) as c_int - 128;
            uv_luma_mult[pl as usize] = gb.get_bits(8) as c_int - 128;
            uv_offset[pl as usize] = gb.get_bits(9) as c_int - 256;
        }
    }
    let overlap_flag = gb.get_bit();
    let clip_to_restricted_range = gb.get_bit();
    Ok(Rav1dFilmGrainData {
        seed,
        num_y_points,
        y_points,
        chroma_scaling_from_luma,
        num_uv_points,
        uv_points,
        scaling_shift,
        ar_coeff_lag,
        ar_coeffs_y,
        ar_coeffs_uv,
        ar_coeff_shift,
        grain_scale_shift,
        uv_mult,
        uv_luma_mult,
        uv_offset,
        overlap_flag,
        clip_to_restricted_range,
    })
}

fn parse_film_grain(
    seqhdr: &Rav1dSequenceHeader,
    show_frame: bool,
    showable_frame: bool,
    gb: &mut GetBits,
) -> Rav1dResult<Rav1dFilmGrainData> {
    let present = seqhdr.film_grain_present != 0 && (show_frame || showable_frame) && gb.get_bit();
    if !present {
        return Ok(Default::default());
    }
    let seed = gb.get_bits(16);
    // An intra frame always carries its own parameters.
    parse_film_grain_data(seqhdr, seed, gb)
}

fn parse_frame_hdr(
    c: &Rav1dContext,
    seqhdr: &Rav1dSequenceHeader,
    temporal_id: u8,
    spatial_id: u8,
    gb: &mut GetBits,
) -> Rav1dResult<Rav1dFrameHeader> {
    let reduced = seqhdr.reduced_still_picture_header != 0;
    let show_existing_frame = !reduced && gb.get_bit();
    if show_existing_frame {
        return Err(Rav1dError::NeedsReference);
    }

    let frame_type = if reduced {
        Rav1dFrameType::Key
    } else {
        match gb.get_bits(2) {
            0 => Rav1dFrameType::Key,
            2 => Rav1dFrameType::Intra,
            // An inter frame or a switch frame.
            _ => return Err(Rav1dError::NeedsReference),
        }
    };
    let show_frame = reduced || gb.get_bit();
    let showable_frame;
    if show_frame {
        if seqhdr.decoder_model_info_present && !seqhdr.equal_picture_interval {
            // The time to show the frame at.
            gb.get_bits(seqhdr.frame_presentation_delay_length.into());
        }
        showable_frame = frame_type != Rav1dFrameType::Key;
    } else {
        showable_frame = gb.get_bit();
    }
    let error_resilient_mode =
        frame_type == Rav1dFrameType::Key && show_frame || reduced || gb.get_bit();
    let disable_cdf_update = gb.get_bit();
    let allow_screen_content_tools = match seqhdr.screen_content_tools {
        Rav1dAdaptiveBoolean::Adaptive => gb.get_bit(),
        Rav1dAdaptiveBoolean::On => true,
        Rav1dAdaptiveBoolean::Off => false,
    };
    if allow_screen_content_tools && seqhdr.force_integer_mv == Rav1dAdaptiveBoolean::Adaptive {
        // Whether motion vectors are whole pixels. In an intra frame they always are.
        gb.get_bit();
    }

    if seqhdr.frame_id_numbers_present {
        gb.get_bits(seqhdr.frame_id_n_bits.into());
    }

    let frame_size_override = !reduced && gb.get_bit();
    if seqhdr.order_hint_n_bits != 0 {
        gb.get_bits(seqhdr.order_hint_n_bits.into());
    }

    if seqhdr.decoder_model_info_present {
        let buffer_removal_time_present = gb.get_bit();
        if buffer_removal_time_present {
            for seqop in &seqhdr.operating_points[..seqhdr.num_operating_points.into()] {
                if seqop.decoder_model_param_present {
                    let in_temporal_layer = seqop.idc >> temporal_id & 1;
                    let in_spatial_layer = seqop.idc >> spatial_id + 8 & 1;
                    if seqop.idc == 0 || in_temporal_layer != 0 && in_spatial_layer != 0 {
                        gb.get_bits(seqhdr.buffer_removal_delay_length.into());
                    }
                }
            }
        }
    }

    let refresh_frame_flags = if frame_type == Rav1dFrameType::Key && show_frame {
        0xff
    } else {
        gb.get_bits(8)
    };
    if refresh_frame_flags != 0xff && error_resilient_mode && seqhdr.order_hint_n_bits != 0 {
        for _ in 0..8 {
            gb.get_bits(seqhdr.order_hint_n_bits.into());
        }
    }
    if c.strict_std_compliance && frame_type == Rav1dFrameType::Intra && refresh_frame_flags == 0xff
    {
        return Err(Rav1dError::InvalidArgument);
    }
    let size = parse_frame_size(seqhdr, frame_size_override, gb);
    let allow_intrabc = allow_screen_content_tools && !size.super_res.enabled && gb.get_bit();

    if !reduced && !disable_cdf_update {
        // Whether a later frame may start from the probabilities this one ends with.
        gb.get_bit();
    }

    let tiling = parse_tiling(seqhdr, &size, gb)?;
    let quant = parse_quant(seqhdr, gb);
    let segmentation = parse_segmentation(&quant, gb);
    let all_lossless = segmentation.lossless.iter().all(|&it| it);
    let delta = parse_delta(&quant, allow_intrabc, gb);
    let loopfilter = parse_loopfilter(seqhdr, all_lossless, allow_intrabc, gb);
    let cdef = parse_cdef(seqhdr, all_lossless, allow_intrabc, gb);
    let restoration = parse_restoration(
        seqhdr,
        all_lossless,
        size.super_res.enabled,
        allow_intrabc,
        gb,
    );

    let txfm_mode = if all_lossless {
        Rav1dTxfmMode::Only4x4
    } else if gb.get_bit() {
        Rav1dTxfmMode::Switchable
    } else {
        Rav1dTxfmMode::Largest
    };
    let reduced_txtp_set = gb.get_bit() as u8;
    let film_grain = parse_film_grain(seqhdr, show_frame, showable_frame, gb)?;

    Ok(Rav1dFrameHeader {
        size,
        film_grain,
        spatial_id,
        show_frame,
        disable_cdf_update,
        allow_screen_content_tools,
        allow_intrabc,
        tiling,
        quant,
        segmentation,
        delta,
        loopfilter,
        cdef,
        restoration,
        txfm_mode,
        reduced_txtp_set,
    })
}

fn parse_tile_hdr(tiling: &Rav1dFrameHeaderTiling, gb: &mut GetBits) -> Rav1dTileGroupHeader {
    let n_tiles = tiling.cols as c_int * tiling.rows as c_int;
    let have_tile_pos = if n_tiles > 1 {
        gb.get_bit() as c_int
    } else {
        0
    };

    if have_tile_pos != 0 {
        let n_bits = tiling.log2_cols + tiling.log2_rows;
        let start = gb.get_bits(n_bits.into()) as c_int;
        let end = gb.get_bits(n_bits.into()) as c_int;
        Rav1dTileGroupHeader { start, end }
    } else {
        Rav1dTileGroupHeader {
            start: 0,
            end: n_tiles - 1,
        }
    }
}

fn parse_obus(
    c: &Rav1dContext,
    state: &mut Rav1dState,
    r#in: &Data,
    gb: &mut GetBits,
) -> Rav1dResult<()> {
    // obu header
    let obu_forbidden_bit = gb.get_bit();
    if c.strict_std_compliance && obu_forbidden_bit {
        return Err(Rav1dError::InvalidArgument);
    }
    let r#type = Rav1dObuType::from_repr(gb.get_bits(4) as usize);
    let has_extension = gb.get_bit();
    let has_length_field = gb.get_bit();
    gb.get_bit(); // reserved

    let mut temporal_id = 0;
    let mut spatial_id = 0;
    if has_extension {
        temporal_id = gb.get_bits(3) as u8;
        spatial_id = gb.get_bits(2) as u8;
        gb.get_bits(3); // reserved
    }

    // obu length field
    if has_length_field {
        let len = gb.get_uleb128() as usize;
        gb.set_remaining_len(len)
            .ok_or(Rav1dError::InvalidArgument)?;
    }
    if gb.has_error() != 0 {
        return Err(Rav1dError::InvalidArgument);
    }

    // We must have read a whole number of bytes at this point
    // (1 byte for the header and whole bytes at a time
    // when reading the leb128 length field).

    assert!(gb.is_byte_aligned());

    // skip obu not belonging to the selected temporal/spatial layer
    if !matches!(r#type, Some(Rav1dObuType::SeqHdr | Rav1dObuType::Td))
        && has_extension
        && state.operating_point_idc != 0
    {
        let in_temporal_layer = (state.operating_point_idc >> temporal_id & 1) as c_int;
        let in_spatial_layer = (state.operating_point_idc >> spatial_id + 8 & 1) as c_int;
        if in_temporal_layer == 0 || in_spatial_layer == 0 {
            return Ok(());
        }
    }

    fn parse_tile_grp(state: &mut Rav1dState, r#in: &Data, gb: &mut GetBits) -> Rav1dResult {
        let hdr = parse_tile_hdr(
            &state
                .frame_hdr
                .as_ref()
                .ok_or(Rav1dError::InvalidArgument)?
                .tiling,
            gb,
        );
        // Align to the next byte boundary and check for overrun.
        gb.bytealign();
        if gb.has_error() != 0 {
            return Err(Rav1dError::InvalidArgument);
        }

        let (_, data) = r#in.clone().split_at(gb.byte_pos());
        let (data, _) = data.split_at(gb.remaining_len());
        // Ensure tile groups are in order and sane; see 6.10.1.
        if hdr.start > hdr.end || hdr.start != state.n_tiles {
            state.tiles.clear();
            state.n_tiles = 0;
            return Err(Rav1dError::InvalidArgument);
        }
        if let Err(_) = state.tiles.try_reserve_exact(1) {
            return Err(Rav1dError::InvalidArgument);
        }
        state.n_tiles += 1 + hdr.end - hdr.start;
        state.tiles.push(Rav1dTileGroup { data, hdr });

        Ok(())
    }

    match r#type {
        Some(Rav1dObuType::SeqHdr) => {
            let seq_hdr = parse_seq_hdr(gb, c.strict_std_compliance)?;
            if gb.has_error() != 0 {
                return Err(Rav1dError::InvalidArgument);
            }

            let op_idx = if c.operating_point < seq_hdr.num_operating_points {
                c.operating_point
            } else {
                0
            };
            state.operating_point_idc = seq_hdr.operating_points[op_idx as usize].idc as c_uint;
            let spatial_mask = state.operating_point_idc >> 8;
            state.max_spatial_id = if spatial_mask != 0 {
                ulog2(spatial_mask) as u8
            } else {
                0
            };

            // If we have read a sequence header which is different from the old one,
            // this is a new video sequence and can't use any previous state.
            // Free that state.

            match &state.seq_hdr {
                None => {
                    state.frame_hdr = None;
                }
                Some(c_seq_hdr) if seq_hdr != **c_seq_hdr => {
                    state.frame_hdr = None;
                    let _ = mem::take(&mut state.content_light);
                    let _ = mem::take(&mut state.mastering_display);
                }
                _ => {}
            }
            state.seq_hdr = Some(Arc::new(seq_hdr)); // TODO(kkysen) fallible allocation
        }
        Some(Rav1dObuType::RedundantFrameHdr) if state.frame_hdr.is_some() => {}
        Some(Rav1dObuType::RedundantFrameHdr | Rav1dObuType::Frame | Rav1dObuType::FrameHdr) => {
            state.frame_hdr = None;
            // TODO(kkysen) C originally re-used this allocation,
            // but it was also pooling, which we've dropped for now.

            let frame_hdr = parse_frame_hdr(
                c,
                state.seq_hdr.as_ref().ok_or(Rav1dError::InvalidArgument)?,
                temporal_id,
                spatial_id,
                gb,
            )?;

            state.tiles.clear();
            state.n_tiles = 0;
            if r#type != Some(Rav1dObuType::Frame) {
                // This is actually a frame header OBU,
                // so read the trailing bit and check for overrun.
                check_trailing_bits(gb, c.strict_std_compliance)?;
            }

            if c.frame_size_limit != 0
                && frame_hdr.size.width[1] as i64 * frame_hdr.size.height as i64
                    > c.frame_size_limit as i64
            {
                return Err(Rav1dError::OutOfRange);
            }

            state.frame_hdr = Some(Arc::new(frame_hdr)); // TODO(kkysen) fallible allocation

            if r#type == Some(Rav1dObuType::Frame) {
                // This is the frame header at the start of a frame OBU.
                // There's no trailing bit at the end to skip,
                // but we do need to align to the next byte.
                gb.bytealign();
                parse_tile_grp(state, r#in, gb)?;
            }
        }
        Some(Rav1dObuType::TileGrp) => {
            parse_tile_grp(state, r#in, gb)?;
        }
        Some(Rav1dObuType::Metadata) => {
            // obu metadata type field
            let meta_type = gb.get_uleb128();
            if gb.has_error() != 0 {
                return Err(Rav1dError::InvalidArgument);
            }

            match ObuMetaType::from_repr(meta_type as usize) {
                Some(ObuMetaType::HdrCll) => {
                    let max_content_light_level = gb.get_bits(16) as u16;
                    let max_frame_average_light_level = gb.get_bits(16) as u16;

                    check_trailing_bits(gb, c.strict_std_compliance)?;

                    state.content_light = Some(Arc::new(Rav1dContentLightLevel {
                        max_content_light_level,
                        max_frame_average_light_level,
                    })); // TODO(kkysen) fallible allocation
                }
                Some(ObuMetaType::HdrMdcv) => {
                    let primaries =
                        array::from_fn(|_| [gb.get_bits(16) as u16, gb.get_bits(16) as u16]);
                    let white_point_x = gb.get_bits(16) as u16;
                    let white_point_y = gb.get_bits(16) as u16;
                    let white_point = [white_point_x, white_point_y];
                    let max_luminance = gb.get_bits(32);
                    let min_luminance = gb.get_bits(32);
                    check_trailing_bits(gb, c.strict_std_compliance)?;

                    state.mastering_display = Some(Arc::new(Rav1dMasteringDisplay {
                        primaries,
                        white_point,
                        max_luminance,
                        min_luminance,
                    })); // TODO(kkysen) fallible allocation
                }
                // Ignore metadata OBUs we don't care about, and don't fail for unknown types.
                Some(ObuMetaType::ItutT35 | ObuMetaType::Scalability | ObuMetaType::Timecode)
                | None => {}
            }
        }
        Some(Rav1dObuType::Td) => state.new_temporal_unit = true,
        // Ignore OBUs we don't care about, and don't fail for unknown types.
        Some(Rav1dObuType::Padding) | None => {}
    }

    if let (Some(_), Some(frame_hdr)) = (state.seq_hdr.as_ref(), state.frame_hdr.as_ref()) {
        let frame_hdr = &**frame_hdr;
        if state.n_tiles == frame_hdr.tiling.cols as c_int * frame_hdr.tiling.rows as c_int {
            if state.tiles.is_empty() {
                return Err(Rav1dError::InvalidArgument);
            }
            if frame_hdr.show_frame {
                rav1d_submit_frame(c, state)?;
                assert!(state.tiles.is_empty());
            } else {
                // Only another frame can make use of this one.
                state.tiles.clear();
            }
            state.frame_hdr = None;
            state.n_tiles = 0;
        }
    }

    Ok(())
}

pub(crate) fn rav1d_parse_obus(
    c: &Rav1dContext,
    state: &mut Rav1dState,
    r#in: &Data,
) -> Rav1dResult<usize> {
    let gb = &mut GetBits::new(r#in);

    parse_obus(c, state, r#in, gb)?;
    Ok(gb.len())
}

#[test]
fn seq_hdr_keeps_reserved_color_values() {
    use av_data::pixel;

    // The payload of a sequence header OBU for a reduced still picture
    // with `color_primaries = 3`, `transfer_characteristics = 0` and `matrix_coefficients = 255`,
    // which are all reserved values.
    let payload = [0x18, 0x0c, 0xff, 0xc0, 0x20, 0x60, 0x1f, 0xe0, 0x80];
    let seq_hdr = parse_seq_hdr(&mut GetBits::new(&payload), false).unwrap();
    assert_eq!((seq_hdr.pri.0, seq_hdr.trc.0, seq_hdr.mtrx.0), (3, 0, 255));

    // Reserved values still convert to `av_data` types.
    let pri = pixel::ColorPrimaries::from(seq_hdr.pri);
    assert_eq!(pri, pixel::ColorPrimaries::Unspecified);
    let trc = pixel::TransferCharacteristic::from(seq_hdr.trc);
    assert_eq!(trc, pixel::TransferCharacteristic::Unspecified);
    let mtrx = pixel::MatrixCoefficients::from(seq_hdr.mtrx);
    assert_eq!(mtrx, pixel::MatrixCoefficients::Unspecified);
}
