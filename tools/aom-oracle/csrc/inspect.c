/* Reads from libaom's decoder which tools a stream uses. Only built with the
 * feature `inspect`. */
#include <stdint.h>
#include <string.h>

#include "aom/aom_decoder.h"
#include "aom/aomdx.h"
#include "av1/common/restoration.h"
#include "av1/decoder/decoder.h"

/* Mirrors `Inspection` in src/lib.rs. */
typedef struct {
    uint32_t reduced_header;
    uint32_t superblock_size;
    uint32_t tile_columns;
    uint32_t tile_rows;
    uint32_t uniform_tiles;
    uint32_t tile_groups;
    uint32_t base_quantizer;
    uint32_t lossless;
    uint32_t coded_width;
    uint32_t superres_denominator;
    uint32_t screen_content_allowed;
    uint32_t intra_block_copy_allowed;
    uint32_t fixed_probabilities;
    uint32_t quantizer_matrices;
    uint32_t chroma_delta_q;
    uint32_t delta_q;
    uint32_t delta_loop_filter;
    uint32_t segmentation;
    uint32_t deblock[2];
    uint32_t cdef_strengths;
    uint32_t cdef_kinds[3];
    uint32_t wiener_units;
    uint32_t self_guided_units;
    uint32_t self_guided_kinds[3];
    uint32_t restoration_unit_sizes[2];
    uint32_t film_grain;
    uint32_t grain_luma_points;
    uint32_t grain_chroma_points;
    uint32_t grain_chroma_from_luma;
    uint32_t grain_overlap;
    uint32_t area;
    uint32_t palette_area;
    uint32_t chroma_palette_area;
    uint32_t intra_block_copy_area;
    uint32_t halfway_block_copies[3];
    uint32_t filter_intra_area;
    uint32_t chroma_from_luma_area;
    uint32_t segments;
    uint32_t quantizers;
    uint32_t loop_filter_deltas;
} OracleInspection;

int aom_oracle_shim_inspect(const uint8_t *data, size_t size,
                            OracleInspection *out);

typedef struct {
    OracleInspection found;
    int frames;
} State;

static uint32_t count(const uint8_t *const seen, const int length) {
    uint32_t total = 0;
    for (int i = 0; i < length; i++) total += seen[i];
    return total;
}

/* Which of the two filters of CDEF a strength turns on. */
static void count_cdef(uint32_t kinds[3], const int strength) {
    const int primary = strength / CDEF_SEC_STRENGTHS;
    const int secondary = strength % CDEF_SEC_STRENGTHS;
    if (strength) kinds[!primary ? 1 : secondary ? 2 : 0]++;
}

/* libaom calls this once a frame has been read, on the thread that decodes. */
static void look(void *const decoder, void *const context) {
    const AV1Decoder *const pbi = decoder;
    const AV1_COMMON *const cm = &pbi->common;
    const SequenceHeader *const seq = cm->seq_params;
    const int planes = seq->monochrome ? 1 : 3;
    State *const state = context;
    OracleInspection *const out = &state->found;
    memset(out, 0, sizeof(*out));
    state->frames++;

    out->reduced_header = seq->reduced_still_picture_hdr;
    out->superblock_size = seq->sb_size == BLOCK_128X128 ? 128 : 64;
    out->tile_columns = (uint32_t) cm->tiles.cols;
    out->tile_rows = (uint32_t) cm->tiles.rows;
    out->uniform_tiles = cm->tiles.uniform_spacing != 0;
    out->tile_groups = (uint32_t) pbi->num_tile_groups;
    out->base_quantizer = (uint32_t) cm->quant_params.base_qindex;
    out->lossless = cm->features.all_lossless;
    out->coded_width = (uint32_t) cm->width;
    out->superres_denominator = cm->superres_scale_denominator;
    out->screen_content_allowed = cm->features.allow_screen_content_tools;
    out->intra_block_copy_allowed = cm->features.allow_intrabc;
    out->fixed_probabilities = cm->features.disable_cdf_update;
    out->quantizer_matrices = cm->quant_params.using_qmatrix;
    out->chroma_delta_q =
        cm->quant_params.u_dc_delta_q || cm->quant_params.u_ac_delta_q ||
        cm->quant_params.v_dc_delta_q || cm->quant_params.v_ac_delta_q;
    out->delta_q = cm->delta_q_info.delta_q_present_flag != 0;
    out->delta_loop_filter = cm->delta_q_info.delta_lf_present_flag != 0;
    out->segmentation = cm->seg.enabled;
    for (int i = 0; i < 2; i++)
        out->deblock[i] = (uint32_t) cm->lf.filter_level[i];

    if (seq->enable_cdef && !cm->features.coded_lossless &&
        !cm->features.allow_intrabc) {
        for (int i = 0; i < cm->cdef_info.nb_cdef_strengths; i++) {
            out->cdef_strengths += cm->cdef_info.cdef_strengths[i] != 0;
            count_cdef(out->cdef_kinds, cm->cdef_info.cdef_strengths[i]);
            if (planes > 1) {
                out->cdef_strengths += cm->cdef_info.cdef_uv_strengths[i] != 0;
                count_cdef(out->cdef_kinds, cm->cdef_info.cdef_uv_strengths[i]);
            }
        }
    }
    for (int plane = 0; plane < planes; plane++) {
        const RestorationInfo *const info = &cm->rst_info[plane];
        if (info->frame_restoration_type == RESTORE_NONE) continue;
        out->restoration_unit_sizes[plane > 0] =
            (uint32_t) info->restoration_unit_size;
        for (int i = 0; i < info->num_rest_units; i++) {
            const RestorationType type = info->unit_info[i].restoration_type;
            out->wiener_units += type == RESTORE_WIENER;
            out->self_guided_units += type == RESTORE_SGRPROJ;
            if (type == RESTORE_SGRPROJ) {
                const int *const radii =
                    av1_sgr_params[info->unit_info[i].sgrproj_info.ep].r;
                out->self_guided_kinds[!radii[0] ? 0 : !radii[1] ? 1 : 2]++;
            }
        }
    }

    const aom_film_grain_t *const grain = &cm->film_grain_params;
    if (seq->film_grain_params_present && grain->apply_grain) {
        out->film_grain = 1;
        out->grain_luma_points = (uint32_t) grain->num_y_points;
        out->grain_chroma_points =
            (uint32_t) (grain->num_cb_points + grain->num_cr_points);
        out->grain_chroma_from_luma = grain->chroma_scaling_from_luma != 0;
        out->grain_overlap = grain->overlap_flag != 0;
    }

    uint8_t segments[MAX_SEGMENTS] = {0};
    uint8_t quantizers[MAXQ + 1] = {0};
    uint8_t deltas[256] = {0};
    const CommonModeInfoParams *const mi = &cm->mi_params;
    for (int row = 0; row < mi->mi_rows; row++) {
        for (int column = 0; column < mi->mi_cols; column++) {
            const MB_MODE_INFO *const block =
                mi->mi_grid_base[row * mi->mi_stride + column];
            out->area++;
            out->palette_area += block->palette_mode_info.palette_size[0] > 0;
            out->chroma_palette_area +=
                block->palette_mode_info.palette_size[1] > 0;
            out->intra_block_copy_area += block->use_intrabc;
            if (block->use_intrabc && planes > 1) {
                /* An odd distance ends between two chroma samples. */
                const int across = seq->subsampling_x && block->mv[0].as_mv.col & 8;
                const int down = seq->subsampling_y && block->mv[0].as_mv.row & 8;
                if (across || down)
                    out->halfway_block_copies[across && down ? 2 : down ? 1 : 0]++;
            }
            out->filter_intra_area +=
                block->filter_intra_mode_info.use_filter_intra;
            out->chroma_from_luma_area +=
                planes > 1 && !block->use_intrabc &&
                block->uv_mode == UV_CFL_PRED;
            segments[block->segment_id & (MAX_SEGMENTS - 1)] = 1;
            quantizers[block->current_qindex & MAXQ] = 1;
            deltas[(uint8_t) block->delta_lf_from_base] = 1;
        }
    }
    out->segments = count(segments, MAX_SEGMENTS);
    out->quantizers = count(quantizers, MAXQ + 1);
    out->loop_filter_deltas = count(deltas, 256);
}

/* Gives the `ORACLE_` numbers of shim.c. */
int aom_oracle_shim_inspect(const uint8_t *const data, const size_t size,
                            OracleInspection *const out) {
    State state = {0};
    aom_codec_ctx_t codec;
    const aom_codec_dec_cfg_t config = {
        .threads = 1, .w = 0, .h = 0, .allow_lowbitdepth = 1};
    aom_codec_err_t error =
        aom_codec_dec_init(&codec, aom_codec_av1_dx(), &config, 0);
    if (error != AOM_CODEC_OK) return error == AOM_CODEC_MEM_ERROR ? 1 : 3;

    aom_inspect_init callback = {.inspect_cb = look, .inspect_ctx = &state};
    error = aom_codec_control(&codec, AV1_SET_INSPECTION_CALLBACK, &callback);
    if (error == AOM_CODEC_OK) {
        /* libaom only inspects when it is given somewhere to put this. */
        Av1DecodeReturn end = {0};
        error = aom_codec_decode(&codec, data, size, &end);
    }
    aom_codec_destroy(&codec);
    if (error == AOM_CODEC_MEM_ERROR) return 1;
    if (error != AOM_CODEC_OK || state.frames != 1) return 3;
    *out = state.found;
    return 0;
}
