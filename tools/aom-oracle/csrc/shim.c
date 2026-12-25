/* The call src/lib.rs makes. It keeps libaom's own structures out of the Rust
 * side, so a new libaom cannot disagree with a hand-written copy of their
 * layout. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "aom/aom_encoder.h"
#include "aom/aomcx.h"

/* Mirrors the numbers `encode` in src/lib.rs matches. */
enum {
    ORACLE_OK = 0,
    ORACLE_NO_MEMORY = 1,
    ORACLE_REFUSED = 2,
    ORACLE_FAILED = 3,
};

/* Mirrors `RawInput` in src/lib.rs. */
typedef struct {
    /* Rows packed; 16-bit samples in native order when `bit_depth` is not 8.
     * The last two are NULL without chroma. */
    const void *planes[3];
    uint32_t width;
    uint32_t height;
    uint32_t bit_depth;
    /* 0: 4:0:0, 1: 4:2:0, 2: 4:4:4, 3: 4:2:2 */
    uint32_t layout;
    int32_t primaries;
    int32_t transfer;
    int32_t matrix;
    int32_t full_range;
    uint32_t threads;
    uint32_t cq_level;
    int32_t cpu_used;
    uint32_t tile_columns_log2;
    uint32_t tile_rows_log2;
    /* -1 keeps what libaom does by itself; 0 and up are the control's own
     * numbers. */
    int32_t tune;
    int32_t lossless;
    int32_t content;
    int32_t palette;
    int32_t intrabc;
    int32_t filter_intra;
    int32_t cfl;
    int32_t cdef;
    int32_t restoration;
    int32_t superblock_size;
    int32_t aq_mode;
    int32_t deltaq_mode;
    int32_t deltalf_mode;
    int32_t chroma_deltaq;
    int32_t qm;
    int32_t cdf_update_mode;
    int32_t tile_groups;
    int32_t film_grain_test_vector;
    /* 0 for none, else 9 to 16. */
    uint32_t superres_denominator;
    uint32_t full_header;
    /* Encodes as a video, whose first pass looks at the picture. */
    uint32_t two_passes;
    /* In superblocks, at most 64 of each; none for tiles of one size. */
    const int32_t *tile_widths;
    const int32_t *tile_heights;
    uint32_t tile_width_count;
    uint32_t tile_height_count;
} OracleInput;

const char *aom_oracle_shim_version(void);
int aom_oracle_shim_encode(const OracleInput *in, uint8_t **data, size_t *size);
void aom_oracle_shim_free(uint8_t *data);

const char *aom_oracle_shim_version(void) {
    return aom_codec_version_str();
}

void aom_oracle_shim_free(uint8_t *const data) {
    free(data);
}

static int status_of(const aom_codec_err_t error) {
    switch (error) {
    case AOM_CODEC_OK: return ORACLE_OK;
    case AOM_CODEC_MEM_ERROR: return ORACLE_NO_MEMORY;
    case AOM_CODEC_INVALID_PARAM: return ORACLE_REFUSED;
    default: return ORACLE_FAILED;
    }
}

/* Appends every packet of a kind the encoder has. */
static int take_packets(aom_codec_ctx_t *const codec,
                        const enum aom_codec_cx_pkt_kind kind,
                        uint8_t **const data, size_t *const size,
                        int *const packets) {
    aom_codec_iter_t iter = NULL;
    const aom_codec_cx_pkt_t *packet;
    *packets = 0;
    while ((packet = aom_codec_get_cx_data(codec, &iter))) {
        *packets += 1;
        if (packet->kind != kind) continue;
        const int frame = kind == AOM_CODEC_CX_FRAME_PKT;
        const void *const bytes =
            frame ? packet->data.frame.buf : packet->data.twopass_stats.buf;
        const size_t length =
            frame ? packet->data.frame.sz : packet->data.twopass_stats.sz;
        if (!length) continue;
        if (length > SIZE_MAX - *size) return ORACLE_NO_MEMORY;
        uint8_t *const grown = realloc(*data, *size + length);
        if (!grown) return ORACLE_NO_MEMORY;
        memcpy(grown + *size, bytes, length);
        *data = grown;
        *size += length;
    }
    return ORACLE_OK;
}

static int configure(aom_codec_ctx_t *const codec, const OracleInput *const in) {
#define SET(control, value)                                        \
    do {                                                           \
        const aom_codec_err_t error =                              \
            aom_codec_control(codec, control, value);              \
        if (error != AOM_CODEC_OK) return status_of(error);        \
    } while (0)
    SET(AOME_SET_CPUUSED, in->cpu_used);
    SET(AOME_SET_CQ_LEVEL, in->cq_level);
    SET(AV1E_SET_TILE_COLUMNS, in->tile_columns_log2);
    SET(AV1E_SET_TILE_ROWS, in->tile_rows_log2);
    SET(AV1E_SET_ROW_MT, (unsigned) (in->threads > 1));
    SET(AV1E_SET_COLOR_PRIMARIES, in->primaries);
    SET(AV1E_SET_TRANSFER_CHARACTERISTICS, in->transfer);
    SET(AV1E_SET_MATRIX_COEFFICIENTS, in->matrix);
    SET(AV1E_SET_COLOR_RANGE,
        (int) (in->full_range ? AOM_CR_FULL_RANGE : AOM_CR_STUDIO_RANGE));
#define SET_IF(control, type, value)                               \
    do {                                                           \
        if ((value) >= 0) SET(control, (type) (value));            \
    } while (0)
    /* First, because some tunings set several of the tools below. */
    SET_IF(AOME_SET_TUNING, int, in->tune);
    SET_IF(AV1E_SET_LOSSLESS, unsigned, in->lossless);
    SET_IF(AV1E_SET_TUNE_CONTENT, int, in->content);
    SET_IF(AV1E_SET_ENABLE_PALETTE, int, in->palette);
    SET_IF(AV1E_SET_ENABLE_INTRABC, int, in->intrabc);
    SET_IF(AV1E_SET_ENABLE_FILTER_INTRA, int, in->filter_intra);
    SET_IF(AV1E_SET_ENABLE_CFL_INTRA, int, in->cfl);
    SET_IF(AV1E_SET_ENABLE_CDEF, unsigned, in->cdef);
    SET_IF(AV1E_SET_ENABLE_RESTORATION, unsigned, in->restoration);
    SET_IF(AV1E_SET_SUPERBLOCK_SIZE, unsigned, in->superblock_size);
    SET_IF(AV1E_SET_AQ_MODE, unsigned, in->aq_mode);
    SET_IF(AV1E_SET_DELTAQ_MODE, unsigned, in->deltaq_mode);
    SET_IF(AV1E_SET_DELTALF_MODE, unsigned, in->deltalf_mode);
    SET_IF(AV1E_SET_ENABLE_CHROMA_DELTAQ, unsigned, in->chroma_deltaq);
    SET_IF(AV1E_SET_ENABLE_QM, unsigned, in->qm);
    SET_IF(AV1E_SET_CDF_UPDATE_MODE, unsigned, in->cdf_update_mode);
    SET_IF(AV1E_SET_NUM_TG, unsigned, in->tile_groups);
    SET_IF(AV1E_SET_FILM_GRAIN_TEST_VECTOR, int, in->film_grain_test_vector);
#undef SET_IF
#undef SET
    return ORACLE_OK;
}

/* Encodes the picture and gives the packets of one kind. Unless it succeeds,
 * `*data` is NULL. */
static int run(const OracleInput *const in, const aom_codec_enc_cfg_t *config,
               const aom_image_t *const image,
               const enum aom_codec_cx_pkt_kind kind, uint8_t **const data,
               size_t *const size) {
    *data = NULL;
    *size = 0;
    aom_codec_ctx_t codec;
    const aom_codec_err_t error =
        aom_codec_enc_init(&codec, aom_codec_av1_cx(), config,
                           in->bit_depth > 8 ? AOM_CODEC_USE_HIGHBITDEPTH : 0);
    if (error != AOM_CODEC_OK) return status_of(error);

    int packets = 0;
    int status = configure(&codec, in);
    if (status == ORACLE_OK)
        status = status_of(aom_codec_encode(&codec, image, 0, 1, 0));
    if (status == ORACLE_OK)
        status = take_packets(&codec, kind, data, size, &packets);
    /* Without a picture: that was the last one. */
    do {
        if (status == ORACLE_OK)
            status = status_of(aom_codec_encode(&codec, NULL, 0, 1, 0));
        if (status == ORACLE_OK)
            status = take_packets(&codec, kind, data, size, &packets);
    } while (status == ORACLE_OK && packets);
    aom_codec_destroy(&codec);

    if (status == ORACLE_OK && !*size) status = ORACLE_FAILED;
    if (status != ORACLE_OK) {
        free(*data);
        *data = NULL;
        *size = 0;
    }
    return status;
}

/* On success the caller frees `*data` with aom_oracle_shim_free(). Otherwise
 * `*data` is NULL. */
int aom_oracle_shim_encode(const OracleInput *const in, uint8_t **const data,
                           size_t *const size) {
    *data = NULL;
    *size = 0;

    aom_codec_iface_t *const iface = aom_codec_av1_cx();
    aom_codec_enc_cfg_t config;
    const aom_codec_err_t error = aom_codec_enc_config_default(
        iface, &config,
        in->two_passes ? AOM_USAGE_GOOD_QUALITY : AOM_USAGE_ALL_INTRA);
    if (error != AOM_CODEC_OK) return status_of(error);

    const int deep = in->bit_depth > 8;
    const int full_chroma = in->layout == 2;
    const int wide_chroma = in->layout == 3;
    config.g_w = in->width;
    config.g_h = in->height;
    config.g_limit = 1; /* writes the still-picture sequence header */
    config.g_threads = in->threads;
    config.g_profile = wide_chroma || in->bit_depth == 12 ? 2 : full_chroma;
    config.g_bit_depth = (aom_bit_depth_t) in->bit_depth;
    config.g_input_bit_depth = in->bit_depth;
    config.monochrome = in->layout == 0;
    config.rc_end_usage = AOM_Q;
    config.full_still_picture_hdr = in->full_header;
    if (in->superres_denominator) {
        config.rc_superres_mode = AOM_SUPERRES_FIXED;
        config.rc_superres_denominator = in->superres_denominator;
        config.rc_superres_kf_denominator = in->superres_denominator;
    }
    if (in->tile_width_count > MAX_TILE_WIDTHS ||
        in->tile_height_count > MAX_TILE_HEIGHTS)
        return ORACLE_REFUSED;
    config.tile_width_count = (int) in->tile_width_count;
    config.tile_height_count = (int) in->tile_height_count;
    for (uint32_t i = 0; i < in->tile_width_count; i++)
        config.tile_widths[i] = in->tile_widths[i];
    for (uint32_t i = 0; i < in->tile_height_count; i++)
        config.tile_heights[i] = in->tile_heights[i];

    aom_image_t image;
    aom_img_fmt_t format = full_chroma   ? AOM_IMG_FMT_I444
                           : wide_chroma ? AOM_IMG_FMT_I422
                                         : AOM_IMG_FMT_I420;
    if (deep) format |= AOM_IMG_FMT_HIGHBITDEPTH;
    /* As aom_image.h describes, the address of a buffer that is given later;
     * nothing reads it before the planes are set. */
    if (!aom_img_wrap(&image, format, in->width, in->height, 1,
                      (unsigned char *) 1))
        return ORACLE_REFUSED;
    image.img_data = NULL;
    image.bit_depth = in->bit_depth;
    image.monochrome = in->layout == 0;
    image.cp = (aom_color_primaries_t) in->primaries;
    image.tc = (aom_transfer_characteristics_t) in->transfer;
    image.mc = (aom_matrix_coefficients_t) in->matrix;
    image.range = in->full_range ? AOM_CR_FULL_RANGE : AOM_CR_STUDIO_RANGE;
    const int chroma_width =
        (int) (full_chroma ? in->width : (in->width + 1) / 2);
    for (int plane = 0; plane < 3; plane++) {
        /* The encoder copies the picture and writes nothing to it. */
        image.planes[plane] = (unsigned char *) in->planes[plane];
        image.stride[plane] =
            (plane ? chroma_width : (int) in->width) * (deep ? 2 : 1);
    }

    if (!in->two_passes)
        return run(in, &config, &image, AOM_CODEC_CX_FRAME_PKT, data, size);

    uint8_t *stats;
    size_t stats_size;
    config.g_pass = AOM_RC_FIRST_PASS;
    int status =
        run(in, &config, &image, AOM_CODEC_STATS_PKT, &stats, &stats_size);
    if (status != ORACLE_OK) return status;
    config.g_pass = AOM_RC_LAST_PASS;
    config.rc_twopass_stats_in.buf = stats;
    config.rc_twopass_stats_in.sz = stats_size;
    status = run(in, &config, &image, AOM_CODEC_CX_FRAME_PKT, data, size);
    free(stats);
    return status;
}
