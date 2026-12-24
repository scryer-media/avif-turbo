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
    /* 0: 4:0:0, 1: 4:2:0, 2: 4:4:4 */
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

/* Appends every packet the encoder has. */
static int take_packets(aom_codec_ctx_t *const codec, uint8_t **const data,
                        size_t *const size, int *const packets) {
    aom_codec_iter_t iter = NULL;
    const aom_codec_cx_pkt_t *packet;
    *packets = 0;
    while ((packet = aom_codec_get_cx_data(codec, &iter))) {
        *packets += 1;
        if (packet->kind != AOM_CODEC_CX_FRAME_PKT || !packet->data.frame.sz)
            continue;
        const size_t length = packet->data.frame.sz;
        if (length > SIZE_MAX - *size) return ORACLE_NO_MEMORY;
        uint8_t *const grown = realloc(*data, *size + length);
        if (!grown) return ORACLE_NO_MEMORY;
        memcpy(grown + *size, packet->data.frame.buf, length);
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
#undef SET
    return ORACLE_OK;
}

/* On success the caller frees `*data` with aom_oracle_shim_free(). Otherwise
 * `*data` is NULL. */
int aom_oracle_shim_encode(const OracleInput *const in, uint8_t **const data,
                           size_t *const size) {
    *data = NULL;
    *size = 0;

    aom_codec_iface_t *const iface = aom_codec_av1_cx();
    aom_codec_enc_cfg_t config;
    aom_codec_err_t error =
        aom_codec_enc_config_default(iface, &config, AOM_USAGE_ALL_INTRA);
    if (error != AOM_CODEC_OK) return status_of(error);

    const int deep = in->bit_depth > 8;
    const int full_chroma = in->layout == 2;
    config.g_w = in->width;
    config.g_h = in->height;
    config.g_limit = 1; /* writes the still-picture sequence header */
    config.g_threads = in->threads;
    config.g_profile = full_chroma;
    config.g_bit_depth = (aom_bit_depth_t) in->bit_depth;
    config.g_input_bit_depth = in->bit_depth;
    config.monochrome = in->layout == 0;
    config.rc_end_usage = AOM_Q;

    aom_image_t image;
    aom_img_fmt_t format = full_chroma ? AOM_IMG_FMT_I444 : AOM_IMG_FMT_I420;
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

    aom_codec_ctx_t codec;
    error = aom_codec_enc_init(&codec, iface, &config,
                               deep ? AOM_CODEC_USE_HIGHBITDEPTH : 0);
    if (error != AOM_CODEC_OK) return status_of(error);

    int packets = 0;
    int status = configure(&codec, in);
    if (status == ORACLE_OK)
        status = status_of(aom_codec_encode(&codec, &image, 0, 1, 0));
    if (status == ORACLE_OK)
        status = take_packets(&codec, data, size, &packets);
    /* Without a picture: that was the last one. */
    do {
        if (status == ORACLE_OK)
            status = status_of(aom_codec_encode(&codec, NULL, 0, 1, 0));
        if (status == ORACLE_OK)
            status = take_packets(&codec, data, size, &packets);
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
