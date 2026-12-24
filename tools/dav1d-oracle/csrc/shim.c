/* The calls src/lib.rs makes. They keep dav1d's own structures out of the
 * Rust side, so a new dav1d cannot disagree with a hand-written copy of
 * their layout. Compiled with the same renaming as dav1d (see build.rs). */
#include "config.h"

#include <errno.h>
#include <stdint.h>
#include <stdlib.h>

#include "dav1d/dav1d.h"

/* Mirrors `Status` in src/lib.rs. */
enum {
    ORACLE_OK = 0,
    ORACLE_NO_PICTURE = 1,
    ORACLE_INVALID = 2,
    ORACLE_NO_MEMORY = 3,
    ORACLE_TOO_LARGE = 4,
    ORACLE_UNSUPPORTED = 5,
    ORACLE_OTHER = 6,
};

/* Mirrors `RawPicture` in src/lib.rs. */
typedef struct {
    Dav1dPicture *handle;
    const uint8_t *data[3];
    ptrdiff_t stride[2];
    int32_t width;
    int32_t height;
    int32_t layout;
    int32_t bit_depth;
    int32_t primaries;
    int32_t transfer;
    int32_t matrix;
    int32_t full_range;
    /* Columns and rows: how many, and as the powers of two coded. */
    int32_t tiles[2];
    int32_t tiles_log2[2];
} OraclePicture;

int dav1d_shim_decode(const uint8_t *data, size_t size, int threads,
                      int apply_grain, unsigned frame_size_limit,
                      OraclePicture *out);
void dav1d_shim_release(Dav1dPicture *picture);
int dav1d_shim_has_assembly(void);

int dav1d_shim_has_assembly(void) {
    return HAVE_ASM;
}

/* The caller keeps the data alive, and the decoder is closed before the call
 * returns. */
static void keep_data(const uint8_t *const data, void *const cookie) {
    (void) data;
    (void) cookie;
}

static int status_of(const int res) {
    switch (res) {
    case DAV1D_ERR(EINVAL): return ORACLE_INVALID;
    case DAV1D_ERR(ENOMEM): return ORACLE_NO_MEMORY;
    case DAV1D_ERR(ERANGE): return ORACLE_TOO_LARGE;
    case DAV1D_ERR(ENOPROTOOPT): return ORACLE_UNSUPPORTED;
    default: return ORACLE_OTHER;
    }
}

static int first_picture(Dav1dContext *const c, const uint8_t *const data,
                         const size_t size, Dav1dPicture *const picture)
{
    Dav1dData input = { 0 };
    int res = dav1d_data_wrap(&input, data, size, keep_data, NULL);
    if (res < 0) return status_of(res);

    int status;
    int idle = 0;
    for (;;) {
        if (input.sz) {
            res = dav1d_send_data(c, &input);
            if (res < 0 && res != DAV1D_ERR(EAGAIN)) {
                status = status_of(res);
                break;
            }
        }
        const int all_sent = !input.sz;
        res = dav1d_get_picture(c, picture);
        if (res >= 0) {
            status = ORACLE_OK;
            break;
        }
        if (res != DAV1D_ERR(EAGAIN)) {
            status = status_of(res);
            break;
        }
        /* The first request after the last byte may only tell the decoder to
         * drain; the one after that has everything there is. */
        if (all_sent && ++idle == 2) {
            status = ORACLE_NO_PICTURE;
            break;
        }
    }
    if (input.sz) dav1d_data_unref(&input);
    return status;
}

int dav1d_shim_decode(const uint8_t *const data, const size_t size,
                      const int threads, const int apply_grain,
                      const unsigned frame_size_limit, OraclePicture *const out)
{
    Dav1dSettings settings;
    dav1d_default_settings(&settings);
    settings.n_threads = threads;
    settings.max_frame_delay = 1;
    settings.apply_grain = apply_grain;
    settings.frame_size_limit = frame_size_limit;

    Dav1dPicture *const picture = calloc(1, sizeof(*picture));
    if (!picture) return ORACLE_NO_MEMORY;
    Dav1dContext *c = NULL;
    const int res = dav1d_open(&c, &settings);
    if (res < 0) {
        free(picture);
        return status_of(res);
    }
    const int status = first_picture(c, data, size, picture);
    /* The picture holds its own references and outlives the decoder. */
    dav1d_close(&c);
    if (status != ORACLE_OK) {
        free(picture);
        return status;
    }

    out->handle = picture;
    for (int i = 0; i < 3; i++) out->data[i] = picture->data[i];
    for (int i = 0; i < 2; i++) out->stride[i] = picture->stride[i];
    out->width = picture->p.w;
    out->height = picture->p.h;
    out->layout = picture->p.layout;
    out->bit_depth = picture->p.bpc;
    out->primaries = picture->seq_hdr->pri;
    out->transfer = picture->seq_hdr->trc;
    out->matrix = picture->seq_hdr->mtrx;
    out->full_range = picture->seq_hdr->color_range;
    out->tiles[0] = picture->frame_hdr->tiling.cols;
    out->tiles[1] = picture->frame_hdr->tiling.rows;
    out->tiles_log2[0] = picture->frame_hdr->tiling.log2_cols;
    out->tiles_log2[1] = picture->frame_hdr->tiling.log2_rows;
    return ORACLE_OK;
}

void dav1d_shim_release(Dav1dPicture *const picture) {
    dav1d_picture_unref(picture);
    free(picture);
}
