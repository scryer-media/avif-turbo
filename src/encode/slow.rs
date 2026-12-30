//! The speeds that take more time than speed 4 for smaller files.
//!
//! Speed 3 screens as speed 4 does and then tries more. Speed 2 weighs
//! candidates in full, with what libaom leaves out left out and with the
//! settings SVT-AV1-HDR has for how a still picture looks. Speed 1 does that
//! with levels chosen by what they cost, with filtered prediction, with blocks
//! of every shape and with the picture restored after CDEF.
//!
//! What costs no time is here for every speed: the quantizers of chroma, and
//! the finer quantizer of superblocks that vary little.

use crate::av1::enc::prelude::{ChromaSampling, ScreeningSettings};

use super::{
    screening::{self, SPLIT_PIXELS},
    still::{Format, StillRole},
};

/// The most pixels of a picture whose 16x16 blocks speed 3 leaves whole or
/// splits in four: a poster 250 samples wide is one. Halves of them save
/// larger pictures 0.4% to 1%, and smaller ones nothing.
const WHOLE_16X16_PIXELS: usize = 400 * 300;

/// The most pixels of a picture whose 8x8 blocks speed 3 halves: a backdrop
/// 1280 samples wide is one. Larger pictures save less than 0.5% by it.
const HALVED_8X8_PIXELS: usize = 2_000_000;

/// The screened search at speed 3, for a picture of so many pixels.
///
/// It is that of speed 4 with blocks divided further, in halves and in
/// smaller transform blocks. A larger picture has blocks of 4x4 too, which
/// speed 4 gives to small ones only, and more modes transformed.
pub(super) fn screening(speed: u8, pixels: usize, format: Format) -> Option<ScreeningSettings> {
    if speed != 3 {
        return None;
    }
    let mut s = screening::screening(4, pixels, format)?;
    if !matches!(format.role, StillRole::ColorPicture) {
        return Some(s);
    }
    s.split_transforms = Some(8);
    if pixels <= HALVED_8X8_PIXELS {
        s.halve_8x8 = Some(16);
    }
    if pixels > WHOLE_16X16_PIXELS {
        s.halve_16x16 = Some(16);
    }
    if pixels > SPLIT_PIXELS {
        s.luma_modes = 5;
        s.chroma_modes = 7;
        // The blocks of 4x4 of subsampled chroma are not screened.
        if !subsampled(format) {
            s.split_8x8 = Some(28);
        }
    }
    Some(s)
}

fn subsampled(format: Format) -> bool {
    matches!(
        format.chroma_sampling,
        ChromaSampling::Cs420 | ChromaSampling::Cs422
    )
}

/// How much rate counts against distortion, over what the quantizer asks for.
///
/// This search finds so many ways to spend a bit that a colour picture is
/// smaller at the same score when each has to earn more.
pub(super) fn rate_weight(speed: u8, format: Format) -> f32 {
    if full(speed, format) { 1.35 } else { 1. }
}

/// How much a bit counts when the levels of a colour picture are chosen, as a
/// factor of lambda, or zero where they are only rounded. It is what speeds 4
/// and 5 use, which choose the levels of the best candidate only. Speed 1
/// chooses those of every candidate, which takes time.
pub(super) fn level_choice(speed: u8, format: Format) -> f32 {
    if speed <= 1 && matches!(format.role, StillRole::ColorPicture) {
        0.5
    } else {
        0.
    }
}

/// Whether the luma of a block may be predicted by a filter. A picture that
/// allows it says of every block of DC prediction whether it is.
pub(super) fn filter_intra(speed: u8, format: Format) -> bool {
    speed <= 1 && matches!(format.role, StillRole::ColorPicture)
}

/// Whether the speed is one of the two that weigh candidates in full, for a
/// colour picture. An alpha plane has none of what follows.
fn full(speed: u8, format: Format) -> bool {
    speed <= 2 && matches!(format.role, StillRole::ColorPicture)
}

/// Whether a colour picture is coded for how it looks.
fn for_looks(format: Format) -> bool {
    matches!(format.role, StillRole::ColorPicture) && !format.for_error
}

/// Whether a picture is coded for the least squared error, as libaom codes a
/// still that it tunes for PSNR. Every way to search stays, and what trades
/// error for looks goes: how activity, texture and variance weigh, the
/// quantizer matrices, the quantizers that differ between planes, and how the
/// quantizer is fitted to the picture. [`Tune::Psnr`](crate::Tune::Psnr) asks
/// for it, at any speed, for colour.
// libaom at ff56526e: av1_cx_iface.c, the defaults of all-intra usage
pub(super) fn for_error(format: Format) -> bool {
    matches!(format.role, StillRole::ColorPicture) && format.for_error
}

/// How much texture that is lost or added counts against a block. The samples
/// of alpha have none to keep.
pub(super) fn ac_bias(speed: u8, format: Format) -> f32 {
    if speed <= 2 && for_looks(format) {
        1.
    } else {
        0.
    }
}

/// How readily one level of a luma block is raised to keep its texture.
pub(super) fn noise_norm(speed: u8, format: Format) -> u8 {
    if speed <= 2 && for_looks(format) {
        1
    } else {
        0
    }
}

/// How sharp the deblocking filter may be told to leave edges.
pub(super) fn deblock_sharpness(speed: u8, format: Format) -> u8 {
    if speed <= 2 && for_looks(format) {
        7
    } else {
        0
    }
}

/// Whether the quantizers of chroma are those SVT-AV1-HDR has for stills. They
/// take no time, and files are 1% smaller at the same score at every speed.
pub(super) fn chroma_offsets(format: Format) -> bool {
    for_looks(format)
}

/// The slowest speed that gives the superblocks that vary little a finer
/// quantizer. It takes no time either, and saves 1% to 2% up to here; the
/// faster speeds gain nothing by it or lose.
const VARIANCE_BOOST_SPEED: u8 = 5;

/// How much finer the quantizer of a superblock that varies little is.
pub(super) fn variance_boost(speed: u8, format: Format) -> u8 {
    if speed <= VARIANCE_BOOST_SPEED && for_looks(format) {
        1
    } else {
        0
    }
}

/// Whether each transform block of a block has a transform type of its own.
pub(super) fn tx_type_per_block(speed: u8, format: Format) -> bool {
    full(speed, format)
}

/// Whether the full search leaves out what libaom leaves out at its slowest
/// setting for stills: modes by the gradients of the source and by how well
/// they predict, transform types, sizes and blocks, and the choice of levels
/// where the prediction is far off.
pub(super) fn pruned_search(speed: u8, format: Format) -> bool {
    full(speed, format)
}

/// Whether the smallest blocks of a colour picture that is searched so are
/// those of 8x8, as libaom has it from this size on at the same setting.
// libaom at ff56526e: set_allintra_speed_feature_framesize_dependent,
// is_4k_or_larger
pub(super) fn whole_8x8(width: usize, height: usize) -> bool {
    width.min(height) >= 2160
}

/// Whether the full search weighs luma at every angle of every mode, and then
/// chroma at every angle of every mode, whatever that of luma is.
pub(super) fn wide_mode_search(speed: u8, format: Format) -> bool {
    full(speed, format)
}

/// Whether each of those angles of luma has the transform that goes with its
/// own prediction, and not that of its mode.
pub(super) fn angle_transforms(speed: u8, format: Format) -> bool {
    full(speed, format)
}

/// Whether a bit counts as much as in libaom tuned for squared error, both
/// between modes and between levels. It takes the place of [`rate_weight`] and
/// of the factor of [`level_choice`], which are for how a picture looks.
pub(super) fn key_frame_lambda(speed: u8, format: Format) -> bool {
    full(speed, format)
}

/// Whether that search ranks the modes of chroma by how well they predict, and
/// weighs only the best few.
pub(super) fn ranked_chroma_modes(speed: u8, format: Format) -> bool {
    wide_mode_search(speed, format)
}

/// Whether how much of its luma a chroma plane is predicted from is chosen by
/// what coding it costs, and not by the error of the prediction alone.
pub(super) fn cfl_by_cost(speed: u8, format: Format) -> bool {
    full(speed, format)
}

/// Whether blocks are divided in every shape there is. It takes a third of the
/// time of speed 1 and saves under 1%, so speed 2 does without.
pub(super) fn extended_partitions(speed: u8, format: Format) -> bool {
    speed <= 1 && matches!(format.role, StillRole::ColorPicture)
}

/// Whether each block is searched with what is left of the best partition so
/// far, and given up once it costs more.
pub(super) fn bounded_blocks(speed: u8, format: Format) -> bool {
    wide_mode_search(speed, format)
}

/// Whether partitions are left out that the costs of others speak against.
pub(super) fn partitions_by_costs(speed: u8, format: Format) -> bool {
    pruned_search(speed, format)
}

/// Whether the strengths of CDEF are chosen by the error each leaves. The
/// colour is then held as a whole, and not a row of tiles at a time, which is
/// why speed 2 does without.
pub(super) fn cdef_search(speed: u8, format: Format) -> bool {
    speed <= 1 && matches!(format.role, StillRole::ColorPicture)
}

/// Whether the picture is restored after CDEF, with filters that are chosen by
/// the error each leaves. It is held as a whole for that too.
pub(super) fn loop_restoration(speed: u8, format: Format) -> bool {
    speed <= 1 && matches!(format.role, StillRole::ColorPicture)
}

/// Whether the size of the units it is restored in follows from statistics, so
/// that only units of that size are filtered to choose from.
pub(super) fn restoration_by_stats(speed: u8, format: Format) -> bool {
    loop_restoration(speed, format)
}
