//! The speeds that take more time than speed 4 for smaller files.
//!
//! Speed 3 screens as speed 4 does and then tries more. Speed 2 weighs every
//! candidate in full, and speed 1 is the same.

use rav1e::prelude::{ChromaSampling, ScreeningSettings};

use super::{
    screening::{self, SPLIT_PIXELS},
    still::{Format, StillRole},
};

/// The screened search at speed 3, for a picture of so many pixels.
///
/// A picture that speed 4 splits to 4x4 is searched as at speed 4: more modes
/// save it less than 1% for a third more time. A larger one has blocks of 4x4
/// too, and more modes transformed, which save 1% to 3% for about half as much
/// time again.
pub(super) fn screening(speed: u8, pixels: usize, format: Format) -> Option<ScreeningSettings> {
    if speed != 3 {
        return None;
    }
    let mut s = screening::screening(4, pixels, format)?;
    if pixels > SPLIT_PIXELS && matches!(format.role, StillRole::ColorPicture) {
        s.luma_modes = 5;
        s.chroma_modes = 7;
        // The blocks of 4x4 of subsampled chroma are not screened.
        if !matches!(
            format.chroma_sampling,
            ChromaSampling::Cs420 | ChromaSampling::Cs422
        ) {
            s.split_8x8 = Some(28);
        }
    }
    Some(s)
}

/// How much rate counts against distortion, over what the quantizer asks for.
///
/// This search finds so many ways to spend a bit that a colour picture is
/// smaller at the same score when each has to earn more.
pub(super) fn rate_weight(speed: u8, format: Format) -> f32 {
    if speed <= 2 && matches!(format.role, StillRole::ColorPicture) {
        1.35
    } else {
        1.
    }
}
