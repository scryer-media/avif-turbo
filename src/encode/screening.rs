//! What the screened search tries at each speed, which stills have their
//! quantizer weighted, and how fine that quantizer is.

use rav1e::prelude::{ChromaSampling, ScreeningSettings};

use super::still::{Format, StillRole};

/// The most pixels of a picture whose 8x8 blocks speeds 5 and 6 try to split:
/// a poster 500 samples wide is one.
///
/// Blocks of 4x4 save posters 250 and 500 samples wide 6% and 3%, and larger
/// pictures about 1%, for up to twice the time.
const SPLIT_PIXELS: usize = 512 * 768;

/// The same for speed 7: a poster 250 samples wide is one.
const FAST_SPLIT_PIXELS: usize = 400 * 300;

/// The screened search at `speed`, where that decides the blocks, for a
/// picture of so many pixels.
pub(super) fn screening(speed: u8, pixels: usize, format: Format) -> Option<ScreeningSettings> {
    let common = ScreeningSettings::default();
    let mut s = match speed {
        4 => ScreeningSettings {
            luma_modes: 4,
            luma_window: 1.12,
            turned_modes: 2,
            every_transform: true,
            min_coefficients: 0.,
            chroma_modes: 3,
            more_chroma_modes: true,
            split_8x8: Some(16),
            level_choice: 0.5,
            flat_16x16: 0.02,
            contrast: 4.,
            ..common
        },
        5 => ScreeningSettings {
            luma_modes: 3,
            luma_window: 1.12,
            turned_modes: 2,
            every_transform: true,
            chroma_modes: 2,
            more_chroma_modes: true,
            level_choice: 0.5,
            flat_16x16: 0.02,
            contrast: 4.,
            ..common
        },
        6 => common,
        7 => ScreeningSettings {
            luma_modes: 1,
            contrast: 2.,
            ..common
        },
        _ => return None,
    };
    match speed {
        5 if pixels <= SPLIT_PIXELS => {
            s.split_8x8 = Some(16);
            s.level_choice = 0.;
        }
        6 if pixels <= SPLIT_PIXELS => {
            s.split_8x8 = Some(20);
            s.few_4x4_modes = true;
            s.every_transform = true;
        }
        7 if pixels <= FAST_SPLIT_PIXELS => {
            s.split_8x8 = Some(32);
            s.few_4x4_modes = true;
        }
        _ => {}
    }
    if matches!(format.role, StillRole::AlphaPlane) {
        // A mask is flat but for its edges, and an error at an edge shows
        // against every background: all its blocks may be split, and an
        // error that one sample carries alone weighs more.
        s.every_transform = true;
        s.min_coefficients = 0.;
        s.split_8x8 = Some(0);
        s.few_4x4_modes = false;
        s.contrast = 1.;
        s.excess_weight = 16.;
    } else if matches!(
        format.chroma_sampling,
        ChromaSampling::Cs420 | ChromaSampling::Cs422
    ) {
        // The screened search leaves these blocks of 4x4 to the full one.
        // They save pictures of this size 1% to 2% at 4:2:0, for a quarter
        // more time at speed 4 and nearly twice the time at speed 6.
        s.split_8x8 = (speed == 4 && pixels <= SPLIT_PIXELS).then_some(32);
    }
    Some(s)
}

/// Whether the quantizer of a still is weighted for the eye: by a matrix for
/// each plane, and with the DC of chroma as fine as that of luma. An alpha
/// plane is not looked at, so it keeps an even step.
pub(super) fn weighted_quantizer(speed: u8, role: StillRole) -> bool {
    speed >= 4 && matches!(role, StillRole::ColorPicture)
}

/// How much finer the quantizer of a weighted still is, by the quantizer its
/// quality number stands for.
///
/// Weighting takes from what the eye sees least, but at one quantizer it
/// takes something. These steps give it back: a quality number means the
/// same mean SSIMULACRA2 score as without the weighting and the screened
/// search. The bend is at quality 80, below which that search kept to blocks
/// of 16x16.
const FINER: [(f32, f32); 9] = [
    (0., 0.),
    (33., 2.5),
    (66., 5.),
    (99., 3.4),
    (121., 4.4),
    (134., 5.4),
    (147., 3.4),
    (160., 3.),
    (255., 0.),
];

/// What speed 4, which drops coefficients in pictures of any size, adds.
const FINER_AT_4: f32 = 0.8;

/// The same for a mask, whose blocks are screened but whose steps are even.
const FINER_MASK: f32 = 10.;

/// The quantizer of a still whose quality number stands for `quantizer`.
pub(super) fn fitted_quantizer(quantizer: u8, speed: u8, role: StillRole) -> u8 {
    let q = f32::from(quantizer);
    let finer = if weighted_quantizer(speed, role) {
        FINER.windows(2).find(|w| q <= w[1].0).map_or(0., |w| {
            let ((from, a), (to, b)) = (w[0], w[1]);
            a + (b - a) * (q - from) / (to - from)
        }) + if speed == 4 {
            FINER_AT_4.min(q / 2.)
        } else {
            0.
        }
    } else if (4..=7).contains(&speed) {
        FINER_MASK.min(q / 2.)
    } else {
        0.
    };
    (q - finer).round() as u8
}

#[cfg(test)]
mod tests {
    use super::{StillRole, fitted_quantizer};

    #[test]
    fn a_finer_quantizer_keeps_the_order_of_qualities() {
        for role in [StillRole::ColorPicture, StillRole::AlphaPlane] {
            for speed in 1..=10 {
                let fitted = (0..=255).map(|q| fitted_quantizer(q, speed, role));
                assert!(fitted.clone().is_sorted(), "speed {speed}");
                assert!(fitted.zip(0..=255).all(|(f, q)| f <= q && q - f <= 10));
                assert_eq!(fitted_quantizer(0, speed, role), 0);
            }
        }
    }
}
