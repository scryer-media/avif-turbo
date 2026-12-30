//! What the screened search tries at each speed, which stills have their
//! quantizer weighted, and how that quantizer is fitted to the picture.

use crate::av1::enc::prelude::{ChromaSampling, QuantizerFit, ScreeningSettings, Texture};

use super::{
    slow,
    still::{Format, StillRole},
};

/// The most pixels of a picture whose 8x8 blocks speeds 4 to 6 try to split:
/// a poster 500 samples wide is one.
///
/// Blocks of 4x4 save posters 250 and 500 samples wide 6% and 3%, and larger
/// pictures about 1%, for up to twice the time.
pub(super) const SPLIT_PIXELS: usize = 512 * 768;

/// The same for speed 7: a poster 250 samples wide is one.
const FAST_SPLIT_PIXELS: usize = 400 * 300;

/// The screened search at `speed`, where that decides the blocks, for a
/// picture of so many pixels.
pub(super) fn screening(speed: u8, pixels: usize, format: Format) -> Option<ScreeningSettings> {
    let common = ScreeningSettings::default();
    let mut s = match speed {
        4 => ScreeningSettings {
            luma_modes: 4,
            luma_window: 1.2,
            turned_modes: 2,
            every_transform: true,
            min_coefficients: 0.,
            chroma_modes: 3,
            more_chroma_modes: true,
            level_choice: 0.5,
            flat_16x16: 0.,
            contrast: f32::INFINITY,
            ..common
        },
        5 => ScreeningSettings {
            more_chroma_modes: true,
            level_choice: 0.5,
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
        4 if pixels <= SPLIT_PIXELS => {
            s.split_8x8 = Some(16);
            s.luma_window = 1.12;
            s.transform_window = Some(1.15);
            s.contrast = 8.;
        }
        5 | 6 if pixels <= SPLIT_PIXELS => {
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
    // Smaller transforms follow an edge or a texture that the mode of the block
    // still predicts. What they cost also tells which blocks not to divide.
    if matches!(speed, 6 | 7) && pixels <= SPLIT_PIXELS {
        s.split_transforms = Some(16);
        s.divide_within = 1.;
    }
    if matches!(format.role, StillRole::AlphaPlane) {
        // A mask is flat but for its edges, and an error at an edge shows
        // against every background: all its blocks may be split, and an
        // error that one sample carries alone weighs more.
        s.every_transform = true;
        s.min_coefficients = 0.;
        s.split_8x8 = Some(0);
        s.split_transforms = None;
        s.divide_within = f32::INFINITY;
        s.few_4x4_modes = false;
        s.transform_window = None;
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
/// plane is not looked at, so it keeps an even step, and so does a picture that
/// is coded for squared error.
pub(super) fn weighted_quantizer(speed: u8, format: Format) -> bool {
    speed >= 1 && matches!(format.role, StillRole::ColorPicture) && !slow::for_error(format)
}

/// How much finer the quantizer of a weighted still is, by the quantizer its
/// quality number stands for: in any picture, and what is added in one that
/// is [`smooth`](Texture::smooth) all over and in one whose
/// [`grain`](Texture::grain) counts in full.
///
/// With one quantizer for all of them, the search and the weighting move a
/// picture's score by up to ten points either way, down where film grain is
/// lost and up where there are slopes. These steps take that back: a quality
/// number means the same mean SSIMULACRA2 score, for each kind of picture, as
/// without the two.
const FINER: [Finer; 12] = [
    (0., [0., 0., 0.]),
    (33., [3.7, -4., -2.4]),
    (66., [6., -6.5, -4.1]),
    (99., [6.5, -7.8, -4.5]),
    (121., [5.9, -7.2, -1.8]),
    (128., [5.4, -5.1, 3.4]),
    (134., [4.6, -3.2, 8.2]),
    (140., [3.8, -2.8, 11.]),
    (147., [2.9, -2.5, 11.7]),
    (159., [1.4, -0.6, 11.6]),
    (172., [1.8, -2.4, 9.5]),
    (255., [0., 0., 0.]),
];

/// The same at speed 10.
const FINER_FASTEST: [Finer; 12] = [
    (0., [0., 0., 0.]),
    (33., [3.7, -4., -2.4]),
    (66., [6., -6.5, -4.1]),
    (99., [6.5, -7.8, -4.5]),
    (121., [4.7, -4.2, 3.3]),
    (128., [6.5, -5.1, 4.7]),
    (134., [5.7, -3., 6.5]),
    (140., [4.1, -1., 8.6]),
    (147., [3.7, -1.5, 8.5]),
    (159., [3., -0.5, 8.7]),
    (172., [2.5, 0., 8.5]),
    (255., [0., 0., 0.]),
];

/// The share of a picture that is grain at which half of what grain adds is
/// added. A score falls about as far with grain on a third of the picture as
/// with grain all over.
const HALF_GRAIN: f32 = 0.1;

type Finer = (f32, [f32; 3]);

/// What each speed from 2 on adds to that, and 1 as 2: at quality 50, at 75,
/// and from 80 on.
const FINER_AT: [[f32; 3]; 9] = [
    [-0.6, -0.7, 0.2],
    [-0.6, -0.7, 0.2],
    [-0.6, -0.7, 0.2],
    [-1., -1., -1.5],
    [0., 0., 0.],
    [0., 0., 0.],
    [-0.2, -0.2, 0.],
    [-0.6, -1.5, -0.7],
    [0., 0., 0.],
];

/// What speeds 1 to 5 add to that again: from quality 85 up, and from quality
/// 70 down, with a slope between. They give the superblocks that vary little
/// a finer quantizer, which moves the score of a quality number up at 85 and
/// down at 70. This takes it back, on four pictures of 6 to 8 megapixels.
const FINER_BOOSTED: [f32; 2] = [-2., 2.];

/// The quantizers that qualities 85 and 70 stand for.
const BOOSTED_BETWEEN: [f32; 2] = [99., 134.];

/// How much coarser the quantizer is at speeds 1 and 2 than it would be, by
/// the quantizer the quality number stands for.
///
/// A bit counts for less at those speeds (`SpeedSettings::key_frame_lambda`), so the
/// same quantizer keeps more detail in a larger file. These steps keep the
/// size a quality number gives within a few percent of what it was on four
/// pictures of 6 to 8 megapixels.
const COARSER: [(f32, f32); 6] = [
    (0., 0.),
    (33., 0.),
    (66., 2.),
    (128., 4.),
    (210., 6.),
    (255., 0.),
];

/// How much finer the quantizer of a mask is at the speeds that do not try
/// every way to code a block. Its steps are even, and at quality 85 no sample
/// of it may be off by more than 24.
const FINER_MASK: f32 = 10.;

/// What [`COARSER`] gives at `q`.
fn coarser(q: f32) -> f32 {
    COARSER.windows(2).find(|w| q <= w[1].0).map_or(0., |w| {
        let ((from, a), (to, b)) = (w[0], w[1]);
        a + (b - a) * (q - from) / (to - from)
    })
}

/// The quantizer of a weighted still of this texture whose quality number
/// stands for `quantizer`.
fn fitted_quantizer(quantizer: u8, texture: Texture, speed: u8) -> u8 {
    let q = f32::from(quantizer);
    let finer = if speed < 10 { &FINER } else { &FINER_FASTEST };
    let Some(between) = finer.windows(2).find(|w| q <= w[1].0) else {
        return quantizer;
    };
    let ((from, a), (to, b)) = (between[0], between[1]);
    let at = |i: usize| a[i] + (b[i] - a[i]) * (q - from) / (to - from);
    let [low, middle, high] = FINER_AT[usize::from(speed.clamp(2, 10) - 2)];
    let boosted = if speed <= 5 {
        let [fine, coarse] = BOOSTED_BETWEEN;
        let [high, low] = FINER_BOOSTED;
        high + (low - high) * ((q - fine) / (coarse - fine)).clamp(0., 1.)
    } else {
        0.
    };
    let more = high
        + (middle - high) * ((q - 121.) / 7.).clamp(0., 1.)
        + (low - middle) * ((q - 128.) / 31.).clamp(0., 1.)
        + boosted;
    let grain = texture.grain / (texture.grain + HALF_GRAIN);
    let finer = at(0) + at(1) * texture.smooth + at(2) * grain + more.clamp(-q / 10., q / 10.);
    let coarser = if speed <= 2 { coarser(q) } else { 0. };
    // Zero would be lossless.
    (q - finer + coarser).round().clamp(q.min(1.), 255.) as u8
}

/// How the quantizer of a still is fitted to its picture, where it is.
pub(super) fn quantizer_fit(speed: u8, format: Format) -> Option<QuantizerFit> {
    if !weighted_quantizer(speed, format) {
        return None;
    }
    Some(match speed {
        1 => |quantizer, texture| fitted_quantizer(quantizer, texture, 1),
        2 => |quantizer, texture| fitted_quantizer(quantizer, texture, 2),
        3 => |quantizer, texture| fitted_quantizer(quantizer, texture, 3),
        4 => |quantizer, texture| fitted_quantizer(quantizer, texture, 4),
        5 => |quantizer, texture| fitted_quantizer(quantizer, texture, 5),
        6 => |quantizer, texture| fitted_quantizer(quantizer, texture, 6),
        7 => |quantizer, texture| fitted_quantizer(quantizer, texture, 7),
        8 => |quantizer, texture| fitted_quantizer(quantizer, texture, 8),
        9 => |quantizer, texture| fitted_quantizer(quantizer, texture, 9),
        _ => |quantizer, texture| fitted_quantizer(quantizer, texture, 10),
    })
}

/// The quantizer to encode with, before it is fitted to the picture.
pub(super) fn base_quantizer(quantizer: u8, speed: u8, role: StillRole) -> u8 {
    if speed >= 3 && matches!(role, StillRole::AlphaPlane) {
        let q = f32::from(quantizer);
        return (q - FINER_MASK.min(q / 2.)).round() as u8;
    }
    quantizer
}

#[cfg(test)]
mod tests {
    use super::{StillRole, base_quantizer, coarser, fitted_quantizer};
    use crate::av1::enc::prelude::Texture;

    #[test]
    fn a_fitted_quantizer_keeps_the_order_of_qualities() {
        for speed in 1..=10 {
            for (grain, smooth) in [(0., 0.), (1., 0.), (0., 1.), (0.5, 0.5)] {
                let texture = Texture { grain, smooth };
                let fitted = (0..=255).map(|q| fitted_quantizer(q, texture, speed));
                assert!(fitted.clone().is_sorted(), "speed {speed}, {texture:?}");
                assert!(fitted.zip(0..=255u8).all(|(f, q)| f.abs_diff(q) <= 16));
                assert_eq!(fitted_quantizer(0, texture, speed), 0);
                assert_ne!(fitted_quantizer(1, texture, speed), 0);
            }
        }
    }

    #[test]
    fn speeds_1_and_2_have_a_coarser_quantizer() {
        for q in 0..=255 {
            let by = coarser(f32::from(q as u8));
            assert!((0. ..=6.).contains(&by), "{q}: {by}");
        }
        // That of quality 75.
        assert_eq!(coarser(128.), 4.);
    }

    #[test]
    fn speeds_1_to_5_move_the_quantizer_for_the_boost() {
        let texture = Texture {
            grain: 0.2,
            smooth: 0.3,
        };
        let of = |speed, q| i16::from(fitted_quantizer(q, texture, speed));
        // Speeds 1 and 2 have one fit. Speed 6 has that of speed 5 without it,
        // but for what `FINER_AT` has between them.
        for q in [60, 99, 134, 200] {
            assert_eq!(of(2, q), of(1, q), "{q}");
        }
        assert_eq!(of(6, 99) - of(5, 99), -3);
    }

    #[test]
    fn a_mask_has_a_finer_quantizer() {
        for speed in 1..=10 {
            let fitted = (0..=255).map(|q| base_quantizer(q, speed, StillRole::AlphaPlane));
            assert!(fitted.clone().is_sorted(), "speed {speed}");
            assert!(fitted.zip(0..=255).all(|(f, q)| f <= q && q - f <= 10));
            let finer = base_quantizer(99, speed, StillRole::AlphaPlane) < 99;
            assert_eq!(finer, speed >= 3, "speed {speed}");
            assert_eq!(base_quantizer(0, speed, StillRole::AlphaPlane), 0);
        }
    }
}
