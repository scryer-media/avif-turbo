//! Settings that depend on the size of the picture.

use crate::av1::enc::prelude::{BlockSize, SegmentationLevel, SpeedSettings};

use super::{
    screening::screening,
    slow,
    still::{Format, StillRole},
};

/// `settings`, which are those of `speed` for any size, for a picture of this
/// one.
pub(super) fn for_size(
    mut settings: SpeedSettings,
    speed: u8,
    width: usize,
    height: usize,
    format: Format,
) -> SpeedSettings {
    let pixels = width * height;
    settings.screening =
        screening(speed, pixels, format).or_else(|| slow::screening(speed, pixels, format));
    settings.cdef_search = slow::cdef_search(speed, format);
    settings.loop_restoration = slow::loop_restoration(speed, format);
    settings.restoration_by_stats = slow::restoration_by_stats(speed, format);
    settings.transform.tx_type_per_block = slow::tx_type_per_block(speed, format);
    settings.partition.extended = slow::extended_partitions(speed, format);
    settings.partition.bounded_blocks = slow::bounded_blocks(speed, format);
    settings.partition.prune_by_costs = slow::partitions_by_costs(speed, format);
    let pruned = slow::pruned_search(speed, format);
    settings.prediction.prune_modes_by_gradient = pruned;
    settings.prediction.prune_modes_by_model = pruned;
    settings.prediction.wide_mode_search = slow::wide_mode_search(speed, format);
    settings.prediction.angle_transforms = slow::angle_transforms(speed, format);
    settings.prediction.rank_chroma_modes = slow::ranked_chroma_modes(speed, format);
    settings.prediction.cfl_by_cost = slow::cfl_by_cost(speed, format);
    settings.transform.reduced_intra_types = pruned;
    settings.transform.fewer_square_sizes = pruned;
    settings.transform.bound_tx_blocks = pruned;
    settings.transform.plain_levels_far_off = pruned;
    if pruned && slow::whole_8x8(width, height) {
        settings.partition.partition_range.min = BlockSize::BLOCK_8X8;
    }
    settings.rate_weight = slow::rate_weight(speed, format);
    settings.key_frame_lambda = slow::key_frame_lambda(speed, format);
    settings.transform.level_choice = slow::level_choice(speed, format);
    settings.prediction.filter_intra = slow::filter_intra(speed, format);
    settings.ac_bias = slow::ac_bias(speed, format);
    settings.transform.noise_norm = slow::noise_norm(speed, format);
    settings.deblock_sharpness = slow::deblock_sharpness(speed, format);
    settings.chroma_offsets = slow::chroma_offsets(format);
    settings.variance_boost = slow::variance_boost(speed, format);
    settings.segment_slack = segment_slack(speed, format);
    if slow::for_error(format) {
        // Segments would have quantizers of their own by the activity in them.
        settings.segmentation = SegmentationLevel::Disabled;
        // The searches compare samples. The tuning for looks always does.
        settings.transform.tx_domain_distortion = false;
        // It is off at low qualities otherwise. libaom has it at all of them.
        settings.cdef = true;
    }
    super::direct::for_size(&mut settings, speed, pixels, format);
    settings
}

/// A block of a colour picture is coded with its neighbours' step when its own
/// is this near. What names the step takes 1% to 2% of a file, and this saves
/// some of that at the same score for no time.
fn segment_slack(speed: u8, format: Format) -> f32 {
    if speed >= 4 && matches!(format.role, StillRole::ColorPicture) {
        1.05
    } else {
        1.
    }
}

#[cfg(test)]
mod tests {
    use crate::av1::enc::prelude::{BlockSize, ChromaSampling, SegmentationLevel};

    use super::{
        super::tuning::{quality_to_quantizer, speed_settings},
        Format, StillRole, for_size,
    };

    fn settings(speed: u8, width: usize, height: usize) -> super::SpeedSettings {
        let (settings, _) = speed_settings(speed, quality_to_quantizer(85.));
        for_size(settings, speed, width, height, Format::RGBA8)
    }

    #[test]
    fn small_pictures_are_split_to_4x4_and_large_ones_at_speed_3() {
        let split = |speed, width, height| {
            settings(speed, width, height)
                .screening
                .is_some_and(|s| s.split_8x8.is_some())
        };
        for speed in 3..=7 {
            assert!(split(speed, 250, 375));
            assert_eq!(split(speed, 500, 750), speed <= 6);
            assert_eq!(split(speed, 2000, 3000), speed == 3);
        }
        assert!(!split(2, 250, 375));
        assert!(!split(8, 250, 375));
    }

    #[test]
    fn speed_3_divides_blocks_in_more_ways_than_speed_4() {
        for (width, height) in [(70, 105), (250, 375), (500, 750), (2000, 3000)] {
            let of = |speed| settings(speed, width, height).screening.unwrap();
            let (slower, faster) = (of(3), of(4));
            assert!(slower.split_transforms.is_some());
            assert_eq!(slower.halve_8x8.is_some(), width < 2000);
            assert_eq!(slower.halve_16x16.is_some(), width > 250);
            assert!(faster.halve_8x8.is_none() && faster.halve_16x16.is_none());
            assert!(faster.split_transforms.is_none());
        }
    }

    #[test]
    fn each_speed_decides_by_how_a_picture_looks_as_far_as_it_has_time() {
        for speed in 0..=10 {
            for role in [Format::RGBA8, Format::RGBA8.alpha()] {
                let (settings, _) = speed_settings(speed, quality_to_quantizer(85.));
                let settings = for_size(settings, speed, 250, 375, role);
                let colour = matches!(role.role, StillRole::ColorPicture);
                let (slowest, full) = (colour && speed <= 1, colour && speed <= 2);
                assert_eq!(settings.cdef_search, slowest, "speed {speed}");
                assert_eq!(settings.loop_restoration, slowest, "speed {speed}");
                assert_eq!(settings.partition.extended, slowest, "speed {speed}");
                assert_eq!(settings.transform.tx_type_per_block, full, "speed {speed}");
                assert_eq!(settings.ac_bias > 0., full, "speed {speed}");
                assert_eq!(settings.transform.noise_norm > 0, full, "speed {speed}");
                assert_eq!(settings.deblock_sharpness > 0, full, "speed {speed}");
                assert_eq!(settings.chroma_offsets, colour, "speed {speed}");
                let boosted = colour && speed <= 5;
                assert_eq!(settings.variance_boost > 0, boosted, "speed {speed}");
                assert!(!settings.transform.sharp_levels, "speed {speed}");
                assert!(!settings.still_lambda, "speed {speed}");
            }
        }
    }

    #[test]
    fn coding_for_squared_error_keeps_the_searches_of_each_speed() {
        for speed in 0..=10 {
            for looks in [Format::RGBA8, Format::RGBA8.alpha()] {
                // A quality that has CDEF, and one that has none for looks.
                for quality in [85., 40.] {
                    let of = |for_error| {
                        let format = Format { for_error, ..looks };
                        let (preset, _) = speed_settings(speed, quality_to_quantizer(quality));
                        for_size(preset, speed, 250, 375, format)
                    };
                    let mut expected = of(false);
                    if matches!(looks.role, StillRole::ColorPicture) {
                        expected.ac_bias = 0.;
                        expected.transform.noise_norm = 0;
                        expected.deblock_sharpness = 0;
                        expected.chroma_offsets = false;
                        expected.variance_boost = 0;
                        expected.segmentation = SegmentationLevel::Disabled;
                        expected.transform.tx_domain_distortion = false;
                        expected.cdef = true;
                    }
                    let (found, expected) = (format!("{:?}", of(true)), format!("{expected:?}"));
                    assert_eq!(found, expected, "speed {speed}, quality {quality}");
                }
            }
        }
    }

    #[test]
    fn speeds_1_and_2_prune_the_full_search() {
        for speed in 0..=10 {
            for role in [Format::RGBA8, Format::RGBA8.alpha()] {
                let (preset, _) = speed_settings(speed, quality_to_quantizer(85.));
                let sized = for_size(preset, speed, 250, 375, role);
                let on = speed <= 2 && matches!(role.role, StillRole::ColorPicture);
                for (settings, on) in [(preset, false), (sized, on)] {
                    let (prediction, transform) = (settings.prediction, settings.transform);
                    let found = [
                        prediction.prune_modes_by_gradient,
                        prediction.prune_modes_by_model,
                        transform.reduced_intra_types,
                        transform.fewer_square_sizes,
                        transform.bound_tx_blocks,
                        transform.plain_levels_far_off,
                    ];
                    assert_eq!(found, [on; 6], "speed {speed}");
                }
            }
        }
    }

    #[test]
    fn speeds_1_and_2_leave_blocks_of_8x8_whole_in_very_large_colour_pictures() {
        let least = |speed, width, height, format| {
            let (preset, _) = speed_settings(speed, quality_to_quantizer(85.));
            let sized = for_size(preset, speed, width, height, format);
            (
                sized.partition.partition_range.min,
                preset.partition.partition_range.min,
            )
        };
        for (width, height, whole) in [
            (2160, 2160, true),
            (2160, 3840, true),
            (2159, 8000, false),
            (8000, 2159, false),
        ] {
            for speed in 0..=10 {
                let (min, preset) = least(speed, width, height, Format::RGBA8);
                let expected = if whole && speed <= 2 {
                    BlockSize::BLOCK_8X8
                } else {
                    preset
                };
                assert_eq!(min, expected, "speed {speed}, {width}x{height}");
                let (min, preset) = least(speed, width, height, Format::RGBA8.alpha());
                assert_eq!(min, preset, "speed {speed}, {width}x{height}, alpha");
            }
        }
    }

    #[test]
    fn speeds_1_and_2_search_every_mode_and_weigh_as_libaom() {
        for speed in 0..=10 {
            for role in [Format::RGBA8, Format::RGBA8.alpha()] {
                let (preset, _) = speed_settings(speed, quality_to_quantizer(85.));
                let sized = for_size(preset, speed, 250, 375, role);
                let on = speed <= 2 && matches!(role.role, StillRole::ColorPicture);
                assert!(!preset.prediction.wide_mode_search, "speed {speed}");
                assert_eq!(sized.prediction.wide_mode_search, on, "speed {speed}");
                for (settings, on) in [(preset, false), (sized, on)] {
                    let found = [
                        settings.prediction.angle_transforms,
                        settings.key_frame_lambda,
                        settings.prediction.cfl_by_cost,
                    ];
                    assert_eq!(found, [on; 3], "speed {speed}");
                }
            }
        }
    }

    #[test]
    fn the_slow_speeds_rank_before_they_weigh() {
        for speed in 0..=10 {
            for role in [Format::RGBA8, Format::RGBA8.alpha()] {
                let (preset, _) = speed_settings(speed, quality_to_quantizer(85.));
                let sized = for_size(preset, speed, 250, 375, role);
                let colour = matches!(role.role, StillRole::ColorPicture);
                let on = [colour && speed <= 2, colour && speed <= 1];
                for (settings, on) in [(preset, [false; 2]), (sized, on)] {
                    let found = [
                        settings.prediction.rank_chroma_modes,
                        settings.restoration_by_stats,
                    ];
                    assert_eq!(found, on, "speed {speed}");
                }
            }
        }
    }

    #[test]
    fn speeds_1_and_2_bound_and_prune_partitions() {
        for speed in 0..=10 {
            for role in [Format::RGBA8, Format::RGBA8.alpha()] {
                let (preset, _) = speed_settings(speed, quality_to_quantizer(85.));
                let sized = for_size(preset, speed, 250, 375, role);
                let on = speed <= 2 && matches!(role.role, StillRole::ColorPicture);
                for (settings, on) in [(preset, false), (sized, on)] {
                    let found = [
                        settings.partition.bounded_blocks,
                        settings.partition.prune_by_costs,
                    ];
                    assert_eq!(found, [on; 2], "speed {speed}");
                }
            }
        }
    }

    #[test]
    fn only_speed_1_chooses_levels_and_filters_in_the_full_search() {
        for speed in 1..=10 {
            let colour = settings(speed, 250, 375);
            assert_eq!(colour.transform.level_choice > 0., speed == 1);
            assert_eq!(colour.prediction.filter_intra, speed == 1);
            let (alpha, _) = speed_settings(speed, quality_to_quantizer(85.));
            let alpha = for_size(alpha, speed, 250, 375, Format::RGBA8.alpha());
            assert_eq!(alpha.transform.level_choice, 0.);
            assert!(!alpha.prediction.filter_intra);
        }
    }

    #[test]
    fn subsampled_chroma_is_split_to_4x4_up_to_speed_4_only() {
        for chroma_sampling in [ChromaSampling::Cs420, ChromaSampling::Cs422] {
            let format = Format {
                chroma_sampling,
                ..Format::RGBA8
            };
            for speed in 3..=7 {
                let split = |width, height| {
                    let (settings, _) = speed_settings(speed, quality_to_quantizer(85.));
                    for_size(settings, speed, width, height, format)
                        .screening
                        .is_some_and(|s| s.split_8x8.is_some())
                };
                assert_eq!(split(250, 375), speed <= 4);
                assert!(!split(2000, 3000));
            }
        }
    }
}
