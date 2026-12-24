//! Settings that depend on the size of the picture.

use rav1e::prelude::SpeedSettings;

/// The most pixels of a picture that is small enough to search every
/// transform type: a poster 250 samples wide is.
const SMALL_PIXELS: usize = 400 * 300;

/// The most pixels of a thumbnail, for which the search of a split is not
/// bounded.
///
/// At speed 4 the bound makes posters 0.5% to 1.8% larger at most sizes up to
/// 160x240, and saves them little time. From 185x278 it costs less than 0.5%
/// and saves more time.
const THUMBNAIL_PIXELS: usize = 200 * 200;

/// `settings`, which are for any size, for a picture of this one.
///
/// Speed 4 leaves some transform types out of its search. A small picture
/// takes little time either way, and saves more from them than a large one.
pub(super) fn for_size(mut settings: SpeedSettings, width: usize, height: usize) -> SpeedSettings {
    if settings.transform.rdo_tx_decision && width * height <= SMALL_PIXELS {
        settings.transform.reduced_tx_set = false;
    }
    if width * height <= THUMBNAIL_PIXELS {
        settings.partition.bound_split_search = false;
    }
    settings
}

#[cfg(test)]
mod tests {
    use super::{
        super::tuning::{quality_to_quantizer, speed_settings},
        for_size,
    };

    #[test]
    fn small_pictures_search_every_transform_type() {
        let reduced = |speed, quality: f32, width, height| {
            let (settings, _) = speed_settings(speed, quality_to_quantizer(quality));
            for_size(settings, width, height).transform.reduced_tx_set
        };
        assert!(!reduced(4, 85., 250, 375));
        assert!(!reduced(4, 85., 400, 300));
        assert!(reduced(4, 85., 401, 300));
        // Nothing is searched at these.
        assert!(reduced(4, 60., 250, 375));
        assert!(reduced(9, 85., 250, 375));
    }

    #[test]
    fn thumbnails_search_splits_without_a_bound() {
        let bounded = |speed, width, height| {
            let (settings, _) = speed_settings(speed, quality_to_quantizer(85.));
            for_size(settings, width, height)
                .partition
                .bound_split_search
        };
        for speed in 4..=8 {
            assert!(!bounded(speed, 70, 105));
            assert!(!bounded(speed, 200, 200));
            assert!(bounded(speed, 201, 200));
            assert!(bounded(speed, 250, 375));
        }
    }
}
