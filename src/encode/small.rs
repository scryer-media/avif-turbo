//! Settings that depend on the size of the picture.

use rav1e::prelude::SpeedSettings;

/// The most pixels of a picture that is small enough to search every
/// transform type: a poster 250 samples wide is.
const SMALL_PIXELS: usize = 400 * 300;

/// `settings`, which are for any size, for a picture of this one.
///
/// Speed 4 leaves some transform types out of its search. A small picture
/// takes little time either way, and saves more from them than a large one.
pub(super) fn for_size(mut settings: SpeedSettings, width: usize, height: usize) -> SpeedSettings {
    if settings.transform.rdo_tx_decision && width * height <= SMALL_PIXELS {
        settings.transform.reduced_tx_set = false;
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
}
