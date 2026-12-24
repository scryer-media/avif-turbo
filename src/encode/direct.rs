//! The speeds that decide blocks without coding candidates.

use crate::av1::enc::prelude::*;

use super::{
    screening::{SPLIT_PIXELS, screening},
    still::{Format, StillRole},
};

/// The most pixels of a thumbnail, which speed 8 searches as speed 7 searches
/// a larger picture. A poster 250 samples wide is one.
///
/// Such posters are 8% smaller for it, for a fifth more time. Larger pictures
/// gain nothing.
const THUMBNAIL_PIXELS: usize = 400 * 300;

/// How speeds 8 to 10 decide blocks; the others search.
///
/// Coding the close calls both ways is what sets 8 and 9 apart from 10. It
/// matters most in smooth pictures, where the estimates say least.
pub(super) fn settings(speed: u8) -> Option<DirectSettings> {
    match speed {
        0..=7 => None,
        8 => Some(DirectSettings {
            flat: 400,
            close_layouts: 100,
            flatter_chroma: 2,
        }),
        9 => Some(DirectSettings {
            flat: 800,
            close_layouts: 10,
            flatter_chroma: 2,
        }),
        _ => Some(DirectSettings {
            flat: 1200,
            close_layouts: 0,
            flatter_chroma: 2,
        }),
    }
}

/// `settings`, which are those of `speed` for any size, for a picture of so
/// many pixels.
///
/// A mask is decided at speed 10 as at speed 9: a large block across the edge
/// of a shape leaves single samples far off, however fine its quantizer.
pub(super) fn for_size(settings: &mut SpeedSettings, speed: u8, pixels: usize, format: Format) {
    if speed == 10 && matches!(format.role, StillRole::AlphaPlane) {
        settings.direct = self::settings(9);
    }
    if speed != 8 || pixels > THUMBNAIL_PIXELS {
        return;
    }
    settings.direct = None;
    settings.screening = screening(7, SPLIT_PIXELS, format);
    settings.partition.partition_range =
        PartitionRange::new(BlockSize::BLOCK_8X8, BlockSize::BLOCK_32X32);
    settings.transform.reduced_tx_set = false;
    settings.transform.coeff_rate_tables = true;
}

#[cfg(test)]
mod tests {
    use super::super::{
        small,
        still::Format,
        tuning::{quality_to_quantizer, speed_settings},
    };

    fn settings(speed: u8, quality: f32, width: usize, height: usize) -> String {
        let (settings, _) = speed_settings(speed, quality_to_quantizer(quality));
        format!(
            "{:?}",
            small::for_size(settings, speed, width, height, Format::RGBA8)
        )
    }

    #[test]
    fn speed_8_searches_thumbnails_as_speed_7_searches_larger_pictures() {
        for quality in [40., 70., 85.] {
            assert_eq!(
                settings(8, quality, 250, 375),
                settings(7, quality, 500, 750)
            );
        }
        for (speed, width, direct) in [
            (7, 1000, false),
            (8, 300, false),
            (8, 301, true),
            (9, 250, true),
        ] {
            let settings = settings(speed, 85., width, 400);
            assert_eq!(settings.contains("direct: Some"), direct, "speed {speed}");
            assert_eq!(
                settings.contains("screening: None"),
                direct,
                "speed {speed}"
            );
        }
    }
}
