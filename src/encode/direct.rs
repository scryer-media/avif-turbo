//! The speeds that decide blocks without coding candidates.

use rav1e::prelude::DirectSettings;

/// How speeds 8 to 10 decide blocks; the others search.
///
/// Coding the close calls both ways is what sets the three apart.
pub(super) fn settings(speed: u8) -> Option<DirectSettings> {
    match speed {
        0..=7 => None,
        8 => Some(DirectSettings {
            fewer_modes: false,
            flat: 400,
            close_layouts: 1000,
            close_modes: 10,
        }),
        9 => Some(DirectSettings {
            fewer_modes: false,
            flat: 800,
            close_layouts: 10,
            close_modes: 0,
        }),
        _ => Some(DirectSettings {
            fewer_modes: true,
            flat: 1200,
            close_layouts: 0,
            close_modes: 0,
        }),
    }
}
