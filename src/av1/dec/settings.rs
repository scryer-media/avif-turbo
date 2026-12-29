use std::ffi::c_uint;

use crate::av1::dec::in_range::InRange;

pub const RAV1D_MAX_THREADS: usize = 256;

pub(crate) struct Rav1dSettings {
    /// 0 for one per logical processor.
    pub n_threads: InRange<u16, 0, { RAV1D_MAX_THREADS as _ }>,
    pub apply_grain: bool,
    /// The most pixels a frame may have. 0 for no limit.
    pub frame_size_limit: c_uint,
    /// The width and height a frame must have. 0 for any.
    pub frame_size: [c_uint; 2],
}

impl Default for Rav1dSettings {
    fn default() -> Self {
        Self {
            n_threads: InRange::new(1).unwrap(),
            apply_grain: true,
            frame_size_limit: 0,
            frame_size: [0; 2],
        }
    }
}
