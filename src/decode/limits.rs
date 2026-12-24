//! What a caller lets a file ask for.

use crate::encode::MAX_PIXELS;

/// The largest picture a caller is ready to decode.
///
/// A file can declare any size in a few bytes. [`read`](crate::read) and
/// [`decode`](crate::decode) hold every size the container and the AV1 data
/// declare to these limits, before anything is decoded or memory is taken for
/// it, and refuse a larger one with
/// [`DecodeError::TooLarge`](crate::DecodeError::TooLarge). They apply to the
/// picture as it is coded, before any crop or rotation, to each coded image
/// and to all the tiles of a grid together; and to the colour and the alpha
/// each on their own. No limit changes what a picture decodes to.
///
/// The default allows [`MAX_PIXELS`] and any width and height. A number of
/// pixels converts to limits, so it can be given in their place:
///
/// ```
/// use dav1fe::{DecodeError, DecodeLimits, EncodeOptions, encode_rgba8, read};
///
/// let file = encode_rgba8(&[90; 40 * 30 * 4], 40, 30, &EncodeOptions::new(9, 80))?;
/// assert!(read(&file, DecodeLimits::default()).is_ok());
/// assert!(read(&file, 40 * 30).is_ok());
///
/// let narrow = DecodeLimits::default().with_max_width(39);
/// let refused = read(&file, narrow).err();
/// assert!(matches!(refused, Some(DecodeError::TooLarge { width: 40, .. })));
/// # Ok::<(), dav1fe::EncodeError>(())
/// ```
///
/// Memory grows with the pixels. [`Picture`](crate::Picture) keeps all planes:
/// three samples a pixel at 4:4:4, one and a half at 4:2:0, one more with
/// alpha, each of one byte at 8 bits and else two. The converted picture takes
/// four samples a pixel in the caller's buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[must_use]
pub struct DecodeLimits {
    max_pixels: u64,
    max_width: u32,
    max_height: u32,
}

impl DecodeLimits {
    /// At most `max_pixels` pixels, of any width and height.
    pub const fn new(max_pixels: u64) -> Self {
        Self {
            max_pixels,
            max_width: u32::MAX,
            max_height: u32::MAX,
        }
    }

    /// Allows at most `max_pixels` pixels.
    pub const fn with_max_pixels(mut self, max_pixels: u64) -> Self {
        self.max_pixels = max_pixels;
        self
    }

    /// Allows at most `max_width` columns.
    pub const fn with_max_width(mut self, max_width: u32) -> Self {
        self.max_width = max_width;
        self
    }

    /// Allows at most `max_height` rows.
    pub const fn with_max_height(mut self, max_height: u32) -> Self {
        self.max_height = max_height;
        self
    }

    /// The most pixels allowed.
    pub const fn max_pixels(&self) -> u64 {
        self.max_pixels
    }

    /// The most columns allowed.
    pub const fn max_width(&self) -> u32 {
        self.max_width
    }

    /// The most rows allowed.
    pub const fn max_height(&self) -> u32 {
        self.max_height
    }

    /// Whether a picture of this size is allowed. Its RGBA8 output must fit
    /// this machine's address space as well.
    pub(super) fn allow(&self, width: u64, height: u64) -> bool {
        width <= self.max_width.into()
            && height <= self.max_height.into()
            && width.saturating_mul(height) <= self.max_pixels.min(isize::MAX as u64 / 4)
    }
}

impl Default for DecodeLimits {
    fn default() -> Self {
        Self::new(MAX_PIXELS)
    }
}

impl From<u64> for DecodeLimits {
    /// The same as [`DecodeLimits::new`].
    fn from(max_pixels: u64) -> Self {
        Self::new(max_pixels)
    }
}
