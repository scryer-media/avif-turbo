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
/// use avif_turbo::{DecodeError, DecodeLimits, EncodeOptions, encode_rgba8, read};
///
/// let file = encode_rgba8(&[90; 40 * 30 * 4], 40, 30, &EncodeOptions::new(9, 80))?;
/// assert!(read(&file, DecodeLimits::default()).is_ok());
/// assert!(read(&file, 40 * 30).is_ok());
///
/// let narrow = DecodeLimits::default().with_max_width(39);
/// let refused = read(&file, narrow).err();
/// assert!(matches!(refused, Some(DecodeError::TooLarge { width: 40, .. })));
/// # Ok::<(), avif_turbo::EncodeError>(())
/// ```
///
/// Memory grows with the pixels. [`Picture`](crate::Picture) keeps all planes:
/// three samples a pixel at 4:4:4, one and a half at 4:2:0, one more with
/// alpha, each of one byte at 8 bits and else two. The converted picture takes
/// four samples a pixel in the caller's buffer.
///
/// [`Self::with_max_memory`] bounds the memory itself. How much a decode takes
/// depends on the threads and on what the picture is decoded to, so each
/// function of [`Still`](crate::Still) that decodes holds its own
/// [estimate](crate::Still::memory_estimate) to the limit, before anything is
/// decoded, and gives
/// [`DecodeError::TooMuchMemory`](crate::DecodeError::TooMuchMemory) when it is
/// over. [`read`](crate::read) refuses only what is over it in every form.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[must_use]
pub struct DecodeLimits {
    max_pixels: u64,
    max_width: u32,
    max_height: u32,
    max_memory: u64,
}

impl DecodeLimits {
    /// At most `max_pixels` pixels, of any width and height.
    pub const fn new(max_pixels: u64) -> Self {
        Self {
            max_pixels,
            max_width: u32::MAX,
            max_height: u32::MAX,
            max_memory: u64::MAX,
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

    /// Allows a decode to take at most `max_memory` bytes, by the estimate of
    /// [`Still::memory_estimate`](crate::Still::memory_estimate), which says what
    /// is counted.
    ///
    /// [`u64::MAX`], the default, is no limit, and nothing is estimated then.
    ///
    /// ```
    /// use avif_turbo::{AlphaOutput, DecodeError, DecodeLimits, EncodeOptions, encode_rgba8, read};
    ///
    /// let pixels = vec![90; 1024 * 1024 * 4];
    /// let file = encode_rgba8(&pixels, 1024, 1024, &EncodeOptions::new(9, 80))?;
    /// let still = read(&file, DecodeLimits::default().with_max_memory(3 << 20))?;
    ///
    /// // A few rows at a time fit, and a buffer for all of them does not.
    /// let mut rgba = vec![0; still.rgba_len()];
    /// still.write_rgba8(&mut rgba, AlphaOutput::Straight)?;
    /// let refused = still.to_rgba8(AlphaOutput::Straight).err();
    /// assert!(matches!(refused, Some(DecodeError::TooMuchMemory { .. })));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub const fn with_max_memory(mut self, max_memory: u64) -> Self {
        self.max_memory = max_memory;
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

    /// The most bytes a decode may take; [`u64::MAX`] when there is no limit.
    pub const fn max_memory(&self) -> u64 {
        self.max_memory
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
