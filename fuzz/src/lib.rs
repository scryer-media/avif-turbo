//! What the fuzz targets share.

use rav1d::{Decoder, Picture, PlanarImageComponent, Rav1dError, Settings};

/// The most pixels a frame may have. It keeps one input fast and its memory
/// small; the code paths do not depend on the size beyond this.
pub const MAX_PIXELS: u32 = 1 << 20;

/// Decodes the first picture an AV1 stream shows, on one thread. `None` when
/// the stream ends without one.
pub fn decode(obus: &[u8]) -> Result<Option<Picture>, Rav1dError> {
    if obus.is_empty() {
        return Ok(None);
    }
    let mut settings = Settings::new();
    settings.set_n_threads(1);
    settings.set_max_frame_delay(1);
    settings.set_frame_size_limit(MAX_PIXELS);
    let mut decoder = Decoder::with_settings(&settings)?;
    let mut sent = decoder.send_data(obus.into(), None, None, None);
    let mut idle = 0;
    loop {
        let pending = match sent {
            Ok(()) => false,
            Err(Rav1dError::TryAgain) => true,
            Err(error) => return Err(error),
        };
        match decoder.get_picture() {
            Ok(picture) => return Ok(Some(picture)),
            Err(Rav1dError::TryAgain) if pending => sent = decoder.send_pending_data(),
            // The first request after the last byte may only tell the decoder
            // to drain; the one after that has everything there is.
            Err(Rav1dError::TryAgain) if idle == 0 => idle = 1,
            Err(Rav1dError::TryAgain) => return Ok(None),
            Err(error) => return Err(error),
        }
    }
}

/// The first `bytes` bytes of a row of a plane.
pub fn row(picture: &Picture, plane: usize, y: usize, bytes: usize) -> &[u8] {
    let component = PlanarImageComponent::try_from(plane).expect("a picture has three planes");
    let start = y * picture.stride(component) as usize;
    &picture.plane(component)[start..][..bytes]
}
