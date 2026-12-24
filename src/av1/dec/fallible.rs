//! Allocations whose size comes from the stream, which fail with an error
//! where the standard library would abort.

use crate::av1::dec::error::Rav1dResult;

/// [`Vec::resize_with`] that returns [`Rav1dError::OutOfMemory`] when there is no memory for it.
///
/// [`Rav1dError::OutOfMemory`]: crate::av1::dec::Rav1dError::OutOfMemory
pub fn try_resize_with<T>(
    vec: &mut Vec<T>,
    new_len: usize,
    value: impl FnMut() -> T,
) -> Rav1dResult {
    vec.try_reserve_exact(new_len.saturating_sub(vec.len()))?;
    vec.resize_with(new_len, value);
    Ok(())
}

#[test]
fn resizing_past_the_address_space_is_an_error() {
    use crate::av1::dec::error::Rav1dError;

    let mut vec = vec![1u16];
    let res = try_resize_with(&mut vec, usize::MAX, Default::default);
    assert_eq!(res, Err(Rav1dError::OutOfMemory));
    assert_eq!(vec, [1]);
}
