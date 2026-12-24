//! RGBA8 rows into rows of YCbCr, with the fastest code this processor has.

#[cfg(target_arch = "aarch64")]
use super::convert::neon;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use super::convert::simd128;
#[cfg(target_arch = "x86_64")]
use super::convert::x86;
use super::still::ycbcr;

/// The code that is used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kernel {
    Portable,
    #[cfg(target_arch = "aarch64")]
    Neon,
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    Simd128,
    #[cfg(target_arch = "x86_64")]
    Sse41,
    #[cfg(target_arch = "x86_64")]
    Avx2,
}

impl Kernel {
    /// Those this processor has, the best first.
    fn all() -> impl Iterator<Item = Self> {
        #[cfg(target_arch = "x86_64")]
        let vector = [
            (is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"))
                .then_some(Self::Avx2),
            is_x86_feature_detected!("sse4.1").then_some(Self::Sse41),
        ];
        // Every processor with this architecture has it.
        #[cfg(target_arch = "aarch64")]
        let vector = [Some(Self::Neon)];
        // So does every engine that takes a module built for it.
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let vector = [Some(Self::Simd128)];
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        let vector = [None];
        // Miri does not run all of the instructions used.
        vector
            .into_iter()
            .flatten()
            .filter(|_| !cfg!(any(avif_turbo_portable, miri)))
            .chain([Self::Portable])
    }

    fn best() -> Self {
        Self::all().next().unwrap_or(Self::Portable)
    }

    /// Converts as many pixels as it can and returns how many. The planes are
    /// as long as `pixels`, or for chroma empty when only luma is asked for.
    #[cfg_attr(
        not(any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )),
        expect(unused_variables, reason = "only the vector kernels need it")
    )]
    fn convert(self, pixels: &[[u8; 4]], luma: &mut [u8], cb: &mut [u8], cr: &mut [u8]) -> usize {
        match self {
            Self::Portable => 0,
            #[cfg(target_arch = "aarch64")]
            Self::Neon => neon::convert(pixels, luma, cb, cr),
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            Self::Simd128 => simd128::convert(pixels, luma, cb, cr),
            // SAFETY: `all` found that the processor has what it needs.
            #[cfg(target_arch = "x86_64")]
            Self::Sse41 => unsafe { x86::convert_sse41(pixels, luma, cb, cr) },
            // SAFETY: as above.
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => unsafe { x86::convert_avx2(pixels, luma, cb, cr) },
        }
    }
}

/// Writes the colour of a row of RGBA8 pixels to a row of each plane.
pub(super) fn color_row(rgba: &[u8], luma: &mut [u8], cb: &mut [u8], cr: &mut [u8]) {
    convert(Kernel::best(), rgba.as_chunks().0, luma, cb, cr);
}

/// Writes only the luma of a row of RGBA8 pixels.
pub(super) fn luma_row(rgba: &[u8], luma: &mut [u8]) {
    convert(Kernel::best(), rgba.as_chunks().0, luma, &mut [], &mut []);
}

fn convert(kernel: Kernel, pixels: &[[u8; 4]], luma: &mut [u8], cb: &mut [u8], cr: &mut [u8]) {
    let len = pixels.len();
    let luma = &mut luma[..len];
    if cb.is_empty() {
        let done = kernel.convert(pixels, luma, &mut [], &mut []);
        for (px, luma) in pixels[done..].iter().zip(&mut luma[done..]) {
            [*luma, ..] = ycbcr(px[0], px[1], px[2]);
        }
        return;
    }
    let (cb, cr) = (&mut cb[..len], &mut cr[..len]);
    let done = kernel.convert(pixels, luma, cb, cr);
    let planes = luma.iter_mut().zip(cb).zip(cr);
    for (px, ((luma, cb), cr)) in pixels.iter().zip(planes).skip(done) {
        [*luma, *cb, *cr] = ycbcr(px[0], px[1], px[2]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each kernel gives what the portable code gives.
    fn compare(pixels: &[[u8; 4]]) {
        let planes = |kernel, chroma: bool| {
            let mut planes =
                [0, 1, 2].map(|p| vec![7; if p == 0 || chroma { pixels.len() } else { 0 }]);
            let [y, u, v] = &mut planes;
            convert(kernel, pixels, y, u, v);
            planes
        };
        for chroma in [false, true] {
            let expected = planes(Kernel::Portable, chroma);
            for kernel in Kernel::all() {
                assert!(planes(kernel, chroma) == expected, "{kernel:?}, {chroma}");
            }
        }
    }

    #[test]
    fn every_color_converts_alike() {
        let mut row = Vec::with_capacity(1 << 16);
        for red in 0..=255 {
            row.clear();
            row.extend((0..=255).flat_map(|g| (0..=255).map(move |b| [red, g, b, g ^ b])));
            compare(&row);
        }
    }

    #[test]
    fn every_length_converts_alike() {
        for len in 1..=67_u8 {
            let row: Vec<_> = (0..len).map(|x| [x * 3, 255 - x, x ^ 0x5a, x]).collect();
            compare(&row);
        }
    }
}
