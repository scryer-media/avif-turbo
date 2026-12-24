use std::ffi::c_uint;
use std::num::NonZero;
use std::sync::OnceLock;
use std::thread::available_parallelism;

use bitflags::bitflags;

use crate::const_fn::const_for;

#[cfg(not(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32"
)))]
bitflags! {
    #[derive(Clone, Copy)]
    pub struct CpuFlags: c_uint {}
}

#[cfg(target_arch = "x86_64")]
bitflags! {
    #[derive(Clone, Copy)]
    pub struct CpuFlags: c_uint {
        const SSE2 = 1 << 0;
        const SSSE3 = 1 << 1;
        const SSE41 = 1 << 2;
        const AVX2 = 1 << 3;

        /// F/CD/BW/DQ/VL/VNNI/IFMA/VBMI/VBMI2/
        /// VPOPCNTDQ/BITALG/GFNI/VAES/VPCLMULQDQ
        const AVX512ICL = 1 << 4;

        /// Flag CPUs where gather instructions are
        /// slow enough to cause performance regressions.
        const SLOW_GATHER = 1 << 5;
    }
}

#[cfg(target_arch = "aarch64")]
bitflags! {
    #[derive(Clone, Copy)]
    pub struct CpuFlags: c_uint {
        const NEON = 1 << 0;
    }
}

#[cfg(target_arch = "wasm32")]
bitflags! {
    #[derive(Clone, Copy)]
    pub struct CpuFlags: c_uint {
        const SIMD128 = 1 << 0;
    }
}

impl CpuFlags {
    pub const fn compile_time_detect() -> Self {
        let individual_flags = [
            #[cfg(target_feature = "sse2")]
            CpuFlags::SSE2,
            #[cfg(target_feature = "ssse3")]
            CpuFlags::SSSE3,
            #[cfg(target_feature = "sse4.1")]
            CpuFlags::SSE41,
            #[cfg(target_feature = "avx2")]
            CpuFlags::AVX2,
            #[cfg(all(
                target_feature = "avx512f",
                target_feature = "avx512cd",
                target_feature = "avx512bw",
                target_feature = "avx512dq",
                target_feature = "avx512vl",
                target_feature = "avx512vnni",
                target_feature = "avx512ifma",
                target_feature = "avx512vbmi",
                target_feature = "avx512vbmi2",
                target_feature = "avx512vpopcntdq",
                target_feature = "avx512bitalg",
                target_feature = "gfni",
                target_feature = "vaes",
                target_feature = "vpclmulqdq",
            ))]
            CpuFlags::AVX512ICL,
            #[cfg(target_feature = "neon")]
            CpuFlags::NEON,
            #[cfg(target_feature = "simd128")]
            CpuFlags::SIMD128,
        ];

        let mut combined_flags = Self::empty();
        const_for!(i in 0..individual_flags.len() => {
            combined_flags = combined_flags.union(individual_flags[i]);
        });
        combined_flags
    }

    #[cfg(not(feature = "asm"))]
    pub fn run_time_detect() -> Self {
        Self::empty()
    }

    #[cfg(feature = "asm")]
    pub fn run_time_detect() -> Self {
        #[cfg_attr(
            not(any(
                target_arch = "x86_64",
                target_arch = "aarch64",
                target_feature = "simd128"
            )),
            expect(unused_mut, reason = "there is nothing to detect")
        )]
        let mut flags = Self::empty();

        // A module that has this code does not load where it cannot run.
        #[cfg(target_feature = "simd128")]
        {
            flags |= Self::SIMD128;
        }

        #[cfg(target_arch = "x86_64")]
        {
            use raw_cpuid::CpuId;

            if is_x86_feature_detected!("sse2") {
                flags |= Self::SSE2;
            }
            if is_x86_feature_detected!("ssse3") {
                flags |= Self::SSSE3;
            }
            if is_x86_feature_detected!("sse4.1") {
                flags |= Self::SSE41;
            }
            if is_x86_feature_detected!("avx2") {
                flags |= Self::AVX2;
            }
            if is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512cd")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512dq")
                && is_x86_feature_detected!("avx512vl")
                && is_x86_feature_detected!("avx512vnni")
                && is_x86_feature_detected!("avx512ifma")
                && is_x86_feature_detected!("avx512vbmi")
                && is_x86_feature_detected!("avx512vbmi2")
                && is_x86_feature_detected!("avx512vpopcntdq")
                && is_x86_feature_detected!("avx512bitalg")
                && is_x86_feature_detected!("gfni")
                && is_x86_feature_detected!("vaes")
                && is_x86_feature_detected!("vpclmulqdq")
            {
                flags |= Self::AVX512ICL;
            }

            /// Detect Excavator, Zen, Zen+, Zen 2, Zen 3, Zen 3+, Zen 4.
            fn is_slow_gather() -> Option<()> {
                let cpu_id = CpuId::new();

                let vendor = cpu_id.get_vendor_info()?;
                let is_amd = vendor.as_str() == "AuthenticAMD";
                if !is_amd {
                    return None;
                }

                let features = cpu_id.get_feature_info()?;
                let family = features.family_id();

                (family <= 0x19).then_some(())
            }
            if flags.contains(Self::AVX2) && is_slow_gather().is_some() {
                flags |= Self::SLOW_GATHER;
            }
        }

        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                flags |= Self::NEON;
            }
        }

        flags
    }
}

/// The CPUs that there is assembly for, from the oldest to the newest, by what
/// each adds to the one before it.
///
/// The names are those that the encoder has for them.
#[cfg(any(test, feature = "cpu-target"))]
const CPU_LEVELS: &[(&str, CpuFlags)] = &[
    #[cfg(target_arch = "x86_64")]
    ("sse2", CpuFlags::SSE2),
    #[cfg(target_arch = "x86_64")]
    ("ssse3", CpuFlags::SSSE3),
    #[cfg(target_arch = "x86_64")]
    ("sse4_1", CpuFlags::SSE41),
    #[cfg(target_arch = "x86_64")]
    ("avx2", CpuFlags::AVX2.union(CpuFlags::SLOW_GATHER)),
    // Only the encoder has code for this one.
    #[cfg(target_arch = "x86_64")]
    ("avx512", CpuFlags::empty()),
    #[cfg(target_arch = "x86_64")]
    ("avx512icl", CpuFlags::AVX512ICL),
    #[cfg(target_arch = "aarch64")]
    ("neon", CpuFlags::NEON),
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    ("simd128", CpuFlags::SIMD128),
];

#[cfg(any(test, feature = "cpu-target"))]
impl CpuFlags {
    /// What is left of these flags on a CPU of the level that is called `name`.
    ///
    /// # Panics
    ///
    /// If there is no such level, or this CPU is below it: a test that was to run
    /// some code must not pass by running other code.
    fn held_to(self, name: &str) -> Self {
        let Some(level) = CPU_LEVELS.iter().position(|(level, _)| *level == name) else {
            let names: Vec<_> = CPU_LEVELS.iter().map(|(name, _)| *name).collect();
            panic!("no CPU level is called '{name}'; there are {names:?}");
        };
        // Not a feature that a CPU has to have.
        #[cfg(target_arch = "x86_64")]
        let has = self | Self::SLOW_GATHER;
        #[cfg(not(target_arch = "x86_64"))]
        let has = self;
        assert!(has.contains(CPU_LEVELS[level].1), "this CPU has no {name}");
        CPU_LEVELS[..=level]
            .iter()
            .fold(Self::empty(), |flags, (_, added)| flags | self & *added)
    }

    /// The flags of every level that this CPU is at or above.
    #[cfg(test)]
    pub(crate) fn levels() -> Vec<Self> {
        let mut levels = Vec::new();
        let mut flags = Self::empty();
        for (_, added) in CPU_LEVELS {
            let added = rav1d_get_cpu_flags() & *added;
            if !added.is_empty() {
                flags |= added;
                levels.push(flags);
            }
        }
        levels
    }
}

/// What the code was compiled for and what the CPU was found to have.
///
/// With the `cpu-target` feature, `RAV1D_CPU_TARGET` takes away what the CPU level it
/// names does not have. Functions that are chosen when compiling stay as they are.
pub(crate) fn rav1d_get_cpu_flags() -> CpuFlags {
    static CPU_FLAGS: OnceLock<CpuFlags> = OnceLock::new();
    *CPU_FLAGS.get_or_init(|| {
        let flags = CpuFlags::run_time_detect() | CpuFlags::compile_time_detect();
        #[cfg(feature = "cpu-target")]
        if let Some(name) = std::env::var_os("RAV1D_CPU_TARGET") {
            return flags.held_to(&name.to_string_lossy());
        }
        flags
    })
}

#[cold]
pub(crate) fn rav1d_num_logical_processors() -> NonZero<usize> {
    available_parallelism().unwrap_or(NonZero::new(1).unwrap())
}

#[cfg(all(
    test,
    feature = "asm",
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_feature = "simd128"
    )
))]
mod tests {
    use super::*;

    #[test]
    fn a_level_has_what_those_below_it_have() {
        let levels = CpuFlags::levels();
        assert!(!levels.is_empty());
        for pair in levels.windows(2) {
            assert!(pair[1].contains(pair[0]) && pair[1].bits() != pair[0].bits());
        }
        assert_eq!(levels.last().unwrap().bits(), rav1d_get_cpu_flags().bits());
        let all = CPU_LEVELS
            .iter()
            .fold(CpuFlags::empty(), |all, (_, added)| all | *added);
        let mut expected = CpuFlags::empty();
        for (name, added) in CPU_LEVELS {
            expected |= *added;
            assert_eq!(all.held_to(name).bits(), expected.bits(), "{name}");
        }
    }

    #[test]
    #[should_panic(expected = "no CPU level is called")]
    fn an_unknown_level_is_refused() {
        rav1d_get_cpu_flags().held_to("sse5");
    }

    #[test]
    #[should_panic(expected = "this CPU has no")]
    fn a_level_above_that_of_the_cpu_is_refused() {
        CpuFlags::empty().held_to(CPU_LEVELS[0].0);
    }

    /// Were the variable not read, every level would pass by running the code of the last.
    #[cfg(feature = "cpu-target")]
    #[test]
    fn the_variable_holds_the_decoder_to_a_level() {
        let Some(name) = std::env::var_os("RAV1D_CPU_TARGET") else {
            return;
        };
        let all = CpuFlags::run_time_detect() | CpuFlags::compile_time_detect();
        let expected = all.held_to(name.to_str().unwrap());
        assert_eq!(rav1d_get_cpu_flags().bits(), expected.bits());
    }
}
