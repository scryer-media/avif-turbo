#![deny(clippy::all)]

#[cfg(feature = "asm")]
mod asm {
    use std::collections::HashSet;
    use std::fmt::Display;
    use std::path::PathBuf;
    use std::str::FromStr;
    use std::{env, fs};

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Arch {
        X86_64,
        Aarch64,
    }

    impl FromStr for Arch {
        type Err = String;

        fn from_str(arch: &str) -> Result<Self, Self::Err> {
            Ok(match arch {
                "x86_64" => Self::X86_64,
                "aarch64" => Self::Aarch64,
                _ => return Err(format!("unexpected arch: {arch}")),
            })
        }
    }

    struct Define {
        name: &'static str,
        value: String,
    }

    impl Define {
        pub fn new(name: &'static str, value: impl Display) -> Self {
            Self {
                name,
                value: value.to_string(),
            }
        }

        pub fn bool(name: &'static str, value: bool) -> Self {
            Self::new(name, value as u8)
        }
    }

    pub fn main() {
        let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

        let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
        let os = env::var("CARGO_CFG_TARGET_OS").unwrap();
        let vendor = env::var("CARGO_CFG_TARGET_VENDOR").unwrap();
        let features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap();

        // Nothing to do on unknown architectures
        let Ok(arch) = arch.parse::<Arch>() else {
            return;
        };
        let os = os.as_str();
        let vendor = vendor.as_str();
        let features = features.split(',').collect::<HashSet<_>>();

        let mut defines = Vec::new();
        let mut define = |define: Define| {
            defines.push(define);
        };

        if vendor == "apple" {
            define(Define::bool("PREFIX", true));
        }

        match arch {
            Arch::X86_64 => {
                define(Define::new("private_prefix", "dav1d"));
                // Convert SSE asm into (128-bit) AVX when compiler flags are set to use AVX instructions.
                // Note that this checks compile-time CPU features, not runtime features,
                // but that does seem to be what `dav1d` does, too.
                define(Define::bool("FORCE_VEX_ENCODING", features.contains("avx")));
            }
            Arch::Aarch64 => define(Define::new("PRIVATE_PREFIX", "dav1d_")),
        }

        let use_nasm = arch == Arch::X86_64;

        let define_prefix = if use_nasm { "%" } else { " #" };

        let config_lines = defines
            .iter()
            .map(|Define { name, value }| format!("{define_prefix}define {name} {value}"))
            .collect::<Vec<_>>();

        let config_contents = config_lines.join("\n");
        let config_file_name = if use_nasm { "config.asm" } else { "config.h" };
        let config_path = out_dir.join(config_file_name);
        fs::write(&config_path, &config_contents).unwrap();

        let x86_generic = &[
            "cdef_avx2",
            "cdef_sse",
            "itx_avx2",
            "itx_avx512",
            "itx_sse",
            "msac",
            "pal",
        ][..];
        let x86_bpc8 = &[
            "cdef_avx512",
            "filmgrain_avx2",
            "filmgrain_avx512",
            "filmgrain_sse",
            "ipred_avx2",
            "ipred_avx512",
            "ipred_sse",
            "loopfilter_avx2",
            "loopfilter_avx512",
            "loopfilter_sse",
            "looprestoration_avx2",
            "looprestoration_avx512",
            "looprestoration_sse",
            "mc_avx2",
            "mc_avx512",
            "mc_sse",
        ][..];
        let x86_bpc16 = &[
            "cdef16_avx2",
            "cdef16_avx512",
            "cdef16_sse",
            "filmgrain16_avx2",
            "filmgrain16_avx512",
            "filmgrain16_sse",
            "ipred16_avx2",
            "ipred16_avx512",
            "ipred16_sse",
            "itx16_avx2",
            "itx16_avx512",
            "itx16_sse",
            "loopfilter16_avx2",
            "loopfilter16_avx512",
            "loopfilter16_sse",
            "looprestoration16_avx2",
            "looprestoration16_avx512",
            "looprestoration16_sse",
            "mc16_avx2",
            "mc16_avx512",
            "mc16_sse",
        ][..];

        let arm_generic = &["itx", "msac", "looprestoration_common"][..];
        let arm_bpc8 = &[
            "cdef",
            "filmgrain",
            "ipred",
            "loopfilter",
            "looprestoration",
            "mc",
        ][..];
        let arm_bpc16 = &[
            "cdef16",
            "filmgrain16",
            "ipred16",
            "itx16",
            "loopfilter16",
            "looprestoration16",
            "mc16",
        ][..];

        let x86_64_all = &[
            x86_generic,
            #[cfg(feature = "bitdepth_8")]
            x86_bpc8,
            #[cfg(feature = "bitdepth_16")]
            x86_bpc16,
        ][..];
        let arm64_all = &[
            arm_generic,
            #[cfg(feature = "bitdepth_8")]
            arm_bpc8,
            #[cfg(feature = "bitdepth_16")]
            arm_bpc16,
        ][..];

        let asm_file_names = match arch {
            Arch::X86_64 => x86_64_all,
            Arch::Aarch64 => arm64_all,
        };

        let asm_file_dir = match arch {
            Arch::X86_64 => ["x86", "."],
            Arch::Aarch64 => ["arm", "64"],
        };
        let asm_extension = if use_nasm { "asm" } else { "S" };

        let asm_file_paths = asm_file_names.iter().flat_map(|a| *a).map(|file_name| {
            let mut path = [&["src"], &asm_file_dir[..], &[file_name]]
                .into_iter()
                .flatten()
                .collect::<PathBuf>();
            path.set_extension(asm_extension);
            println!("cargo:rerun-if-changed={}", path.to_str().unwrap());
            path
        });

        let rav1dasm = "rav1dasm";

        if use_nasm {
            let mut nasm = nasm_rs::Build::new();
            nasm.min_version(2, 14, 0);
            nasm.files(asm_file_paths);
            #[cfg(debug_assertions)]
            nasm.flag("-g");
            #[cfg(debug_assertions)]
            nasm.flag(match os {
                "windows" => "-fwin64",
                _ => "-Fdwarf",
            });
            nasm.flag(&format!("-I{}/", out_dir.to_str().unwrap()));
            nasm.flag("-Isrc/");
            let obj = nasm.compile_objects().unwrap_or_else(|e| {
                println!("cargo:warning={e}");
                panic!("NASM build failed. Make sure you have nasm installed or disable the \"asm\" feature.\n\
                    You can get NASM from https://nasm.us or your system's package manager.\n\nerror: {e}");
            });

            // cc is better at finding the correct archiver
            let mut cc = cc::Build::new();
            for o in obj {
                cc.object(o);
            }
            cc.compile(rav1dasm);
        } else {
            let mut cc = cc::Build::new();
            cc.files(asm_file_paths)
                .include(".")
                .include(&out_dir)
                .debug(cfg!(debug_assertions))
                .compile(rav1dasm);
        }

        println!("cargo:rustc-link-lib=static={rav1dasm}");
    }
}

fn main() {
    #[cfg(feature = "asm")]
    {
        asm::main();
    }
}
