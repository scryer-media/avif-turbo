//! Assembles the kernels of the encoder and of the decoder, and says to the
//! compiler which of them there are.
//!
//! x86-64 takes NASM; AArch64 takes the C compiler, which assembles `.S`
//! files. The two halves come from two projects and name some files and
//! functions alike, so each has its own folder of `OUT_DIR`, its own library
//! and its own prefix for the names of its functions.

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

const ENCODER: &str = "src/av1/enc";
const DECODER: &str = "src/av1/dec";

/// The files that are assembled for x86-64, in `x86/` of each half.
const ENCODER_X86: &[&str] = &[
    "cdef_avx2",
    "cdef_avx512",
    "cdef_dist",
    "cdef_rav1e",
    "cdef_sse",
    "cdef16_avx2",
    "cdef16_avx512",
    "cdef16_sse",
    "ipred_avx2",
    "ipred_avx512",
    "ipred_sse",
    "ipred16_avx2",
    "ipred16_avx512",
    "ipred16_sse",
    "itx_avx2",
    "itx_avx512",
    "itx_sse",
    "itx16_avx2",
    "itx16_avx512",
    "itx16_sse",
    "satd",
    "satd16_avx2",
    "sse",
    "tables",
];
const DECODER_X86: &[&str] = &[
    "cdef_avx2",
    "cdef_sse",
    "itx_avx2",
    "itx_avx512",
    "itx_sse",
    "msac",
    "pal",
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
];

/// The files that are assembled for AArch64, in `arm/` of each half.
const ENCODER_ARM: &[&str] = &[
    "64/cdef",
    "64/cdef16",
    "64/cdef_dist",
    "64/itx",
    "64/itx16",
    "64/ipred",
    "64/ipred16",
    "64/satd",
    "64/sse",
    "tables",
];
const DECODER_ARM: &[&str] = &[
    "64/itx",
    "64/msac",
    "64/looprestoration_common",
    "64/cdef",
    "64/filmgrain",
    "64/ipred",
    "64/loopfilter",
    "64/looprestoration",
    "64/mc",
    "64/cdef16",
    "64/filmgrain16",
    "64/ipred16",
    "64/itx16",
    "64/loopfilter16",
    "64/looprestoration16",
    "64/mc16",
];

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    // The tests that compare with other decoders, and with files that are not
    // published, are built in the repository only.
    if Path::new("tools/dav1d-oracle/Cargo.toml").exists() {
        println!("cargo:rustc-cfg=repository");
    }

    // Miri runs no assembly, and docs.rs has no use for it. The variables
    // named CARGO_CFG_* are the `--cfg` flags of the build.
    println!("cargo:rerun-if-env-changed=DOCS_RS");
    if ["CARGO_CFG_AVIF_TURBO_PORTABLE", "CARGO_CFG_MIRI", "DOCS_RS"]
        .iter()
        .any(|name| env::var_os(name).is_some())
    {
        return;
    }
    println!("cargo:rustc-cfg=asm");
    match &*cargo_cfg("TARGET_ARCH") {
        "x86_64" => {
            println!("cargo:rustc-cfg=nasm_x86_64");
            encoder_x86();
            decoder_x86();
        }
        "aarch64" => {
            println!("cargo:rustc-cfg=asm_neon");
            encoder_arm();
            decoder_arm();
        }
        // The vectors of WebAssembly are part of the target, not looked for.
        "wasm32" if has_target_feature("simd128") => {
            println!("cargo:rustc-cfg=wasm_simd128");
        }
        _ => {}
    }
}

/// What the target is, by the name of the `cfg` that asks for it.
fn cargo_cfg(name: &str) -> String {
    env::var(format!("CARGO_CFG_{name}")).unwrap_or_default()
}

fn has_target_feature(name: &str) -> bool {
    cargo_cfg("TARGET_FEATURE")
        .split(',')
        .any(|feature| feature == name)
}

/// Apple's targets put an underscore before the name of a function.
fn is_apple() -> bool {
    cargo_cfg("TARGET_VENDOR") == "apple"
}

/// The folder of `OUT_DIR` for one half, with its configuration in it.
fn configured(half: &str, file: &str, config: &str) -> PathBuf {
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"))
        .join(Path::new(half).file_name().expect("a half has a name"));
    fs::create_dir_all(&out_dir).expect("create a folder of OUT_DIR");
    fs::write(out_dir.join(file), config).expect("write the configuration");
    out_dir
}

/// The paths of the files of one half, for which cargo runs this again when
/// one of them, or one that they include, changes.
fn sources(half: &str, folder: &str, names: &[&str], extension: &str) -> Vec<PathBuf> {
    println!("cargo:rerun-if-changed={half}/{folder}");
    names
        .iter()
        .map(|name| PathBuf::from(format!("{half}/{folder}/{name}.{extension}")))
        .collect()
}

fn encoder_x86() {
    let mut config = String::from(
        "%pragma preproc sane_empty_expansion true
%define private_prefix rav1e
%define ARCH_X86_32 0
%define ARCH_X86_64 1
%define PIC 1
%define STACK_ALIGNMENT 16
%define HAVE_AVX512ICL 1
",
    );
    if is_apple() {
        config += "%define PREFIX 1\n";
    }
    let out_dir = configured(ENCODER, "config.asm", &config);
    let mut nasm = nasm_rs::Build::new();
    nasm.min_version(2, 15, 0);
    assemble_x86(nasm, ENCODER, ENCODER_X86, &out_dir, "rav1easm");

    // Local symbols of the assembly confuse debuggers.
    if let Some(strip) = strip_command() {
        let _ = Command::new(strip)
            .arg("-x")
            .arg(out_dir.join("librav1easm.a"))
            .status();
    }
}

fn decoder_x86() {
    // Whether the SSE code is assembled as 128-bit AVX code, which is right
    // when the compiler may use AVX everywhere. This is what the crate is
    // compiled for, not what the processor turns out to have.
    let force_vex = u8::from(has_target_feature("avx"));
    let mut config =
        format!("%define private_prefix dav1d\n%define FORCE_VEX_ENCODING {force_vex}\n");
    if is_apple() {
        config += "%define PREFIX 1\n";
    }
    let out_dir = configured(DECODER, "config.asm", &config);
    let mut nasm = nasm_rs::Build::new();
    nasm.min_version(2, 14, 0);
    if cfg!(debug_assertions) {
        nasm.flag("-g").flag(match &*cargo_cfg("TARGET_OS") {
            "windows" => "-fwin64",
            _ => "-Fdwarf",
        });
    }
    assemble_x86(nasm, DECODER, DECODER_X86, &out_dir, "rav1dasm");
}

/// Assembles files that include `config.asm` from `out_dir` and the rest from
/// their half.
fn assemble_x86(
    mut nasm: nasm_rs::Build,
    half: &str,
    names: &[&str],
    out_dir: &Path,
    library: &str,
) {
    let objects = nasm
        .out_dir(out_dir)
        .include(out_dir)
        .include(half)
        .files(sources(half, "x86", names, "asm"))
        .compile_objects()
        .unwrap_or_else(|error| {
            panic!(
                "NASM build failed. Make sure you have nasm installed.\n\
                 You can get NASM from https://nasm.us or your system's package manager.\n\n\
                 error: {error}"
            )
        });
    println!("cargo:rerun-if-changed={half}/ext");
    // cc is better at finding the archiver of the target.
    let mut cc = cc::Build::new();
    cc.out_dir(out_dir);
    for object in objects {
        cc.object(object);
    }
    cc.compile(library);
}

fn strip_command() -> Option<String> {
    let target = env::var("TARGET").expect("cargo sets TARGET");
    // Named as Cargo names the setting of the linker.
    let variable = target.replace('-', "_").to_uppercase();
    let explicit = env::var(format!("CARGO_TARGET_{variable}_STRIP"))
        .or_else(|_| env::var("STRIP"))
        .ok();
    // The command is for one kind of target: that of macOS breaks the
    // archives of musl.
    let host = env::var("HOST").expect("cargo sets HOST");
    explicit.or_else(|| (host == target).then(|| "strip".into()))
}

fn encoder_arm() {
    let mut config = String::from(
        "#define PRIVATE_PREFIX rav1e_
#define ARCH_AARCH64 1
#define ARCH_ARM 0
#define CONFIG_LOG 1
#define HAVE_ASM 1
",
    );
    if is_apple() {
        config += "#define PREFIX 1\n";
    }
    let has_func = u8::from(assembler_has_func());
    config += &format!("#define HAVE_AS_FUNC {has_func}\n");
    let out_dir = configured(ENCODER, "config.h", &config);
    cc::Build::new()
        .files(sources(ENCODER, "arm", ENCODER_ARM, "S"))
        .include(ENCODER)
        .include(&out_dir)
        .out_dir(&out_dir)
        .compile("rav1e-aarch64");
}

/// Whether the assembler knows the directives `.func` and `.endfunc`.
fn assembler_has_func() -> bool {
    let out_dir = configured("probe", "func.S", ".func probe\n.endfunc\n");
    cc::Build::new()
        .file(out_dir.join("func.S"))
        .out_dir(&out_dir)
        .cargo_metadata(false)
        .warnings(false)
        .cargo_warnings(false)
        .try_compile("probe_func")
        .is_ok()
}

fn decoder_arm() {
    let mut config = String::from("#define PRIVATE_PREFIX dav1d_\n");
    if is_apple() {
        config += "#define PREFIX 1\n";
    }
    let out_dir = configured(DECODER, "config.h", &config);
    cc::Build::new()
        .files(sources(DECODER, "arm", DECODER_ARM, "S"))
        .include(DECODER)
        .include(&out_dir)
        .out_dir(&out_dir)
        .debug(cfg!(debug_assertions))
        .compile("rav1dasm");
}
