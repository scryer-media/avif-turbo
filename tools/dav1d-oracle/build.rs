//! Compiles the vendored dav1d for both sample sizes: portable C only, or with
//! the `asm` feature also dav1d's assembly for 64-bit Arm and x86. No meson,
//! ninja or network is needed, only a C compiler, and `nasm` for the assembly
//! of x86.
//!
//! The decoder in this repository exports dav1d's own C function names. A
//! program that links both would otherwise have two of each, and the linker
//! could quietly give one library's calls to the other. So the sources are
//! copied to the build directory with every `dav1d_` identifier renamed to
//! `dav1d_oracle_`, and compiled there; `vendor/` itself stays as released.

use std::{
    env,
    ffi::OsStr,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

/// `libdav1d_sources` of dav1d's `src/meson.build`.
const SOURCES: [&str; 25] = [
    "cdf",
    "cpu",
    "ctx",
    "data",
    "decode",
    "dequant_tables",
    "getbits",
    "intra_edge",
    "itx_1d",
    "lf_mask",
    "lib",
    "log",
    "mem",
    "msac",
    "obu",
    "pal",
    "picture",
    "qm",
    "ref",
    "refmvs",
    "scan",
    "tables",
    "thread_task",
    "warpmv",
    "wedge",
];

/// `libdav1d_tmpl_sources`: compiled once for 8-bit and once for 16-bit
/// samples.
const TEMPLATES: [&str; 13] = [
    "cdef_apply_tmpl",
    "cdef_tmpl",
    "fg_apply_tmpl",
    "filmgrain_tmpl",
    "ipred_prepare_tmpl",
    "ipred_tmpl",
    "itx_tmpl",
    "lf_apply_tmpl",
    "loopfilter_tmpl",
    "looprestoration_tmpl",
    "lr_apply_tmpl",
    "mc_tmpl",
    "recon_tmpl",
];

/// The `arm/64` files of `libdav1d_sources_asm`.
const ARM64_ASSEMBLY: [&str; 20] = [
    "cdef",
    "cdef16",
    "filmgrain",
    "filmgrain16",
    "ipred",
    "ipred16",
    "itx",
    "itx16",
    "lf_mask",
    "loopfilter",
    "loopfilter16",
    "looprestoration",
    "looprestoration16",
    "looprestoration_common",
    "mc",
    "mc16",
    "mc16_sve",
    "mc_dotprod",
    "msac",
    "refmvs",
];

/// The `x86` files of `libdav1d_sources_asm` that hold every instruction set.
const X86_ASSEMBLY: [&str; 5] = ["cpuid", "lf_mask", "msac", "pal", "refmvs"];

/// The `x86` files that come as `_sse`, `_avx2` and `_avx512`.
const X86_ASSEMBLY_BY_SET: [&str; 14] = [
    "cdef",
    "cdef16",
    "filmgrain",
    "filmgrain16",
    "ipred",
    "ipred16",
    "itx",
    "itx16",
    "loopfilter",
    "loopfilter16",
    "looprestoration",
    "looprestoration16",
    "mc",
    "mc16",
];

/// The processors dav1d's assembly is built for here.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Assembly {
    Arm64,
    X86_64,
}

impl Assembly {
    /// The assembly to build: none unless the `asm` feature asks for it.
    fn wanted() -> Option<Self> {
        env::var_os("CARGO_FEATURE_ASM")?;
        let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
        let bits = env::var("CARGO_CFG_TARGET_POINTER_WIDTH").unwrap_or_default();
        match (arch.as_str(), bits.as_str()) {
            ("aarch64", "64") => Some(Self::Arm64),
            ("x86_64", "64") => Some(Self::X86_64),
            // A build that quietly left the assembly out would be measured as
            // if it had it.
            _ => panic!("the asm feature has no assembly for {arch} with {bits}-bit pointers"),
        }
    }

    /// Its directories under `src`.
    fn directories(self) -> &'static [&'static str] {
        match self {
            Self::Arm64 => &["arm"],
            Self::X86_64 => &["x86", "ext"],
        }
    }
}

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=vendor");
    println!("cargo::rerun-if-changed=csrc");

    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("set by cargo"));
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("set by cargo"));
    let source = fs::read_to_string(root.join("vendor/SOURCE")).expect("read vendor/SOURCE");
    let version = field(&source, "version");
    let commit = field(&source, "commit");
    println!("cargo::rustc-env=DAV1D_ORACLE_VERSION={version}");
    println!("cargo::rustc-env=DAV1D_ORACLE_COMMIT={commit}");

    let tree = out.join("dav1d");
    copy_renamed(&root.join("vendor/include"), &tree.join("include"));
    let assembly = Assembly::wanted();
    let directories = assembly.map_or(&[][..], Assembly::directories);
    copy_renamed_if(&root.join("vendor/src"), &tree.join("src"), &|directory| {
        directory == "win32" || directories.iter().any(|wanted| directory == *wanted)
    });
    copy_renamed(&root.join("csrc"), &tree.join("csrc"));
    fs::write(
        tree.join("include/vcs_version.h"),
        format!("#define DAV1D_VERSION \"{version}\"\n"),
    )
    .expect("write vcs_version.h");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let msvc = env::var("CARGO_CFG_TARGET_ENV").is_ok_and(|target| target == "msvc");
    let compiler = || {
        let mut build = cc::Build::new();
        build
            .include(&tree)
            .include(tree.join("csrc"))
            .include(tree.join("include"))
            // The decoder is unusably slow unoptimized, and it is not what is
            // being debugged.
            .opt_level(3)
            .debug(false)
            // As in a released dav1d: broken input is an error, not an abort.
            .define("NDEBUG", None)
            .warnings(false);
        if msvc {
            build.flag("/std:c11").flag("/experimental:c11atomics");
        } else {
            build.std("c11");
        }
        if target_os == "linux" || target_os == "android" {
            build.define("_GNU_SOURCE", None);
        }
        if assembly.is_some() {
            build.define("DAV1D_ORACLE_ASM", None);
        }
        build
    };
    let source_file = |name: &str| tree.join("src").join(format!("{name}.c"));

    let mut library = compiler();
    library.files(SOURCES.map(source_file));
    library.file(tree.join("csrc/shim.c"));
    if target_os == "windows" {
        library.file(tree.join("src/win32/thread.c"));
    }
    match assembly {
        Some(Assembly::Arm64) => {
            assert!(
                !msvc,
                "the asm feature needs an assembler MSVC does not have"
            );
            library.file(tree.join("src/arm/cpu.c"));
            let file = |name: &str| tree.join("src/arm/64").join(format!("{name}.S"));
            library.files(ARM64_ASSEMBLY.map(file));
        }
        Some(Assembly::X86_64) => {
            library.file(tree.join("src/x86/cpu.c"));
            library.objects(assemble_x86(&tree, &out.join("objects-asm"), &target_os));
        }
        None => {}
    }
    // The two sizes compile the same files, so their objects need separate
    // directories.
    for depth in ["8", "16"] {
        let objects = out.join(format!("objects{depth}"));
        fs::create_dir_all(&objects).expect("create an object directory");
        library.objects(
            compiler()
                .files(TEMPLATES.map(source_file))
                .define("BITDEPTH", depth)
                .out_dir(objects)
                .compile_intermediates(),
        );
    }
    library.compile("dav1d_oracle");
}

/// Assembles dav1d's x86-64 files with `nasm`, or the program `NASM` names.
fn assemble_x86(tree: &Path, objects: &Path, target_os: &str) -> Vec<PathBuf> {
    println!("cargo::rerun-if-env-changed=NASM");
    fs::create_dir_all(objects).expect("create an object directory");
    let nasm = env::var_os("NASM").unwrap_or_else(|| "nasm".into());
    let (format, symbol_prefix) = match target_os {
        "macos" | "ios" => ("macho64", "%define PREFIX 1\n"),
        "windows" => ("win64", ""),
        _ => ("elf64", ""),
    };
    // What meson writes to config.asm. The assembler puts `private_prefix` and
    // an underscore before every name it exports.
    fs::write(
        tree.join("csrc/config.asm"),
        format!(
            "%define ARCH_X86_32 0\n\
             %define ARCH_X86_64 1\n\
             %define FORCE_VEX_ENCODING 0\n\
             %define PIC 1\n\
             %define STACK_ALIGNMENT 16\n\
             %define private_prefix dav1d_oracle\n\
             {symbol_prefix}"
        ),
    )
    .expect("write config.asm");

    let by_set = X86_ASSEMBLY_BY_SET
        .iter()
        .flat_map(|name| ["sse", "avx2", "avx512"].map(|set| format!("{name}_{set}")));
    X86_ASSEMBLY
        .map(String::from)
        .into_iter()
        .chain(by_set)
        .map(|name| {
            let object = objects.join(format!("{name}.o"));
            let status = Command::new(&nasm)
                .args(["-f", format])
                // nasm joins a directory and a file name without a separator.
                .arg(format!("-I{}/", tree.join("src").display()))
                .arg(format!("-I{}/", tree.join("csrc").display()))
                .arg(tree.join("src/x86").join(format!("{name}.asm")))
                .arg("-o")
                .arg(&object)
                .status()
                .expect("run nasm 2.14 or later, which the asm feature needs on x86-64");
            assert!(status.success(), "nasm failed on {name}.asm: {status}");
            object
        })
        .collect()
}

/// The value of `name=` in `vendor/SOURCE`.
fn field<'a>(source: &'a str, name: &str) -> &'a str {
    source
        .lines()
        .find_map(|line| line.strip_prefix(name)?.strip_prefix('='))
        .unwrap_or_else(|| panic!("vendor/SOURCE has no {name}"))
}

/// Copies a directory, renaming the `dav1d_` identifiers of every file.
fn copy_renamed(from: &Path, to: &Path) {
    copy_renamed_if(from, to, &|_| true);
}

/// The same, leaving out the directories `wanted` does not take by name.
fn copy_renamed_if(from: &Path, to: &Path, wanted: &dyn Fn(&OsStr) -> bool) {
    fs::create_dir_all(to).expect("create a source directory");
    for entry in fs::read_dir(from).expect("list a source directory") {
        let entry = entry.expect("list a source directory");
        let (from, to) = (entry.path(), to.join(entry.file_name()));
        if from.is_dir() {
            if wanted(&entry.file_name()) {
                copy_renamed(&from, &to);
            }
        } else {
            let text = fs::read_to_string(&from).expect("read a source file");
            fs::write(&to, text.replace("dav1d_", "dav1d_oracle_")).expect("write a source file");
        }
    }
}
