//! Compiles the vendored dav1d: portable C only, no assembly, both sample
//! sizes. No meson, ninja, nasm or network is needed, only a C compiler.
//!
//! The decoder in this repository exports dav1d's own C function names. A
//! program that links both would otherwise have two of each, and the linker
//! could quietly give one library's calls to the other. So the sources are
//! copied to the build directory with every `dav1d_` identifier renamed to
//! `dav1d_oracle_`, and compiled there; `vendor/` itself stays as released.

use std::{
    env, fs,
    path::{Path, PathBuf},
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
    copy_renamed(&root.join("vendor/src"), &tree.join("src"));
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
        build
    };
    let source_file = |name: &str| tree.join("src").join(format!("{name}.c"));

    let mut library = compiler();
    library.files(SOURCES.map(source_file));
    library.file(tree.join("csrc/shim.c"));
    if target_os == "windows" {
        library.file(tree.join("src/win32/thread.c"));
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

/// The value of `name=` in `vendor/SOURCE`.
fn field<'a>(source: &'a str, name: &str) -> &'a str {
    source
        .lines()
        .find_map(|line| line.strip_prefix(name)?.strip_prefix('='))
        .unwrap_or_else(|| panic!("vendor/SOURCE has no {name}"))
}

/// Copies a directory, renaming the `dav1d_` identifiers of every file.
fn copy_renamed(from: &Path, to: &Path) {
    fs::create_dir_all(to).expect("create a source directory");
    for entry in fs::read_dir(from).expect("list a source directory") {
        let entry = entry.expect("list a source directory");
        let (from, to) = (entry.path(), to.join(entry.file_name()));
        if from.is_dir() {
            copy_renamed(&from, &to);
        } else {
            let text = fs::read_to_string(&from).expect("read a source file");
            fs::write(&to, text.replace("dav1d_", "dav1d_oracle_")).expect("write a source file");
        }
    }
}
