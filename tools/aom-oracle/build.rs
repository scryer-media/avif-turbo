//! Builds libaom's encoder, assembly included, from the checkout that
//! `LIBAOM_SOURCE` names. Everything it writes goes to the build directory.
//!
//! Without `LIBAOM_SOURCE` the crate still compiles, so that the workspace
//! needs neither the checkout nor CMake; it then has no encoder and says so.

use std::{
    env,
    ffi::OsStr,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

const SOURCE_VARIABLE: &str = "LIBAOM_SOURCE";

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=csrc");
    println!("cargo::rerun-if-changed=SOURCE");
    println!("cargo::rerun-if-env-changed={SOURCE_VARIABLE}");

    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("set by cargo"));
    let source = fs::read_to_string(root.join("SOURCE")).expect("read SOURCE");
    let version = field(&source, "version");
    let commit = field(&source, "commit");
    println!("cargo::rustc-env=AOM_ORACLE_VERSION={version}");
    println!("cargo::rustc-env=AOM_ORACLE_COMMIT={commit}");

    let Some(checkout) = env::var_os(SOURCE_VARIABLE).filter(|path| !path.is_empty()) else {
        return;
    };
    if env::var("HOST") != env::var("TARGET") {
        println!("cargo::warning=libaom is only built for the machine that builds it");
        return;
    }
    let checkout = PathBuf::from(checkout);
    check_commit(&checkout, commit);
    let inspect = env::var_os("CARGO_FEATURE_INSPECT").is_some();
    let (build, library) = build_library(&checkout, inspect);

    let mut shim = cc::Build::new();
    shim.file("csrc/shim.c").include(&checkout).warnings(true);
    if inspect {
        // It reads the decoder's own structures, whose headers need the ones
        // the build generates.
        shim.file("csrc/inspect.c").include(&build);
        println!("cargo::rustc-cfg=libaom_inspect");
    }
    shim.compile("aom_oracle_shim");
    // After the shim, which calls it.
    println!("cargo::rustc-link-search=native={}", library.display());
    println!("cargo::rustc-link-lib=static=aom");
    if env::var("CARGO_CFG_TARGET_OS").is_ok_and(|target| target == "linux") {
        println!("cargo::rustc-link-lib=m");
        println!("cargo::rustc-link-lib=pthread");
    }
    println!("cargo::rustc-cfg=libaom");
}

/// The value of `name=` in `SOURCE`.
fn field<'a>(source: &'a str, name: &str) -> &'a str {
    source
        .lines()
        .find_map(|line| line.strip_prefix(name)?.strip_prefix('='))
        .unwrap_or_else(|| panic!("SOURCE has no {name}"))
}

/// Fails unless the checkout holds the commit `SOURCE` names, unchanged.
fn check_commit(checkout: &Path, commit: &str) {
    let git = |args: &[&str]| {
        let output = Command::new("git")
            .arg("-C")
            .arg(checkout)
            .args(args)
            .output();
        let output = output.expect("run git");
        assert!(
            output.status.success(),
            "{SOURCE_VARIABLE} is no git checkout"
        );
        String::from_utf8_lossy(&output.stdout).trim().to_owned()
    };
    assert_eq!(
        git(&["rev-parse", "HEAD"]),
        commit,
        "{SOURCE_VARIABLE} is at another commit than tools/aom-oracle/SOURCE"
    );
    assert_eq!(
        git(&[
            "--no-optional-locks",
            "status",
            "--porcelain",
            "--untracked-files=no"
        ]),
        "",
        "the checkout {SOURCE_VARIABLE} names has changes"
    );
}

/// Builds the static library, with the decoder and its inspection when
/// `inspect` is set. Gives the build directory and the one the library is in.
fn build_library(checkout: &Path, inspect: bool) -> (PathBuf, PathBuf) {
    let build = PathBuf::from(env::var_os("OUT_DIR").expect("set by cargo")).join("libaom");
    let mut configure = Command::new("cmake");
    configure.arg("-S").arg(checkout).arg("-B").arg(&build);
    if Command::new("ninja").arg("--version").output().is_ok() {
        configure.args(["-G", "Ninja"]);
    }
    configure.args([
        // libaom is what is being measured, so it is always optimized.
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_SHARED_LIBS=0",
        "-DCONFIG_PIC=1",
        "-DCONFIG_AV1_ENCODER=1",
        // Only the resizing of video uses libyuv, and it needs a C++ runtime.
        "-DCONFIG_LIBYUV=0",
        "-DCONFIG_WEBM_IO=0",
        "-DENABLE_NASM=1",
        "-DENABLE_APPS=0",
        "-DENABLE_DOCS=0",
        "-DENABLE_EXAMPLES=0",
        "-DENABLE_TESTDATA=0",
        "-DENABLE_TESTS=0",
        "-DENABLE_TOOLS=0",
    ]);
    let inspect = u8::from(inspect);
    configure.arg(format!("-DCONFIG_AV1_DECODER={inspect}"));
    configure.arg(format!("-DCONFIG_INSPECTION={inspect}"));
    if env::var("CARGO_CFG_TARGET_OS").is_ok_and(|target| target == "macos") {
        // What rustc links for; the default is the version of the SDK.
        let version = env::var("MACOSX_DEPLOYMENT_TARGET").unwrap_or("11.0".into());
        configure.arg(format!("-DCMAKE_OSX_DEPLOYMENT_TARGET={version}"));
    }
    run(&mut configure);

    let mut compile = Command::new("cmake");
    compile.arg("--build").arg(&build);
    compile.args(["--config", "Release", "--target", "aom", "--parallel"]);
    compile.arg(
        env::var_os("NUM_JOBS")
            .as_deref()
            .unwrap_or(OsStr::new("1")),
    );
    run(&mut compile);

    // Visual Studio puts the library in a directory of its own.
    let release = build.join("Release");
    let library = if release.is_dir() {
        release
    } else {
        build.clone()
    };
    (build, library)
}

fn run(command: &mut Command) {
    let status = command.status().expect("run cmake");
    assert!(status.success(), "cmake failed: {status}");
}
