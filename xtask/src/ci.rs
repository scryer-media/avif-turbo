//! `cargo xtask ci`: the checks `.github/workflows/ci.yml` runs. The workflow
//! runs them through this task, so what passes here is what passes there.

use std::{
    env,
    path::Path,
    process::{Command, ExitCode},
};

use crate::cmd::repo_root;

const USAGE: &str = "\
cargo xtask ci <check>...

  fmt          formatting of every crate
  clippy       lints of the crate, its tools and the fuzz targets
  docs         the crate's documentation, without warnings
  msrv         everything compiles with the oldest Rust the crate names,
               which has to be installed
  test         tests of the crate and the reference decoder, with the assembly
               of this machine
  doctests     the examples in the crate's documentation and README alone
  test-scalar  the same tests with the encoder kept to its portable code, and
               those of the crate built without assembly or vector kernels
  test-scalar-encoder, test-scalar-portable
               one half of test-scalar
  test-levels  the tests of the crate once for each CPU level with assembly
               that this machine has, held to it
  tools        tests of the benchmark and the reference encoder, and of the
               reference decoder with its assembly
  wasm         builds the crate for WebAssembly with and without its vector
               kernels, and tests it with them, for which wasmtime has to
               be installed
  fuzz         builds the fuzz targets, for which cargo-fuzz has to be
               installed
  android compiles the crate for Android, on 64-bit and 32-bit Arm and on
          x86-64, for which those targets have to be installed
  ios     compiles the crate for iOS and for its simulators, the same way
  miri         runs tests of the portable code in Miri, which has to be
               installed for the compiler of the fuzz targets
  asan         runs the tests with AddressSanitizer, with the same compiler:
               those of the portable code, then those of the assembly
  asan-portable, asan-kernels
               one half of asan

x86-64 needs NASM. Nothing here needs libaom.";

/// One command, with the variable it runs under when it needs one.
struct Step {
    variable: Option<(&'static str, &'static str)>,
    args: &'static [&'static str],
}

const fn step(args: &'static [&'static str]) -> Step {
    Step {
        variable: None,
        args,
    }
}

const FMT: &[Step] = &[
    step(&["fmt", "--all", "--check"]),
    step(&["fmt", "--manifest-path", "fuzz/Cargo.toml", "--check"]),
];

/// The imported code, whose folders have a `rustfmt.toml` of their own.
/// `cargo fmt` formats a crate by one file, so it leaves them out.
const FORMATTED_APART: &[&str] = &["src/av1/enc", "src/av1/dec"];

// The features add code that is linted nowhere else; neither needs libaom.
const CLIPPY: &[Step] = &[
    step(&[
        "clippy",
        "--locked",
        "-p",
        "avif-turbo",
        "-p",
        "xtask",
        "-p",
        "aom-oracle",
        "-p",
        "avif-bench",
        "-p",
        "dav1d-oracle",
        "--features",
        "aom-oracle/inspect,avif-bench/dav1d-asm",
        "--all-targets",
        "--no-deps",
        "--",
        "-D",
        "warnings",
    ]),
    step(&[
        "clippy",
        "--locked",
        "--manifest-path",
        "fuzz/Cargo.toml",
        "--all-targets",
        "--no-deps",
        "--",
        "-D",
        "warnings",
    ]),
];

const DOCS: &[Step] = &[Step {
    variable: Some(("RUSTDOCFLAGS", "-D warnings")),
    args: &["doc", "--locked", "--no-deps", "-p", "avif-turbo"],
}];

const TEST: &[Step] = &[
    step(&[
        "nextest",
        "run",
        "--locked",
        "-p",
        "avif-turbo",
        "-p",
        "dav1d-oracle",
        "--no-fail-fast",
    ]),
    step(&[
        "test",
        "--doc",
        "--locked",
        "-p",
        "avif-turbo",
        "--no-fail-fast",
    ]),
];

// The encoder can be held to portable code when it runs. Some of the decoder's
// functions are chosen when it is compiled, so its portable code is what a
// build without any assembly has.
const TEST_SCALAR: &[Step] = &[
    Step {
        variable: Some(("RAV1E_CPU_TARGET", "rust")),
        args: &[
            "nextest",
            "run",
            "--locked",
            "-p",
            "avif-turbo",
            "-p",
            "dav1d-oracle",
            "--no-fail-fast",
        ],
    },
    Step {
        variable: Some(("RUSTFLAGS", "--cfg avif_turbo_portable")),
        args: &[
            "nextest",
            "run",
            "--locked",
            "-p",
            "avif-turbo",
            "--no-fail-fast",
        ],
    },
];

/// The variables that hold the encoder and the decoder to a CPU level. The
/// decoder reads its own only in a build with `CPU_TARGET`.
const LEVEL_VARIABLES: [&str; 2] = ["RAV1E_CPU_TARGET", "RAV1D_CPU_TARGET"];

const CPU_TARGET: (&str, &str) = ("RUSTFLAGS", "--cfg avif_turbo_cpu_target");

const TEST_AT_LEVEL: &[&str] = &[
    "nextest",
    "run",
    "--locked",
    "-p",
    "avif-turbo",
    "--no-fail-fast",
];

const TOOLS: &[Step] = &[step(&[
    "nextest",
    "run",
    "--locked",
    "-p",
    "aom-oracle",
    "-p",
    "avif-bench",
    "-p",
    "dav1d-oracle",
    "--features",
    "avif-bench/dav1d-asm",
    "--no-fail-fast",
])];

/// What Miri runs, and the model of borrows it holds that to: the code that
/// keeps `unsafe` behind an interface, and small pictures all the way through
/// both halves. It is a hundred times slower than a build without
/// optimization, so whatever loops over large inputs is left to
/// AddressSanitizer. `docs/unsafe.md` says what each lane is there for.
const MIRI: &[(&str, &[&str])] = &[
    (
        STACKED_BORROWS,
        &[
            "miri",
            "test",
            "--locked",
            "-p",
            "avif-turbo",
            "--lib",
            "--",
            "av1::dec::align",
            "av1::dec::disjoint_mut",
            "av1::dec::fallible",
            "av1::dec::getbits",
            "av1::enc::ec::test::booleans",
            "av1::enc::ec::test::cdf",
            "av1::enc::ec::test::mixed",
            "av1::enc::ec::test::recordings",
            "av1::enc::tiling::plane_region",
            "av1::enc::tiling::tile_blocks",
            "av1::enc::tiling::tiler::test::test_tile_blocks",
            "av1::enc::util::align",
            "av1::tests",
        ],
    ),
    (
        STACKED_BORROWS,
        &[
            "miri",
            "test",
            "--locked",
            "-p",
            "avif-turbo",
            "--test",
            "round_trip",
            "--",
            "a_small_picture_comes_back",
        ],
    ),
    // The planes of the tiles of a frame do not keep to Stacked Borrows: each
    // is made from a borrow of the whole frame while the others are in use.
    (
        TREE_BORROWS,
        &[
            "miri",
            "test",
            "--locked",
            "-p",
            "avif-turbo",
            "--lib",
            "--",
            "av1::enc::tiling::tiler::test::test_tile_write",
        ],
    ),
    // The one test on threads, which is there to look for data races. Rayon's
    // `crossbeam-epoch` does not keep to Stacked Borrows, and it holds on to
    // memory until the program ends, which Miri would report as leaked.
    (
        THREADS,
        &[
            "miri",
            "test",
            "--locked",
            "-p",
            "avif-turbo",
            "--test",
            "round_trip",
            "--",
            "a_small_picture_is_the_same_on_two_threads",
        ],
    ),
];
/// The tests read files, and the time to seed a hash map with.
const STACKED_BORROWS: &str = "-Zmiri-disable-isolation";
const TREE_BORROWS: &str = "-Zmiri-disable-isolation -Zmiri-tree-borrows";
const THREADS: &str = "-Zmiri-disable-isolation -Zmiri-tree-borrows -Zmiri-ignore-leaks";

/// What AddressSanitizer runs. It does not see what assembly reads and writes,
/// so the first run has none. `memory` counts allocations, which the sanitizer
/// pads.
const ASAN: &[&str] = &[
    "nextest",
    "run",
    "--locked",
    "-p",
    "avif-turbo",
    "--no-fail-fast",
    "-E",
    "not binary(memory)",
    "--target",
];
const ASAN_FLAGS: &[&str] = &[
    "-Zsanitizer=address --cfg avif_turbo_portable",
    "-Zsanitizer=address",
];

/// The target feature that the vector kernels of WebAssembly are chosen by.
const SIMD128: (&str, &str) = ("RUSTFLAGS", "-C target-feature=+simd128");

const BUILD_WASM: &[&str] = &[
    "build",
    "--locked",
    "-p",
    "avif-turbo",
    "--target",
    "wasm32-unknown-unknown",
];

const TEST_WASM: &[&str] = &[
    "nextest",
    "run",
    "--locked",
    "-p",
    "avif-turbo",
    "--target",
    "wasm32-wasip1",
    "--no-fail-fast",
];

pub fn ci(args: impl Iterator<Item = String>) -> ExitCode {
    env::set_current_dir(repo_root()).expect("enter the repository root");
    let checks: Vec<String> = args.collect();
    if checks.is_empty() {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    }
    if checks
        .iter()
        .any(|check| check == "-h" || check == "--help")
    {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let mut failed = Vec::new();
    for check in &checks {
        let passed = match check.as_str() {
            "fmt" => fmt(),
            "clippy" => all(CLIPPY),
            "docs" => all(DOCS),
            "msrv" => msrv(),
            "android" => compiles_for(ANDROID),
            "ios" => compiles_for(IOS),
            "test" => all(TEST),
            "doctests" => all(&TEST[1..]),
            "test-scalar" => all(TEST_SCALAR),
            "test-scalar-encoder" => all(&TEST_SCALAR[..1]),
            "test-scalar-portable" => all(&TEST_SCALAR[1..]),
            "test-levels" => test_levels(),
            "tools" => all(TOOLS),
            "wasm" => wasm(),
            "fuzz" => fuzz(),
            "miri" => miri(),
            "asan" => asan(ASAN_FLAGS),
            "asan-portable" => asan(&ASAN_FLAGS[..1]),
            "asan-kernels" => asan(&ASAN_FLAGS[1..]),
            other => {
                eprintln!("ci: unknown check '{other}'\n\n{USAGE}");
                return ExitCode::from(2);
            }
        };
        if !passed {
            failed.push(check.as_str());
        }
    }
    if failed.is_empty() {
        ExitCode::SUCCESS
    } else {
        eprintln!("ci: failed: {}", failed.join(", "));
        ExitCode::FAILURE
    }
}

/// Checks the formatting of every crate, and of the code that has its own.
fn fmt() -> bool {
    let mut passed = all(FMT);
    for folder in FORMATTED_APART {
        let module = format!("{folder}/mod.rs");
        let args = [
            "--check",
            "--edition",
            "2024",
            "--config-path",
            folder,
            &module,
        ];
        passed &= run(Command::new("rustfmt").args(args), &args);
    }
    passed
}

/// The Android targets a phone, a tablet or an emulator runs.
const ANDROID: &[&str] = &[
    "aarch64-linux-android",
    "armv7-linux-androideabi",
    "x86_64-linux-android",
];

/// The iOS targets: a device, and the simulators of both kinds of Mac.
const IOS: &[&str] = &[
    "aarch64-apple-ios",
    "aarch64-apple-ios-sim",
    "x86_64-apple-ios",
];

/// Compiles the library for each of `targets`, also after one failed. Nothing
/// is linked, so this needs the targets of the compiler and no more, unless
/// the build assembles code for them.
fn compiles_for(targets: &[&str]) -> bool {
    let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let mut passed = true;
    for target in targets {
        let args = ["check", "--locked", "--lib", "--target", target];
        passed &= run(Command::new(&cargo).args(args), &args);
    }
    passed
}

/// Runs every step, also after one failed, and says whether all passed.
fn all(steps: &[Step]) -> bool {
    let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let mut passed = true;
    for step in steps {
        let mut command = Command::new(&cargo);
        command.args(step.args);
        if let Some((name, value)) = step.variable {
            println!("ci: {name}='{value}'");
            command.env(name, value);
        }
        passed &= run(&mut command, step.args);
    }
    passed
}

/// The CPU levels with assembly, from the oldest to the newest, and whether
/// this CPU has each.
fn cpu_levels() -> Vec<(&'static str, bool)> {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::is_x86_feature_detected as has;
        let avx512 = has!("avx512f")
            && has!("avx512cd")
            && has!("avx512bw")
            && has!("avx512dq")
            && has!("avx512vl");
        let avx512icl = avx512
            && has!("avx512vnni")
            && has!("avx512ifma")
            && has!("avx512vbmi")
            && has!("avx512vbmi2")
            && has!("avx512vpopcntdq")
            && has!("avx512bitalg")
            && has!("gfni")
            && has!("vaes")
            && has!("vpclmulqdq");
        vec![
            ("sse2", true),
            ("ssse3", has!("ssse3")),
            ("sse4_1", has!("sse4.1")),
            ("avx2", has!("avx2")),
            ("avx512", avx512),
            ("avx512icl", avx512icl),
        ]
    }
    #[cfg(target_arch = "aarch64")]
    {
        vec![("neon", true)]
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        Vec::new()
    }
}

/// Runs the tests once for each level, and says at the end which ones ran.
fn test_levels() -> bool {
    let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let mut results = Vec::new();
    for (level, present) in cpu_levels() {
        if !present {
            results.push(format!("{level}: not run, this CPU has none"));
            continue;
        }
        let mut command = Command::new(&cargo);
        command.args(TEST_AT_LEVEL).env(CPU_TARGET.0, CPU_TARGET.1);
        for name in LEVEL_VARIABLES {
            println!("ci: {name}='{level}'");
            command.env(name, level);
        }
        let result = if run(&mut command, TEST_AT_LEVEL) {
            "passed"
        } else {
            "failed"
        };
        results.push(format!("{level}: {result}"));
    }
    println!("ci: test-levels: {}", results.join("; "));
    !results.iter().any(|result| result.ends_with("failed"))
}

/// Builds for WebAssembly, and runs the tests in wasmtime.
fn wasm() -> bool {
    let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let root = env::current_dir().expect("find the repository root");
    // The tests read files of the repository by their paths on this machine.
    let runner = format!("wasmtime run --dir={}", root.display());
    let vectors: &[_] = &[SIMD128];
    let testing = &[SIMD128, ("CARGO_TARGET_WASM32_WASIP1_RUNNER", &runner)];
    let mut passed = true;
    for (args, variables) in [
        (BUILD_WASM, &[][..]),
        (BUILD_WASM, vectors),
        (TEST_WASM, testing),
    ] {
        let mut command = Command::new(&cargo);
        command.args(args);
        for (name, value) in variables {
            println!("ci: {name}='{value}'");
            command.env(name, value);
        }
        passed &= run(&mut command, args);
    }
    passed
}

/// Builds the fuzz targets with the compiler `fuzz/rust-toolchain.toml` pins.
fn fuzz() -> bool {
    // rustup hands down the toolchain it started this program with, in front
    // of the one the directory asks for.
    let in_fuzz = |args: &[&str]| {
        let mut command = Command::new("cargo");
        command.args(args).current_dir("fuzz");
        command.env_remove("RUSTUP_TOOLCHAIN");
        run(&mut command, args)
    };
    // `cargo fuzz` has no `--locked`, so what that would refuse is looked for
    // first.
    in_fuzz(&["tree", "--locked", "--quiet", "--depth", "0"]) && in_fuzz(&["fuzz", "build"])
}

/// The compiler `fuzz/rust-toolchain.toml` pins, which Miri and the sanitizers
/// need too.
fn nightly() -> String {
    let file = include_str!("../../fuzz/rust-toolchain.toml");
    let channel = file
        .lines()
        .find_map(|line| line.strip_prefix("channel = "))
        .expect("a channel in fuzz/rust-toolchain.toml");
    channel.trim_matches('"').to_owned()
}

/// The oldest compiler the crate says it builds with.
fn minimum() -> String {
    let file = include_str!("../../Cargo.toml");
    let version = file
        .lines()
        .find_map(|line| line.strip_prefix("rust-version = "))
        .expect("a rust-version in Cargo.toml");
    version.trim_matches('"').to_owned()
}

/// Compiles everything with the oldest compiler.
fn msrv() -> bool {
    let args = ["check", "--locked", "--workspace", "--all-targets"];
    let mut command = Command::new("cargo");
    let version = minimum();
    println!("ci: RUSTUP_TOOLCHAIN='{version}'");
    command.args(args).env("RUSTUP_TOOLCHAIN", version);
    run(&mut command, &args)
}

/// Runs a few tests in Miri.
fn miri() -> bool {
    let mut passed = true;
    for (flags, args) in MIRI {
        let mut command = Command::new("cargo");
        command.args(*args).env("RUSTUP_TOOLCHAIN", nightly());
        println!("ci: MIRIFLAGS='{flags}'");
        command.env("MIRIFLAGS", flags);
        passed &= run(&mut command, args);
    }
    passed
}

/// Runs the tests with AddressSanitizer. A target has to be named, or build
/// scripts and procedural macros would be built with it too.
fn asan(builds: &[&str]) -> bool {
    let version = Command::new("rustc").arg("-vV").output();
    let version = String::from_utf8(version.expect("run rustc").stdout).expect("text");
    let host = version
        .lines()
        .find_map(|line| line.strip_prefix("host: "))
        .expect("a host in what rustc says");
    let mut args = ASAN.to_vec();
    args.push(host);
    let mut passed = true;
    for flags in builds {
        let mut command = Command::new("cargo");
        command.args(&args).env("RUSTUP_TOOLCHAIN", nightly());
        println!("ci: RUSTFLAGS='{flags}'");
        command.env("RUSTFLAGS", flags);
        passed &= run(&mut command, &args);
    }
    passed
}

fn run(command: &mut Command, args: &[&str]) -> bool {
    let program = Path::new(command.get_program()).file_stem();
    let program = program.unwrap_or_default().display();
    println!("ci: {program} {}", args.join(" "));
    command.status().is_ok_and(|status| status.success())
}
