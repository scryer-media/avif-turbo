//! `cargo xtask ci`: the checks `.github/workflows/ci.yml` runs. The workflow
//! runs them through this task, so what passes here is what passes there.

use std::{env, process::Command, process::ExitCode};

use crate::cmd::repo_root;

const USAGE: &str = "\
cargo xtask ci <check>...

  fmt          formatting of every crate
  clippy       lints of the crate, its tools and the fuzz targets
  docs         the crate's documentation, without warnings
  test         tests of the crate, the encoder, the decoder and the reference
               decoder, with the assembly of this machine
  test-scalar  the same tests with the encoder and the decoder kept to their
               portable code
  tools        tests of the benchmark and the reference encoder, and of the
               reference decoder with its assembly
  fuzz         builds the fuzz targets, for which cargo-fuzz has to be
               installed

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

// `enc/` and `dec/` are not linted until their code is folded into the crate.
// The features add code that is linted nowhere else; neither needs libaom.
const CLIPPY: &[Step] = &[
    step(&[
        "clippy",
        "--locked",
        "-p",
        "dav1fe",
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
    args: &["doc", "--locked", "--no-deps", "-p", "dav1fe"],
}];

const TEST: &[Step] = &[
    step(&[
        "nextest",
        "run",
        "--locked",
        "-p",
        "dav1fe",
        "-p",
        "rav1e",
        "-p",
        "rav1d",
        "-p",
        "dav1d-oracle",
        "--no-fail-fast",
    ]),
    step(&[
        "test",
        "--doc",
        "--locked",
        "-p",
        "dav1fe",
        "--no-fail-fast",
    ]),
];

// The encoder chooses its code when it runs. The decoder has no such switch,
// so its portable code is what a build without the `asm` feature has.
const TEST_SCALAR: &[Step] = &[
    Step {
        variable: Some(("RAV1E_CPU_TARGET", "rust")),
        args: &[
            "nextest",
            "run",
            "--locked",
            "-p",
            "dav1fe",
            "-p",
            "rav1e",
            "-p",
            "dav1d-oracle",
            "--no-fail-fast",
        ],
    },
    step(&[
        "nextest",
        "run",
        "--locked",
        "-p",
        "rav1d",
        "--no-default-features",
        "--features",
        "bitdepth_8,bitdepth_16",
        "--no-fail-fast",
    ]),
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
            "fmt" => all(FMT),
            "clippy" => all(CLIPPY),
            "docs" => all(DOCS),
            "test" => all(TEST),
            "test-scalar" => all(TEST_SCALAR),
            "tools" => all(TOOLS),
            "fuzz" => fuzz(),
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

fn run(command: &mut Command, args: &[&str]) -> bool {
    println!("ci: cargo {}", args.join(" "));
    command.status().is_ok_and(|status| status.success())
}
