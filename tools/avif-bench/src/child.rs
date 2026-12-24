//! The process that does an operation once, and the calls that start it.
//!
//! The input goes through the child's standard input: width, height and
//! length as little-endian 64-bit numbers, then the bytes. What it measured
//! comes back on its standard output as JSON.

use std::{
    env,
    hint::black_box,
    io::{self, Read, Write},
    process::{Command, ExitCode, Stdio},
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};

use crate::{
    codec::{self, Implementation, Operation, Settings},
    source::Input,
    usage,
};

/// The first argument of a child process.
pub const COMMAND: &str = "child";
/// The second argument of one that compares samples and measures nothing.
const VERIFY: &str = "verify";

/// What a child process has to do.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Request {
    pub operation: Operation,
    pub implementation: Implementation,
    pub settings: Settings,
}

/// What one run cost.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Sample {
    pub width: u32,
    pub height: u32,
    /// Bytes of AV1 data an encoder wrote.
    pub encoded_bytes: Option<u64>,
    pub wall_ns: u64,
    pub cpu_ns: Option<u64>,
    pub peak_bytes: Option<u64>,
    /// The part of the peak above what was resident before the operation.
    pub added_bytes: Option<u64>,
}

/// Measures one operation in a process of its own.
pub fn run(request: &Request, input: &Input) -> Result<Sample, String> {
    let request = serde_json::to_string(request).map_err(|error| error.to_string())?;
    let output = spawn(&request, input)?;
    serde_json::from_slice(&output).map_err(|error| format!("unreadable measurement: {error}"))
}

/// Decodes a file with this repository's decoder and with dav1d, in a process
/// of its own, and fails when they differ.
pub fn verify(input: &Input) -> Result<(), String> {
    spawn(VERIFY, input).map(drop)
}

/// Starts this program again and gives what it prints.
fn spawn(argument: &str, input: &Input) -> Result<Vec<u8>, String> {
    let program = env::current_exe().map_err(|error| error.to_string())?;
    let mut child = Command::new(program)
        .args([COMMAND, argument])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| error.to_string())?;
    // The child reads all of its input before it prints anything, so neither
    // side can wait for the other. One that dies early leaves a write error,
    // but its exit status says more.
    let written = child
        .stdin
        .take()
        .map_or(Ok(()), |mut stdin| write_input(&mut stdin, input));
    let output = child
        .wait_with_output()
        .map_err(|error| error.to_string())?;
    if !output.status.success() {
        let message = String::from_utf8_lossy(&output.stderr);
        return Err(match message.trim() {
            "" => output.status.to_string(),
            message => message.to_owned(),
        });
    }
    written.map_err(|error| error.to_string())?;
    Ok(output.stdout)
}

fn write_input(stdin: &mut impl Write, input: &Input) -> io::Result<()> {
    let length = input.bytes.len() as u64;
    for number in [input.width.into(), input.height.into(), length] {
        stdin.write_all(&u64::to_le_bytes(number))?;
    }
    stdin.write_all(&input.bytes)
}

fn read_input(stdin: &mut impl Read) -> Result<Input, String> {
    let mut number = || {
        let mut bytes = [0; 8];
        stdin
            .read_exact(&mut bytes)
            .map_err(|error| error.to_string())?;
        Ok::<_, String>(u64::from_le_bytes(bytes))
    };
    let size = [number()?, number()?].map(u32::try_from);
    let length = usize::try_from(number()?).map_err(|error| error.to_string())?;
    // Allocated once and exactly, so that reading leaves nothing behind that
    // would count as memory of the operation.
    let mut bytes = vec![0; length];
    stdin
        .read_exact(&mut bytes)
        .map_err(|error| error.to_string())?;
    match size {
        [Ok(width), Ok(height)] => Ok(Input {
            width,
            height,
            bytes,
        }),
        _ => Err("size out of range".into()),
    }
}

/// What the process does when it is a child.
pub fn main(args: &[String]) -> ExitCode {
    let result = match args {
        [argument] if argument == VERIFY => read_input(&mut io::stdin().lock())
            .and_then(|input| codec::verify(&input.bytes).map_err(|error| error.to_string())),
        [argument] => serde_json::from_str(argument)
            .map_err(|error| error.to_string())
            .and_then(|request| measure(&request))
            .and_then(|sample| serde_json::to_string(&sample).map_err(|error| error.to_string()))
            .map(|sample| println!("{sample}")),
        _ => Err("a child process takes one argument".into()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

fn nanoseconds(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

fn measure(request: &Request) -> Result<Sample, String> {
    let input = read_input(&mut io::stdin().lock())?;
    let resident = usage::resident_memory();
    let cpu_before = usage::cpu_time();
    let start = Instant::now();
    let done = black_box(codec::run(
        request.implementation,
        request.operation,
        black_box(input),
        &request.settings,
    ));
    let wall = start.elapsed();
    let cpu_after = usage::cpu_time();
    let peak = usage::peak_memory();
    let done = done.map_err(|error| error.to_string())?;
    let (width, height) = done.size();
    Ok(Sample {
        width,
        height,
        encoded_bytes: done.encoded_bytes(),
        wall_ns: nanoseconds(wall),
        cpu_ns: cpu_after
            .zip(cpu_before)
            .map(|(after, before)| nanoseconds(after.saturating_sub(before))),
        peak_bytes: peak,
        added_bytes: peak
            .zip(resident)
            .map(|(peak, resident)| peak.saturating_sub(resident)),
    })
}
