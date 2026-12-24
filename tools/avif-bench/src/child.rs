//! The process that does an operation once, and the calls that start it.
//!
//! The input goes through the child's standard input: width, height and
//! length as little-endian 64-bit numbers, then the bytes. What it measured
//! comes back on its standard output as a line of JSON, followed by what an
//! encoder wrote.

use std::{
    env,
    hint::black_box,
    io::{self, Read, Write},
    process::{Command, ExitCode, Stdio},
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};

use crate::{
    codec::{self, Av1, Encoded, Implementation, Operation, Settings},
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
    pub av1_bytes: Option<u64>,
    /// Bytes of the AVIF file, from an encoder that writes one.
    pub file_bytes: Option<u64>,
    pub wall_ns: u64,
    pub cpu_ns: Option<u64>,
    /// Instructions retired and cycles taken by all threads, where the system
    /// tells.
    pub instructions: Option<u64>,
    pub cycles: Option<u64>,
    pub peak_bytes: Option<u64>,
    /// The part of the peak above what was resident before the operation.
    pub added_bytes: Option<u64>,
}

/// The line of JSON.
#[derive(Serialize, Deserialize)]
struct Reply {
    sample: Sample,
    /// How the bytes after the line divide, when an encoder wrote some.
    encoded: Option<Parts>,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
enum Parts {
    File,
    Av1 { color: usize, alpha: Option<usize> },
}

/// Measures one operation in a process of its own. Also gives what an encoder
/// wrote.
pub fn run(request: &Request, input: &Input) -> Result<(Sample, Option<Encoded>), String> {
    let request = serde_json::to_string(request).map_err(|error| error.to_string())?;
    read_reply(&spawn(&request, input)?)
}

fn write_reply(
    output: &mut impl Write,
    sample: Sample,
    encoded: Option<&Encoded>,
) -> Result<(), String> {
    let reply = Reply {
        sample,
        encoded: encoded.map(|encoded| match encoded {
            Encoded::File(_) => Parts::File,
            Encoded::Av1(av1) => Parts::Av1 {
                color: av1.color.len(),
                alpha: av1.alpha.as_ref().map(Vec::len),
            },
        }),
    };
    let mut line = serde_json::to_vec(&reply).map_err(|error| error.to_string())?;
    line.push(b'\n');
    let parts = match encoded {
        None => [None, None],
        Some(Encoded::File(file)) => [Some(file), None],
        Some(Encoded::Av1(av1)) => [Some(&av1.color), av1.alpha.as_ref()],
    };
    [&line]
        .into_iter()
        .chain(parts.into_iter().flatten())
        .try_for_each(|part| output.write_all(part))
        .and_then(|()| output.flush())
        .map_err(|error| error.to_string())
}

fn read_reply(output: &[u8]) -> Result<(Sample, Option<Encoded>), String> {
    let end = output.iter().position(|&byte| byte == b'\n');
    let (line, bytes) = output.split_at(end.unwrap_or(output.len()));
    let reply: Reply =
        serde_json::from_slice(line).map_err(|error| format!("unreadable measurement: {error}"))?;
    let encoded = reply.encoded.map(|parts| {
        // After the line break.
        let bytes = bytes.get(1..)?;
        let (color, alpha) = match parts {
            Parts::File => return Some(Encoded::File(bytes.to_vec())),
            Parts::Av1 { color, alpha } => (color, alpha),
        };
        let (color, rest) = bytes.split_at_checked(color)?;
        (rest.len() == alpha.unwrap_or(0)).then(|| {
            Encoded::Av1(Av1 {
                color: color.to_vec(),
                alpha: alpha.map(|_| rest.to_vec()),
            })
        })
    });
    match encoded {
        Some(None) => Err("the encoded image is incomplete".into()),
        encoded => Ok((reply.sample, encoded.flatten())),
    }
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
            .and_then(|(sample, encoded)| {
                write_reply(&mut io::stdout().lock(), sample, encoded.as_ref())
            }),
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

fn measure(request: &Request) -> Result<(Sample, Option<Encoded>), String> {
    let input = read_input(&mut io::stdin().lock())?;
    let resident = usage::resident_memory();
    let cpu_before = usage::cpu_time();
    let counters_before = usage::counters();
    let start = Instant::now();
    let done = black_box(codec::run(
        request.implementation,
        request.operation,
        black_box(input),
        &request.settings,
    ));
    let wall = start.elapsed();
    let counters = usage::counters().zip(counters_before);
    let cpu_after = usage::cpu_time();
    let peak = usage::peak_memory();
    let done = done.map_err(|error| error.to_string())?;
    let (width, height) = done.size();
    let encoded = done.into_encoded();
    let lengths = encoded.as_ref().map(Encoded::lengths).transpose();
    let lengths = lengths.map_err(|error| error.to_string())?;
    let sample = Sample {
        width,
        height,
        av1_bytes: lengths.map(|lengths| lengths.av1 as u64),
        file_bytes: lengths.and_then(|lengths| Some(lengths.file? as u64)),
        wall_ns: nanoseconds(wall),
        cpu_ns: cpu_after
            .zip(cpu_before)
            .map(|(after, before)| nanoseconds(after.saturating_sub(before))),
        instructions: counters
            .map(|(after, before)| after.instructions.saturating_sub(before.instructions)),
        cycles: counters.map(|(after, before)| after.cycles.saturating_sub(before.cycles)),
        peak_bytes: peak,
        added_bytes: peak
            .zip(resident)
            .map(|(peak, resident)| peak.saturating_sub(resident)),
    };
    Ok((sample, encoded))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hands_back_what_an_encoder_wrote() {
        let sample = Sample {
            width: 3,
            height: 4,
            av1_bytes: Some(5),
            file_bytes: None,
            wall_ns: 6,
            cpu_ns: None,
            instructions: Some(8),
            cycles: None,
            peak_bytes: Some(7),
            added_bytes: None,
        };
        // A line break in the data has to stay data.
        let color = b"ab\ncd".to_vec();
        for alpha in [None, Some(b"\nalpha".to_vec())] {
            let encoded = Encoded::Av1(Av1 {
                color: color.clone(),
                alpha,
            });
            let mut output = Vec::new();
            write_reply(&mut output, sample.clone(), Some(&encoded)).expect("it is written");
            let (read, read_encoded) = read_reply(&output).expect("it is read");
            assert_eq!((read.width, read.wall_ns), (3, 6));
            assert_eq!(read_encoded, Some(encoded));
            output.pop();
            assert!(read_reply(&output).is_err());
        }
        let file = Encoded::File(color);
        let mut output = Vec::new();
        write_reply(&mut output, sample.clone(), Some(&file)).expect("it is written");
        assert!(read_reply(&output).is_ok_and(|(_, encoded)| encoded == Some(file)));

        let mut output = Vec::new();
        write_reply(&mut output, sample, None).expect("it is written");
        assert!(read_reply(&output).is_ok_and(|(_, encoded)| encoded.is_none()));
    }
}
