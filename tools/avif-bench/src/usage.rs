//! What this process has used of the machine. A figure the system does not
//! give is `None`.

use std::time::Duration;

/// User and system time of all threads so far.
#[cfg(unix)]
pub fn cpu_time() -> Option<Duration> {
    let usage = rusage()?;
    let duration = |time: libc::timeval| {
        let seconds = u64::try_from(time.tv_sec).ok()?;
        let micros = u64::try_from(time.tv_usec).ok()?;
        Some(Duration::from_secs(seconds) + Duration::from_micros(micros))
    };
    Some(duration(usage.ru_utime)? + duration(usage.ru_stime)?)
}

#[cfg(unix)]
fn rusage() -> Option<libc::rusage> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: the pointer is to a `struct rusage` that may be written.
    let status = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
    // SAFETY: a `struct rusage` is numbers only, so zeroes are a valid one,
    // whether or not the call wrote to it.
    (status == 0).then(|| unsafe { usage.assume_init() })
}

/// What the processor counted for all threads of this process.
#[derive(Clone, Copy, Debug)]
pub struct Counters {
    /// Instructions retired. The least disturbed by what else runs.
    pub instructions: u64,
    pub cycles: u64,
}

/// The counts so far.
#[cfg(target_vendor = "apple")]
pub fn counters() -> Option<Counters> {
    let mut info = std::mem::MaybeUninit::<libc::rusage_info_v4>::zeroed();
    // SAFETY: the buffer is a `struct rusage_info_v4`, which is what the
    // flavor asks for, and asking a process about itself is always allowed.
    let status = unsafe {
        libc::proc_pid_rusage(
            libc::getpid(),
            libc::RUSAGE_INFO_V4,
            info.as_mut_ptr().cast(),
        )
    };
    // SAFETY: the structure is numbers only, so zeroes are a valid one.
    let info = (status == 0).then(|| unsafe { info.assume_init() })?;
    // A processor that is not counted, as in a virtual machine, gives zeroes.
    (info.ri_instructions > 0).then_some(Counters {
        instructions: info.ri_instructions,
        cycles: info.ri_cycles,
    })
}

#[cfg(not(target_vendor = "apple"))]
pub fn counters() -> Option<Counters> {
    None
}

/// The most memory resident at once so far, in bytes.
#[cfg(target_vendor = "apple")]
pub fn peak_memory() -> Option<u64> {
    // In bytes here, unlike elsewhere.
    u64::try_from(rusage()?.ru_maxrss).ok()
}

/// The memory resident now, in bytes.
#[cfg(target_vendor = "apple")]
pub fn resident_memory() -> Option<u64> {
    let mut info = std::mem::MaybeUninit::<libc::proc_taskinfo>::zeroed();
    let size = size_of::<libc::proc_taskinfo>() as libc::c_int;
    // SAFETY: the buffer is a `struct proc_taskinfo` of the size given, and
    // asking a process about itself is always allowed.
    let written = unsafe {
        libc::proc_pidinfo(
            libc::getpid(),
            libc::PROC_PIDTASKINFO,
            0,
            info.as_mut_ptr().cast(),
            size,
        )
    };
    // SAFETY: the structure is numbers only, so zeroes are a valid one.
    (written == size).then(|| unsafe { info.assume_init() }.pti_resident_size)
}

/// The most memory resident at once so far, in bytes. Not `ru_maxrss`: Linux
/// starts that at the peak of the process that ran this one.
#[cfg(target_os = "linux")]
pub fn peak_memory() -> Option<u64> {
    status_field("VmHWM:")
}

/// The memory resident now, in bytes.
#[cfg(target_os = "linux")]
pub fn resident_memory() -> Option<u64> {
    status_field("VmRSS:")
}

#[cfg(target_os = "linux")]
fn status_field(name: &str) -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let value = status.lines().find_map(|line| line.strip_prefix(name))?;
    let kilobytes: u64 = value.trim().strip_suffix("kB")?.trim().parse().ok()?;
    Some(kilobytes * 1024)
}

#[cfg(not(unix))]
pub fn cpu_time() -> Option<Duration> {
    None
}

#[cfg(not(any(target_vendor = "apple", target_os = "linux")))]
pub fn peak_memory() -> Option<u64> {
    None
}

#[cfg(not(any(target_vendor = "apple", target_os = "linux")))]
pub fn resident_memory() -> Option<u64> {
    None
}
