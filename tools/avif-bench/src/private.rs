//! Temporary files that hold somebody's pictures: on Unix no other user can
//! open them, whatever the mask of this process says. Elsewhere they get what
//! the temporary directory gives.

use std::{
    fs::{self, DirBuilder, File, OpenOptions},
    io,
    path::Path,
};

/// Makes a file to write. Fails when there is anything at `path`, a link
/// included.
pub fn create_file(path: &Path) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options.open(path)
}

/// Makes a file to write in place of the one at `path`, if there is one. That
/// is removed and not opened, so a link there is not followed.
pub fn replace_file(path: &Path) -> io::Result<File> {
    match fs::remove_file(path) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
        _ => create_file(path),
    }
}

/// Makes a directory. Fails when there is anything at `path`.
pub fn create_directory(path: &Path) -> io::Result<()> {
    #[cfg_attr(not(unix), expect(unused_mut))]
    let mut builder = DirBuilder::new();
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(path)
}

#[cfg(all(test, unix))]
mod tests {
    use std::{
        env,
        io::Write,
        os::unix::fs::{PermissionsExt, symlink},
        process::{self, Command},
    };

    use super::*;

    /// Set in the process that has the permissive mask.
    const OPEN_MASK: &str = "AVIF_BENCH_TEST_OPEN_MASK";

    #[test]
    fn nobody_else_can_open_them() {
        if env::var_os(OPEN_MASK).is_none() {
            // All threads share the mask, so a process of its own gets one that
            // takes no permission away.
            let output = Command::new("sh")
                .args(["-c", "umask 000 && exec \"$0\" \"$@\""])
                .arg(env::current_exe().unwrap())
                .args(["--exact", "private::tests::nobody_else_can_open_them"])
                .env(OPEN_MASK, "1")
                .output()
                .unwrap();
            let says = String::from_utf8_lossy(&output.stdout);
            assert!(output.status.success(), "{says}");
            assert!(says.contains("1 passed"), "{says}");
            return;
        }
        let mode = |path: &Path| fs::symlink_metadata(path).unwrap().permissions().mode() & 0o777;
        let directory = env::temp_dir().join(format!("avif-bench-private-{}", process::id()));
        create_directory(&directory).unwrap();
        assert!(create_directory(&directory).is_err());
        let [file, other] = ["file", "other"].map(|name| directory.join(name));
        // The mask is as said: another file is open to all.
        fs::write(&other, "other").unwrap();
        let modes = [&directory, &other].map(|path| mode(path));
        create_file(&file).unwrap().write_all(b"first").unwrap();
        let created = mode(&file);
        let again = create_file(&file).is_err();
        // A link in its place is replaced, and what it leads to is not written.
        fs::remove_file(&file).unwrap();
        symlink(&other, &file).unwrap();
        let through_link = create_file(&file).is_err();
        replace_file(&file).unwrap().write_all(b"second").unwrap();
        let replaced = mode(&file);
        let contents = [&file, &other].map(|path| fs::read_to_string(path).unwrap());
        fs::remove_dir_all(&directory).unwrap();

        assert_eq!(modes, [0o700, 0o666]);
        assert_eq!([created, replaced], [0o600; 2]);
        assert!(again && through_link);
        assert_eq!(contents, ["second", "other"]);
    }
}
