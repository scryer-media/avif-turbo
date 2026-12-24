# Changelog

## Fork

How this crate differs from the two projects it was taken from:
[rav1e](https://github.com/xiph/rav1e) at `d37e52a0` (0.8.1, plus the
changes that lower its memory use on still pictures), under `enc/`, and
[rav1d](https://github.com/memorysafety/rav1d) at `570ea3be` (1.1.1), under
`dec/`.

- Both are members of one Cargo workspace. Their own workspace and profile
  sections, lock files, continuous integration files and toolchain pins are
  removed; the repository root has one of each.
- The minimum Rust version of the `dav1fe` crate is 1.97.1 and its edition is
  2024.

## 0.1.0 (unreleased)

The first version of the fork. The encoder and the decoder build as imported.
The `dav1fe` crate has no public API yet.
