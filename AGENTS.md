# Agent and contributor rules for avif-turbo

These rules apply to every automated agent and every human contributor.

## What this repository is

`avif-turbo` reads and writes AVIF still pictures. It is a fork of two projects:

- [rav1e](https://github.com/xiph/rav1e), the AV1 encoder, BSD 2-Clause, taken
  at `d37e52a0` (0.8.1 plus the changes that lower its memory use on still
  pictures). It is in `src/av1/enc/`.
- [rav1d](https://github.com/memorysafety/rav1d), the Rust port of the dav1d
  AV1 decoder, BSD 2-Clause, taken at `570ea3be` (1.1.1). It is in
  `src/av1/dec/`.

It is a hard fork: it is not rebased onto either project, nothing is sent
back, and the code diverges for good. Both histories are kept, so `git log` and `git blame` still name the original
authors.

The fork was made for one reason: **a small AVIF codec.** An AVIF still is one
AV1 intra frame per item. Everything a video codec carries for the frames in
between (motion search and compensation, reference frames, rate control,
lookahead, frame threading) is removed, and so is everything outside the
library (command-line tools, the C interfaces). What is left is tuned for
still pictures: file size, speed and peak memory.

## Layout

- `src/` is the `avif-turbo` crate: the AVIF container, the public API and the
  codec.
- `src/av1/enc/` is the encoder, imported from rav1e, and `src/av1/dec/` the
  decoder, imported from rav1d, both reduced. They are private modules that
  share no code. Each keeps the formatting (`rustfmt.toml` in its folder) and
  the lint list (`mod.rs`) it came with.
- `build.rs` assembles the kernels: NASM on x86-64, the C compiler on AArch64.
- `xtask/` holds the repository tasks. `docs/` holds written summaries.

## Scope

- **Still pictures only.** One coded picture per item: a colour item, an
  optional alpha item, and grids of them. 8, 10 and 12 bits; 4:4:4, 4:2:2,
  4:2:0 and monochrome.
- **Out of scope:** image sequences (animated AVIF) beyond their primary
  still, and layered or progressive AVIF. Both need frames that predict from
  other frames. A file that needs one is refused with an error that says so,
  never decoded wrongly.
- **The decoder reads every still any encoder may write.** Removing a coding
  tool from the decoder needs proof that no intra frame can use it. Palette,
  intra block copy, filter intra, chroma from luma, film grain and
  super-resolution all stay.
- **The encoder writes what it chooses.** It may leave a tool unused; every
  file it writes is a valid AV1 still that dav1d decodes.

## Divergence rules

1. **Every change is ours to make.** There is no upstream to confine a diff
   for. Change what the work needs, where it lives.
2. **Bugs are fixed here.** A bug inherited from rav1e, rav1d or dav1d is a
   bug in this crate; it is fixed and released here.
3. **Keep the `## Fork` section of `CHANGELOG.md` honest.** It records how
   this crate differs from the commits it was taken at. A change that adds to
   that difference is noted there in the same commit.
4. **A removal is complete.** Code removed for being video-only goes with its
   tests, tables, assembly and feature flags. No stub, no dead flag, no
   commented-out block.

## Licence and provenance

The crate is `BSD-2-Clause AND BSD-3-Clause AND BSD-3-Clause-Clear`, with the
Alliance for Open Media patent licence in `PATENTS`. The code from rav1e, rav1d and dav1d, and the
code written here, is BSD-2-Clause. The still-picture encoder settings and
the clean-up of colour under transparent pixels come from the
[ravif](https://github.com/kornelski/cavif-rs) crate, version 0.13.0, and are
BSD-3-Clause, Kornel's; `LICENSE-BSD-3-Clause` is that crate's own licence
file. Encoder decisions tuned for how a picture looks come from
[SVT-AV1-HDR](https://github.com/juliobbv-p/svt-av1-hdr), a fork of SVT-AV1,
at `22f52ae62` (4.3.1), and are BSD-3-Clause-Clear, the Alliance for Open
Media's; `LICENSE-BSD-3-Clause-Clear` is that project's own licence file.

- **Named sources only.** Code comes from rav1e or rav1d at the commits
  above, from a later commit of either that the change names, from dav1d,
  libaom or libavif at a named commit, from ravif 0.13.0, from SVT-AV1-HDR
  at `22f52ae62`, or is written here. All but ravif and SVT-AV1-HDR are BSD
  2-Clause. The AV1 and AVIF specifications, ISO/IEC 14496-12 and
  ISO/IEC 23008-12 may be read freely.
- **Never from a copyleft, weak-copyleft or commercial implementation.** No
  code, table or structure is taken from an MPL, LGPL, GPL, AGPL or
  commercially licensed AVIF, HEIF or AV1 implementation, and none is opened
  as a reference while writing code here. `avif-parse` and `mp4parse` are
  MPL. A change that cannot show where its code came from is not merged.
- **ravif-derived code stays in its own files.** Each starts with a header
  naming ravif and its version, Kornel's copyright line and
  `SPDX-License-Identifier: BSD-3-Clause`, and lists what was changed here.
  Code written here does not go into those files, and theirs does not leave
  them. `LICENSE-BSD-3-Clause` is ravif's own file; do not edit it.
- **SVT-AV1-HDR-derived code stays in its own files.** Each starts with a
  header naming SVT-AV1-HDR, the commit and the files it came from, their
  copyright lines and `SPDX-License-Identifier: BSD-3-Clause-Clear`, and
  lists what was changed here. Code written here does not go into those
  files, and theirs does not leave them. This holds too for code that
  reached this crate through scryer-rav1e. `LICENSE-BSD-3-Clause-Clear` is
  SVT-AV1-HDR's own file; do not edit it.
- **Ported code says so.** A file holding code ported from dav1d, libaom or
  libavif names the files it came from and the commit, keeps the copyright
  line, and lists what was changed here.
- **`PATENTS` is the Alliance for Open Media's own text.** Do not edit it.
- New dependencies must be MIT, Apache-2.0, BSD, ISC, Zlib or Unicode
  licensed. Anything else is refused.

## Codec rules

- **dav1d is the decoding oracle.** AV1 decoding is exact: for every still
  dav1d accepts, this crate produces the same samples. Where the two differ,
  this crate is wrong until the difference is shown to be a dav1d bug, and
  then the test says so.
- **The encoder's output is always valid for dav1d.** Every encoder change is
  covered by a test that decodes the result and checks it against the
  encoder's own reconstruction.
- **Reducing the code does not change the result.** A change that only
  removes video code leaves the encoder's bytes and the decoder's samples
  identical on the test corpus, and its test says so. A change that is meant
  to alter output is made separately.
- Reference implementations in C appear only as dev-dependencies. The
  published crate links no C.
- The portable Rust path is complete on its own. Assembly and other
  architecture-specific code is selected at run time and checked against the
  portable path on the same inputs.
- Thread counts default to one. The consumer asks for more.
- A claim about speed, file size or memory comes with a measurement on a
  named corpus, against libaom or dav1d. Raw results stay outside the
  repository; summaries go in `docs/`.

## Reading hostile images

- **No allocation and no unit of work is sized by a header field without a
  limit check first.** Every number in an AVIF file is attacker-chosen: box
  sizes, item counts, extents and offsets, grid dimensions, the picture size,
  tile counts. Before anything is reserved, walked or decoded from one, it is
  bounded by the bytes the file actually has and by the decoder's limits.
- No input panics, hangs or reads out of bounds. A crafted file that does is
  a security bug; it gets a regression test and, where it fits, a fuzz seed.
- Limits never change what a well-formed image decodes to.

## Unsafe code

The imported code uses `unsafe` and assembly, and new code may. Each `unsafe`
block written or changed here carries a written safety argument.
[docs/unsafe.md](docs/unsafe.md) counts the kinds there are and says what
checks each; a change that adds a kind, or a way to check one, updates it.
`cargo xtask ci miri` runs in CI on every push, and `cargo xtask ci asan`
every night and on request, in its own workflow. Do not suppress a failure
in one of those lanes.

## Repository hygiene

- Commits are SSH-signed. Never pass `--no-gpg-sign`.
- Never run destructive git working-tree operations (`checkout --`,
  `restore`, `reset --hard`, `clean`, `stash`) in a shared checkout.
- Branch names use gitflow prefixes: `feature/…`, `bugfix/…`, `hotfix/…`.
- Do not push. The maintainer pushes. Never push a tag fetched from rav1e or
  rav1d: this repository's tags are its own releases.
- The pre-commit hook (`.githooks/pre-commit`) rejects home paths, the local
  username and secrets. Keep it enabled: `git config core.hooksPath .githooks`.
- Images are tracked only under `tests/`, and `tests/CREDITS.md` records
  where each came from and that it may be redistributed.
- `cargo xtask ci fmt clippy docs test` must pass before a commit is
  proposed; `cargo xtask ci` lists every check CI runs, and CI runs them
  through the same command.
- Any change to the `avif-turbo` crate's code bumps its version, `Cargo.lock` and
  `CHANGELOG.md` in the same change.
- Use `cargo nextest run --no-fail-fast` for test sweeps. Install
  `cargo-nextest` 0.9.143 as in CI. Run doctests separately with
  `cargo test --doc`.
- Keep raw benchmark data, machine-readable reports and profiling bundles
  outside the repository. Commit Markdown summaries and source identities.
