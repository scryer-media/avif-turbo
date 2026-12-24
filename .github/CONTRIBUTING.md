# Contributing

Thanks for looking. A few things before you open a pull request:

- Read [AGENTS.md](../AGENTS.md); the fork rules there apply to humans too.
- This is a hard **fork** of [rav1e](https://github.com/xiph/rav1e) and
  [rav1d](https://github.com/memorysafety/rav1d). It is not rebased onto
  either and nothing is sent back, so a fix lands here on its own terms.
- It covers AVIF still pictures only. Video, image sequences and layered
  images are out of scope.
- Code comes from the projects named in "Licence and provenance" in
  [AGENTS.md](../AGENTS.md), or from you. Never from a copyleft,
  weak-copyleft or commercially licensed implementation. By contributing you
  license your work as BSD-2-Clause.
- Run the checks listed under "Repository hygiene" in
  [AGENTS.md](../AGENTS.md) locally. The build needs NASM on x86-64 and clang
  on ARM64.
- Record every divergence from the two projects in the "Fork" section of
  [CHANGELOG.md](../CHANGELOG.md), in the same change.
- Enable the hooks once per clone: `git config core.hooksPath .githooks`.

Install the test runner with `cargo install cargo-nextest --locked --version 0.9.143`.
Nextest runs unit and integration tests; Cargo runs doctests.
