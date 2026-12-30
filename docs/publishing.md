# Publishing

A release is one run of `.github/workflows/release.yml`, started from the
Actions tab on `main`. It releases the version `Cargo.toml` has; none is typed.
Nothing is tagged, pushed or published from a releaser's machine. Only the
release owner can run it: the jobs are skipped for any other account, and for
a rerun that another account starts.

## Setup

- **Trusted publishing** at
  `https://crates.io/crates/avif-turbo/settings`: repository owner
  `scryer-media`, repository `avif-turbo`, workflow `release.yml`, environment
  `crates-io`. No secrets are needed: the workflow gets a short-lived token
  from crates.io through OIDC.
- **The `crates-io` environment** of the GitHub repository allows the branch
  `main` and has a required reviewer, who approves each publish.
- **The repository variable `RELEASE_OWNER_ID`** holds the account id of the
  release owner. Without it no job of the workflow runs.

The release workflow needs `contents: write` to create the tag and the GitHub
release, which it requests for that job only.

## Each release

1. On `main`:
   - set `version` in `Cargo.toml` and refresh `Cargo.lock`;
   - make sure `CHANGELOG.md` has a `## <version>` heading that is not marked
     unreleased (the `## Fork` section stays where it is; it is the record of
     the divergence from rav1e and rav1d, not a release note);
   - commit, signed, and push. Wait for `ci` to go green on that commit.
2. Actions → `release` → Run workflow, branch `main`, with `dry_run` left
   on. The run refuses a branch other than `main`, a version below the newest
   on crates.io, a changelog section missing or still marked unreleased, a
   tag `v<version>` at another commit, a commit whose push to `main` did not
   pass `ci`, a public API change larger than the version bump
   (`cargo semver-checks`), and a crate that does not package.
3. Run it again with `dry_run` off. The publish job waits for the reviewer
   of the `crates-io` environment to approve it. It then publishes to
   crates.io, and the tag `v<version>` and the GitHub release are created at
   the commit that was checked, with the changelog section as the notes.

A run that fails can be repeated: a version already on crates.io, a tag
already at that commit and a release that already exists are taken as done.

## Checking on a machine

`cargo xtask release --dry-run` makes the checks that need no GitHub: the
branch, a clean tree, a signed HEAD, the changelog section, a README that
shows the version or its major.minor, the tests in release mode
(`--skip-tests` leaves them to CI) and a `cargo publish --dry-run`. It lists
everything it finds and changes nothing.
