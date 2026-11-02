**Release-readiness assessment evidence, 2026-10-28**

Assessment source: `d000f0f4be974feb215ebf6c635682bd6f46c9a0`, initially clean.
See [the proposed release plan](../../../docs/RELEASE_READINESS_PLAN.md) and
[receipt.json](receipt.json) for commands, exit statuses, source/artifact hashes,
test totals, and qualification boundaries. Logs are lossless gzip files.

`formula_probe.rs` is a standalone public-API counterexample consumer, not a
production source modification or a passing correctness test. Its output shows:

- An unknown numeric-filter variable and an unparseable predicate both succeed
  with an all-true mask.
- A conjunction is partially interpreted.
- Cloning a term drops its attached polynomial basis.
- `poly(x, 3)` produces a `(5, 1)` matrix identical to the raw `x` design.

To reproduce, create a disposable Cargo project, copy `formula_probe.rs` to
`src/main.rs`, copy `probe-Cargo.toml` to `Cargo.toml`, and decompress
`probe-Cargo.lock.gz` to `Cargo.lock`. Adjust the manifest's local `fmri-design`
path if the checkout was relocated. Run `cargo run --locked` in that project;
the original probe used `--offline` with already cached dependencies and the
workspace's target directory. An exit status of zero means the observed behavior
was printed successfully. The release repair must change these outcomes.

`github-runs.json` and `github-releases.json` are fresh, reduced GitHub API
observations. Full historical preview test logs and calibration evidence remain
in their original locations. No new full-workspace, group-calibration, benchmark,
browser, or real-data qualification was performed for this assessment.
