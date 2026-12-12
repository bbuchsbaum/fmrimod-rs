# Reproducing the GLM comparison

Use the repository root with the evidence files in this directory. The runner
extracts the [baseline](https://github.com/bbuchsbaum/fmrimod-rs/commit/fc0473c5fc5d584a59c9e01ce024b252b2ac4414)
and [candidate](https://github.com/bbuchsbaum/fmrimod-rs/commit/a3907b607ae596e22201e2212e3c2be129d5e88f)
by commit. Both must exist locally. Use a new, absolute scratch path D.
Allow about 10 GB of scratch plus space for a full workspace build. The
timing scripts use Apple Accelerate and macOS `/usr/bin/time -l`. Run with
Python assertions enabled. Use Python 3.12.11 with NumPy 2.5.5, SciPy
1.18.1, NiBabel 5.5.0 and Nilearn 0.12.1, R 4.5.1 and Rust 1.91.1.
Use the lockfile and leave other builds idle during timed measurements.
The final run reused the verified, unchanged baseline executables from the
first pass and rebuilt the corrected candidate in a new target directory.
The steps below build both from source.

## Matched builds and timing

```sh
set -euo pipefail
export D="$(mktemp -d)"
export E="$PWD/evidence/glm-efficiency" Q="$D/pair"
export PYTHON="$(command -v python3)"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
bash "$E/bench.sh" build "$Q"
bash "$E/bench.sh" measure "$Q"
```

Only the examples are added to the scratch archives. The baseline gets
exactly the same `glm_probe.rs` as the candidate. After saving the
uninstrumented executables, the runner temporarily inserts a diagnostic at
the two design decomposition sites and runs `selected_setup` once per
revision to count calls. It restores both sources before continuing.
Keep separate Cargo targets for the two archives. Git archive timestamps
can precede a cached build from a different revision. The runner also
rejects identical binaries for the changed benchmarks.

For the whole-brain and independent comparisons, set AFNI_BIN to the
macos_13_ARM directory from the [official archive](https://afni.nimh.nih.gov/pub/dist/tgz/macos_13_ARM.tgz).
The URL changes over time. Require the archive digest in [the ledger](ledger.json)
and executable digests in [the smoke receipt](receipts/smoke.json).
Use the public inputs and model in [real-multirun](../real-multirun/README.md)
with the NumPy and NiBabel versions above. The prepare step downloads
about 2.7 GB and checks the pinned hashes.

```sh
export STAGED="$D/staged"
"$PYTHON" evidence/real-multirun/check.py prepare "$D/raw" "$STAGED"
bash "$E/bench.sh" references "$Q"
for file in "$Q/before/src/evidence/regression/algebra/"*.json; do
  cmp "$file" "$Q/after/src/evidence/regression/algebra/${file##*/}"
done
"$PYTHON" "$E/measure_io.py" build "$Q"
bash "$E/bench.sh" whole "$Q"
"$PYTHON" "$E/measure_io.py" measure "$Q" > "$Q/io.json"
"$PYTHON" "$E/paired.py" "$Q/after-afni" "$Q/before/bin/afni_reml" \
  "$Q/after/bin/afni_reml" --pairs 9 --after-first > "$Q/repeats.json"
```

The whole-brain step compares each Rust version to AFNI, then both Rust
versions against exactly the same staged case. It verifies ordered reader
output and times repeated edits. The I/O probe builds extra example
binaries with timers around the reader, conversion and serialization.
Those measurements have their own runs. The last command adds nine pairs,
starting with the candidate. This continues the original alternating order
through twelve pairs, six starting with each version. The primary results
still use the original three. Each command creates new outputs
and expects absent destination files or directories where it writes them.

## Independent R and multirun checks

Set FMRIAR to the local fmriAR source repository. The archive hash must
match the fixture. The commands below use a private library and a scratch
copy of the generators. The original full-grid generator assumes a local
source path and Git HEAD. Substitute the verified archive path and ID
without changing the statistical calculation.

```sh
export REV=a3907b607ae596e22201e2212e3c2be129d5e88f
export RUN="$D" R_LIBS="$D/rlib"
mkdir -p "$D/oracles/evidence" "$D/oracles/crates/fmri-reg/tests/fixtures" \
  "$D/oracles/crates/fmri-noise/tests/fixtures" "$D/oracles/scripts" \
  "$D/fmriAR" "$R_LIBS" "$D/fresh"
git -C "$FMRIAR" archive ca27f2772bb4675573fae717a992c993c2f986c8 > "$D/provider.tar"
echo "26e2e476ee489b8f50ace39abeadd7502e72f6b827a17ccc32618f3d2063edfa  $D/provider.tar" | shasum -a 256 -c -
tar xf "$D/provider.tar" -C "$D/fmriAR"
R CMD INSTALL --library="$R_LIBS" "$D/fmriAR"
ln -s "$R_LIBS" "$D/oracles/evidence/r-library"
cp scripts/generate_{rank_ar,arp_contract,selected_arp_estimation,selected_estimation,selected_gls}.R "$D/oracles/scripts/"
(
  cd "$D/oracles"
  "$PYTHON" - <<'PY'
from pathlib import Path
p = Path('scripts/generate_arp_contract.R')
s = p.read_text().replace("path.expand('~/code/fmriAR')", "file.path(Sys.getenv('RUN'),'fmriAR')")
p.write_text(s.replace("system2('git',c('-C',source,'rev-parse','HEAD'),stdout=TRUE)",
                       "'ca27f2772bb4675573fae717a992c993c2f986c8'"))
PY
  Rscript --vanilla scripts/generate_rank_ar.R "$D/provider.tar"
  for name in arp_contract selected_arp_estimation selected_estimation selected_gls; do
    Rscript --vanilla "scripts/generate_$name.R"
  done
)
Rscript --vanilla evidence/afni-reml/qualification/cosine.R > "$Q/cosine.json"
"$PYTHON" "$E/check_r.py" "$D/oracles" > "$Q/r-fixtures.json"
git archive "$REV" Cargo.toml Cargo.lock crates | tar xf - -C "$D/fresh"
cp "$D/oracles/crates/fmri-reg/tests/fixtures/"*.json "$D/fresh/crates/fmri-reg/tests/fixtures/"
for pkg in fmri-reg fmri-noise; do
  cp "$D/oracles/crates/fmri-noise/tests/fixtures/arp.json" "$D/fresh/crates/$pkg/tests/fixtures/"
done
(
  cd "$D/fresh"
  export CARGO_TARGET_DIR="$D/fresh/target"
  cargo test --locked --release -p fmri-reg -p fmri-noise --all-features \
    --test arp --test selected_gls --test selected_arp_estimation --test selected_estimation \
    -- --test-threads=1 --nocapture
  cargo run --release --locked -p fmrimod --features nifti --example real_multirun -- "$STAGED" "$Q/multirun"
)
"$PYTHON" evidence/real-multirun/check.py verify "$STAGED" "$Q/multirun" > "$Q/multirun.json"
```

Use Bash for brace expansion. On macOS the installed provider library can
have a different hash on each build. Only the provider binary and local
paths may differ in the provenance. The comparisons check source hashes,
every numerical value, case structure and metadata. The R rebuild and the
dense covariance scripts have no dependency on Rust fitted values.

## Workspace checks

[The check record](checks.json) lists commands, results and counts. The
two large cosine screens are enabled in release tests. Use a clean archive
of REV, with the stored fixtures, for the workspace and numerical tests.
For the local workspace suite set `CARGO_PROFILE_DEV_DEBUG=0` and
`CARGO_INCREMENTAL=0`. The external consumer check fetches the published commit.

```sh
python3 scripts/verify_git_consumer.py --rev "$REV" --output "$D/git-consumer"
```

## Separate compatibility check

The optional compatibility record in [checks.json](checks.json) used a
disposable copy of the candidate with the changes to `crates/` from
[24b2b9a](https://github.com/bbuchsbaum/fmrimod-rs/commit/24b2b9a0b985af75cfd5cf0e4d4c34d201bfc569)
applied on top. This checks the calibration and ordinary inference changes
available at that commit. All 115 library and integration tests passed,
and the two example programs compiled. No combined version was used for
the timings or the reference comparisons. Repeating this extra check
requires that second commit locally and the locked Cargo dependencies
in the local cache.

```sh
base=fc0473c5fc5d584a59c9e01ce024b252b2ac4414
extra=24b2b9a0b985af75cfd5cf0e4d4c34d201bfc569
mkdir "$D/compatibility"
git archive "$REV" Cargo.toml Cargo.lock crates | tar xf - -C "$D/compatibility"
git diff --binary "$base" "$extra" -- crates > "$D/calibration-compat.diff"
(
  cd "$D/compatibility"
  git apply --check "$D/calibration-compat.diff"
  git apply "$D/calibration-compat.diff"
  export CARGO_TARGET_DIR="$PWD/target" CARGO_BUILD_JOBS=2
  cargo test --release --offline --locked --all-features -p fmri-noise -p fmri-reg \
    --lib --tests -- --test-threads=1
  cargo check --locked --offline --release -p fmri-reg --all-features \
    --example calibrated --example ordinary
)
```
