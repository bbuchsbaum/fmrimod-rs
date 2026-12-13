# Reproducing the temporal-noise comparison

## Check the published conclusions without any MRI files

Start at the repository root. The audit needs only the source tree and
the checked-in tables and manifests. It does not run native providers.
Use Python with assertions enabled. These were the reference versions.

```sh
set -eu
Q=evidence/ar-comparison
W=$(mktemp -d)
python3.12 -m venv "$W/py"
. "$W/py/bin/activate"
python -m pip install numpy==2.5.5 scipy==1.18.1 nibabel==5.5.0
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$Q/check_metrics.py"
python "$Q/check_study.py" --results "$Q/results"
python "$Q/check_extensions.py" "$Q/results"
python "$Q/selection_replay.py" verify "$Q/results"
python "$Q/analyze_shared.py" "$Q/results" --verify
```

[check_study.py](check_study.py) checks source and fixture provenance,
provider checks, map identities, coverage counts, qualification gates,
paired intervals and the decisions. [check_extensions.py](check_extensions.py)
checks the additional experiments and the timing receipts. Counts and
means can be audited here. Full reruns below regenerate the estimates from
images. Private locations, images, intermediate arrays and native binaries
are outside this repository.

## Separate source tree for rebuilding

Use a fresh export to avoid changing any original manifest or mixing
different executables in the same run. Use a local filesystem with ample
temporary space. Keep the original checkout available to compare receipts.
Values of `Q` and `W` carry over from the first block.

```sh
mkdir "$W/source" "$W/metrics"
git archive HEAD | tar -xf - -C "$W/source"
cd "$W/source"
for script in spatial components local_spectrum pooling; do
  Rscript "$Q/$script.R"
done
cargo test --locked --release -p fmri-reg -p fmri-noise --all-features
cargo test --locked --release -p fmri-reg -p fmri-noise --no-default-features
cargo test --locked --release -p fmrimod --test pooling
cargo build --locked --release -p fmri-reg --all-features --example ar_comparison --example ordinary
cargo build --locked --release -p fmrimod --target-dir "$W/pool-target" --example pooling_check
export POOLING_CHECK="$W/pool-target/release/examples/pooling_check"
python "$Q/check_rebuild.py"
```

These fixtures use R 4.5.1 with digest 0.6.39 and jsonlite 2.0.0. The study
used rustc 1.91.1 on Apple M3 Max, 14 cores, 36 GB, macOS 27.2 and
Python 3.12.11. [check_rebuild.py](check_rebuild.py) checks exact output
bytes from the ten Rust estimators across all five verification designs
and from the directional estimator and its calibration on the two
primary designs. [Reference fingerprints](results/replay.json) use the
original binaries. Executable identity is reported separately. An output
mismatch requires investigation even if the dense-solve tolerances pass.
In the [independent local rebuild](results/rebuild.json) both programs
had different executable hashes and identical verification arrays.
Cross-platform byte identity is not assumed.

## Native and supplementary dependencies

- Put the 3dDeconvolve, 3dREMLfit, 3dinfo, 3dvolreg and 3dAutomask programs of
  [AFNI](https://afni.nimh.nih.gov/pub/dist/tgz/) 26.3.16 (December 3,
  2026 macos_13_ARM) in PATH. The archive URL is mutable. The pins in
  [native.py](native.py) and [public_data.py](public_data.py) check
  each program independently.
- Use [FSL FILM](https://fsl.fmrib.ox.ac.uk/fsl/docs/) 2111.2,
  build h7b0906f_3. The [explicit macOS arm64 environment](film-osx-arm64.lock)
  includes package hashes. The run used micromamba 2.10.0.
- Use [SPM 26.10.01](https://github.com/spm/spm/tree/489515f8cac23ad02487b0473d97ac36c258b6d0)
  and GNU Octave 11.1 with octave-cli and the build tools for Octave MEX.
  The comparison uses the native SPM routines with Octave as interpreter.
  The [manifest](results/native-inputs.json) includes the itemized SPM
  and FILM source hashes.
- Use a separate [Python environment](nilearn.lock) for the Nilearn
  comparisons. Follow each project's distribution and license terms.

```sh
export AFNI_DONT_LOGFILE=YES AFNI_COMPRESSOR=NONE
export AFNI_NIFTI_TYPE_WARN=NO AFNI_VERSION_CHECK=NO
export FSLDIR="$W/fsl" FSLOUTPUTTYPE=NIFTI SPM_DIR="$W/spm"
export MAMBA_ROOT_PREFIX="$W/mamba"
micromamba create --yes --prefix "$FSLDIR" --file "$Q/film-osx-arm64.lock"
curl -fsSL https://codeload.github.com/spm/spm/tar.gz/489515f8cac23ad02487b0473d97ac36c258b6d0 -o "$W/spm.tar.gz"
echo "aa9255f671ba2d146eb22803b4d015288b5e83c67bc029d387ed14d0e2f39e3e  $W/spm.tar.gz" | shasum -a 256 -c -
mkdir "$SPM_DIR"
tar -xzf "$W/spm.tar.gz" --strip-components=1 -C "$SPM_DIR"
(cd "$SPM_DIR/src" && make PLATFORM=octave -j4 && make PLATFORM=octave install)
python -m venv "$W/nilearn"
N="$W/nilearn/bin/python"
"$N" -m pip install -r "$Q/nilearn.lock"
python "$Q/check_native.py" "$W/native-check.json"
python "$Q/public_test.py" "$W/public" "$W/verify" --mode verify
```

Use the pinned binary versions. A new native binary, provider version or
model choice calls for a separately identified comparison.

## Identify a new execution

The original lock binds the exact executables. Keep it for a rerun with
identical hashes. To reproduce using a newly built Rust binary, first run
the checks above. Only in the **fresh export**, preserve the originals and
record new manifests. Do this before any measurement. The following commands
keep the native configuration and the development decision fixed. The
new manifest hashes identify a separate replication.

```sh
test "$PWD" = "$W/source"
test ! -e .git
mv "$Q/results" "$W/original"
mkdir "$Q/results"
cp "$W/original/native-inputs.json" "$W/original/development.json" "$Q/results/"
cp "$W/native-check.json" "$Q/results/native-check.json"
python "$Q/check_rust.py"
python "$Q/rust_batch.py" "$W/rust-maps" "$W/provider-maps" --mode freeze
"$N" "$Q/supplement.py" "$W" --mode verify
"$N" "$Q/bart_test.py" "$W/bart" "$W/metrics" --freeze
python "$Q/peak.py" "$W/peak" "$W/metrics" --mode freeze
"$N" "$Q/continuous.py" "$W/continuous" "$W/metrics" --mode freeze
"$N" "$Q/selection.py" "$W" --mode freeze
"$N" "$Q/shared_check.py" "$W" --mode freeze
python "$Q/check_study.py"
```

Each new run needs a fresh working directory. A stopped job can resume
from completed files in its own directory. Never reuse a shard from another
run. Worker counts below control independent jobs. The original jobs ran
concurrently at reduced priority, with one thread per BLAS and OpenMP
operation. The number of workers can be reduced on a smaller computer.

## Generate and score the maps

```sh
python "$Q/native_batch.py" "$W/provider-maps" --run-frozen --workers 7
python "$Q/rust_batch.py" "$W/rust-maps" "$W/provider-maps" --mode run --workers 3
python "$Q/earlier.py" "$W/prior" --mode frozen --task both --workers 1
python "$Q/analyze.py" "$W" "$W/metrics"
"$N" "$Q/supplement.py" "$W" --mode fit --workers 2
python "$Q/peak.py" "$W/peak" "$W/metrics" --mode run
"$N" "$Q/continuous.py" "$W/continuous" "$W/metrics" --mode run --workers 2
"$N" "$Q/selection.py" "$W" --mode simulate --workers 3
"$N" "$Q/analyze_selection.py" "$W" "$W/metrics" --mode simulate
"$N" "$Q/shared_check.py" "$W" --mode simulate --workers 2
```

For the original execution the independent map files were scored by
`analyze.py --task` as each of the five designs finished. The default
command above runs the same five reports and the combined report together.
The supplementary report below requires both simulated and resting data.

## Predict independent runs

Use the [existing participant list](public-pairs.json). The staging job
downloads pairs from the public OpenNeuro bucket, checks file integrity
and retains processed slabs and hashes. It may require tens of GB of
network transfer. BART_CACHE should point to a dedicated empty directory
or one already prepared by [bart_cache.py](bart_cache.py). The cache
contains the ds000001 directory and 100 downloaded files totaling
2,320,239,120 bytes. MOTOR_DATA should point to the local BIDS root of
[ds000114](https://doi.org/10.18112/openneuro.ds000114.v1.0.2).
Only the [listed 22 files](motor-pairs.json) are needed. The following
also works when the two data directories are on an external disk.

```sh
mkdir -p "$W/public"
cp "$Q/public-pairs.json" "$W/public/"
python "$Q/public_data.py" "$W/public" --workers 2
cp "$W/public/staged.json" "$W/metrics/"
python "$Q/public_test.py" "$W/public" "$W/real" --mode prediction --workers 2
python "$Q/public_test.py" "$W/public" "$W/real" --mode earlier --workers 1
python "$Q/analyze_public.py" "$W/real" "$W/metrics"
"$N" "$Q/supplement.py" "$W" --mode public --workers 2
python "$Q/analyze_supplement.py" "$W" "$W/metrics"
python "$Q/bart_cache.py" "$BART_CACHE"
python "$Q/bart_data.py" "$BART_CACHE" "$W/bart"
"$N" "$Q/bart_test.py" "$W/bart" "$W/metrics" --workers 2
python "$Q/motor_data.py" "$MOTOR_DATA" "$W/motor"
"$N" "$Q/selection.py" "$W" --mode motor --workers 2
"$N" "$Q/analyze_selection.py" "$W" "$W/metrics" --mode motor
"$N" "$Q/shared_check.py" "$W" --mode motor
python "$Q/analyze_shared.py" "$W/metrics"
python "$Q/analyze_shared.py" "$W/metrics" --verify
"$N" "$Q/shared_support.py" "$W" --workers 3
```

The [four-way extension](SHARED.md) adds one common shape to the
original three alternatives. Its two extra score files come from
the same 3,500 inputs and ten motor participants. The join verifies the
input hashes and assessment sample for each case. The selector in
`fmrimod` still uses the original three alternatives.

The final command is a separate, retrospective [support check](shared_support.py).
It reruns the four validation fits on the two segments when requiring all
256 assessment locations prevented a choice. It requires a match to the
original three common counts and mean losses within 1e−6, and to the
original shared score across all sites within 1e−8. It then evaluates all
four models on exactly the common coordinates with the original 95%
minimum. This check preserves the original failures and scores.

### Diagnosing a failed motor fit

The optional [iteration diagnostic](fast_budget.py) copies the source into
a temporary directory and builds a separate example that exposes just the
optimizer limit and tolerance. It repeats the original ten motor fits,
checks the original effects, widths, losses and failures and tries a
256-step budget at unchanged tolerance and a 1,024-step budget with a
stricter tolerance. It writes only `motor-fast-budget.json` to the results
directory. The motor comparison retains every original failure.

```sh
python "$Q/fast_budget.py" "$W"
```

### Retrospective application of the within-run selector

The [selector](SELECTION.md) was fixed before its new simulated maps and
motor sessions. Its additional use on the two resting cohorts and BART
was decided **after** inspecting those studies. No settings change.
[The replay](selection_replay.py) checks the first-run arrays against the
original records, chooses one strategy per person using only those arrays
and records the two segment losses. A second command joins the choices to
the completed full fits after verifying complete common support. The
archive option `--rest-archive /path/to/rest-inputs.tar` can replace the
unpacked resting arrays for the choice step.

```sh
"$N" "$Q/selection_replay.py" choose "$W/metrics" --root "$W"
python "$Q/selection_replay.py" score "$W/metrics"
python "$Q/selection_replay.py" verify "$W/metrics"
```

## Measure resource use and verify the new results

The [R audit](#independent-r-audit) below is part of the final check. Run
it on the fresh tables before validating all comparisons.

```sh
python "$Q/cost.py" "$W/cost" --report "$W/metrics/cost.json"
python "$Q/check_study.py" --results "$W/metrics"
python "$Q/recheck.py" "$W" "$W/metrics"
Rscript "$Q/verify_lead.R" "$W/metrics" > "$W/metrics/decisions.csv"
Rscript "$Q/verify_choices.R" "$W/metrics"
python "$Q/check_extensions.py" "$W/metrics"
```

Keep the receipts in `$W/metrics` together with the corresponding locks
in the exported tree. Include software versions and machine information.
The [cost runner](cost.py) records elapsed time, CPU time and child and
driver memory separately. Process startup, file I/O, provider setup and
the performance of other jobs influence these measurements. Timings,
absolute paths, binary hashes and other execution details can vary even
when the finite-precision estimates agree.

## Independent R audit

[verify_choices.R](verify_choices.R) independently reconstructs the three
and four alternatives from the two segment scores, the chosen losses on
3,500 new maps and ten motor participants, and the 70 retrospective
choices. It also checks the common-location replay. The second command
reconstructs the five
paired comparisons on each endpoint from the compressed map scores and
the participant records. It uses `stats::t.test` with independent
acquisitions and paired effects within each map or participant. It
requires complete common coverage of all primary target locations by the
five planned peers and the candidate. The last command checks the
result against the stored decision table.

```sh
Rscript "$Q/verify_choices.R" "$Q/results"
Rscript "$Q/verify_lead.R" "$Q/results" > "$W/decisions.csv"
Rscript -e 'a <- commandArgs(TRUE); stopifnot(isTRUE(all.equal(read.csv(a[1]), read.csv(a[2]), tolerance=1e-10)))' "$Q/results/decisions.csv" "$W/decisions.csv"
```

[recheck.py](recheck.py) verifies the archived lock and map identities
and sends the raw estimates in 25-map batches to [recheck.R](recheck.R).
R computes the generating autocorrelations independently, including
`stats::ARMAacf` for the order-six filter. It reconstructs t intervals
from the reported effects, SEs and degrees of freedom. Earlier interval
procedures supply their own centers and half-widths. R compares the counts
of delivered, covering and rejecting intervals, recomputes Wilson bounds
with `stats::prop.test` without continuity correction and reconstructs
the paired power comparison from discordant decisions. Counts and
decisions must agree exactly. Numerical differences above 1e−10 fail.
These checks reassess the raw estimates. The [independent fixture
tests](METHODS.md#independent-numerical-checks) address the estimators
themselves.

## Rebuild the figures and tables

Once the audited CSV and JSON files are present, the presentation requires
only Python’s standard library. Supply either the published results or
the completed metrics directory for a replication. These commands write
to a fresh folder.

```sh
mkdir "$W/render"
python "$Q/tables.py" "$Q/results" "$W/render/TABLES.md"
python "$Q/figures.py" "$Q/results" "$W/render"
for name in TABLES.md coverage.svg comparisons.svg borrowing.svg; do
  cmp "$Q/$name" "$W/render/$name"
done
```

The participant sensitivity table checks that every forecast it compares
had common support. A new study with missing predictions needs the paired
scores on common locations and an explicit accounting of missing sites.
Do not rank participants by losses computed on different subsets.
