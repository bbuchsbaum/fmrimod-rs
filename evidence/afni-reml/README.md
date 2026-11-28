# Voxelwise REML evidence

The [implementation plan](../../docs/AFNI_REML_PLAN.md) defines the estimands,
covariance conventions, search, benchmarks, and qualification boundary.
The Rust API is available through
[fmrimod::reml](../../crates/fmrimod/src/reml.rs).

Prepare one original-row design with `BoundReml`, using an
`ObservationSelection` for original run lengths and retained rows. Pass
the same declared observation IDs when running an assay or reader.
`RemlSearch::refined(3, 0.8, 0.8, false)` fits untruncated stationary
ARMA(1,1) per voxel. Add `.with_afni_cutoff(0.0001)?` to reproduce
AFNI's bandwidth and candidate eligibility on the tested full-rank designs.
Covariance and residual variance have the same unit-diagonal convention in
both cases. Contrast inference conditions on the selected covariance.
`RemlVoxel` distinguishes regular fits, exact fits with unidentified
covariance, and invalid voxels. The dataset path emits feature blocks in
order with a caller-specified working budget, including a separate
reservation for shared factor storage.

## Reproduce

Use Python with NumPy, NiBabel, and SciPy. The native provider was
[AFNI 26.3.12](https://github.com/afni/afni/tree/9be280d93e066b46c85d400c42195803fdf25bc5),
official macOS arm64, compiled November 17, 2026. The release artifact came
from [AFNI's binary archive](https://afni.nimh.nih.gov/pub/dist/tgz/).
The downloaded `macos_13_ARM.tgz` SHA-256 was
`9adc32ebb93699f3e6af763a3d0bb84edf8d636b779bad5377cd509f5398b0ff`.
Each receipt records the binary hash. The reviewed development source
`58ecc512` is a separate revision.

From the repository root, set `AFNI_BIN` to the native binary directory.
Each command expects a new output directory. Add `--mode ols` to the
benchmark command for `3dDeconvolve` and choose one worker so its matrix
setup and fitting times are available separately. The public replay
command takes the staged directory from the pinned multirun fixture.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cargo build --release --locked -p fmri-reg --example afni_reml
rust_runner=target/release/examples/afni_reml
python3 evidence/afni-reml/afni_baseline.py --afni-bin "$AFNI_BIN" \
  --rust "$rust_runner" /tmp/afni-reml-smoke
python3 evidence/afni-reml/benchmark.py --afni-bin "$AFNI_BIN" \
  --rust "$rust_runner" --voxels 50000 --workers 8 --block 1024 \
  --drop-diagnostics /tmp/afni-reml-primary
python3 evidence/afni-reml/benchmark.py --afni-bin "$AFNI_BIN" \
  --rust "$rust_runner" --drop-diagnostics /tmp/afni-reml-single
python3 evidence/afni-reml/real_replay.py --afni-bin "$AFNI_BIN" \
  --rust "$rust_runner" /path/to/staged-bart /tmp/afni-reml-real
python3 evidence/afni-reml/calibration.py --rust "$rust_runner" /tmp/afni-reml-coverage
cargo run --locked -p fmrimod --features nifti --example voxelwise_reml_maps -- \
  /tmp/afni-reml-smoke/input.nii /tmp/afni-reml-smoke/rust_adaptive.json /tmp/afni-reml-maps
python3 evidence/afni-reml/check_maps.py /tmp/afni-reml-smoke /tmp/afni-reml-maps
```

The deterministic dense fixture is checked by
[cargo test reml](../../crates/fmri-reg/tests/reml.rs). Regenerate it with
`python3 evidence/afni-reml/reference.py crates/fmri-reg/tests/fixtures/arma_reml.json`.
The source SHA-256 is embedded in the fixture. The dense oracle uses
explicit Cholesky covariance, SVD fits, and constrained fits for F tests.
The near-exact fixture uses an offset of 10,000, residual SD near 0.001,
and an F/t tolerance that accounts for amplified roundoff at that scale.
Regular cases use the tighter tolerances in the test.

## Results

| Workload | Workers | AFNI setup plus fit | Rust prepare plus fit | Ratio |
| --- | ---: | ---: | ---: | ---: |
| OLS, 300 scans, 32 columns, 50,000 voxels, 2 GLTs | 1 | 10.19 s | 0.842 s | 12.1× |
| 300 scans, 32 columns, 50,000 voxels, Grid 3, 2 GLTs | 8 | 14.19 s | 1.075 s | 13.2× |
| 300 scans, 32 columns, 1,000 voxels, Grid 3, 2 GLTs | 1 | 1.08 s | 0.133 s | 8.1× |
| 1,200 scans, 32 columns, 100,000 voxels, Grid 5, 30 GLTs | 8 | 318.75 s | 99.95 s | 3.19× |
| 1,200 scans, 32 columns, 1,000 voxels, Grid 5, 30 GLTs | 8 | 3.38 s | 2.91 s | 1.16× |

The OLS and Grid 3 rows are medians of three alternated pairs. Each Grid 5
stress case was run once with dispersed covariance parameters. The primary fit reused
all 109 candidate factors in 14.17 MiB. The fine-grid pilot retained
55 factors under its 32 MiB budget and rebuilt 7,000 factors during the
fit. The full stress case also retained 55 factors and rebuilt 397,262. Primary peak process RSS was 93 MiB in AFNI and 348 MiB in the Rust
runner, which holds a resident f64 copy and retains the requested outputs.
The dataset API also supports ordered block delivery without retaining the
whole result.

[OLS samples and parity](receipts/ols-1.json) ·
[Primary samples and parity](receipts/primary-8.json) ·
[Single-worker samples](receipts/single-1.json) ·
[Full fine-grid case](receipts/stress-full.json) ·
[Fine-grid pilot](receipts/stress-pilot.json) ·
[Executable smoke comparison](receipts/smoke.json) ·
[Independent map readback](receipts/maps.json) ·
[Public BART replay](receipts/real-bart.json) ·
[Coverage and shared-AR comparison](receipts/coverage-with-shared-ar.json) ·
[Provenance](receipts/provenance.json).

## Larger workloads

Use `--scans 1200 --voxels 100000 --grid 5 --glts 30 --noise dispersed`
for the full-size fine-grid case. The same harness checks all requested
contrasts before writing a timing receipt.

## Interpretation

The staged timing uses AFNI's reported setup and fitting phases and Rust's
preparation plus fitting time. OLS parity checked uncapped F values by
independently refitting the reduced model, then applied AFNI's cap of
1,000 for map comparisons. AFNI capped 185 Full F and 185 joint GLT F
values. [AFNI OLS statistic caps](https://github.com/afni/afni/blob/58ecc512ae2d0fc11d70c9c4ed01b4bc38ff06cc/src/RegAna.c#L553). The primary run uses
uncompressed AFNI input, the same input samples staged for Rust, 288 of 300
retained scans, 32 design columns, 50,000 features, two GLTs, Grid 3,
and eight workers. AFNI's extra Ljung–Box diagnostic is validated in a
separate untimed invocation. AFNI writes NIfTI bricks and the Rust runner
writes JSON. Their process elapsed times and peak RSS are reported in the
receipts with those different I/O costs. The stage comparison supports a
fitting speedup. The end-to-end NIfTI example is a separate correctness
check.

The public BART replay uses the first subject of the pinned
[multirun fixture](../real-multirun/README.md), with 588 of 600 scans and
7,780 masked lattice voxels. Its shared input design comes from AFNI and
includes four task columns, run intercepts, linear drift, and run-specific
motion. The programs agreed on the selected ARMA parameters, beta and
variance maps, task effect and t, and Full F.

The Gaussian coverage screen uses the original retained time distances and
the same 95% interval rule for 5,000 attempts per panel. Its heterogeneous
panel mixes four stationary parameter pairs. The held-out panel estimates
noise from independent data with the same covariance. A shared-AR
comparison estimates one correlation parameter from 64 independent
representative series per panel. Voxelwise REML gave coverage of 93.84%
for homogeneous and 94.12% for heterogeneous noise. Coverage for that
shared-AR procedure was 97.74% and 83.56%, respectively. These results
apply to the specified scenarios and the particular shared estimate.
