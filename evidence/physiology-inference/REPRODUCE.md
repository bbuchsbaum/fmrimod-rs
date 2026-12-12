# Reproduce the physiological covariance investigation

Use the complete qualification tree from the revision containing the
[report](README.md). The simulations reuse [the earlier designs](../ordinary-inference/designs.py)
and the existing compiled directional estimator. Keep this directory
in place relative to the other evidence and Rust sources.

## Environment

The recorded run used macOS arm64, Apple M3 Max, Python 3.12.11 with
NumPy 2.5.5 and SciPy 1.18.1, nibabel 5.5.0, base R 4.5.1 and Rust
1.91.1. Run the following from the repository root. Keep Python
assertions enabled. Limit each BLAS process to one thread before
importing NumPy. The last argument to the long simulation commands
controls the number of separate processes.

```sh
set -eu
Q=evidence/physiology-inference
D="$(mktemp -d)"
export D Q
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
uv venv --python 3.12.11 "$D/env"
uv pip install --python "$D/env/bin/python" numpy==2.5.5 scipy==1.18.1 nibabel==5.5.0
export PATH="$D/env/bin:$PATH"
cargo build --locked --release -p fmri-reg --all-features --example ordinary
```

The expected example path is `target/release/examples/ordinary`.
The original executable SHA-256 was
`8fd1aa9a356cf90bee0f22ca372d87ebd7a8d1d7d459762400ac1d15466f39e8`.
Machine code, rounding, timings and some input hashes depend on the
build, BLAS, platform and libraries. Check these explicitly when a
byte comparison differs. Each full study records sources, executable,
versions and thread limits. Checkpoints reject incompatible inputs.
Use separate new scratch directories when changing the protocol.

## Checks and mathematical bounds

```sh
python "$Q/checks.py" "$D/checks.json"
python "$Q/band_check.py" "$D/band_checks.json"
python "$Q/coexist_study.py" check "$D/joint_checks.json"
python "$Q/test_runner.py" "$D/runner.json"
python "$Q/test_power.py" "$D/power_checks.json"
python "$Q/bound.py" "$D/bound.json"
python "$Q/sensitivity.py" "$D/sensitivity.json"
python "$Q/path_bound.py" "$D/path_bound.json"
python "$Q/refine.py" "$D/refine.json"
python "$Q/check_refine.py" "$D/refine.json" "$D/refine_checks.json"
python "$Q/timing.py" "$D/cost.json"
```

- [checks.py](checks.py) sends fresh calibration draws, coefficients
  and observations to [dense.R](dense.R). The R program constructs the
  covariances, GLS fits, restricted likelihoods, conditional risks and
  roots independently. Absolute and relative tolerances are 2 × 10⁻¹³
  for covariance, 2 × 10⁻⁹ for estimates, half-widths and diagnostic
  SEs, 10⁻¹⁰ for initial risk and 3 × 10⁻⁸ for roots. R uses an
  independent root search. The final risk must lie below the finite-bank
  ceiling plus 10⁻¹¹. This exercise checks evaluation of a trained rule,
  without attempting to replicate the Python training optimizer in R.
- [band_check.py](band_check.py) and [coexist_study.py](coexist_study.py)
  check the latent frequency and joint-amplitude arguments against
  explicitly constructed covariances. [test_runner.py](test_runner.py)
  covers all four CLI families, corrupted or changed inputs, persistent
  missing slots, and prepared versus restored intervals.
- [test_power.py](test_power.py) covers reparameterization, arbitrary
  contrasts and the analytic Student special case. The four numerical
  integrations follow [POWER.md](POWER.md), [VALIDATION.md](VALIDATION.md),
  [FOCUS.md](FOCUS.md) and [PRECISION.md](PRECISION.md) respectively.
  The calculations have different null constraints. Keep them separate.
  [control.R](control.R) independently rebuilds the original design,
  both covariance matrices and the control integral with symmetric
  whitening, adaptive integration and a noncentral F density.
  [check_refine.py](check_refine.py) checks agreement of the control
  and reference power to 10⁻⁹ and recomputes each upper limit from
  the recorded sample moments. This checks the integration and bounds,
  without repeating the Monte Carlo sampling in R.
- [timing.py](timing.py) starts one child per design, preloads 50,000
  targets and checks all paired outputs. Memory is whole-process peak
  resident size, including inputs and both outputs. Serialization to
  bytes is outside the timers. Reload includes decoding and rebuilding
  matrices. No disk or image throughput is measured.

After following [the design example](USE.md) in the same shell, run
the following to check all 120,000 example simulations with independent
GLS and shifted refits. These are demonstration data, excluded from
the six experimental panels.

```sh
python "$Q/test_design.py" "$EXAMPLE/example.json" "$EXAMPLE" "$D/example_checks.json"
```

## Simulations

```sh
python -u "$Q/validate.py" "$D/main" 4
python -u "$Q/focus.py" "$D/focus" 2
python -u "$Q/band_study.py" "$D/bands" 3
python -u "$Q/coexist_study.py" "$D/joint" 3
python -u "$Q/alignment.py" "$D/alignment" 3
python "$Q/audit.py" "$D/main/simulations.json" "$D/audit_simulations.json"
for name in focus bands joint
do
  python "$Q/audit.py" "$D/$name/$name.json" "$D/audit_$name.json"
done
python "$Q/audit_alignment.py" "$D/alignment/alignment.json" "$D/audit_alignment.json"
```

Both auditors can also run on the corresponding archived JSON directly.
They regenerate Gaussian draws, compare full input and covariance
hashes, independently fit known-shape contrasts to the innovations
by SVD and count coverage and rejections. They reconstruct the Wilson
and decision checks and check paired discordance counts. The alignment
audit evaluates the projected variance on the original frequency
search grids by dense matrix multiplication. The audits do not re-fit
every competing method. Use the study commands for that.

Each directory contains intermediate records to support resumption.
The final JSON contains the source manifest and all records. Compare
counts, thresholds, preparation settings and numerical discrepancies.
Exclude elapsed-time fields from numerical comparisons. Calibration of
continuous bands and simultaneous mixtures can take substantially
longer than the primary study. Fewer processes reduce peak memory.

## Public scans

[OpenNeuro ds003592](https://openneuro.org/datasets/ds003592/versions/1.0.13)
and the [data descriptor](https://doi.org/10.1038/s41597-022-01231-7)
describe the public source. The [sample manifest](results/sample.json)
records the public S3 keys, sidecars and available files. The
[staging manifest](results/staged.json) records the image and sampled
array hashes, program hashes, frequencies and retained counts.
[PUBLIC.md](PUBLIC.md) specifies the acquisition, censoring,
sampling and interpretation.

The following stage is optional for simulation replay. It downloads
the waveforms and large images. Allow several GB of working space.
Use a machine compatible with the pinned AFNI programs. The original
macOS arm64 distribution was the
[provider archive](https://afni.nimh.nih.gov/pub/dist/tgz/macos_13_ARM.tgz).
Its contents can change. Require the pinned archive below or an
existing trusted installation with both matching executable hashes.
The relevant programs are [3dvolreg](https://afni.nimh.nih.gov/pub/dist/doc/program_help/3dvolreg.html)
and [3dAutomask](https://afni.nimh.nih.gov/pub/dist/doc/program_help/3dAutomask.html).
The staging script checks their hashes before use.

```sh
curl --fail --location https://afni.nimh.nih.gov/pub/dist/tgz/macos_13_ARM.tgz -o "$D/afni.tgz"
(
  cd "$D"
  printf '%s\n' '2034403bfde711afba01fafd58a03bed60885db000b9a1a8b773124e586dc87a  afni.tgz' | shasum -a 256 -c -
  tar -xzf afni.tgz macos_13_ARM/3dvolreg macos_13_ARM/3dAutomask
)
python "$Q/fetch.py" "$D/public"
python "$Q/stage.py" "$D/public" "$D/macos_13_ARM"
python -u "$Q/transfer.py" "$D/public" "$D/transfer" 2
python "$Q/audit_external.py" "$D/transfer/external.json" "$D/public" "$D/audit_external.json"
```

[fetch.py](fetch.py) uses the frozen availability sample on replay.
[stage.py](stage.py) removes temporary image volumes after sampling.
Keep the public arrays and traces outside the repository.
[audit_external.py](audit_external.py) reads the sampled arrays and
waveforms, checks hashes, recomputes peaks using tapered periodograms,
rebuilds the motion mask and task inputs, compares direct assignment
ranks to interval inversion at zero and recalculates all participant
summaries and paired bootstrap limits using resampling weights.

## Early exploratory work

The early reports are retained for transparency. They do not enter
the final test counts or determine coverage. These commands replay
the archived settings, one result per file. The original screening
timings need not repeat. Use [trial.py](trial.py), [screen.py](screen.py)
and [variants.py](variants.py) for the changing support, objectives
and background comparisons.

```sh
mkdir "$D/development"
python - <<'PY'
import json
import os
from pathlib import Path
import subprocess
import sys
root = Path(os.environ["Q"])
out = Path(os.environ["D"]) / "development"
for name, module, fields in [
    ("screening", "trial", ["name", "mode", "m", "temp"]),
    ("probing", "screen", ["name", "mode", "upper"]),
    ("flex", "variants", ["name", "variant", "upper"]),
]:
    for i, row in enumerate(json.loads((root / "results" / (name + ".json")).read_text())):
        subprocess.run([sys.executable, root / (module + ".py"),
                        *(str(row[key]) for key in fields),
                        out / f"{name}-{i}.json"], check=True)
PY
python "$Q/weighting.py" "$D/development"
python "$Q/peaks.py" "$D/development"
```

The [focused weights](results/weighting.json) and
[task-frequency comparison](results/peak_screen.json) informed the
two later protocols. Those protocols use their own fresh draws.

## Final block-design comparison

The [folded-grid protocol](FOLDED.md) followed a failed transfer study.
The development programs compare frequency spacing, temperature and
training objectives. Their numeric power predictions are approximate.
One denser grid did not converge under the original objective. That
candidate is recorded as unscored. The following replays the diagnostics.

```sh
mkdir "$D/oscillators"
python "$Q/alias_pilot.py" "$D/alias_pilot.json"
for design in 0 1
do
  python "$Q/density.py" "$D/oscillators" "$design" peak 1.0 0.75 1.5 check
  python "$Q/minwidth.py" "$D/oscillators" "$design"
done
```

The corresponding records are collected by filename in
[folded_pilot.json](results/folded_pilot.json). Repeat the independent
dense checks, the study and the audit with the following commands.

```sh
python "$Q/folded_check.py" "$D/folded_checks.json"
python -u "$Q/folded_study.py" "$D/folded" 3
python "$Q/audit_folded.py" "$D/folded/folded.json" "$D/audit_folded.json"
```

The runner checks source hashes from [the archived small
fixture](results/folded_checks.json). On this fixture the mean objective
reached its iteration cap. The check required rejection of that bank,
and used the converged balanced rule for the serialization check.
[audit_folded.py](audit_folded.py) checks all input hashes, the projected
GLS reference, coverage and precision decisions, training support,
frequency margins and held-out strata. It reconstructs the binding
calibration draws and compares their roots and risks with independent
dense precision calculations. It additionally replays cases 10 and 29
through the separate one-bank interval path on every design.

## Balanced application and pulse power limit

[Test the balanced runner](test_balanced.py) on a separate small fixture.
This runs both consumers of a saved preparation. It checks the binding
root, serialization, censor pattern, changed batch size, unavailable
outputs and rejection of an archive with outcomes. The one additional
40,000-draw software test is outside the study counts. Its result is
in [balanced_check.json](results/balanced_check.json).

```sh
python "$Q/test_balanced.py" "$D/balanced_check.json"
python "$Q/pulse_power.py" "$D/pulse_power.json" 3
python "$Q/check_pulse.py" "$D/pulse_power.json" "$D/pulse_checks.json"
```

The [post hoc power calculation](PULSE_POWER.md) evaluates six bounds
on fresh draws with fixed designs. It checks directional log likelihood
ratios against original GLS residuals and against a separate whitening
transformation to 10⁻⁹. It also checks the optimum for identical
shapes against the noncentral Student probability to 10⁻¹⁰. Row 2,
the legacy alias shape, and row 22 on the 40 s design represent the
same covariance within roundoff. Both identifiers are retained.
Repeated shapes do not change the mathematical bound.

[check_pulse.py](check_pulse.py) checks nonnegative multipliers,
normalized mixture weights, all source pins and numerical decisions.
It passes the design, retained seconds, pulse parameters and active
weights for the 28 s schedule and 5% size to a separate
[base R calculation](pulse_reference.R). R rebuilds all covariances,
projects nuisance effects out of full signals by dense precision
matrices, and computes the two-sign likelihood using the noncentral
F density ratio. It draws 131,072 new signals of both signs with
seed 4610101. Require absolute agreement to .01 for the two Monte
Carlo estimates, 10⁻⁸ for reference power and the same exclusion
after R's separate one-sided 99.9% Hoeffding allowance.
[Full bounds](results/pulse_power.json) and [R verification](results/pulse_checks.json).

## Rebuild tables and figures

Run the offline integrity check within the released tree. It checks
the ledger, internal source and audit hashes, CSV entries, local links,
SVG structure, comparison counts and seed uniqueness. It does not
download external data or repeat the fits. The JSON contains timing
fields, so a new run normally has a different file hash. To compare
reports, regenerate derivatives of the archived JSON in scratch space.

```sh
python "$Q/integrity.py"
python "$Q/tabulate.py" "$D/display"
python "$Q/chart.py" "$D/display/results/summary.svg"
python "$Q/alias_plot.py" "$D/display/results/alias.svg"
for name in TABLES.md results/estimates.csv results/summary.svg results/alias.svg
do
  cmp "$Q/$name" "$D/display/$name"
done
```

The CSV is one row per case and method. Cases in the main and focused
experiments use [panel.py](panel.py) labels. Other case numbers are
zero-based indices from their protocols. The law field is either an
[earlier covariance identifier](../ordinary-inference/broader.py),
an ARMA parameter pair, or a sum of variance fraction, time constant
in seconds and frequency in Hz triples. Rates and limits are proportions.
`unit_gls_sd` uses unit marginal covariance scale. `joint` is successful
and covered per attempt. `passes` scores the statistical conditions
and `accepted` also requires preparation success. A missing SE or
optional absolute-effect comparison is left blank. An empty case
label denotes a numbered scenario.
