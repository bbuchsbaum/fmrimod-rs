# Screen a fixed contrast before seeing outcomes

These Python tools support a sensitivity analysis for one fMRI
contrast. They implement the [study methods](VALIDATION.md). The
Rust fitting API is unchanged. Use the [replay environment](REPRODUCE.md)
and run the examples from the workspace root. No public downloads,
R installation or Rust executable are needed for this example.

## 1. Specify the question

Use a fixed, finite, full-column-rank design, a nonzero contrast
and the original acquisition times. Include all nuisance regressors
and run intercepts that the scientific model needs. The software
does not add them. The columns must be well conditioned. Retain at
least two residual degrees of freedom. A single sampling interval
in seconds applies to every run.

The design archive contains exactly five real numeric arrays.

| Key | Meaning |
|---|---|
| `x` | Retained observations by regressors, in time order |
| `c` | One-dimensional contrast, one weight per column of `x` |
| `lengths` | Positive integer run lengths **before** censoring |
| `rows` | Increasing zero-based integer indices in the original concatenated runs |
| `tr` | Positive scalar sampling interval in seconds |

For example, with two runs of length 90, row 90 is the first scan
of the second run. A gap from 23 to 27 is four TRs. Runs are
independent. The following example reproduces the slow study design.

```sh
set -eu
Q=evidence/physiology-inference
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export EXAMPLE="$(mktemp -d)"
python - <<'PY'
import os
from pathlib import Path
import numpy as np
folder = Path(os.environ["EXAMPLE"])
scan = np.arange(180)
rows = np.setdiff1d(scan[scan % 11 != 0], [24, 25, 26, 91, 92])
x = np.column_stack([rows < 90, rows >= 90, np.sin(.071 * rows)])
np.savez(folder / "design.npz", x=x, c=[0., 0., 1.], lengths=[90, 90],
         rows=rows, tr=2.)
PY
```

## 2. Ask whether the desired power is possible

The optional [power screen](power_screen.py) uses only the design.
It compares an effect with one covariance shape and zero effect
with another. For this screen each shape combines two exponential
correlations, with time constants of 3 and 50 seconds. A value of
zero for the slow fraction gives a pure 3 s exponential. White noise
is a different model.

```sh
python "$Q/power_screen.py" "$EXAMPLE/design.npz" "$EXAMPLE/bound.json" \
  --alternative 0 --null .25 --draws 250000 --seed 4610057
```

The program computes an **upper** bound on power at 2.8 true GLS
standard deviations. Its target is the power of the Student test with
known covariance shape, less ten percentage points. The two limits
apply to false positive probabilities of 5% and 7%. An `excluded`
result rules out that power target for the chosen pair within the
[specified class of tests](POWER.md). An `inconclusive` result leaves
the question open. Neither output estimates the power of the actual
procedure below.

The argument assumes invariance to nuisance shifts and positive
rescaling, with sign symmetry or power averaged over the two signs,
and no additional informative measurements. The program uses 16,384
independent pilot directions to choose two constants and fresh draws
for integration. Its 99.9% joint numerical limits apply to one
prespecified invocation. Screening many pairs and keeping the most
favorable one requires new independent verification. This short
example uses other constants and draws than the [frozen study](FOCUS.md).
The [checked example](results/power_checks.json) excludes the target
at both levels. Here it makes sense to reconsider the design.

## 3. Prepare a sensitivity analysis

For demonstration we continue even with that limitation. Freeze
one family and one seed before seeing any target results. Omitting
`--seed` requests fresh randomness which the bank records. Do not
search seeds or compare intervals to decide which family to report.
In a study document independent reasons for the choices.

| Family | Scope |
|---|---|
| `fixed` | [Separate continuous drift, breathing or pulse amplitudes](VALIDATION.md) at two supplied frequencies in Hz. |
| `population` | The same paths at [seven respiratory and six pulse frequencies](physical.py). No interpolation between frequencies. |
| `bands` | [Separate continuous frequency ranges](BANDS.md) of ±.05 and ±.075 Hz about supplied respiratory and pulse centers. |
| `simultaneous` | The original fixed template plus [simultaneous drift, breathing and pulse](JOINT.md) with a specified background and fixed frequencies. |

Only `fixed` and `bands` accept `--breath` and `--heart`. Both are
required for these families. The accepted measurement windows are
.12–.45 and .65–1.80 Hz. The following values reproduce the benchmark
assumptions. A previous session's peripheral peaks do not identify
the spectral amplitudes or validate the assumed covariance.

```sh
python "$Q/research.py" prepare "$EXAMPLE/design.npz" "$EXAMPLE/bank.json" \
  --family fixed --breath .286 --heart 1.016 --seed 4610081
```

Preparation can be expensive, particularly for the two continuous
extensions. The bank records the fitting grid, paths or bands, training
and calibration settings, multipliers, software versions, relevant
source hashes and design fingerprint. The SHA-256 check guards against
accidental changes. Only load trusted files.

## 4. Check the cost on this design

Use [check_design.py](check_design.py) with the design and saved bank
to evaluate prespecified synthetic scenarios before observing any target
series. [scenarios.json](scenarios.json) illustrates the input. Each
named case is a list of independent stationary Gaussian components
specified as `[variance fraction, decay time in seconds, frequency in Hz]`.
Fractions must sum to one. Use zero frequency for an exponential and
both zero time and zero frequency for white noise. A nonzero frequency
gives an exponentially damped cosine. A scenario can deliberately lie
outside the bank. It will still be evaluated.

```sh
python "$Q/check_design.py" "$EXAMPLE/design.npz" "$EXAMPLE/bank.json" \
  "$Q/scenarios.json" "$EXAMPLE/example.json" --seed 4610083 --effect .5
```

The optional extra coefficient `--effect` is in units of marginal
noise SD, held fixed across scenarios. It does not change the standard
2.8 GLS SD criterion. The program generates 40,000 independent datasets
per case and pairs each interval with known-shape GLS. It keeps one
full simulation matrix in memory. Apply this to the actual original
run lengths, contrast and censor pattern. Prespecify scenarios that
include plausible departures. Check every row, including controls.
An independent second bank quantifies sensitivity to calibration.

In the [recorded example](results/example.json) the white-noise case
passes both objectives. With 40% long drift the interval covers 95.1%
but detects only 64.3% at the standardized effect. A pulse at 1.091 Hz
reduces coverage to 91.8%. Interpret these as warnings for this design,
with one specific bank. They do not select a different model or certify
scanner performance.

## 5. Apply the same rule to each voxel block

Add `y`, a two-dimensional array of retained observations by targets.
Keep the other five arrays identical. This example simulates independent
white noise and one failed target. In an analysis, ensure that both
the design and the signal use the same retained rows and that the
mean model is scientifically defensible.

```sh
python - <<'PY'
import os
from pathlib import Path
import numpy as np
folder = Path(os.environ["EXAMPLE"])
with np.load(folder / "design.npz", allow_pickle=False) as f:
    design = dict(f)
x = design["x"]
y = np.random.default_rng(4610082).normal(size=(len(x), 129))
y += .5 * x[:, [-1]]
y[:, -1] = np.nan
np.savez(folder / "data.npz", **design, y=y)
PY
python "$Q/research.py" apply "$EXAMPLE/bank.json" "$EXAMPLE/data.npz" \
  "$EXAMPLE/intervals.npz" --batch 32
python - <<'PY'
import json
import os
from pathlib import Path
import numpy as np
folder = Path(os.environ["EXAMPLE"])
bank = json.loads((folder / "bank.json").read_text())
with np.load(folder / "intervals.npz", allow_pickle=False) as f:
    ok = f["delivered"]
    assert ok[:-1].all() and not ok[-1]
    assert str(f["bank_hash"]) == bank["sha256"]
    assert np.isnan(f["estimate"][-1])
    print(f["scope"])
    print("First estimate and interval", f["estimate"][0], f["lower"][0], f["upper"][0])
    print("Unavailable targets", np.flatnonzero(~ok))
PY
```

The output preserves target order. Use `estimate`, `lower` and
`upper` directly. The `diagnostic_se` is a separate estimate of
sampling variability. Applying a Student cutoff to it changes the
test. Check `delivered`, `scope`, `family` and `bank_hash`. Retain
failures in any delivery count. A different design, contrast, TR,
censor pattern or run partition requires a new preparation. Output
files must be new. The CLI loads an entire NPZ block into memory,
then limits the number of columns processed together with `--batch`.
Split very large inputs into separate files in advance.

The [coverage argument](MATH.md) assumes Gaussian noise with one
common scale, a correctly specified mean and a shape inside the chosen
set. It averages over independent calibration randomness. It cannot
establish protection for one particular saved bank, an unknown scanner
spectrum, a selected contrast or a thresholded spatial map. No
general-purpose 95% recommendation follows from this example.

## Alternative for continuous frequency uncertainty

The [balanced block study](FOLDED.md) used the same noise components
with a different grid and width objective. To test **that specific
assumption**, substitute this preparation for the one in step 3.
Use the resulting bank in steps 4 and 5. The command takes a
design-only archive with the same five keys. As with the earlier
example, any outputs must be new.

```sh
python "$Q/prepare_balanced.py" "$EXAMPLE/design.npz" "$EXAMPLE/balanced.json" \
  --seed 4610102
python "$Q/check_design.py" "$EXAMPLE/design.npz" "$EXAMPLE/balanced.json" \
  "$Q/scenarios.json" "$EXAMPLE/balanced-example.json" --seed 4610103 --effect .5
python "$Q/research.py" apply "$EXAMPLE/balanced.json" "$EXAMPLE/data.npz" \
  "$EXAMPLE/balanced-intervals.npz" --batch 32
```

This preparation fixes breathing at .236–.336 Hz with up to 40% of
variance, or pulse at .941–1.091 Hz with up to 30%. It also includes
the original drift path and controls. It assumes one of these paths
at a time. The chosen bands and damping times are assumptions. The
earlier `bands` option uses a different grid and calibration. Neither
command estimates a person's breathing or pulse from the fMRI data.

In the [saved example](results/balanced_example.json), at a pulse of
1.091 Hz the interval covered 95.64% of targets, with 70.06% power
at 2.8 standard deviations. It missed the power goal with white
noise and mixed drift. This is one example bank on the slow design.
The comparison illustrates the price of widening the model.

[prepare_balanced.py](prepare_balanced.py) keeps both training records
for reproducibility and saves only the balanced rule for application.
A failed balanced optimization stops preparation. These checks can
take minutes. The [three block schedules](TABLES.md#balancing-the-worst-expected-width)
show why using the actual design is important. Success on one schedule
cannot establish acceptable power on another. Select the family for
independent scientific reasons before seeing the targets.
