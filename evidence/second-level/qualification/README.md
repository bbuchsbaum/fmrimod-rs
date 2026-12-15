# Held-out inference results

Freeze [41d87cf](LOCK.md) precedes evaluation. The [protocol](../PROTOCOL.md)
specifies the decision rules. Every primary candidate and comparator
delivered all 10,000 fits in each arm. The six independent cells include
48 [native image analyses](native.json). The repeated cells have their own
reference and no comparison to an independent-subject method.

## Independent participants

All numbers in the table are percentages. Coverage refers to the signal
arm. With zero delivery failures, null coverage is 100 minus null rejection.
Each peer entry is null rejection / power. Bold peer entries passed their
own null and delivery gates. Every eligible power comparison passed the
prespecified margin. [Scores](scores.json) include the 24 paired bounds,
discordance counts, calibration intervals, failures, non-nominated controls,
bias, RMSE, heterogeneity and interval widths.

| Cell | Candidate | Null | Coverage | Power | FLAME 1 | FLAME 1+2 | MEMA | SPM | Decision |
|---|---|---:|---:|---:|---|---|---|---|---|
| mean30 | PM | 5.14 | 94.85 | 59.66 | **5.14 / 60.04** | 7.23 / 63.98 | **5.22 / 59.98** | **4.76 / 56.14** | Pass |
| est30 | REML | 5.04 | 94.97 | 60.29 | **5.28 / 60.97** | 7.40 / 64.23 | 5.72 / 61.81 | **5.08 / 57.55** | Pass |
| small8 | PM | 4.23 | 95.73 | 16.79 | 4.32 / 16.84 | 8.92 / 27.01 | 6.16 / 19.22 | **4.78 / 16.56** | Inconclusive |
| adj100 | PM | 5.36 | 94.87 | 98.42 | **5.17 / 98.36** | 5.54 / 98.49 | **5.32 / 98.41** | **4.66 / 97.87** | Pass |
| diff30 | PM | 5.81 | 94.61 | 38.00 | 5.77 / 38.00 | 7.58 / 40.96 | 5.98 / 38.39 | **5.28 / 35.01** | Inconclusive |
| ar30 | REML | 5.11 | 95.20 | 57.88 | **5.43 / 58.93** | 7.40 / 62.74 | 5.56 / 59.01 | **4.94 / 55.30** | Pass |

Both proposed estimators use modified Knapp–Hartung. The smallest eligible
one-sided power bound was −1.34 percentage points versus FLAME 1 at ar30,
above −2. FLAME 1+2 had five null rates above 6% and one inconclusive
interval. Its extra detections therefore cannot establish better calibrated
power in these specific configurations. This does not characterize other
MCMC settings. No native confidence interval comparison is implied.

At n=8 the Wilson null interval reached down to 3.85%, and at 15 vs 15
it reached up to 6.29%. Neither lies inside the required 4–6% band.
Do not switch to another estimator based on those outcomes. The end-to-end
ar30 case passed for exactly the stationary rho=0.4 generator, five-lag
bias correction, 160 scans and four censored windows. Every one of the
600,000 specified-AR controls passed the dense contrast check. Extrapolation
to stronger or spatially varying noise is unwarranted.

## Repeated visits

| Target | Null % | Signal coverage % | Power % | Decision |
|---|---:|---:|---:|---|
| Random intercept, 30 × 3 | 5.22 | 94.80 | 82.75 | Pass |
| Correlated random slope, 30 × 3 | 4.85 | 94.86 | 40.98 | Pass |

The participant test succeeded alongside constrained REML in all 40,000
primary fits. A dense GLS oracle checked the target, its model SE and the
restricted objective on ten draws per arm, including both secondary visit
models, at 1e-9 scaled error. The t test uses the empirical subject-level
SE. The full covariance model's normal intervals are a separate comparator.

## Stress findings

Each stress case has 1,000 attempts per arm. Preserve the limitations.
At rho=0.95 only 956 and 953 complete cohorts arrived. The null rejection
count was 62, and 897 intervals covered the signal. Invalid corrected AR
estimates remained failures. With unequal visits three null fits failed,
72 rejected and signal coverage was 93.7% using normal plug-in inference.
Unequal group heterogeneity gave 2.7% rejection. The zero-heterogeneity
8-person case gave 1.1%. With four sampling df only 92.0% of signal
intervals covered. Informative precision gave 43.6% rejection, and an
extreme effect at a high-leverage participant gave 14.0%. Treat these
as explicit limits on portability. The [scores](scores.json) retain
all 13 stress cases and both conditional and all-attempt counts.

## Replay

To reproduce the original experiment, use revision a1cedf6. Later
revisions use the equivalent AR reset iterator from 068f037 for the
current Rust linter. The [compatibility checker](../compat/verify.py)
checks the entire original source manifest after reconstructing that
loop in memory. In a temporary directory it reverses the
[SL2 changes](../sl2/baseline.patch) to the group API and regression
along with the [permutation repair](../compat/module-repairs.patch) to
`resampling.rs`. It also reverses the [first-level GLM changes](../compat/glm.patch)
using the versions in f237801 as the baseline. The original SL1 source
and executable pins stay intact.
The SL2 manifest tracks the updated replay tool and the additional patches.
For the pre-merge SL2 tooling use revision 915fde5.

To compare a current build against archived inputs and outputs, point
SLROOT at the original archive, build the examples below, export the
paths shown below and run `python3 evidence/second-level/compat/verify.py --refit`.
This is a regression check on the same draws. It excludes elapsed time
and requires exact numerical replication, including all failure outcomes.
The GLM integration changes the last few digits of first-level estimates,
so the strict check stops at `ar30-null`. Use f237801 for the earlier
exact replay.

For the integrated GLM, run
`python3 evidence/second-level/compat/verify.py --compare-glm` instead.
This separate check allows an absolute difference of `1e-12` with no
relative tolerance only in the double-precision first-level `ar` arrays
for `ar30` and `ar95`. The independent dense GLS checks still run.
The maximum observed difference was `1.613e-14` across both arms and
both cells. After the study's original conversion to single precision,
group inputs, fit results and failure outcomes matched exactly across
all 186,000 cohort draws. These draws repeat the original evaluation.

For fresh original runs, set up the [native programs](../native/README.md).
Set AR_SOURCE to the archived task directory containing tasks.json and
tasks.tar, SLROOT to a new empty writable directory, and python3 to the
pinned interpreter. The archive is required for the locked public cohort
preflight. No data are downloaded by the runner.

```sh
d=evidence/second-level/qualification
shasum -a 256 -c "$d/SHA256SUMS"
cargo build --release --locked -p fmri-group -p fmri-reg --example second_level_ar --example second_level_visits --example second_level_study --example second_level_bench
export SLBIN="$PWD/target/release/examples"
export PYTHONPATH="$PWD/$d:$PWD/$d/../native:$PWD/$d/../development:$PWD/$d/../robust"
python3 "$d/run.py" smoke
python3 "$d/run.py" evaluation generate
python3 "$d/run.py" evaluation peers
w=$(mktemp -d)
python3 "$d/score.py" "$w"
cmp "$d/scores.json" "$w/scores.json"
Rscript --vanilla "$d/audit.R"
```

The original run launched one peer process sequence per cell after
generation. A sequential replay is supported. [Raw hashes](raw.sha256)
authenticate the archived 42 arrays and 48 native outputs. Fit timing is
part of the original archives, so use scores for comparisons across runs.
Inputs and frozen stream hashes are separate. The independent R audit
recomputed 118 sets of gates and all 24 paired bounds from counts,
using score intervals without continuity correction and exact binomial
bounds when required. Tolerance 1e-10.
