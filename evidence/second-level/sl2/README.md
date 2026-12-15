# SL2 — Participant precision and adjusted regression

**Equal weighting fixed the mean bias in these simulations.** A more
accurate estimate of the variance component alone did not fix it. For an
unadjusted population mean, use one vote per participant if measurement
precision could depend on the true effect. Prespecify the analysis.
In the independent-precision control, weighting retained a power advantage.

## Why the weighted mean moved

Let b be a participant's deviation from the population mean. At any fixed
heterogeneity variance t, the large-sample shift of an inverse-variance
mean is E[w b] / E[w] with w = 1 / (v + t), assuming centered measurement
error conditional on b and v. In linked30 the two halves of the population
have mean deviations ±sqrt(0.4 × 2/π). At t = 0.4 their weights are 2 and
2/3. The expected shift is about +0.252. The measured Paule–Mandel (PM)
shift was +0.257. Reversing the weights reversed the bias. Increasing the
sample size narrowed intervals around the shifted mean.

The original [SL1 stress result](../qualification/README.md) was 436
rejections in 1,000 null cohorts. SL2 used a separate stream. It repeated
the extreme relation, reversed it, softened it, changed the sample size,
added variance estimation error and included an independent control.
[Protocol](PROTOCOL.md) and candidates at 33e4a87 predate SL2 inference
evaluation. Each row has 30,000 null and 30,000 positive-signal cohorts.
All four methods delivered every fit. The table shows percentages.

| Design | PM null | REML null | Ordinary t null | Corrected null | Corrected signal coverage | Corrected power |
|---|---:|---:|---:|---:|---:|---:|
| Linked, 30 | 44.96 | 55.52 | 5.39 | 5.23 | 94.97 | 47.49 |
| Reversed, 30 | 45.31 | 55.85 | 5.66 | 5.41 | 95.00 | 63.97 |
| Gradual, 30 | 25.63 | 24.81 | 5.11 | 4.78 | 95.24 | 50.29 |
| Linked, 100 | 86.24 | 94.46 | 5.18 | 5.09 | 95.13 | 95.90 |
| Independent, 30 | 5.47 | 5.17 | 5.06 | 5.25 | 94.77 | 56.24 |
| Linked, estimated variance, 30 | 40.86 | 49.03 | 5.46 | 5.27 | 94.83 | 47.12 |

PM and REML use modified Knapp–Hartung. Both equal-participant tests passed
the two-sided null and coverage criteria in all six settings. The ordinary
t calculation is a direct SciPy reference. The Rust correction uses a
monotone cubic motivated by [Hall (1992)](https://doi.org/10.1111/j.2517-6161.1992.tb01876.x)
with the sample skewness and Student critical values specified in the
protocol. Its interval inverts that test. The raw mean and empirical SE
are unchanged. [Independent R checks](check.R) on 144 draws solved the
endpoints numerically. Maximum error divided by one plus absolute reference
was 1.55e-13 against a 1e-9 limit.

**Directional tradeoff.** Ordinary t exceeded the directional warning
threshold in three designs. In linked30 its negative and positive null
tails were 1.47% and 3.92%. The correction brought them to 2.26% and
2.97% and avoided warnings in every design. Its mean interval width rose
from 0.738 to 0.757. Positive-signal power fell by 9.20 percentage points
(paired 95% interval −9.53 to −8.87). Reversing the link increased power
by 7.66 points (7.36 to 7.97). With independent precision, PM detected
60.52% versus 56.24% for the correction. See [scores](scores.json) for
all counts, Wilson intervals, bias, widths, array hashes and eligible
paired comparisons. These comparisons are descriptive.

Use ordinary participant t as the simple equal-weight reference. The
[optional correction](../../../crates/fmri-group/src/participant_mean.rs)
is experimental when directional balance matters. Do not pick a method
from the results or treat a correlation between observed effect and SE
as a reliable test of the latent relationship. These simulations do not
address biased first-level effects, selective missingness, correlated
participants, skewed covariates, repeated measures, spatial inference or
how common this mechanism is in real fMRI data. No defaults changed.

## One-worker adjusted image benchmark

Apple M3 Max, macOS arm64, release Rust 1.91.1, SPM26 under Octave,
one library thread. The [SL1 timing definition](../whole-brain/README.md)
includes image reads through synced effect, signed t and two-sided p maps.
Each method ran once initially and eight times in rotation on the same
100 × 200,000 image with intercept and two covariates. Warm file caches.
Peak sampled aggregate resident memory includes the adapter and can
double-count shared pages. The table reports medians over the warm trials.

| Method | Image to maps, s | Including launch, s | Peak MB |
|---|---:|---:|---:|
| Rust PM at d4ca82b | 4.489 | 5.193 | 975 |
| Rust PM with reused scaled inputs | 3.467 | 4.175 | 976 |
| Rust ordinary regression | 0.299 | 1.025 | 645 |
| SPM ordinary regression | 3.977 | 4.656 | 1,166 |

Reusing square roots, scaled design columns and the weighted response
keeps the pivoted QR and compensated residual calculation. The original
and optimized PM maps agreed exactly, with identical evaluation counts.
The median paired speed ratio was 1.29× versus the original build.
The optimized PM workflow finished ahead of SPM in all eight warm pairs
(1.15× median). PM also reads variance images and estimates heterogeneity.
Only ordinary regression matches SPM's statistical model here. Its
paired speed ratio was 13.62×, or 4.68× including launch. The maximum
absolute differences in effect, t and p were 1.50e-8, 4.77e-7 and 5.97e-8,
within 2e-6 absolute plus relative tolerance. The Octave adapter, image
format, file caches and machine affect these results. [Trial records](timings.json)
include cold and warm observations, program versions, binary and map hashes.

## Reproduction

Use a full checkout, LF endings, R and the [SL1 native environment](../native/README.md)
including single-thread variables, with psutil 7.2.2. The timing adapter
checks all SL1 peer pins even though this comparison only invokes SPM.
The [original lock](../qualification/SHA256SUMS) stays intact. The
[SL1 verifier](../compat/verify.py) uses [the reverse diff](baseline.patch)
in a temporary directory for two group source files. The SL2 manifest
checks current sources separately. From the repository root run

```sh
d=evidence/second-level/sl2
shasum -a 256 -c "$d/SHA256SUMS"
export SLBIN="$PWD/target/release/examples"
export PYTHONPATH="$PWD/$d/../development:$PWD/$d/../native:$PWD/$d/../qualification:$PWD/$d/../robust:$PWD/$d/../whole-brain"
export SLROOT="$(mktemp -d)"
cargo build --release --locked -p fmri-group --example participant_ols --example second_level_study --example second_level_images
python3 "$d/inference.py" "$SLROOT/draws"
cmp "$d/scores.json" "$SLROOT/draws/scores.json"
cargo test --release --locked -p fmri-group
```

For timing, build d4ca82b separately and run in a disposable export.
The timing harness writes a new timings.json next to itself. The original
SL2 raw simulation archive is stored separately on the external study drive.
Timings will vary. Numerical hashes assume the pinned environment.

```sh
mkdir "$SLROOT/base" "$SLROOT/replay"
git archive d4ca82b | tar -xf - -C "$SLROOT/base"
(cd "$SLROOT/base" && cargo build --release --locked -p fmri-group --example second_level_images)
export SLBASE="$SLROOT/base/target/release/examples"
cp "$d/timing.py" "$SLROOT/replay/"
python3 "$SLROOT/replay/timing.py"
```
