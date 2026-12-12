# Calibrating first-level t intervals with estimated noise

**Use matched nulls when their assumptions are defensible.** With a
separate sample to fit shared AR(1), both it and voxelwise REML passed
all six primary panels using 39 matched null series. The bootstrap also
passed the initial screen without controls, but missed on some fresh
draws. Use it for sensitivity analysis. The ordinary model-based
standard errors and the default fitting paths have not changed.

## Which data do I need?

A control is a series whose true contrast is zero. After applying the
same design, censoring, run boundaries, filter policy and contrast, the
controls' absolute t statistics must be exchangeable with the target's
absolute studentized **error**. The controls need the same noise behavior
as the target. This is a scientific assumption that the software cannot
verify. Proximity in the brain or an insignificant observed t is insufficient.
Do not select controls by observed outcomes or reuse training data as controls.

For [matched_gls and matched_reml](../../../crates/fmri-reg/src/output/calibration.rs),
pass retained rows by series, target first. With shared AR, train on
independent data and freeze the fitted filter. Under this conditioning,
even a poor common filter gives an exchangeable rank when the noise matches.
For REML, refit the same search independently on every column. For m
controls, a continuous exchangeable target has uniform rank among m+1.
For 39 controls, the 38th smallest absolute control t therefore covers
38/40 of future errors. Multiply this cutoff by the target's own SE and
center on the target effect. The two-sided p-value for zero counts the
target plus all controls at least as extreme, divided by 40. Ties are
conservative. The minimum of 19 controls gives coarse p-values.
This coverage averages over new controls and targets. Reusing one panel
does not guarantee 95% coverage conditional on that particular draw.

Without controls, BootstrapDesign fits a stationary ARMA model per
target. It colors independent Gaussian innovations under the selected
covariance, preserving gaps and restarting at run boundaries. Every
replicate reselects the covariance. Studentization removes the overall
scale and the design absorbs translations under the null. The unknown
correlation still enters through a fitted estimate. The method can miss
when that estimate is inaccurate. For the tested grid use persistent_search().
The same prepared object can process multiple blocks, caching scores by
fitted pair for a single design, contrast, search and innovation bank.
Always retain failed fits. Neither method addresses joint or mapwise error.

## Primary study

The [protocol](PROTOCOL.md) was frozen at
[28c721e](https://github.com/bbuchsbaum/fmrimod-rs/commit/28c721e0338e0e4b49fd97c8c3c176d19c6fd5ca).
Each cell gives percent coverage on 5,000 independent Gaussian targets
with a zero sinusoidal slope, two 90-scan runs and 158 retained rows.
Shared training redraws 64 mixed-noise representatives per target.
Both matched methods use the same 39 additional independent controls per
target. The bootstrap uses 1,999 simulations per selected pair and no
observed controls. Its Monte Carlo interval conditions on the simulation
bank. All primary fits delivered, with Wilson upper failure bound 0.077%.
Bold cells pass both [Wilson gates](../../inference-boundary/PROTOCOL.md).
The first REML pair of columns uses Grid 3 at .8. The last two use the
same exhaustive grid with AR up to .99. Student columns use residual df.

| AR, MA | Known | Shared Student | Shared matched | REML Student | REML matched | Wider Student | Wider bootstrap |
|---|---:|---:|---:|---:|---:|---:|---:|
| [0, 0](results/0.json) | **94.56** | 100.00 | **94.88** | **95.26** | **94.44** | **96.02** | **95.12** |
| [.45, .25](results/1.json) | **95.66** | 93.54 | **95.32** | **94.74** | **95.72** | **94.72** | **95.26** |
| [.70, −.20](results/2.json) | **94.24** | 87.36 | **94.60** | 93.02 | **95.02** | 93.44 | **94.70** |
| [.80, .60](results/3.json) | **94.94** | 57.16 | **94.96** | 91.60 | **94.52** | 93.08 | **94.30** |
| [.40, 0](results/4.json) | **95.60** | 98.78 | **95.72** | **94.88** | **95.32** | **94.76** | **94.62** |
| [.95, 0](results/5.json) | **95.26** | 34.02 | **95.02** | 61.92 | **95.18** | 90.24 | **94.02** |

The gain has a cost in precision. At AR(.95) the mean half-width with
known covariance was .766. Matched shared AR intervals had mean half-width
.927, up from .196. Matched voxelwise REML gave .889, up from .376.
The wider-grid bootstrap gave .844. Calibration changes the critical
value. It leaves the fitted effect and the model's SE intact.

## Where the assumptions break

* [White controls for AR(.95)](results/10.json) gave 17.88% coverage with
  shared AR and 63.16% with REML. Invalid matching can make inference worse.
* [Heavy censoring](results/7.json) eliminated required lag pairs. Shared AR
  delivered zero intervals. REML with controls covered 95.16%.
  [Short runs](results/6.json) gave 95.06% and 94.98% respectively.
* Under ARMA(.80,.60) with a .5 slope, matched shared and matched REML
  covered 95.04% and 95.14% for [blocks](results/8.json), 94.88% and
  95.14% for [events](results/9.json). Bootstrap coverage was 94.34%
  and 93.38%. The event panel missed the Wilson rule. These are synthetic
  stress tests. There is no measured real-data coverage here.

## Robustness checks

[Three follow-up seeds](repeat.py) changed targets, training samples,
controls and simulation banks together. They include two generating
pairs outside the search grid. Both matched procedures passed each of
the 15 checks. The table shows bootstrap coverage, with misses marked.

| Panel | Seed 12122027 | Seed 12122028 | Seed 12122029 |
|---|---:|---:|---:|
| ARMA(.80,.60) | [94.06](results/12122027/3.json) | [94.38](results/12122028/3.json) | [94.30](results/12122029/3.json) |
| AR(.95) | [94.42](results/12122027/5.json) | [92.82 miss](results/12122028/5.json) | [94.10](results/12122029/5.json) |
| Events | [94.92](results/12122027/9.json) | [95.30](results/12122028/9.json) | [95.24](results/12122029/9.json) |
| ARMA(.87,−.13) | [94.66](results/12122027/11.json) | [94.84](results/12122028/11.json) | [94.40](results/12122029/11.json) |
| ARMA(.94,.10) | [93.62 miss](results/12122027/12.json) | [94.52](results/12122028/12.json) | [95.00](results/12122029/12.json) |

A [precision diagnostic](precision.py) paired the first 1,999 columns
of a new bank with the full 9,999, using the same 20,000 new targets
per row (seed 12122030). All delivered. The last column is a 95% Wilson
interval conditional on the larger bank.

| Panel | 1,999 | 9,999 | Wilson % |
|---|---:|---:|---:|
| [ARMA(.80,.60)](results/precision/3.json) | 94.71 | 94.72 | 94.40–95.02 |
| [AR(.95)](results/precision/5.json) | 94.64 | 94.32 | 93.99–94.63 |
| [Events](results/precision/9.json) | 95.56 | 94.965 | 94.65–95.25 |
| [ARMA(.94,.10)](results/precision/12.json) | 93.37 | 94.125 | 93.79–94.44 |

All four larger-bank results passed the numerical gate. For two persistent
panels the entire interval still lies below 95%. A larger bank estimates
the fitted model's distribution more precisely. It cannot establish
that the fitted covariance describes the target. Keep the earlier misses.

## Checks and cost

[Independent dense QR](check.py) verified each original panel's first
target, including the 39 controls and all 1,999 bootstrap refits. It
conditions on the returned shared AR coefficient. Maximum absolute
discrepancy in effect, SE, cutoff, endpoints or p-value was 3.35e-11 or
less against a 1e-9 limit. It checked Wilson decisions for all 26 panels
of 5,000 targets. [Dense results](results/dense.json) also generate the
[automated regression](../../../crates/fmri-reg/tests/calibration.rs).
The latter uses deterministic reference columns solely to check computation.

In the primary study the median accumulated seconds per 5,000 targets
were 3.21 for training and matched GLS, 10.24 for matched REML, and
8.70 for the wider grid including bootstrap. These timings exclude
Python generation and input transfer. The first two exclude initial
design and cache setup. The third includes setup and 18–41 simulations
of entire banks per panel. Each runner used one thread and 32 MiB per
REML factor cache. Several panels ran concurrently on a shared Mac.
The innovation bank, simulated data and cached scores use extra memory.
These are costs of the study, not matched throughput benchmarks.

## Reproduction

The [ledger](results/ledger.json) identifies source revisions and binaries.
The [primary implementation](https://github.com/bbuchsbaum/fmrimod-rs/commit/ae730c4766bdf8042da082ea562145e01cbaaec2)
used the explicit exhaustive grid in the runner. The public grid helper
and the independent innovation lifetime are in
[4947997](https://github.com/bbuchsbaum/fmrimod-rs/commit/4947997e80881e01a47af382c19a7edded195b07).
Run these commands from the repository root with an empty scratch directory
D. Use Rust 1.91.1, Python 3.12.11, NumPy 2.5.5 and SciPy 1.18.1.
The stored raw output hashes include elapsed time. Compare counts and
numerical output separately from timing and binary hashes.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
Q=evidence/afni-reml/calibrated
cargo build --locked --release -p fmri-reg --example calibrated
B="$PWD/target/release/examples/calibrated"
python "$Q/study.py" "$B" "$D/study" 0 1 2 3 4 5 6 7 8 9 10
for seed in 12122027 12122028 12122029
do
    python "$Q/repeat.py" "$B" "$D/study" "$seed"
done
python "$Q/check.py" "$D/study"
python "$Q/precision.py" "$B" "$D/precision" 3 5 9 12
cargo test --locked --release -p fmri-reg --test calibration
cargo test --locked --release -p fmri-reg --features accelerate --doc
```
