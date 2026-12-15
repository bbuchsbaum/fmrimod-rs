# First-level intervals without matched null controls

**Use the assignment mechanism when the experiment supplies one and the
effect model is defensible.** For a fixed design, the new voxelwise
calibration substantially improves intervals under the tested ARMA
conditions. It still misses too often with some mixtures of slow and
fast noise. Keep both methods opt-in. Existing shared AR(1) and
voxelwise REML outputs retain their conditional interpretation.

This study follows the [matched-control comparison](../afni-reml/calibrated/README.md).
It concerns a single prespecified contrast at a single location. No
method here certifies a whole map, a selected region, a group analysis,
or an arbitrary scan with unknown noise.

| What the experiment provides | Defensible use |
|---|---|
| Recorded random assignment and a sharp additive response | [Invert the assignment test](METHODS.md#inverting-the-actual-assignment-mechanism). It permits arbitrary serial dependence in the baseline. Recreate the actual randomization, including restrictions. |
| Fixed design, credible mean and stationary Gaussian ARMA noise | [Calibrate voxelwise GLS](METHODS.md#calibrating-a-selected-gls-contrast) as a model-based analysis. Report sensitivity to the noise and response assumptions. |
| Unknown assignment, mixed noise or task-correlated artifacts | Treat fitted intervals as conditional. Check the mean and examine sensitivity to alternative spectra. A winning ARMA fit alone cannot establish 95% coverage. |
| A common AR(1) filter estimated from other voxels | Use it as a working filter. Heterogeneous neighbors can leave the target's uncertainty seriously understated. |

## What changed in the estimates

The new [Rust procedure](../../crates/fmri-reg/src/output/ordinary.rs)
keeps the selected GLS coefficient. It simulates how often each candidate
noise model wins for the supplied design and contrast, then adjusts
interval widths to account for those choices. It needs no reference
voxels. Width and standard error are calibrated separately.

We fixed the [comparison and seeds](CONFIRMATION.md) at
[942c09d](https://github.com/bbuchsbaum/fmrimod-rs/commit/942c09d4ef613adcfb42f349a52fcb32bf37b677)
before generating confirmation outcomes. The study used **1,400,000
independent synthetic datasets** across 43 cases. Each method saw the
same outcomes in a case. Repeated preparations reused those outcomes
and therefore add no independent datasets. All target fits were delivered.
The known-covariance control passed the 95% criteria in all 39 Gaussian
cases with correct means.

**All 21 primary cases passed** with calibration, compared with 14 for
the ordinary Student interval on the same 106-shape search. A pass
required the entire coverage Wilson interval within 93–97%, the upper
failure limit at most 1% and mean SE within 5% of empirical SD.
All three independent calibration banks and the known-covariance control
had to pass in each case. Across the 63 calibrated results, coverage
ranged from 94.545% to 95.625% and the SE ratio from 0.981 to 1.023.

![Conditional and calibrated coverage for all 21 primary cases, with Wilson limits](coverage.svg)

At AR(.95), 95% coverage rose from **90.385% to 95.045%** in the first
bank. The other two gave 95.095% and 95.045%. Mean full width grew
from 1.411 to 1.711. For an effect of 2.8 known-covariance SD, rejection
fell from 81.7% to 70.5%. The original interval also rejected too often
under the null. Knowing the covariance gave 79.8% power at width 1.532.
The largest precision costs occur in some apparently easy cases. Under
white noise calibration gave 59.2% power against 79.3% with known
covariance. See [all estimates](RESULTS.md) and [counts, widths, power,
selection frequencies and solver diagnostics](results/confirmation.json).

## Where the result fails

Six of the 19 [stress cases](RESULTS.md#stress-cells) failed. These
comparisons were descriptive and could not qualify additional regimes.

| Failure | Calibrated coverage | Interpretation |
|---|---:|---|
| Mixture of 3 s and 50 s time scales | 85.535% | Mean SE was only 75% of the observed SD. |
| Pink noise with a slow contrast | 91.375% | The tested grid missed important low-frequency variation. |
| Respiratory component in a rapid acquisition | 89.855% | A narrow spectral peak can matter even with physiological regressors. |
| Damped low-frequency oscillation | 97.855% | Mean SE was 18% too large. |
| Hemodynamic response delayed by 2 s | 3.180% | Even the known-covariance interval covered the intended amplitude only 2.75% of the time. |
| Omitted task-locked signal | 51.555% | The unwanted component was indistinguishable from a task effect. |

The [tail studies](RESULTS.md#tail-probabilities) used 200,000 new
datasets each. All three cases passed at 1%. Only the event case passed
at 0.1%. At AR(.95), conditional rejection at that threshold was 1.4285%.
The calibrated banks gave 0.136%, 0.110% and 0.100%. The first bank and
the known-covariance control both missed the prespecified Wilson bounds.
White noise also missed the rule in one bank. Do not interpolate a
calibrated p-value from the three half-widths or use this result to
justify a spatial threshold.

## What happened on public data

All 24 presampled [UCLA resting runs](https://github.com/OpenNeuroDatasets/ds000030/blob/master/README)
contributed 256 centers each. Each 152-volume run retained 101–148
observations. We added task predictors independent of the scans, with
drift, motion, five aCompCor columns and censoring held fixed. The
[external analysis](external.py) weighted each person equally. The
limits below use 10,000 paired bootstrap samples of people. The 6,144
locations per pseudo-task are spatially dependent.

| Pseudo-task | Conditional rejection | Calibrated rejection and 95% limits | Assignment test |
|---|---:|---:|---:|
| Blocks | 6.35% | 5.37% [4.61, 6.20] | — |
| Slow events | 4.95% | 4.65% [4.09, 5.24] | — |
| Randomized event pairs | 5.29% | 5.05% [4.44, 5.71] | 4.92% [4.43, 5.42] |

For blocks the paired change was −0.98 percentage points [−1.35, −0.62].
Adding 0.5 times the block predictor gave rejection of 45.95% after
calibration and 49.48% before. All three paired injections recovered
the coefficient increment to within 1.12e−13 with the same selected
shapes and half-width changes below 1.43e−14 at 95%. This checks a
known change. Absolute coverage of real activation remains unknown.
[Local pooling](RESULTS.md#public-resting-data) was competitive here,
with one unavailable patch per task. It was unreliable under
[controlled differences among neighbors](METHODS.md#alternatives-considered-during-development).

For the randomized labels only, the [assignment procedure](../../crates/fmri-reg/src/output/randomization.rs)
repeated the actual within-pair coin flips while leaving the scans intact.
The formal coverage argument depends on that mechanism and a common
additive response for every allowed assignment. Arbitrary relabeling,
assignment-dependent censoring or a misspecified response can break it.

On the six [public BART runs](../real-multirun/README.md), independent
fits of pumps minus control pumps agreed in sign across runs at 59.4%,
52.7% and 62.9% of the 256 matched locations per person. Mean absolute
differences divided by the root sum of squared adjusted SEs were 1.028,
0.835 and 0.772. Changes in real activation can contribute. Three people
support a descriptive comparison only. See the [subject summaries](results/external.json)
and [source and sampled-array hashes](results/sources.json).

## Cost on 50,000 voxels

[Three alternating pairs](results/performance.json) used the same
[AFNI benchmark inputs](../afni-reml/receipts/primary-8.json). All six
source hashes matched. Both Rust paths computed A minus B on 288 of
300 scans, 32 columns, 106 candidate shapes, eight workers, 1,024
features per block, a 32 MiB factor cache and single-threaded BLAS.
The calibrated path also used 2,048 simulated directions per shape.

| Median | Conditional | Calibrated |
|---|---:|---:|
| Preparation | 0.012 s | 4.521 s |
| Fitting | 1.242 s | 1.229 s |
| Subprocess wall time including I/O | 1.836 s | 6.497 s |
| Peak child resident memory | 142.6 MiB | 186.3 MiB |

The two paths returned identical coefficients, model SEs and selected
shapes at all 50,000 locations. The largest error against dense solutions
for 200 presampled columns was 2.54e−14 or less. Most extra time went
into reusable preparation. Measurements were on a shared Apple M3 Max
with variable load. Peak memory includes the Rust process's inputs and
scratch, excluding the Python feeder and AFNI staging. AFNI rebuilt
the design only. This comparison measures the extra cost of calibration.

## Decision and next experiment

Leave shared AR(1) conditional. Keep voxelwise calibration available
for model-based sensitivity analysis. Use assignment inversion where
the recorded experiment and estimand justify it. Neither residual
whiteness nor agreement with a selected covariance certifies the
unknown spectrum.

After observing the failures we tested a [separate finite-family
bound](SUPPLEMENT.md) on 360,000 fresh datasets. If the true Gaussian
shape is on a prespecified list, the construction protects at least
95% pointwise coverage. It covered 95.79% for the time-scale mixture
and 95.39% for the respiratory example, but its white-noise interval
was 2.54 times the reference width and power fell to 4.28%. It has
no unique SE or protection for shapes outside the list. This is a
research comparator only. [All 18 outcomes](RESULTS.md#separate-finite-family-experiment).

The next question is whether physically plausible ranges of drift
time scales and physiological frequencies can protect a particular
contrast without that loss of precision. Fix ranges using acquisition
information independent of the target. Test unseen mixtures and
frequencies between grid points, repeat the current coverage and power
comparisons on fresh data, and reserve another acquisition protocol
for external validation. Treat misspecified task responses as a separate
mean-model problem.

See the [original plan](PLAN.md), [derivations and reproduction commands](METHODS.md),
[independent checks](METHODS.md#independent-checks) and [source ledger](results/ledger.json).
