# How adaptive noise estimation works

A voxel can have just 150 observations, while the scan contains thousands
of other voxels. Which of them can help us estimate how long a fluctuation
in this voxel tends to last?

`LocalSpectrum` learns several recurring patterns of temporal correlation
from the scan. It estimates a different mixture of those patterns at each
voxel. **Voxels share information about noise. Each voxel keeps its own
signal, effect estimate and residual variance.**

Statisticians call this partial pooling. It helps when several kinds of
noise recur across the image. It can
hurt when a voxel is unusual or one pattern would suffice for the entire
image. The [fitting guide](fit.md#when-noise-varies-across-voxels) shows
how to use the estimator for one contiguous, regularly sampled run.

## From residuals to a fitted noise model

Write the time series at voxel *v* as `yᵥ = Xβᵥ + εᵥ`. The noise covariance
is `σᵥ² Rᵥ`. The scale tells us how variable the noise is. The correlation
matrix `Rᵥ` tells us how observations separated by one, two or more scans
tend to vary together. We call that sequence of correlations a *shape*.

1. **Account for the experimental design.** Regress out the task, drift
   and nuisance terms and normalize the residuals at each voxel. Fitting
   the design changes the correlations we observe. If `M` projects out
   the design, noise with covariance `V` leaves residual covariance
   `M V Mᵀ`. The estimator predicts how each candidate spectrum would
   look after that projection.
2. **Learn recurring shapes.** The model starts with short-lag correlations
   and pools evidence about power at different frequencies across voxels.
   It learns up to 18 shapes from a library that includes white noise,
   AR(1), ARMA(1,1), mixtures of fast and slow decay, power-law backgrounds
   and damped oscillations. It needs no tissue labels.
3. **Refine each shape.** Correct discrepancies at lags 0 through 13.
   Taper the correction at longer lags, reduce it when few voxels support
   the shape and keep the correlation matrix positive definite.
4. **Weight the shapes at each voxel.** Score how well each shape explains
   that voxel’s normalized residuals under a Gaussian model. Give more
   weight to shapes common nearby and across the image. The algorithm
   alternates shape fitting and weight updates five times.
5. **Fit the effect.** Average the shapes using the voxel’s weights and
   use the resulting full correlation matrix in generalized least squares
   (GLS) on that voxel’s original observations.

For example, a voxel might receive 15% fast decay, 75% slow decay and
10% oscillatory noise. Its fitted correlation at **each lag** is the
weighted average of those three correlations. These illustrative weights
describe a fit. They do not identify physiological sources or give
calibrated probabilities of tissue membership.

The model assumes stationary noise within the run. It does not require a
particular autoregressive order. Calling `predictor(voxel, 6)` gives the
six coefficients that best predict the next observation from the previous
six under the fitted correlation. The GLS fit still uses the full matrix.
For an explicit AR order, multiple runs or retained gaps, see `SpatialAr`
in the [spatial example](https://github.com/bbuchsbaum/fmrimod-rs/blob/c3e152e3dc9e56b135af5d8adc7d12061ff77be1/crates/fmri-reg/examples/spatial_noise.rs).

[Algorithm and fixed settings](https://github.com/bbuchsbaum/fmrimod-rs/blob/c3e152e3dc9e56b135af5d8adc7d12061ff77be1/evidence/ar-comparison/CANDIDATE.md) ·
[Rust implementation](https://github.com/bbuchsbaum/fmrimod-rs/blob/c3e152e3dc9e56b135af5d8adc7d12061ff77be1/crates/fmri-reg/src/local_spectrum.rs) ·
[Independent numerical checks](https://github.com/bbuchsbaum/fmrimod-rs/blob/c3e152e3dc9e56b135af5d8adc7d12061ff77be1/evidence/ar-comparison/METHODS.md#independent-numerical-checks)

## What differs across methods

| Method in the comparison | How it estimates temporal correlation |
|---|---|
| AFNI 3dREMLfit | Fits a separate ARMA(1,1) model at each voxel. |
| SPM AR | Estimates a common AR(1) plus white noise model. |
| SPM FAST | Estimates a common shape from a dictionary of exponential covariance components. |
| FSL FILM | Tapers voxelwise correlation estimates and smooths them spatially. |
| Local AR(6) in this study | Pools design-corrected lag estimates over a neighborhood and fits a six-lag model. |
| Adaptive `LocalSpectrum` | Learns multiple shapes across the image and weights them using each voxel’s data and local and global prevalence. |

An ARMA(1,1) process has a single geometric decay after lag one. A voxel
with both fast fluctuations and slow drift can require several timescales.
A common shape can capture multiple timescales but still miss the
differences between regions. Local smoothing works well when nearby
voxels have similar noise. The adaptive model can also borrow a pattern
from distant voxels if it fits the target well.

See [Olszowy et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6428826/)
for the package differences and [Parlak et al.](https://pubmed.ncbi.nlm.nih.gov/36685218/)
for prior work on local AR regularization. The [matched protocol](https://github.com/bbuchsbaum/fmrimod-rs/blob/c3e152e3dc9e56b135af5d8adc7d12061ff77be1/evidence/ar-comparison/PROTOCOL.md#matching-and-controls)
specifies the versions, shared design and settings. SPM ran under Octave.

## Where the improvement came from

The primary study used 5,000 independently simulated maps for each of two
block designs. The score was mean squared error in the estimated
autocorrelations at lags 1–24. Lower is better. The adaptive fit averaged
**0.00759 versus 0.02026 for AFNI**, a 62.5% reduction. The adaptive fit
had lower mean error than all five planned alternatives. The others were
SPM FAST (0.02910), FSL FILM (0.03645), SPM AR (0.04199) and the
earlier Rust voxelwise REML estimator (0.02026).

We also tested versions of the estimator with individual features disabled.

| Variant | Mean squared error |
|---|---:|
| Require a single shared shape | 0.03251 |
| Learn multiple shapes without favoring nearby voxels | 0.01032 |
| Omit the short-lag correction | 0.00801 |
| Full adaptive model | **0.00759** |

The largest loss came from forcing all voxels to share one shape. Even
without a preference for neighbors, learning several shapes across the
image performed well. The spatial information helped further on these
maps. The short-lag adjustment made a smaller difference. These changes
can interact, so their effects cannot be added together.
[Full comparison tables](https://github.com/bbuchsbaum/fmrimod-rs/blob/c3e152e3dc9e56b135af5d8adc7d12061ff77be1/evidence/ar-comparison/TABLES.md#estimation-on-the-two-primary-designs)

### Which noise patterns mattered most?

This **post hoc breakdown** averages each noise type over both designs
and three locations per design, giving the same weight to interiors,
edges and isolated voxels. Bold indicates lower average error.

| Simulated noise | AFNI | Adaptive |
|---|---:|---:|
| White noise | **0.000304** | 0.000569 |
| Moderate AR(1) | **0.001367** | 0.003501 |
| ARMA(1,1) | **0.001360** | 0.002458 |
| Highly persistent AR(1) | 0.037645 | **0.009468** |
| Fast and slow fluctuations | 0.058465 | **0.023500** |
| Respiratory oscillation | 0.005853 | **0.000750** |
| Oscillation near the task frequency | 0.009252 | **0.005155** |
| AR(6) | 0.002949 | **0.001201** |
| Approximately pink noise | 0.065186 | **0.021738** |

**Three of nine noise types accounted for 93.46% of the net reduction
in error relative to AFNI.** These were highly persistent AR(1), fast
and slow fluctuations, and approximately pink noise. We divided their summed
error differences by the signed sum across all nine types, including
the three where AFNI did better. This percentage depends on how often
each type occurs in the benchmark. Their prevalence in scans is unknown.

Two features of the benchmark matter. The [simulator](https://github.com/bbuchsbaum/fmrimod-rs/blob/c3e152e3dc9e56b135af5d8adc7d12061ff77be1/evidence/ar-comparison/simulation.py)
includes families represented in the adaptive library. And the highly
persistent process had an AR coefficient of 0.90, above AFNI’s default
[AR search limit of 0.80](https://afni.nimh.nih.gov/pub/dist/doc/program_help/3dREMLfit.html).
The [AFNI invocation](https://github.com/bbuchsbaum/fmrimod-rs/blob/c3e152e3dc9e56b135af5d8adc7d12061ff77be1/evidence/ar-comparison/native.py) left that limit in place.
The study cannot separate the effect of this bound from other differences
between the methods.

To reproduce the table and percentage, run this base R code from the
repository root. It uses the unrounded [28 s](https://github.com/bbuchsbaum/fmrimod-rs/blob/c3e152e3dc9e56b135af5d8adc7d12061ff77be1/evidence/ar-comparison/results/block28-accuracy.csv)
and [40 s](https://github.com/bbuchsbaum/fmrimod-rs/blob/c3e152e3dc9e56b135af5d8adc7d12061ff77be1/evidence/ar-comparison/results/block40-accuracy.csv) results. Each input also
contains summary rows, which we exclude to avoid counting observations twice.

```r
read_scores <- function(seconds) {
  path <- sprintf("evidence/ar-comparison/results/block%d-accuracy.csv", seconds)
  subset(read.csv(path), noise != "all" & position != "all" &
           method %in% c("AFNI", "adaptive"))
}
scores <- rbind(read_scores(28), read_scores(40))
stopifnot(nrow(scores) == 108, all(scores$missing == 0),
          all(xtabs(~ task + noise + position + method, scores) == 1))
error <- with(scores, tapply(mse, list(noise, method), mean))
print(round(error[, c("AFNI", "adaptive")], 6))
difference <- error[, "AFNI"] - error[, "adaptive"]
slow <- c("persistent", "mixed_drift", "pink")
round(100 * sum(difference[slow]) / sum(difference), 2)
```

## Does the advantage carry over?

**Separate runs from the same person.** A shape fitted on one run
explained the pattern of residuals in later runs better than AFNI for
26 of 27 and 23 of 27 people in [two resting cohorts](https://github.com/bbuchsbaum/fmrimod-rs/blob/c3e152e3dc9e56b135af5d8adc7d12061ff77be1/evidence/ar-comparison/PRIMARY_RESULTS.md),
15 of 16 on the [balloon task](https://github.com/bbuchsbaum/fmrimod-rs/blob/c3e152e3dc9e56b135af5d8adc7d12061ff77be1/evidence/ar-comparison/BART_RESULTS.md) and 8 of 10 in
a [motor retest](https://github.com/bbuchsbaum/fmrimod-rs/blob/c3e152e3dc9e56b135af5d8adc7d12061ff77be1/evidence/ar-comparison/TRANSFER_RESULTS.md#predicting-another-visit).
That is 72 of 80 across the four comparisons. The task studies were
follow-ups. The motor confidence interval included zero. These scores
assess how well the fitted correlations transfer to another run. The true
activation and noise covariance in those scans are unknown.

**Different spatial patterns.** A single shape won when every voxel
had the same noise, and SPM FAST led the external methods there.
In [1,000 paired simulations](https://github.com/bbuchsbaum/fmrimod-rs/blob/c3e152e3dc9e56b135af5d8adc7d12061ff77be1/evidence/ar-comparison/TRANSFER_RESULTS.md#holding-the-target-data-fixed),
local AR(6) won when its coefficients varied smoothly. Rearranging the
surrounding coefficients while keeping the measured time series fixed
raised local AR(6) error from 0.00348 to 0.01603. Adaptive error changed
from 0.00842 to 0.00873. The adaptive fit was less sensitive to misleading
neighbors, at a cost when the neighbors were reliable.

**Uncertainty about activation.** A narrow noise peak near the task
frequency can have little influence on average correlation error and a
large influence on the standard error of the contrast. Fitting the task
can remove much of the evidence for that peak. In the 28 s simulation
at an isolated voxel with such noise, the adaptive 95% interval covered
89.62% of active effects. The corresponding null test rejected 9.78% of
the time at a 5% threshold.

Across all 54 conditions, the adaptive fit met the coverage, delivery
and power requirements in 44, compared with 33 for AFNI and 54 for
GLS given the true noise shape. **Treat the reported intervals as
conditional on the estimated covariance.** The [inference results](https://github.com/bbuchsbaum/fmrimod-rs/blob/c3e152e3dc9e56b135af5d8adc7d12061ff77be1/evidence/ar-comparison/PRIMARY_RESULTS.md#uncertainty-about-an-effect)
give the exceptions and the [mathematical explanation](https://github.com/bbuchsbaum/fmrimod-rs/blob/c3e152e3dc9e56b135af5d8adc7d12061ff77be1/evidence/ar-comparison/METHODS.md#why-an-excellent-average-estimate-can-still-give-the-wrong-p-value)
shows why estimating the average correlation well can still leave the
uncertainty of a particular contrast unresolved.
