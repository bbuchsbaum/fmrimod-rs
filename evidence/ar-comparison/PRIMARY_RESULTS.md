# The primary comparison

The adaptive spectrum estimated autocorrelation more accurately than
all five planned competitors in simulation. Its estimates also predicted
the next run better in both resting cohorts. For these designs the model
is a good first choice for estimating temporal dependence. A pointwise
interval can still miss its nominal 95% coverage by a consequential amount.

The [input and analysis plan](PROTOCOL.md) and the [chosen estimator](CANDIDATE.md)
were fixed before inspecting these scores. We compared native AFNI 3dREMLfit,
FSL FILM and SPM AR and FAST under Octave, plus the existing stationary
voxelwise ARMA REML implementation in Rust. The [methods](METHODS.md)
explain how we matched inputs and how each program supplied an implied
autocorrelation. No method had the true noise law or activation labels.

## Estimating temporal dependence

We generated 5,000 independent 3D maps for each of two block designs.
Each map combined nine noise laws and three kinds of location, with one
null and one active target of each kind. We first averaged errors within
each map. This gives 10,000 independent comparisons with equal design
weights and 540,000 evaluated targets per method. A separate 4,000 maps
were used exclusively for a sensitivity diagnostic.

| Method | Mean squared error, lags 1–24 | Excess prediction MSE | Loss at rest, TR 1 s | Loss at rest, TR 3 s |
|---|---:|---:|---:|---:|
| **Adaptive** | **0.007593** | **1.36%** | **−0.010107** | **−0.033558** |
| AFNI | 0.020265 | 5.02% | −0.008326 | −0.031133 |
| FILM | 0.036445 | 21.47% | −0.002284 | −0.018765 |
| SPM AR | 0.041992 | 30.49% | −0.001695 | −0.021231 |
| SPM FAST | 0.029105 | 15.30% | −0.005424 | −0.025094 |
| Rust REML | 0.020265 | 5.02% | −0.008326 | −0.031132 |

Smaller is better throughout. The first two columns use [simulated truth](results/primary.json).
Excess compares the fitted and optimal predictions given the previous 12
observations. The two [resting columns](results/public.json) measure how
well the first run predicts the residual direction of the second, relative
to a white working model. Each number is the mean over 27 people in one
cohort. It is a log loss in nats per residual dimension. Activation
truth is unknown.

![Paired 99% intervals for all five planned comparisons favor the adaptive model on all three endpoints.](comparisons.svg)

**The lead met the prespecified criterion.** All 15 upper confidence
limits were below zero. We used 99% intervals for the five comparisons
within each endpoint. The decision required passing all three endpoints.
The [R reconstruction](results/decisions.csv) includes both 95% and 99%
limits. All six methods supplied every targeted correlation at both
primary designs and predicted every resting location. Assigning unit loss
to missing estimates left the conclusions unchanged.

Relative to AFNI, the adaptive estimate reduced average squared error
by 62.5%. Its absolute advantage was 0.01267, with a simultaneous
interval from 0.01262 to 0.01272. It had lower prediction loss on 26 of
27 people at TR 1 s and 23 of 27 at TR 3 s. The corresponding mean
advantages were 0.00178 [0.00127, 0.00230] and 0.00242 [0.00085, 0.00399].
The practical size of these differences depends on the contrast.

### Where averaging can mislead

Compared with AFNI, the adaptive method had smaller error in 43 of 54
design, noise and location combinations. Nine of the eleven reversals
occurred at isolated voxels with noise different from their neighbors.
Both designs had an exception even among moderately correlated boundary
voxels. These are descriptive comparisons of means. See [40 s errors](results/block40-accuracy.csv)
and [28 s errors](results/block28-accuracy.csv).

Restricting the adaptive method to a common shape gave error 0.03251.
Removing spatial priors while retaining shape learning across the
volume gave 0.01032. Omitting the short-lag correction gave 0.00801.
That last variant scored slightly better on the TR 3 s resting data.
The adaptive minus uncorrected difference was +0.000094,
with a descriptive 99% interval of [−0.000501, +0.000690]. The data
do not settle which of those two variants transfers better there.

The explicit local AR(6) fit gave error 0.02414, and the pooled Rust
FAST-style estimator gave 0.04162. The latter fits one shape to a field
that deliberately contains nine. These figures illustrate a mismatch
between pooling assumptions and spatial structure. They do not establish
an optimal order for all fields. The separately added [Nilearn and
smoothed AR(6) comparisons](results/supplement-results.json) also had
higher average errors and resting losses. Results are specific to these
settings and providers.

## Uncertainty about an effect

The same estimator passed the pointwise coverage, fit delivery and
power requirements in **44 of 54** conditions. A condition is one
combination of design, noise law and position. Both the zero and
nonzero effects must pass. All 540,000 adaptive intervals were delivered.
Known-shape GLS passed in all 54 conditions.

![Pointwise coverage by design, temporal noise and location. The adaptive model misses ten cells, including isolated voxels with a spectral peak near the task.](coverage.svg)

The clearest failure is a single voxel with noise oscillating close to
the experimental period. In the 28 s design its active contrast varied
almost exactly as much as it would with known covariance. The estimated
interval was only 87.1% as wide. It covered 4,481 of 5,000 effects, or
89.62% [88.74%, 90.44%]. On the matching null series the rejection rate
was 9.78%. For the 40 s design the corresponding null rate was 10.28%.
Those are close to twice the intended 5%.

A short-lag average is relatively insensitive to a narrow spectral
peak. The design also removes evidence at the frequencies used for the
contrast. An accurate average covariance estimate can therefore coexist
with an overly small SE. The [projection identity](METHODS.md#why-an-excellent-average-estimate-can-still-give-the-wrong-p-value)
illustrates the issue and the limits of this argument.

See the [40 s](results/block40-intervals.csv) and [28 s](results/block28-intervals.csv)
tables for every Wilson bound, joint coverage, width and detection rate.
The [sham contrasts](results/public.csv) at rest are descriptive.
For instance, approximately 5.38% and 5.01% of the adaptive tests rejected
in the two resting cohorts. This cannot establish coverage for a true task.

## What the earlier methods add

The comparison reuses the same target series and design. Earlier
procedures receive the individual series. The adaptive spatial estimator
also uses the rest of the training image. A detection corresponds to
exclusion of zero by that procedure’s own interval. The injected effect
is 2.8 known-shape standard deviations.

| Method | Coverage and delivery / 54 | Also meets power limit | Worst coverage | Mean relative width | Raw null rejection | Raw power |
|---|---:|---:|---:|---:|---:|---:|
| Known shape | 54 | 54 | 94.36% | 1.000 | 4.99% | 79.44% |
| Adaptive | 44 | 44 | 89.62% | 0.998 | 5.45% | 79.20% |
| AFNI | 33 | 33 | 82.20% | 0.971 | 6.78% | 80.07% |
| Selected model alone | 28 | 28 | 82.44% | 0.968 | 7.04% | 80.08% |
| Directional calibration | 39 | 37 | 86.58% | 1.028 | 5.69% | 76.56% |
| Interval envelope | 4 | 4 | 93.24% | 1.289 | 2.22% | 59.88% |
| Fixed physiological range | 44 | 44 | 85.30% | 1.035 | 5.18% | 76.44% |
| Population physiological range | 45 | 44 | 84.48% | 1.048 | 5.13% | 75.55% |

The envelope’s low pass count mainly reflects excessive coverage under
a two-sided calibration criterion. It raised the minimum observed
coverage but often made detection difficult. Directional calibration
improved the selected model. The physiological ranges gave many well
calibrated cases, yet missed the near-task peak badly at TR 1 s.
Allowing an explicit task-frequency peak in a [separate experiment](PEAK_RESULTS.md)
protected against that case at an unacceptable power cost under the
predefined margin.

Some of the apparent power advantage of an uncorrected test is excess
null rejection. Using separate maps to calibrate size **with knowledge
of the true regime and location**, adaptive power averaged 78.58%
and AFNI power 76.93%, at respective null rates of 5.09% and 5.08%.
This diagnostic is unavailable in ordinary data. A blanket 95% interval
recommendation would exceed the evidence.

### Where the methods disagree

The fixed and population physiological ranges and the adaptive interval
each passed 44 conditions, with different exceptions. In either comparison,
39 passed for both approaches, five only for the adaptive interval and five
only for the physiological range. The range methods met the requirements
at the three high-persistence locations missed by the adaptive interval.
Only the adaptive method of these three passed at all three locations under
the 28 s design with AR(6) noise.

Five of the ten adaptive failures involved the oscillation near the task.
At an isolated voxel with that oscillation, **none of the 22 estimated-noise
procedures** met both requirements under either primary design. On the 28 s
task, null rejection there was 9.78% for adaptive, 17.32% for AFNI, 27.68%
for FILM, 29.48% for SPM AR and 20.28% for SPM FAST. Those rates describe
this particular stress test. They do not estimate how often real scans
contain the problem.

The [overlap table](TABLES.md#where-the-procedures-disagree) lists every
exception and the alternatives that met the requirements. These are
descriptive comparisons. The true noise process and location class would
be unknown in practice.

## Independent checks

The [R audit](recheck.R) recomputed the generating correlations from
analytic formulas and ARMAacf and reconstructed the provider intervals
from the raw effect estimates, SEs and degrees of freedom. The earlier
methods supplied their fitted interval centers and half-widths.
All coverage, delivery, rejection and power decisions agreed over
12,420,000 intervals across 23 procedures. The largest numerical
difference across the checked quantities was below 6 × 10⁻¹⁴.
See [40 s](results/block40-r.json), [28 s](results/block28-r.json),
[paired decision checks](verify_lead.R) and [replication instructions](REPRODUCE.md).
