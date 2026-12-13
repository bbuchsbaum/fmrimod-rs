# Estimating temporal noise in a first-level fMRI model

For a contiguous run with spatially heterogeneous noise, **start with
the adaptive spectrum**. It had 62.5% lower mean squared autocorrelation
error than AFNI on the two primary simulations and predicted a separate
run better in both resting cohorts. It met all 15 planned comparisons.
**Keep its contrast intervals conditional.** It passed the pointwise
coverage, delivery and power requirements in 44 of 54 conditions.

[How the model works](../../docs/guide/adaptive-noise.md) ·
[Error by noise type and reproducible R calculation](../../docs/guide/adaptive-noise.md#which-noise-patterns-mattered-most) ·
[Primary findings](PRIMARY_RESULTS.md) · [Detailed tables](TABLES.md) ·
[Methods and limitations](METHODS.md) · [Reproduce or audit](REPRODUCE.md)

## How to read the comparison

The [protocol](PROTOCOL.md) fixed the simulated maps, public participants
and decisions. The [candidate](CANDIDATE.md) was chosen on separate
development data and fixed before opening the evaluation scores. We ran
AFNI 3dREMLfit, FSL FILM and SPM AR and FAST under matched designs.
SPM ran under GNU Octave. Rust voxelwise ARMA REML was the fifth planned
peer. [Nilearn and smoothed AR(6)](SUPPLEMENT.md) were later additions.

| Evidence | What we can learn |
|---|---|
| [10,000 independent maps](PRIMARY_RESULTS.md#estimating-temporal-dependence) | We know the true correlation. Average squared error at lags 1–24 was 0.00759 for adaptive and 0.02026 for AFNI. The excess error of the implied 12-lag predictor was 1.36% and 5.02%. |
| [Two resting cohorts](TABLES.md#prediction-at-rest) | Fit one run, then score how well that correlation predicts residuals in a different run. Adaptive gave lower loss than AFNI for 26 of 27 and 23 of 27 people. |
| [Balloon task](BART_RESULTS.md) | Fit run one and predict both later runs. Adaptive gave the lowest mean loss of 17 fits and beat AFNI in 15 of 16 people. |
| [Motor test and retest](TRANSFER_RESULTS.md#predicting-another-visit) | Adaptive had lower loss than AFNI for eight of ten people. The paired 95% interval for the mean difference includes zero. |
| [Different schedules and spatial patterns](TRANSFER_RESULTS.md) | Local AR(6) led on smooth AR(6) fields. One common shape led on homogeneous fields. Rearranging neighboring voxels changed which method worked best. |

The simulated noise families overlap the estimator’s library. Test runs
from real people help check whether the estimated correlations carry over.
Motion, physiology and unmodeled task signals can all change across runs.
There is no ground truth for activation or noise in these public data.
The studies compare specific versions and settings with a common design.
They cannot rank every configuration or whole analysis pipeline.

## What the model does

A persistent time series in one voxel need not have the same noise as
the voxel next to it. The model learns several correlation patterns from
the field and estimates how strongly each pattern applies to each voxel.
Evidence from that voxel, its neighbors and the whole field contributes.
Only the target voxel’s signal enters the final effect estimate for a
given fitted shape. The model can return a full correlation sequence or
the coefficients predicting the next observation from a chosen number
of past observations.

| Need | Opt-in Rust API |
|---|---|
| Several patterns in one contiguous run | [LocalSpectrum](../../crates/fmri-reg/src/local_spectrum.rs) |
| A specific AR order, multiple runs or retained gaps | [SpatialAr](../../crates/fmri-reg/src/spatial.rs) with explicit gap policy and lag budget |
| One common shape in a pool of similar features | [FastDesign](../../crates/fmri-reg/src/components.rs), a regularized fit with FAST-style covariance components |
| Explore choosing one strategy within a run | [PoolingPlan](../../crates/fmrimod/src/pooling.rs) and its [independent evaluation](TRANSFER_RESULTS.md#choosing-how-much-to-share) |

From the workspace root, try the [spatial example](../../crates/fmri-reg/examples/spatial_noise.rs)
and [pooling example](../../crates/fmrimod/examples/pooling.rs).

```sh
cargo run --release -p fmri-reg --example spatial_noise
cargo run --release -p fmrimod --example pooling
```

## Why the inference recommendation is narrower

The noise most easily mistaken for an effect can also be the hardest to
estimate after regressing out that effect. At an isolated voxel with
an oscillation near the 28 s task period, the adaptive model’s interval
covered only 89.62% of active effects. The corresponding null test rejected
9.78% of the time. [Every estimated-noise procedure](TABLES.md#where-the-procedures-disagree)
missed at least one requirement at that location under both block designs.
The known-shape control passed all 54 conditions.

The two [physiological range procedures](PRIMARY_RESULTS.md#where-the-methods-disagree)
also qualified in 44 conditions each. They performed better in some
persistent-noise cases. [Explicit protection at the task frequency](PEAK_RESULTS.md)
brought coverage back to about 95% for the two original near-task laws,
at a loss of 11–18 percentage points of detection power. This falls
outside the agreed margin. The comparison leaves inference defaults
unchanged. It covers individual contrasts, without spatial multiplicity
correction or group inference.

## Reproducibility and cost

Independent R calculations checked the fitted models on small examples,
reconstructed 12.42 million interval attempts and repeated all 15 paired
decisions. See the [numerical checks](METHODS.md#independent-numerical-checks),
[study records](results/) and [audit commands](REPRODUCE.md).
The audit runs without MRI images or native provider installations.
The optional full rerun requires the listed providers and data.

The [50,000-voxel comparison](TABLES.md#matched-50000-voxel-workload)
required one effect, SE, degrees of freedom and 24 correlations at each
voxel. All eight configurations delivered every row in three trials.
The adaptive runner took a median 8.85 seconds with 570 MiB peak child
memory. AFNI took 9.69 seconds with 42 MiB for its largest child. Local
AR(6) took 2.00 seconds and 367 MiB. These measurements include startup
and different data exchange costs. The table reports CPU time and the
Python driver separately. The runners ran sequentially at reduced
priority on a shared Apple M3 Max. The one-minute load average ranged
from 18.4 to 35.7. Small timing differences may change on another run.

The [earlier qualification](../afni-reml/qualification/README.md) covers
shared AR(1), voxelwise REML and the contrast repair. It uses a different
design and workload. Keep those decisions separate from the present
comparison.
