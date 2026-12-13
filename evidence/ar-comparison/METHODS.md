# What an AR comparison can answer

Serial dependence changes how much evidence a time series supplies for
an effect. When the noise regularly rises and falls with a task, the
fitted coefficient can absorb some of that variation. The residuals
then contain less evidence of it. The difficulty is familiar in fMRI.
See [Purdon and Weisskoff](https://pmc.ncbi.nlm.nih.gov/articles/PMC6873371/),
[Olszowy et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6428826/),
[Corbin et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6175228/)
and [Parlak et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9847678/).
The question here is how these implementations perform at these settings.

## Why an excellent average estimate can still give the wrong p-value

Let M project off the design X. If the true covariance is V, the residual
covariance is M V M. For any positive semidefinite A, replacing V by
V + X A X' leaves that residual covariance unchanged. A stationary example
uses a sine and cosine at the task frequency with equal random coefficient
variances. Their covariance is proportional to the cosine of the lag.
When X contains both columns, even perfect knowledge of the residual
covariance leaves that contribution undetermined. The
[analytic test](../../crates/fmri-reg/tests/local_spectrum.rs) checks
this identity and the effect on a contrast.

A damped oscillation is less extreme. Some information survives in the
residuals and nearby frequencies. Spatial borrowing can help when nearby
voxels share the pattern. It can obscure an exception when their noise
differs. A short-lag average can look accurate while a narrow band that
matters for a particular contrast remains wrong. This explains why we
test estimation, prediction, coverage, power and fit delivery separately.
The exact identity gives no general lower bound on achievable power for
the damped processes in this study.

## What the new Rust code estimates

All models take a time-by-feature response matrix, with the same retained
rows as the design. Supply an intercept and all drift and nuisance terms.
[TemporalDesign](../../crates/fmri-reg/src/temporal.rs) factors the design,
retains its numerical column space and maps an estimable contrast into
that basis. Residualization and subsequent whitening use that same space.
A rank loss on whitening or an invalid input is an error. Estimate a target
effect using its own series, with its own fitted residual scale.

| API | Information shared across voxels | Intended use and boundaries |
|---|---|---|
| [SpatialAr](../../crates/fmri-reg/src/spatial.rs) | Design-corrected lag moments from variance-normalized residuals, averaged with explicit positive neighborhood weights | Fixed order p including 1 and 6. Supports multiple independent runs and explicit gap handling. One temporal shape per neighborhood across runs. |
| [FastDesign](../../crates/fmri-reg/src/components.rs) | One exponential-polynomial covariance shape fitted to normalized residual second moments | A pool expected to have similar noise. Multiple runs and actual retained lag distances are allowed. |
| [LocalSpectrum](../../crates/fmri-reg/src/local_spectrum.rs) | A small set of shapes learned from the whole map, with soft voxel assignments informed by the local neighborhood | One contiguous, regularly sampled run. At least 19 frames and 14 residual degrees of freedom. |
| [PoolingPlan](../../crates/fmrimod/src/pooling.rs) | One choice across the whole mask among local AR(6), the adaptive spectrum and its version without spatial priors | Experimental follow-up. At least 68 contiguous frames, with adequate rank and lag support in both temporal segments. |

For local AR, the lag-correction budget is separate from the AR order.
Beyond the budget only the correction equations truncate the covariance.
The fitted stationary AR has a full tail. If a corrected moment sequence
cannot produce a stable recursion, the estimator shrinks off-diagonals
toward zero. Inspect `retained_fraction()` for the fraction kept.
`weight_count()` is the inverse sum of squared normalized weights.
Spatial dependence prevents interpreting it as a count of independent
samples. A nonpositive variance after pooling fails explicitly.

The FAST-style Rust estimator uses the exponential time scales and
polynomial terms of SPM FAST, adds a white component, compresses the
sampled basis and regularizes both parameters and covariance. It
normalizes residual energy by voxel and uses a positive-definite
line search. It pools all supplied features. SPM uses its own
component fitting, scaling and voxel selection. Their numerical results
can differ even with the same design.

The [adaptive algorithm](CANDIDATE.md) estimates full stationary
correlations. It initializes spatial groups, learns shapes from projected
frequency information, adjusts short lags and updates memberships with
restricted likelihood and spatial and global prevalence. The memberships
are working weights. They have no demonstrated posterior calibration.
The final shape is a convex combination of positive-definite correlations.
`predictor(voxel, p)` returns the coefficients of the optimal linear
predictor for that fitted shape using the last p observations, most recent
first. This does not identify a unique true AR order.

The [selection rule](SELECTION.md) evaluates the ability to predict one
temporal segment from another, chooses one strategy, then refits it on
the entire run. For the validation residual projection M it factors
M V M + I − M. That matrix has unit eigenvalues on the design space and
the eigenvalues of the restricted covariance on the residual space.
The [independent R test](pooling.R) uses an explicit residual basis.

## What counts as a fair comparison

We use the same float32 inputs, nuisance regressors, temporal samples,
contrast, target coordinates and support mask where the programs allow
it. The [native interface](native.py) checks column order and reported
statistics. FILM centers the data and takes the nonconstant columns.
SPM gets drift columns in the design in place of a second high-pass
operation. SPM's estimation mask can differ by its F selection. Our
[SPM driver](spm_provider.m) uses the original component estimation code,
including that selection, and checks the fast simulation route against
full image fits. Public fits use the full image route. Output precision,
initial conditions, treatment of the mean and model-specific degrees of
freedom remain provider specific.

A lag estimate means the model's implied autocorrelation, scaled to one
at lag zero. For AFNI it comes from the fitted AR and MA values. For
FILM it comes from the saved tapered correlations, with zeros beyond
their window. For SPM it comes from the covariance estimated by SPM.
For Nilearn it comes from the stationary correlation implied by its
fitted coefficients. The interval uses each provider's own effect, SE
and degrees of freedom. Thus a score for the implied shape need not
predict the behavior of a particular finite-run whitening algorithm.

The package versions, settings, matched checks, tolerance limits,
positive controls, independent simulation units and missing-fit rules are
in the [protocol](PROTOCOL.md). The four native configurations and
existing Rust REML were the five planned peers. The [Nilearn and
Yule–Walker comparisons](SUPPLEMENT.md), [BART](BART.md), [continuous
fields](CONTINUOUS.md), [selector](SELECTION.md) and [design-based
interval](PEAK.md) are separate follow-ups. None can replace a failed
primary test.

### Scores

For simulated truth ρ, the primary error is the mean of (ρ̂ₖ − ρₖ)² over
lags 1–24. A missing sequence incurs unit loss in a separate analysis.
To score prediction, solve the Yule–Walker equations at order 12. For
the estimated weights a and true optimum b, the excess risk is

    (a − b)' R (a − b) / (1 − r'b),

where R is the true covariance of the previous twelve standardized
observations and r is their correlation with the current one. A value
of .02 means 2% extra mean squared prediction error. A singular or
invalid prediction remains missing.

In real data there is no observed covariance truth. Estimate a shape
from the first run and form its restriction B to the second run's
residual space. For the projected second series z with d residual
dimensions, use

    [log|B| / d + log((z' B⁻¹ z)/(z'z))] / 2.

This is the Gaussian residual-direction log loss per dimension relative
to a white working covariance. Smaller values mean the model places
more probability on the observed directions. Amplitude is intentionally
absent. A sham contrast at rest and prediction of task residuals cannot
determine true activation, pointwise coverage, cluster correction or
group error rates.

## Independent numerical checks

| Object | Independent calculation | Tolerance |
|---|---|---|
| Spatial AR | [R projection equations, ARMAacf and dense GLS](spatial.R) with two runs, gaps, orders 1, 6 and 10 | 2e−10 times one plus absolute reference |
| Pooled components | [R QR residual basis and BFGS](components.R) | Objective 1e−9, scale 1e−6, correlations and SE 2e−6, effects 3e−6 |
| Local spectrum | [R dense residual covariance and GLS](local_spectrum.R) | Weights, correlations, AR predictors, effect and SE within 2e−8 |
| Pooling choice | [R quadratic form in residual coordinates](pooling.R) and [alternate Python fit](selection.py) | R 1e−10, scores 1e−6, refits 1e−8 absolute and relative |
| Native programs and GLS | [Independent reconstructions](check_native.py) and [Rust checks](check_rust.py) | AFNI t 2e−4, FILM t 5e−4, SPM t 1e−4, known GLS and dense Rust checks 1e−8 |
| Continuous AR(6) | [R stationary covariance with a dense Cholesky](continuous.R) | Correlation 1e−11, complete time series 1e−10 |

The simulation classes overlap the adaptive library. The continuous
AR(6) fields, shifted transfer parameters and public prediction checks
test different aspects of generalization. None represent all scanners,
tasks, processing pipelines or software versions. Fixed spatial masks,
short slabs, serially stationary simulations, the Gaussian assumption,
the absence of motion censoring on the public data and the number of
participants limit external conclusions.
