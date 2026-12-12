# A matched test of temporal covariance estimation in first-level fMRI

**First lock.** This file freezes the input generator, provider settings, scoring
rules and held-out sets before native simulation. A second lock names the Rust
candidate and all tuning choices after development and before qualification
results can be read. The established comparators can be run beforehand. Their
held-out estimates remain sealed. Only execution failures, elapsed time,
dimensions, finiteness checks and input hashes may be inspected in that interval.

## Scientific question

Can local information improve estimation of the temporal covariance, keep
pointwise intervals calibrated and preserve sensitivity? These are separate
questions. Previous work on [spatially varying AR models](https://pmc.ncbi.nlm.nih.gov/articles/PMC9847678/),
[FAST](https://pmc.ncbi.nlm.nih.gov/articles/PMC6175228/) and
[package differences](https://pmc.ncbi.nlm.nih.gov/articles/PMC6428826/)
motivates the comparisons. No inference about cluster correction, familywise
error, group analysis, preprocessing workflows or all software versions follows.

## What is locked

- [simulation.py](simulation.py) specifies every design and seed. Each map
  has 1,323 voxels, nine shuffled regions, randomly placed active and null
  pairs, heterogeneous amplitudes, and a spatial moving average with randomly
  selected strength. Spatial innovations cross region boundaries. Baseline
  intensity can be shared across regions. An isolated voxel has the intensity
  of its host region. No method gets region labels, simulation parameters or
  active-site flags. All see the same float32 values.
- Two primary acquisitions have TR 2 s with 128 volumes and 40 s blocks,
  or TR 1 s with 168 volumes and 28 s blocks. Include the intercept, DCT drift
  terms for periods of at least 128 s, two nuisance regressors and an HRF
  convolved target. Nine laws cover white, moderate AR(1), ARMA(1,1), high
  persistence, two exponential scales including drift, a respiratory line,
  a damped line close to the task, AR(6) and approximate pink noise.
- Use 5,000 **independently generated maps per primary acquisition**,
  indices 0 through 4999 of the qualification stream. Every map contributes
  one null and one 2.8 oracle standard deviation target per law and location
  class. Each primary cell therefore has 5,000 independent attempts for each
  endpoint. Compute map-level differences before uncertainty intervals.
  Never count voxels within a map as independent replicates.
- Use a disjoint calibration stream of 2,000 maps per primary acquisition to
  estimate 95th percentiles of absolute statistics separately by method,
  law and position. These are a size-matched sensitivity diagnostic with
  unattainable knowledge of the generating regime. Report achieved
  qualification rejection alongside power. Never use them as operational
  critical values or to tune the methods. Raw nominal inference is primary.
- Development has its own stream, using only the primary designs. Reserve
  transfer indices 0 through 999 each for the 0.72 s event experiment,
  a 3 s slow block task with shifted parameters and stronger/weaker spatial
  dependence, and a homogeneous mixture at TR 2 s. In the homogeneous
  control all regions share one covariance. Pool results by map, with no
  nominal interval claim from these smaller sets. Verification uses separate
  maps solely to check implementation and matching.
- The corpus is fixed by [public-pairs.json](public-pairs.json). Include both
  runs of all 27 participants in [Yale ds003673](https://github.com/OpenNeuroDatasets/ds003673)
  and 27 hash-ordered people in [ds003592](https://github.com/OpenNeuroDatasets/ds003592)
  after excluding the earlier screening sample. [public_data.py](public_data.py)
  selects by availability only. The original images remain outside Git.
  Use 192 contiguous volumes per run after discarding 10 or 4 frames,
  respectively. Register both to the first retained frame of run one by
  rigid transformation. Use the central nine axial slices of the run-one
  brain mask, no spatial smoothing of the data and no motion censoring.
  Retain motion regressors and DCT drift terms. No replacement of failures.
  Both sessions are reserved for testing. Staging and geometry checks do
  not use the estimators.

## Matching and controls

Use actual first-level estimators, with deliberately common preprocessing.
Compare [native.py](native.py) and [spm_provider.m](spm_provider.m).

- AFNI 26.3.16 uses 3dDeconvolve with polort zero and the common nuisance
  regressors then 3dREMLfit Grid 3. Check the contrast vector after column
  ordering and rounding, and read the t degrees of freedom from the header.
- FSL FILM 2111.2 uses film_gls, spatial autocorrelation smoothing, mask size
  5 and the provider's Tukey window. Supply nonconstant centered columns,
  as FILM removes the mean internally. Use its saved contrast variance,
  degrees of freedom and tapered correlations normalized to lag zero.
- SPM 26.10.01 runs in GNU Octave with its own MEX extensions. Compare both
  AR expansion at 0.2 and FAST. The same drift columns enter X, with K=1.
  Preserve the default F selection threshold of 0.001. Use unmodified
  spm_Ce, spm_est_non_sphericity (including spm_reml), spm_sp and spm_SpUtil
  on equivalent dense storage. Verify against complete spm_spm and
  spm_contrasts image fits on all verification designs. Provider comparisons
  concern these matched settings, not each product's end-to-end defaults.
- Rust comparators include stationary voxelwise ARMA REML, spatial AR(1)
  and AR(6), pooled FAST-style covariance estimation, and a local candidate
  selected only on development. Test earlier experimental intervals on
  identical qualification targets. Their inferential performance is separate
  from the covariance leaderboard. Use known-shape GLS as a positive control.
- Independent checks reconstruct AFNI t statistics by dense linear algebra,
  FILM t values by matching its FFT, mean and scale conventions, SPM statistics
  through full output volumes, and known GLS by a second solve. Tolerances are
  absolute 2e-4, 5e-4, 1e-4 and 1e-8, respectively. Image output is float32.
  Check both the reduced and full-length correlation output paths.

## Endpoints and decisions

1. Primary estimation score is mean squared error in the **autocorrelation**
   at lags 1 through 24. Average the two targets in each class, then give
   equal weight to each noise law, location class and acquisition. Report
   prediction error of the best linear predictor from 12 lags implied by
   the estimate, relative to the true optimal 12-lag error. Lower is better.
   Report interiors, edges and single-voxel exceptions separately. Evaluate
   a candidate's advantage using paired 95% intervals over independent maps
   and simultaneous comparisons against the four external configurations and
   existing Rust REML. Report missing fits, common support and comparisons
   including failure penalties (unit loss for a missing ACF).
2. Use two-sided 95% pointwise intervals. Report attempts, delivery, coverage
   conditional on delivery, joint delivery and coverage, null rejection,
   interval width relative to known GLS, power, and uncertainty by regime
   and position. For a nominal recommendation require both two-sided Wilson
   95% coverage intervals wholly in 93–97% and the Wilson upper failure
   bound at most 1%. Require a valid oracle control. Require both designs
   and every relevant cell for a general primary recommendation. Do not
   treat excess nominal rejections as improved sensitivity. Assess calibration
   and power separately, including the earlier ten-point power margin against
   known GLS. Record stress failures even if average estimation improves.
3. For each public participant select up to 512 run-one locations in the
   central three slices without using outcomes. Estimate the noise on run
   one. Predict the direction of the independent run-two residuals using
   the full implied temporal correlation, controlling for the second run's
   design. For an orthonormal residual basis U, B = U' V U, z = U' y and d
   residual dimensions, score (log|B| / d + log[(z' inv(B) z)/(z'z)]) / 2.
   This scale-invariant Gaussian log loss is zero for white working noise.
   Compare within participant, then across participants separately by dataset.
   A sham contrast in rest is descriptive. It cannot establish true coverage.
4. A claim of leading noise estimation requires an advantage over every named
   peer in the primary score and evidence of transfer on public scans.
   Control the five planned comparisons by Bonferroni intervals per endpoint.
   Report both the size and uncertainty of differences. Do not select a new
   winner after examining held-out results. If the lead falls short, report
   the shortfall and use fresh data for any subsequent claim. A lead in
   estimating correlation alone never promotes inference defaults.

Record source hashes and provider versions, calibrator seeds, thread counts,
timing and memory boundaries. Preserve prior negative results and label all
post-lock analyses. No method may silently revert to independent errors.
