# Physiological nuisance estimation in fmrimod-rs

**Proposal, 2026-11-29.** Add run-specific, image-derived nuisance regressors
to first-level models. Start with explicit-mask aCompCor, add tCompCor as an
opt-in selector, then evaluate GLMdenoise-style rank selection on repeated
task runs. In each case, the primary output is a small, inspectable nuisance
design. The first-level model estimates its coefficients jointly with the task
effects. Physiological recordings and segmentation are separate inputs or
workflows.

## Running CompCor

Run the synthetic example with a reference region outside the analysis mask.

```sh
cargo run --locked -p fmrimod --example compcor
```

The implemented methods are explicit-mask aCompCor and fixed-rank tCompCor
with count or fraction selection. Use an original-row selection and optional
baseline columns. The estimator always removes an intercept on each run.
Estimate from a loaded wider source or a selective reader, call
`CompCor::augment`, then prepare the result with
`SubjectSession::prepare_compcor`. OLS and fixed AR are supported, including
selected rows. Volumetric references must match the analysis grid and source
identity. A preparation receipt labels the inference as conditional on
data-derived regressors.

The implementation reduces standardized feature blocks with Householder QR,
then obtains the temporal PCs from the reduced factor with SVD. This holds
numeric work to run-local matrix sizes. Whole-brain timing and RSS depend on
the run length, block size, and storage backend. The reader-based temporal
selector uses two passes and expects immutable input.

The tests compare selected voxel IDs, subspace projectors and singular values
against the pinned phynd source. Independent R QR and Cholesky fits check task
coefficients, marginal variance, rank and df through the first-level session.
Rebuild the fixture with
`Rscript --vanilla scripts/generate_compcor_reference.R /path/to/phynd crates/fmrimod/tests/fixtures/compcor.json`.
See the [runnable example](../crates/fmrimod/examples/compcor.rs) and
[tests](../crates/fmrimod/tests/compcor.rs).

## Selecting a component count across task runs

`select_compcor_rank` accepts a fixed anatomical component estimate, an
explicit analysis scoring mask, and the base full-grid OLS model. Mark the
shared task columns and the fixed drift columns. Each non-task design column
belongs to one run. Reference and scoring voxels are disjoint. The selector
scores held-out task prediction on a common target, then returns a model
ready for `SubjectSession::prepare_compcor`. Its receipt records the score
curve, the chosen rank, invalid candidates, and scoring support. Request a
fraction of peak gain such as 0.95. Rank zero is valid when no candidate
improves baseline prediction.

A gain fraction of 1 selects the first rank attaining the best stored score
when there is a meaningful improvement. Candidate ranks reuse drift-adjusted
held-out targets if the numeric budget has room for eight bytes per retained
scan per scoring voxel in addition to the working set. With less room the
selector recomputes each block and keeps the same scoring rule.

The independent R fixture selected one PC. Median held-out R² was 0.094,
0.302 and 0.148 for zero, one and two PCs. The Rust test checks the three
scores, the final coefficients and marginal variance, a nonestimable
training fold, and the zero-gain case. The portable cohort round trip
preserves the conditional variance flag and rank-selection provenance.
Automatic noise-pool discovery, voxelwise HRF tuning, and adaptive
whitening remain future work. This selector has its own fixed-mask contract.

## Synthetic resource measurement

On arm64 macOS with Rust 1.91.1, the portable release build estimated two
aCompCor components from a resident synthetic f64 matrix of 180 scans by
8,000 reference voxels. Measurements used one thread, three fresh processes
per block size, and the same input and output for each run. Estimation time
excludes input construction and verification. Peak RSS includes the entire
process and was read with `wait4`.

| Feature block | Median estimation time | Maximum process RSS |
| --- | ---: | ---: |
| 64 | 0.360 s | 28.73 MiB |
| 256 | 0.136 s | 28.89 MiB |
| 8,000 | 0.097 s | 37.73 MiB |

The full temporal subspace projector agreed with the analytic two-factor
span to within 3e-16 in all runs. Both reported singular values agreed across
block sizes to eight decimal places. These measurements cover resident
synthetic estimation. Disk and gzip-reader cost, long runs, and whole-brain
processing still need their own measurements. See the
[synthetic workload](../evidence/compcor/benchmark.rs) and
[process measurements](../evidence/compcor/resource.csv).

## What the existing implementations give us

- **phynd.** At `ca7e0f0dd29551b495f1050a1fdb2171dcf1ee35`,
  `R/compcor.R` returns the component time courses as well as cleaned BOLD.
  It supports an anatomical pool outside the analysis mask, a high-variance
  pool, and a `wNN` fallback that estimates a pool from temporal roughness.
  It detrends, optionally removes DCT drift, normalizes each usable voxel,
  and truncates numerical rank. Its optional `design` guard protects coefficients
  for the associated OLS objective. Its tests already supply good cases for
  outside-mask pools, pure drift, numerical rank, and task protection. The
  original paper screens the pool for stimulus association and uses a
  modified broken-stick retention rule. Define precisely which conventions
  are being matched in any parity claim.
  [Behzadi et al., 2007](https://cfmriweb.ucsd.edu/tliu/pdf/behzadi07_compcor.pdf)
- **fmrimod-rs.** `fmri-data` already has observation and feature identities,
  volume geometry, selective reads, and budgeted execution. The numeric
  `fmri-design::nuisance` API has run-local drift, intercepts and block-diagonal
  assembly. The facade's matrix `ModelSpec` works without the optional formula
  frontend. The session consumes original-grid designs and already carries row
  selection, AR gap policy, named estimands and a fit receipt. The existing
  `NoisePolicy` controls covariance and whitening. A component estimator
  supplies columns for the mean model, which can be used with OLS or GLS.
  [Nuisance design](NUISANCE.md) · [Session preparation](../crates/fmrimod/src/session.rs)
- **GLMdenoise.** The reference implementation identifies voxels with adequate
  MR signal and poor task prediction, estimates PCs within each run, and
  searches the number of PCs via leave-one-run-out task prediction. It uses
  run-wise polynomial detrending and unit-length normalization for PCA. The
  score predicts the deterministic task part from training-run coefficients;
  it projects out polynomial drift from both prediction and measured response.
  Candidate PC counts share the same scoring target and denominator. The
  MATLAB implementation chooses the smallest rank sufficiently close to the
  peak **gain over zero PCs**.
  [Kay et al., 2013](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2013.00247/full) ·
  [GLMdenoisedata source](https://kendrickkay.net/GLMdenoise/doc/GLMdenoise/GLMdenoisedata.html) ·
  [GLMestimatemodel source](https://kendrickkay.net/GLMdenoise/doc/GLMdenoise/GLMestimatemodel.html)

## 1. Explicit-mask aCompCor and first-level fitting

Start with a private numeric module behind a small public
`fmrimod::confounds` API. Dependency direction is facade to data, then facade
to regression for the final fit. Keep component extraction reusable with a
borrowed observation-by-feature matrix and a reader-backed input through
existing `ArrayReader` and `ReadSelection`. Let the extractor accept a
supplied run-local baseline matrix. Provide an adapter for the existing drift
design when the formula feature is enabled. Promote shared assembly code only
if both facade and design need it. A new crate or estimator trait can wait
until a second implementation establishes the interface it needs.

The public fixed-rank API is used as follows.

```rust
let confounds = estimate_compcor(&source, &rows, baseline.view(), pool, options)?;
let model = confounds.augment(&base_spec, memory_budget)?;
session.prepare_compcor(&model, working_budget)?;
```

- **Inputs.** Borrow BOLD with original ordered observation IDs and run
  boundaries. Bind each anatomical reference to the source grid and ordered
  voxel identities before any numeric read. Use `VolumeSpace` geometry and
  map support into its native voxel index space, since whole-space equality
  also compares support. WM and CSF may supply a pooled mask or independently
  named masks. Analysis support and reference support may differ, including
  complete disjointness. A masked analysis reader cannot recover excluded
  reference voxels. Open a separate support view of the same verified source
  or read both supports from a broader source.
- **Estimation.** Build the baseline, including an explicit run intercept,
  on each original grid. Restrict it and the reference voxel series to the
  same retained fit rows. For the phynd comparison use constant and linear
  trend with optional DCT drift,
  normalized residual series, and an explicit `Fixed(k)` policy. Form one
  rank-aware projection with an orthonormal baseline basis. Exclude and count
  nonfinite, constant and effectively all-trend reference series before they
  can be scaled into components. For phynd parity, match its residual
  scale floor of `1e-8` times the original centered scale and its relative
  singular-value threshold of `1e-6`. Return a typed failure for a wholly
  unusable pool and report any usable rank below the request. Check separately for
  rank loss against other nuisance columns, nonestimable task contrasts, or
  insufficient final residual degrees of freedom.
- **Result.** Return owned, run-local time courses with stable names,
  original-row mappings, supplied and usable voxel IDs or a checked mask
  digest, singular values, requested and effective rank, baseline and
  solver settings, and source provenance. Report task overlap and changes in
  contrast estimability and variance factor. Use a deterministic sign rule for
  export and compare subspaces for correctness. Flag a nearly tied spectral
  cluster that straddles the requested cutoff.
- **Attachment.** Append named run-local columns, zero off-run, to the base
  design. Resolve existing named task contrasts after attachment. For censored
  runs store scores on retained rows and carry that selection with the artifact.
  An original-grid adapter may zero-fill excluded rows as storage sentinels
  only after checking that the fit and any AR residual-estimation step consume
  only rows for which components exist. The first integration can require
  equal component, fit, and AR-estimation rows. Keep original gaps and
  covariance startup policy. Changing the task contrast alone should reuse
  the prepared model and component estimate. Changing source, pool, rows,
  drift, or method settings invalidates the corresponding result.
- **Inference.** For fixed covariance, select rows and whiten response,
  task and nuisance with the same operator. For feasible GLS, estimate AR
  from residuals of the augmented model and record both stages of estimation.
  Carry a separate data-derived-confound flag through the fit receipt and
  variance provenance. The current cohort path uses the AR-estimation flag
  as its approximation indicator. Before exporting CompCor variance for
  group weighting, make the conditioning visible in the durable output and
  enforce the relevant admission policy. Residual df is retained observations
  minus augmented numerical rank. Conditional variance and t/F statistics
  carry no claim about calibration after learning the columns or selecting rank.
  [Selected GLS](SELECTED_GLS.md) · [Cohort variance provenance](../crates/fmrimod/src/cohort.rs)

For fixed nuisance columns, joint regression equals residualizing **both**
the task design and the response against the nuisance in the fitting metric.
The joint fit also accounts for nuisance rank. A design-protection projection
would answer a different scientific question and would have to use the same
selected, whitened metric to preserve GLS coefficients. Near-perfect
task–nuisance overlap is an identification problem. Report the overlap and
loss of precision with the fit diagnostics.

**Small check run for this plan.** A deterministic 96-scan example used
phynd's direct-SVD aCompCor to recover a known nuisance direction from 12
reference voxels outside the 40-voxel analysis mask. The absolute normalized
overlap was 1 to 12 decimals. Base R with selected stationary AR(1) covariance
(`rho = 0.55`, nine excluded scans) gave task beta 2.000000 by both augmented
GLS and whitened partial regression. Response-only cleaned OLS yielded
1.280000. A nuisance column made Euclidean-orthogonal to the task on the
full grid gave beta 3.800000 when added to selected GLS, whose baseline
without that column gave 3.921479. This is an algebra and integration
witness using R 4.5.1 and the local R source. Rust and real-data parity remain
implementation gates.

**Implementation order and gates.** Deliver one explicit-mask, full-grid OLS
example first. Compare the selected nuisance IDs, singular values, subspace
and resulting fitted quantities with a fresh pinned phynd run and independent
R QR or NumPy. Then add unequal runs with censor gaps and a dense-covariance
GLS oracle for beta, rank, RSS, variance, and t/F. Exercise misaligned grids,
missing support, unequal row identity, nonfinite or all-trend series, tied
components, rank loss, and exhausted budgets. Measure wall time, peak RSS,
passes over the source, and numerical agreement on one public preprocessed
task dataset with a matching WM/CSF mask before claiming whole-brain support.

## 2. tCompCor and bounded reads

Add a high-variance selector over an explicitly supplied candidate mask.
Rank voxels by residual variance **before** unit scaling. Make count and
fraction conventions explicit and break exact score ties by stable feature
identity. Keep phynd's `max(5*k, ceil(fraction*n))` default pool size in a
matched fixture or documented preset. Excluding obvious task tissue through
the candidate mask is the first control. Compare a later task-association
screen separately, since it changes pool membership and conditions inference
on the design. Test activation in the high-variance tail and measure the
effect on task amplitude and variance. Keep automatic `wNN` and PHYCAA-style
component selection for a later comparison using the same output contract.
Use fMRIPrep-generated confounds directly when its mask, censoring, filtering
and retention conventions are required. Attach the matching cosine terms
once when using those CompCor columns.
[fMRIPrep confound workflow](https://github.com/nipreps/fmriprep/blob/master/fmriprep/workflows/bold/confounds.py)

Use direct SVD as the first bounded reference. For whole-brain selection,
scan feature blocks for variance, then reread the chosen columns for PCA.
Benchmark a budgeted time-by-time Gram accumulator with the existing matrix
dependencies. Qualification must compare it to direct SVD near the rank
threshold, since the Gram spectrum squares the singular values and loses
resolution at the low end. If that matters within the intended envelope,
reduce feature blocks with QR and take the SVD of the reduced factor,
or reject the Gram route when its accuracy cannot be established. Budget
reader scratch, block buffers, factor and eigensolver work as well as the
result. A time-by-time accumulator is quadratic in retained scans. Record
repeated gzip decoding and use the existing staged feature-major path when
benchmarks justify it. Add an explained-variance rank rule only after the
denominator is defined over the full usable spectrum.

## 3. GLMdenoise-style task prediction and component count

**First implement rank selection with a supplied reference pool.** Require at
least two independent runs with shared task codings and a fixed caller-supplied
task design. Use OLS for the first selector and its final fit. Reserve adaptive
whitening and HRF selection for later evidence. A fold is invalid when its
training runs cannot estimate a task direction needed for held-out prediction.
A single run or unrelated run-wise conditions can use fixed-rank CompCor.

For each candidate `k`, including zero, fit training runs jointly with the
first `k` PCs for each training run and run-specific baseline columns. Predict
the held-out task signal using the shared task coefficients. Score both held-out
prediction and response after the same fixed drift projection, with the same
denominator and scoring voxels across candidates. Never fit held-out target
coefficients for the candidate PCs to make its prediction look better. Freeze
a scoring mask and a near-peak improvement rule before inspecting the scores.
For example, choose the smallest count reaching 95% of the best positive
gain in median held-out R² over zero PCs, with zero selected when no
candidate improves the baseline. Use the exact upstream rule in the parity
fixture.
Return the curve, fold support, valid voxel counts, chosen `k`, and reason
for selecting zero or any invalid candidate. Refit the ordinary augmented
model on all admitted runs after selection. Reuse per-run factorizations and
feature blocks where profiling shows they matter. Start with repeated calls
to the existing regression kernel as the check on any reuse optimization.
Accumulate prediction error and denominators across folds by feature block.
Budget the per-voxel scores needed for exact medians or use bounded staging.

**Then add automatic pool discovery.** Compare the upstream fixed-HRF
workflow by matching its intensity threshold, baseline CV score, exclusion
mask, PC rank rule and scoring-voxel rules on pinned inputs. The released
MATLAB example provides a multi-run reference workload. For an independent
generalization claim, hold out runs outside the entire procedure. Inside
each outer training set, recompute pool membership, choice of scoring voxels
if adaptive, and rank selection. To use inner scores as estimates of
generalization, fit any adaptive pool using only the inner training data.
If reference BOLD from a held-out run is
used to estimate time-local components, define which reference channels are
available at use time and keep them disjoint from scored targets. State
whether reference BOLD is available during prediction. The original
all-runs pool protocol and this outer evaluation answer different questions.
Report separately the reference parity, unbiased held-out performance, and
post-selection inference. [GLMdenoise example dataset](https://www.kendrickkay.net/GLMdenoise/html/example1.html)

Use an independent run-wise reference for every fold score, the baseline
and chosen rank, the noise pool and the final task contrasts. Compare against
zero PCs and fixed-rank aCompCor on the same held-out units. Simulate
task-aligned nuisance, weak true task signal in the pool, unequal or missing
conditions, short runs, censor gaps, and temporally correlated errors.
Use known effects and nulls to measure bias, false positives and interval
coverage with Monte Carlo uncertainty and all fit failures counted. Compare
against the same outcomes with fixed covariance before considering a combined
adaptive-rank and estimated-AR path.

## First implementation slice

Implement phase 1 through the full-grid OLS example with a reference mask
outside the analysis support. The deliverable is an inspectable component
artifact and an end-to-end augmented contrast fit, with source-bound phynd
and independent linear-algebra checks. Start with `cargo test --locked -p
fmrimod`, then qualify the relevant `nifti` and `formula` feature paths if
they are included in that slice. Run `python3 scripts/check_repository.py`
for public guide or package changes. Gate each exposed branch using the
existing [release parity contract](RELEASE_PARITY_CONTRACT.md). The feature
proposal sits alongside the current release scope, whose supported workflow
already accepts explicit nuisance covariates.
