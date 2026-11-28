# Voxelwise ARMA REML and AFNI benchmark plan

Implement first-level voxelwise ARMA(1,1) REML with explicit censoring,
rank-aware inference, and bounded memory. Use `3dDeconvolve` as the OLS
peer and `3dREMLfit` as the voxelwise REML peer. The performance target is
a 10× fitting speedup on a prespecified whole-brain REML workload with
matched statistical work. Report OLS, fixed-covariance GLS, preparation,
and end-to-end speed separately.

Mote `bd-01M8HVRD6ECESREDNZGYJQF4WE` tracks implementation and is linked to
R6. Use the existing [release parity contract](RELEASE_PARITY_CONTRACT.md)
for evidence and admission. This is a first-level project. The existing
shared AR and zero-history ARMA APIs retain their statistical contracts.

## Reference comparisons

| Comparison | Common inputs and model | What it establishes |
| --- | --- | --- |
| Dense f64 oracle | Explicit stationary ARMA correlation, original retained times, independent runs, full-rank basis, exhaustive small grid | Whitening, determinants, every candidate score, global grid minimum, coefficients, variance, and t/F geometry |
| AFNI compatibility | Same design, mask, retained rows, run boundaries, contrasts, band truncation, valid candidates, and adaptive search | Agreement with the pinned executable and timing for equivalent work |
| Exact stationary ARMA | Untruncated covariance, first at the same parameter pairs, then on a finer declared grid | Effect of removing the cutoff, quality of the search, and inference under known simulated truth |

Pin AFNI source at [`58ecc512`](https://github.com/afni/afni/tree/58ecc512ae2d0fc11d70c9c4ed01b4bc38ff06cc)
for the first comparison. Record the executable build, flags, and hash.
Use a test/benchmark covariance backend that reproduces AFNI's bandwidth
rule at its default `-CORcut 0.0001`, including the cutoff on candidate
admission. Start with dense reconstruction on small fixtures. Use a
banded factor for the matched performance run. The exact scalar filter
models the infinite covariance tail. Use a cutoff sweep at fixed parameters
to measure the difference. Set parity tolerances from the output precision,
conditioning, and observed truncation effects. [AFNI covariance and search source](https://github.com/afni/afni/blob/58ecc512ae2d0fc11d70c9c4ed01b4bc38ff06cc/src/remla.c#L657).

## Statistical contract

- Use one stationary ARMA parameter pair per voxel, shared across independent
  runs. Retain original within-run distances after censoring. Start at the
  stationary marginal at each run's first retained observation, even if its
  initial scans were censored. An empty run contributes no rows. Detect
  columns made zero or dependent by censoring.
- Set numerical rank once on the retained design `X`. Use its retained SVD
  basis `X0 = U_r`, with `beta = V_r S_r^-1 alpha` for reported minimum-norm
  coefficients and `C0 = C V_r S_r^-1` for estimable contrasts. Check
  estimability in the original coefficient space. Use `df = n_retained - r`
  and reject an invalid design or nonpositive residual df before fitting.
- Minimize `df * log(RSS_theta) + logdet(R_theta) +
  logdet(X0' R_theta^-1 X0)`. A basis change adds a constant independent of
  `theta`. Compare scores in a common basis or as differences from a fixed
  reference candidate. Use unit-diagonal `R_theta`, so `RSS_theta / df`
  estimates marginal noise variance. Whiten design and response identically.
- Canonicalize exact white noise to `(0, 0)`. Preserve AFNI's candidate
  eligibility, traversal, and strict tie rule in compatibility runs. Compare
  score gaps, implied covariance, and final outputs on flat profiles. A near
  tie can lead adaptive searches down different branches, so inspect the
  first diverging decision and score both winners on the same objective.
- Distinguish masked voxels, invalid retained data, exact fits with unidentified
  covariance and undefined t/F, and valid small residuals. Apply AFNI's
  all-zero masking only in its comparison. Never silently substitute IID
  after a fit failure. Preserve feature order and report failure counts.
- Compute Full F for the full model versus the baseline model, including
  declared nuisance regressors in the baseline. Its numerator df is
  `rank(X) - rank(X_baseline)`. A shortcut using the tail of `Q'y` requires
  the first QR columns to span the baseline. Compare rank-deficient cases
  against the dense oracle and document differences from AFNI's singular
  design conventions. [AFNI Full F definition](https://afni.nimh.nih.gov/pub/dist/doc/program_help/3dDeconvolve.html).

For scalar whitening, let `D = (a+b)^2 + (1-a)(1+a)`, `q = (1-a)(1+a)/D`,
and `delta0 = (a+b)^2/D`. Here `q` is the innovation variance of an ARMA
process with marginal variance one. Start each run with `delta = delta0`,
`F = 1`, `c = d = 0`, and `s = 1`. For a retained-row gap `g >= 1`, prepare
the next row as follows.

```text
u = a^(g-1)                       # 0^0 = 1 for the pure MA case
delta_new = delta0 * (1-u^2) + u^2 * b^2 * q * delta_prev / F_prev
F = q + delta_new
c = a * u
d = u * b * q / F_prev
s = 1 / sqrt(F)
```

The exact covariance log determinant is `sum(log(F))`. Construct the
independent dense oracle from lag-one correlation
`lambda = (a+b)(1+a*b)/D` and correlations `lambda * a^(lag-1)` at
positive lags. Cross-run entries are zero.

## Implementation order

1. **Build the oracle and pin the benchmark inputs.** Add an independent
   dense driver under `evidence/afni-reml/` using explicit covariance,
   Cholesky, explicit residuals, and constrained-model refits for F tests.
   Generate deterministic synthetic inputs and a provenance manifest. Stage
   one small AFNI OLS case and fixed ARMA GLS via `-ABfile '=a,b'`. Use AFNI's
   exported design and row metadata as common inputs. Compare marginal
   variance to the square of AFNI's residual SD. The gate is per-voxel
   agreement and a recorded source, executable, input, and tolerance
   manifest. [AFNI output and fixed-parameter options](https://afni.nimh.nih.gov/pub/dist/doc/program_help/3dREMLfit.html).
2. **Implement exact stationary whitening in `fmri-noise`.** Reuse
   [`ObservationSelection`](../crates/fmri-noise/src/selected.rs) and prepare
   per-row scalar coefficients `c`, `d`, and `s` from the nonnegative
   innovation variance recurrence. For a retained row, compute
   `v = y - c * y_prev - d * v_prev` and `y_white = s * v`. Expose the
   covariance log determinant and reuse the existing `WhiteningPlan`
   interface for fixed fits. Use `(a+b)^2 + (1-a)(1+a)` for the variance
   denominator and a stable evaluation of the gap power difference. Start
   with `|a| < 1`, `|b| < 1`. Dense tests cover pure AR/MA, exact white
   noise, negative correlations, leading and clustered censoring, run
   resets, and near-boundary parameters. The whitening hot loop uses two
   multiply-adds and a multiply per sample before norm accumulation.
3. **Implement a simple voxelwise f64 grid fit in `fmri-reg`.** Factor the
   retained design once. Project out the OLS fit per block and whiten that
   residual against each candidate. Fit and subtract its projection on the
   whitened design for the reference path. Recover coefficients by adding
   the GLS residual correction to the stored OLS coefficients. Update both
   if the residual is reorthogonalized. Keep a small exhaustive grid mode
   for verification and implement a deterministic multilevel search. The
   gate is candidate scores and winning fits against the dense oracle,
   including near ties, rank deficiency, large means and near-exact fits.
4. **Prepare contrasts and connect bounded execution.** For a candidate
   QR with triangular factor `T`, use triangular solves and an orthonormal
   basis `U_C` for `T^-T C0'`. The partial F numerator sum of squares is
   `||U_C' Q' y_white||^2`, with numerator df `rank(C0)`. For a single row,
   use the norm of the triangular solve times the residual SD for its SE.
   Test redundant rows and reject non-estimable requests. Return requested
   effects, uncertainty, t/F and per-voxel covariance diagnostics without
   storing a dense covariance for every voxel. Reuse the ordered
   [dataset block executor](../crates/fmri-reg/src/dataset.rs) where it fits
   the working-memory contract. Expose voxelwise REML explicitly through
   the `fmrimod` first-level entry point. Verify observation and feature
   identities, worker/block invariance, memory rejection, and map export.
5. **Optimize the search and final pass.** Group candidate requests by
   refinement level within bounded slabs and use time-major blocks for
   vectorized whitening and GEMM. Track visits per voxel and candidate.
   Cache factors within a byte budget and allow recomputation across levels,
   slabs, and the final pass. Batch winners and use actual bucket widths.
   Include gather and residual buffers in the budget. At the stress size,
   retaining the entire f64 residual matrix alone would cost 960 MB.
   Profile whitening, preparation, gathers, projection, and contrasts
   before adding a backend. Use projected energy subtraction only with an
   error guard and direct-residual fallback. Keep search and final fitting
   in f64 for this tranche. Evaluate mixed precision as a measured extension
   only if candidate screening protects the search path as well as the final
   winner. At `a=b=0.9`, a 300-row check found covariance condition number
   about 128,000, so a blanket f32 accuracy assumption is unsafe.

## Benchmark and admission

Run native AFNI and Rust on the same machine and architecture. A pinned
container is suitable when both binaries run under the same container
conditions. Verify the image architecture and binary revision. Match the
input bytes, mask, completed output bricks, and output precision. Use
uncompressed NIfTI for the primary end-to-end comparison and measure
compression separately. Match CPU budgets at one and several workers using
`-jobs`, `OMP_NUM_THREADS`, and the Rust executor. Control BLAS threading.
Use eight physical cores for the primary target where available and declare
the worker count before timing. Verify the one-worker result separately.

| Workload | Scans × regressors × voxels | Purpose |
| --- | --- | --- |
| Smoke | 300 × 8 × 1,000 | Fail-fast OLS, fixed GLS, REML, both grid levels |
| Primary | 300 × 32 × 50,000 | Whole-brain fit, unequal runs, clustered censoring, spatially clustered noise, default grid, 2 GLTs |
| Stress | 1,200 × 32 × 100,000 | Factor and slab memory, fine grid, dispersed voxel parameters, 30 GLTs including multi-row tests |

Before timing, freeze seeds and workload hashes. Run the same primary case
with default and finer grids (`-Grid 3` and `-Grid 5`), both contrast counts,
and clustered and dispersed noise as separate changes. A public multirun
replay checks the full workflow alongside synthetic controls. Include
near-boundary and ill-conditioned cases in numerical tests. Parameters
beyond AFNI's range belong to the exact-model tests.

Report paired repetitions, median and spread, peak process RSS, working
buffer and cache limits, fit failures, candidate counts, and solver settings.
Report preparation, search, final fit, and I/O. Define fitting time as noise
search plus final computation of the requested statistics. Include setup and
output writes in end-to-end elapsed time. Keep raw logs, hashes, commands,
and exact revisions under `evidence/afni-reml/`. A speed claim requires the
matched numerical gate first. Report the observed ratio even if it misses 10×.

Qualify inference separately on seeded Gaussian simulations with known
stationary covariance, homogeneous estimated noise (same-feature and
independent noise estimation), and heterogeneous voxelwise noise. Compare
AFNI, exact REML, and the existing shared AR workflow on coverage, null
rejection, effect error, and delivery rate. Report parameter and covariance
error, objective gaps, and Monte Carlo uncertainty. Freeze simulation
panels and admission thresholds before inspecting candidate results.
Retain all attempts in the delivery and joint coverage denominators.
The existing persistent AR coverage result used stationary initialization
and homogeneous noise.
Treat finite-lag correction as a hypothesis and measure it by varying the
lag budget and comparing the estimated covariance with truth. AFNI parity
or lower REML score alone cannot establish calibrated inference.
[Existing inference evidence](../evidence/inference-boundary/RESULTS.md).
