# Pointwise inference without matched controls

The [plan](PLAN.md) separates development from the [frozen comparison](CONFIRMATION.md).
The [results](RESULTS.md) give all decisions. The two opt-in procedures below
target different experiments. Both require a contrast defined before looking
at outcomes. Either procedure can be applied one block of voxels at a time.

## Why the usual interval missed

For a fixed covariance shape, write the contrast estimate as `g'y`. Its
sampling variance is `g' V g` for the actual covariance V. Correctly computing
the fitted model's variance can still give a poor answer when the fitted
shape differs from V. [Paired simulations](results/diagnosis.json) separate
this effect from reusing the target to choose the weights. The diagnostic
grid includes the generating shape. Each case has 10,000 independent targets
and another independent set for choosing weights.

At AR(.95), selecting ARMA by restricted likelihood on the same data
gave 89.87% coverage. Choosing the shape on an independent draw gave
89.96%. With those independent weights, using the true covariance and
scale to compute the standard error gave 94.93%. The fixed AR(.51)
proxy for a heterogeneous pool gave just 33.43% with its own variance.
The true-variance comparison isolates a mechanism. It is unavailable in
ordinary data. With weights chosen on the target, even that calculation
does not generally give a Gaussian pivot.

### Alternatives considered during development

* **Neighbors.** [Thirty-three panels](results/spatial.json) used 1,200
  independent 13-voxel neighborhoods each. Neighbors had different task
  coefficients and scales. The spatial cases used a common innovation
  component of variance 0.45. The pooled fit shared a correlation shape
  while estimating each scale separately. For an AR(.95) center, coverage
  fell from 94.67% with matching neighbors to 36.08% with twelve AR(.40)
  neighbors. Robust borrowing and empirical Bayes mixtures helped in some
  cases. The empirical Bayes version covered only 89.5% for an
  ARMA(.70, −.20) center in the latter neighborhood. This was a test of
  local sharing motivated by [work on regional variation in fMRI
  autocorrelation](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2022.1051424/full).
* **AR order.** [Lag moments](lag_screen.py) use the same residual
  projection M for the observations and the within-run lag matrices D.
  The moment system has entries tr(D_l M D_k M). We fitted Yule–Walker
  models of orders 1, 2, 4 and 6, individually and with partial or full
  pooling. In the spatial AR(.95) panel, selection by AIC covered 83.48%
  among delivered individual fits. Pooled order 4 covered 85.46%.
  Individual order 6 delivered just 851 of 1,000 fits. [All panels](results/lag.json).
* **Continuous search and small samples.** [Continuous REML](small_sample.py)
  preserved gaps, initialized each run at stationarity and allowed AR from
  0 to .99 and MA from −.95 to .95. At AR(.95), conditional coverage was
  90.0%. Combining moment degrees of freedom and a Kenward–Roger-type
  variance adjustment gave 95.25% among 948 delivered fits. Boundary
  estimates lost the other 52. Mean adjusted SE was 1.186 times empirical
  SD. The screen used expected information and numerical derivatives.
  See the [derivation for mixed models](https://openpharma.github.io/mmrm/main/articles/kenward.html)
  for background. This experiment makes no claim of package equivalence.
  Bartlett sandwich estimators with a working AR(.51), leverage correction
  or moment matching and bandwidths 4 through 60 reached at most 90.4%
  in that panel. [Small-sample results](results/small_sample.json).
* **Resampling and composite nulls.** On [10,000 new development
  targets](results/pivots.json) at AR(.95), the conditional, studentized
  bootstrap, iterated bootstrap and jointly calibrated intervals covered
  89.67%, 94.12%, 94.55% and 94.61%. The last three repeated covariance
  selection. A union of intervals over shapes surviving a likelihood
  rank test spent .005 on shape exclusion and .045 on the interval.
  Its hull covered 99.09% with mean width 2.147 versus 1.711 for joint
  calibration. This conservative comparison is separate from the later
  [likelihood-weighted experiment](SUPPLEMENT.md).
* **Broader spectra.** An exploratory version used a clipped 15-step
  iteration and 1,024 random directions per shape in each of two
  independent banks. For the slow sinusoid with mixed time scales, the
  estimated rejection probability at 5% was 14.97%. Adding more generating
  laws to the [calibration equations](results/broader.json) reduced it
  to 9.28%. Adding shapes to [selection as well](results/library.json)
  gave 7.18%. These are conditional probability averages on fresh
  directions. The instability of the early iteration led to the bounded
  solver below before confirmation.
* **Run replication.** [Separate-run fits](confirm.py) use a fixed
  AR(.51) working filter and a t interval on the run estimates. This
  needs independent Gaussian estimates with common mean and variance
  for the usual exact result. Even where coverage was close to 95%,
  two runs left only one degree of freedom. At AR(.95) the mean width
  was 8.823 against 1.711 for the calibrated fit. See the `runwise`
  entries in the [confirmation data](results/confirmation.json).

## Calibrating a selected GLS contrast

[DirectionalDesign](../../crates/fmri-reg/src/output/ordinary.rs) takes
the retained design X, the original observation selection, one estimable
contrast c and a fixed grid. The study used 106 distinct stationary
ARMA(1,1) correlations from `arma_grid()`. Runs are independent and use
the same shape and scale. The correlation across a censored gap depends
on elapsed scans. The reference mean is in the column space of X.
All design choices, including censoring, are treated as fixed.

Let θ be the contrast and d the number of retained observations minus
design rank. Under generating shape i and Gaussian errors with unknown
positive scale, let b_i and s_i be the GLS estimate and residual-df
standard error computed using i. Whiten by i and project out the whitened
design. The unit residual direction U is independent of the Gaussian
fitted coordinate and of the residual length. Consequently
`T = (b_i − θ) / s_i` has a Student law with d degrees of freedom
independent of U.

Let K denote the shape selected by exhaustive restricted likelihood.
Adding a fitted mean shifts all contrast estimates equally. Positive
rescaling multiplies every SE and estimate difference by the same
factor and leaves K unchanged. Thus the following quantities depend
only on U under i.

    K,   R = s_K / s_i,   Δ = (b_K − b_i) / s_i

The interval b_K ± q_K s_K misses when |T + Δ| > q_K R. Its conditional
miss probability is available from the Student CDF F_d.

    p_i(U, q) = F_d(Δ − q_K R) + F_d(−Δ − q_K R)

For each shape in turn, color an independent bank of standard Gaussian
innovations, fit with that shape fixed, then repeat the whole search.
Reuse the same innovation matrix across generating shapes. This gives
a Monte Carlo mean P_i(q) of p_i over 2,048 directions per shape.
Integrating the pivot removes the need to estimate a rare tail by
counting extreme observations in the preparation sample.

For each two-sided level α in .05, .01 and .001, set q_j equal to the
ordinary Student cutoff times (1 + z_j). Starting from zero, approximately
minimize the following loss with −.35 ≤ z_j ≤ 1.

    Σ_i [(P_i(q) − α) / (5 α)]² + .005 Σ_j z_j²

The penalty limits changes to poorly identified cutoffs. The damped
Gauss–Newton iteration solves a bounded quadratic approximation by
coordinate updates and accepts improving steps. It stops at projected
gradient at most 1e−8 for half the loss or 128 iterations. Any crossing
of cutoffs is repaired by raising the more stringent cutoff. The reported
gradient precedes repair and the simulated rejection follows repair.
This fits average errors across the grid. There is no worst-case size
guarantee, even on the grid.

### Why adjusted SE and interval width differ

Write τ_i for the true SD of b_i. Symmetry gives mean shift zero.
The independent residual length has second moment d in standardized
units, so E(s_i²) = τ_i². Since b_i is independent of the residual,
the SD of b_K is τ_i sqrt(1 + E_i Δ²). Put
`c4 = sqrt(2/d) Γ((d+1)/2) / Γ(d/2)`. The expected adjusted SE divided
by that SD is

    c4 E_i[R w_K] / sqrt(1 + E_i Δ²).

Match this ratio to one over all i by linear least squares with penalty
.005 Σ_j (w_j − 1)², then clip factors to [.5, 2]. A singleton grid
preserves the known-shape SE. The output `adjusted_se` estimates repeated
sampling variability on average. Each `half_widths` entry already equals
the corresponding q_K times `model_se`. Use `interval_95()` directly.
Multiplying again by w_K or substituting a t p-value would change the test.

### Computation and failure behavior

Prepare once for a fixed design, selection, grid and contrast. The
simulation bank must be independent of the outcomes. The factor cache
limit excludes inputs, one 256-column simulation block with fitting
scratch per worker, and calibration storage of order shapes × draws
plus shapes squared. A failed simulation fails preparation. Invalid
or degenerate targets remain errors in their original result slots.
The code never substitutes a white noise fit on error.

Across the [91 synthetic preparations](results/confirmation.json), eight
reached the iteration cap for at least one level. The largest projected
gradients were 1.13e−6, 9.87e−9 and 3.11e−8 in level order. Nineteen
preparations required 22 nesting repairs in total. We kept these fits in
the evaluation. The optimizer returning a table does not certify that
the optimum was reached. Inspect `diagnostics()` and `calibrations()`,
repeat preparation with independent draws and report instability. Only
fresh outcomes can test calibration.

## Inverting the actual assignment mechanism

[RandomizedContrast](../../crates/fmri-reg/src/output/randomization.rs)
addresses a different question. Suppose that every admissible schedule z
would have produced `Y(z) = μ + θ x(z)` for the same arbitrary baseline
time series μ. The predictor x includes the prespecified hemodynamic
response and reflects the original randomization, including any pairing,
counterbalancing and order restrictions. Nuisance regressors, retained
times and preprocessing must be invariant to assignment under this sharp
additive model. It is enough for the baseline to be independent of
assignment conditional on those fixed inputs. Its temporal covariance
can be arbitrary.

Supply N columns with the observed x_0 first. The remaining columns are
independent draws from the actual law, retaining repeats, or the rest of
a complete uniform enumeration. Let M remove fixed nuisances, define
u_j = M x_j / ||M x_j|| and a = ||M x_0||. For a proposed coefficient b,
compute the two-sided rank

    p(b) = (1 + Σ_{j>0} 1{|u_j′(y − b x_0)| ≥ |u_0′(y − b x_0)|}) / N.

At the true coefficient the adjusted series is the common baseline.
The realized schedule and the simulated schedules are exchangeable,
or the realized one is uniform on the enumerated set. Counting ties
as exceedances gives Pr[p(θ) ≤ .05] ≤ .05. This probability averages over
the randomization and Monte Carlo draws. The same argument generally
fails if labels are invented for a fixed task or scan rows are shuffled.
For background see [randomization versus permutation](https://arxiv.org/abs/1912.02633)
and [rank tests with random reference samples](https://arxiv.org/abs/1411.7565).

The full inversion requires no search over b. Put h = u_0′y / a,
e_j = u_j′(y − h x_0), b_j = u_j′x_0 and t = h − b. Competitor j counts
when |e_j + b_j t| ≥ a |t|, between the two sorted roots

    −e_j / (a + b_j),   e_j / (a − b_j).

Convert each closed interval back to the b scale. Every one contains h,
so the set where at least floor(N/20) competitors count is a single
interval. Take that order statistic from the low end of the lower bounds
and the high end of the upper bounds. Identical or opposite directions
always count. The implementation computes 1 ± u_j′u_0 by the squared
distance formula, treats nearly coincident directions as ties, and
rounds outward to protect numerical ties. When the whole line is
accepted, `interval_95` is `None`. A predictor that vanishes after
nuisance projection fails preparation. Dropping such assignments or
drawing replacements would alter the law.

The public pseudo-task used 2,000 schedules including the observed one.
Each event pair had independent fair A/B order. This does not establish
the assignment law or a sharp response model for a real task.

## Independent checks

* The [R calculation](independent.R) uses a single base R 4.5.1 library,
  `stats::ARMAacf` on the original lags, dense Cholesky, QR and L-BFGS-B.
  Both Rust backends matched the selected parameters in two six-shape
  problems, including a completely censored run. The largest differences
  were 5.50e−15 for effects and model SE, 3.23e−7 for radii and 1.13e−6
  for cutoffs. This is an independent implementation of the equations.
  The method has no established package reference.
* [Dense Python checks](verify.py) matched selections on 318 targets
  covering the full grid. Maximum raw error was 3.98e−14 and the largest
  discrepancy in integrated rejection was 3.03e−14. They also checked
  finite differences of the objective, and detected deliberate errors
  in run boundaries, gaps and the residual divisor. For four fixed
  residual directions, 100,000 fresh fitted coordinates and residual
  radii per direction checked the conditional probability directly.
  [Tolerances and errors](results/verify.json) record absolute and relative
  tolerances in that order. Raw estimates use 2e−9 and 1e−8, optimized
  quantities use 2e−5 each, and integrated probabilities use 2e−8 each.
* [Direct enumeration](results/assignment.json) agreed on 26,240 decisions
  across 128 possible assignments and five arbitrary baselines. Each
  baseline covered 122/128 of the assignments. The [R rank calculation](randomized.R)
  and both compiled paths agreed on 520 decisions per backend. On all
  6,144 public centers the compiled p-values matched direct ranks exactly
  and endpoints matched the independent Python solution to absolute and
  relative tolerance 2e−8. [Compiled comparisons](results/randomization.json).
* Rust [directional tests](../../crates/fmri-reg/tests/ordinary.rs) and
  [assignment tests](../../crates/fmri-reg/tests/randomization.rs) cover
  analytic special cases, rank and estimability, failure slots, numerical
  ties and invariance. The cross-language checks concern numerical
  agreement. Statistical performance is assessed separately on the
  [frozen matrix](CONFIRMATION.md).

## Reproduction

Use the repository root in a full checkout of the report revision. The
[ledger](results/ledger.json) binds source hashes, provider information,
tolerances, commands and result files to the two compiled paths. The
recorded run used Rust 1.91.1 on Apple silicon, R 4.5.1 with the macOS
framework layout, Python 3.12.11, NumPy 2.5.5, SciPy 1.18.1 and NiBabel
5.5.0. The cross-backend checks require macOS Accelerate. For an offline
audit of the archived results, use the pinned Python environment and
Git history. These two commands check the stored evidence without
downloading data or refitting.

```sh
Q=evidence/ordinary-inference
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
python "$Q/audit.py"
python "$Q/report.py" --check
```

The audit recomputes Wilson limits and decisions, design hashes, paired
subject summaries and provenance checks. Run the following in the same
shell to generate fresh files outside the archive. Use a fresh directory
to avoid reusing completed cells. The reference scripts check assumptions
and tolerances during execution. Compare the new counts, estimates and
hashes with the archived files. Times, binary hashes and floating-point
results can depend on the build and platform.

```sh
D=$(mktemp -d)
cargo build --locked --release -p fmri-reg --all-features --example ordinary --example randomized_labels
python "$Q/verify.py" "$D/verify.json"
python "$Q/designs.py" "$D/matrix.json"
python "$Q/confirm.py" "$D/confirm"
python "$Q/assignment.py" "$D/assignment.json"
python "$Q/finite.py" "$D/finite.json"
```

For external evaluation, [stage.py](stage.py) retrieves large public
images using the [source manifest](results/sources.json), verifies hashes
and keeps only sampled arrays with their metadata. It requires at least
1.7 GB free before downloading each image. Keep sampled data out of Git.

```sh
python "$Q/stage.py" "$D/public"
python "$Q/external.py" "$D/public" "$D/ext"
python "$Q/check_randomization.py" "$D/public" "$D/randomization.json"
```

For cost measurement set `AFNI_BIN` to the directory with the pinned
`3dDeconvolve` executable. [cost.py](cost.py) checks this binary and
the original workload hashes. It uses macOS `/usr/bin/time -l`.

```sh
python "$Q/cost.py" stage "$D/cost" "$AFNI_BIN"
python "$Q/cost.py" measure "$D/cost" "$PWD/target/release/examples/ordinary" "$D/performance.json"
```

The following development screens are separate from confirmation.

```sh
python "$Q/diagnose.py" "$D/diagnosis.json"
python "$Q/spatial_screen.py" "$D/spatial.json"
python "$Q/lag_screen.py" "$D/lag.json" 1000
python "$Q/small_sample.py" "$D/small_sample.json" 1000
python "$Q/pivots.py" "$D/pivots.json" 1500 10000
python "$Q/broader.py" "$D/broader.json" 1024
python "$Q/library.py" "$D/library.json" 1024
```
