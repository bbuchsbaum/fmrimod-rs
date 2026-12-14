# SL1 evaluation lock

This record supplements [S0](../PROTOCOL.md) before accessing evaluation
outcomes. The [generator](run.py), [source hashes](SHA256SUMS) and
[pins](pins.json) fix every stream, participant archive, candidate and
executable. Replays on other platforms must revalidate the executable
against the numerical oracles and retain their own binary digest. Do not
silently overwrite the original lock. Python 3.12.11, NumPy 2.5.5 default_rng
(PCG64). Hash the concatenated eight-byte seeds in replicate order.
The development smoke run used only dev streams and previously inspected
sub-01 from each public study.

## Decisions

* Primary independent comparisons comprise six designs × four native tests
  (Bonferroni denominator 24 including any ineligible peers). Use the S0
  Wilson, paired and delivery gates with no adjustment after unblinding.
  Prespecified methods are PM-mKH at mean30, small8, adj100 and diff30,
  REML-mKH at est30 and ar30. No fallback. Include both, OLS, known-input
  common effect and DL normal as diagnostics only. Only complete subject
  sets are eligible. Failure at either level counts against delivery.
  Success requires all applicable gates. Flag results crossing a limit as
  inconclusive when the point passes but its confidence bound does not.
  Judge calibrated peers on two-sided tests alone. There is no imagewise
  correction or familywise claim.
* Native settings and outputs are [S1](../native/README.md) as implemented
  in native.py, including the installed FLAME 1+2 defaults for MCMC and
  thresholds and fixed seed 16483. All voxels independent, no spatial
  smoothing. Use full rectangular support. One image per arm, 20 × 20 × 25
  for a complete primary cell. AFNI single worker in S7. Demand correct
  design, sign, df where supplied, geometry and readable output. Count
  missing fits as failures. Samples are paired by original array index.
* ar30 and ar95 use the real selected-row AR1 estimator, global moments
  within a single subject time series, five correction lags, preserved
  gaps and tolerance 1e-12. Precompute the fixed OLS geometry and correction
  once. Estimate each subject separately. Fit stationary GLS and pass its
  conditional task contrast variance to the group fit. No clipping.
  The specified-AR control also estimates residual scale. Draw the 160
  scans at stationarity before censoring. Independently check every
  specified-AR fit against dense GLS at 2e-9 absolute plus 1e-9 relative.
* Repeated cells require successful constrained REML plus the balanced
  participant t with 29 df. Primary slope tests target the coefficient of
  visit coordinates −1,0,1. Visit covariance, fixed signal and intercept
  variance follow S0. Draw from the marginal Cholesky. Compare every
  delivered participant test to independent NumPy/SciPy calculations and
  the first ten full fits per arm to dense likelihood calculations.
  Retain the normal plug-in as a control. No native power contrast here.
* All primary cells have exactly 10,000 draws per arm. All 13 secondary
  cells have 1,000 per arm, no nomination, no native requirement. See
  [development](../development/study.py) for boundary, df4 and leverage,
  [robust](../robust/robust.py) for unequal, tails, extreme, precision,
  linked, missing and influential. Use the common mean or indicated
  difference, no robust fallback. ar95 changes only rho. visit_boundary
  sets G and eta to zero in slope30. unequal_visits removes the final
  visit from participants 0,3,…,27, retains the generalized REML fit
  and reports only plug-in intervals. Keep full denominators throughout.

## Image costs and public data

The S8 candidate is PM-mKH for known sampling variances (including both
adjusted and unadjusted workloads), REML-mKH for real estimated-variance
means. Use identical float32 arrays across peers. Synthetic draws at n=30
and 100 use the S0 null data generator with seed 719413+n−30, as in
second_level_bench.rs. Preserve all 100,000 or 200,000 features in
50 × 40 × 50 or 50 × 80 × 50 support. Adjusted adds the two centered
columns without changing observations. Native outputs compared on effect,
statistic and two-sided p maps. Keep richer uncertainty outputs separate
from the matched comparison. Preserve native overheads. No default switch.

Measure both one and eight worker limits as supported. Record single-worker
peers separately when they cannot parallelize internally. One initial
process and five interleaved warm calls, rotating deterministic order,
record all times. Each synthetic image has independent voxel fits with
no spatial dependence. Keep native MCMC settings fixed, even if expensive.
Use the same budget and limits as S0, preserve failures and report
unavailable rows. Process-tree RSS is sampled and a lower bound on peak.

Use the hashed archived first-run arrays of the public BART (sub-02 to
sub-16) and motor (sub-02 to sub-10) studies. Reserve sub-01 from each
for development. Intersect all first-run masks within each cohort in
native voxel index order. Fit the first nonconstant design column (index 1)
adjusted for all remaining columns by OLS. Use signed t derived from
estimates and variances. Use full common support in a compact layout
and record its hash. Native indices lack anatomical registration. These
are descriptive workload and agreement comparisons only. For controlled
checks, multiply subject contrast images by independent random signs using
SL1/evaluation/{bart,motor}/{null,signal}/0 and inject +0.4 times the
across-participant RMS effect for signal. Do not count correlated voxels
as independent. No neuroanatomical or population inference.
