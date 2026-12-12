# First-level GLM contrasts and AR inference

[Completed study and numerical checks, December 12, 2026](../evidence/afni-reml/qualification/README.md)

Fix the two reproducible contrast failures first. The existing solver already fits ordinary designs accurately and quickly. A second, independent repair brings the full-grid AR estimator into agreement with the rank selected by OLS. The scientific decision is which noise models, designs and censoring patterns support a nominal 95% interval.

| Deliverable | Mote issue | Start condition |
| --- | --- | --- |
| Direct t and F contrast repair | `bd-01M8PC6ZPBFRE4TGN14R76E9M8` | Ready |
| Full-grid AR rank repair and R fixture | `bd-01M8PC7D6Z2WWXP1K3AFWNSDR1` | Ready on a separate branch |
| Coverage study and inference guidance (R4) | `bd-01M8PC7NKA1CW2QYS516FJWVED` | Freeze the protocol now. Use a tested candidate for the final run. |
| Matched performance and memory checks (existing R6) | `bd-01M61EFA1H1RW1P6GA0VS33VS0` | Capture the baseline before changing the relevant path |

Use the reviewed published revision `c16c254` as the comparison point. The local checkout at `5323d4d` contains an unpublished rank fix alongside unrelated edits. For implementation, start from current upstream in an isolated worktree and port only the reviewed changes. Retain the existing [release parity requirements](RELEASE_PARITY_CONTRACT.md).

## 1. Repair contrast uncertainty

Put the following analytic regressions in `fmri-reg/tests` before modifying the direct contrast methods. For 128 rows indexed from zero, let each of `u, w, z` be +1 when the corresponding index bit (1, 2, 4) is clear and −1 otherwise. Use tolerance `1e-12`.

| Witness | Required result |
| --- | --- |
| Fit columns `[1, u+d*w, u-d*w]` to `0.5 + 0.043*u + 0.25*z`. Test `[0,1,1]` at `d=2^-26` and `2^-28`. | The effect is 0.043, residual df is 125, residual variance is 0.064, and SE is `sqrt(0.064/128)`. The two-sided p is 0.05675221. Both cases must succeed. The old direct API gives 0.04188453 in the first case and rejects the second. |
| Set `d=0.25` and the coefficient of `u` to 2. Jointly test the intercept and the sum above. Multiply the second hypothesis row by `1e-7`, then permute the rows. | All versions give F(2,125) = 4250. Genuinely redundant rows still produce the documented direct-API error. |

Use the existing prepared-output calculation for t variance, the squared norm of `c X⁺` (with the whitened design for GLS). For joint F, scale each hypothesis row and its effect together and use a rank-revealing factorization of the contrast factor before forming a quadratic statistic. Reuse the existing factors where practical. Preserve public signatures, estimability checks and feature-level handling of zero residual variance.

Check owned and borrowed fits, prepared outputs, and exposed map paths. Run on portable and macOS Accelerate backends. Include a fixed-covariance GLS case against independent dense whitening, a one-row F = t² check, and an exactly aliased non-estimable contrast. Bind numerical tolerances to the analytic/reference values. For the first witness, an absolute tolerance of `1e-6` on p and a relative tolerance of `1e-6` on SE separate rounding from the observed failure. Practitioner-facing examples should agree whichever supported contrast entry point they use.

## 2. Integrate the existing AR rank repair

Review the local changes to `fmri-reg/src/lib.rs`, `fmri-noise/src/correction.rs` and `fmri-reg/tests/arp.rs`. Carry the same retained design basis through initial OLS residualization and noise bias correction. Check both `estimate_ar1` and `estimate_ar`. Audit the session's explicit tolerance restriction against the repaired behavior before broadening what it accepts.

Regenerate the regression fixture using a pinned source build of R **fmriAR**. At tolerance `1e-6`, the nearly collinear design in the local regression retains rank two. Independently residualize against its analytic two-column span in R, then compare AR(1) and AR(2) coefficients, residual df and final GLS contrasts. At `1e-12`, exercise the rank-three path. Keep the default full-grid AR(4) comparison and selected-row gap tests. Record generator, provider and source hashes, commands, tolerances and measured differences with the candidate.

## 3. Decide where estimated-noise intervals are reliable

The exploratory mixed-noise run at seed 142871 yielded 94.30% coverage for voxelwise REML and 84.66% for shared AR(1). Its most persistent subgroup, with AR coefficient 0.8 and MA coefficient 0.6, yielded 91.84% and 57.92% respectively. One shared AR coefficient was estimated per panel. Both covariance family and pooling differed between the methods.

1. Extend the [existing calibration driver](https://github.com/bbuchsbaum/fmrimod-rs/blob/c16c254/evidence/afni-reml/calibration.py). Freeze seeds, primary hypotheses, designs, censoring, rank tolerance and ARMA search bounds before the confirmatory run. Use two 90-scan runs and the existing four generating pairs. Report white noise, (0.45, 0.25), (0.70, −0.20) and (0.80, 0.60) separately. Include homogeneous AR(1) controls at 0.4 and 0.95 to isolate covariance-family mismatch. Keep short runs and heavy censoring as named stress cases.
2. Pair methods on identical target data. Compare true covariance, shared AR(1) and voxelwise REML. For shared AR, distinguish the original conditional experiment from repeated use of the procedure. For the latter, draw a fresh representative set and an independent target per replicate, or analyze uncertainty by independent representative-set draw if targets are reused. Record representative-set size and composition. In failed strata compare a representative set matched to the target noise type with the pooled set. For REML record how often the fitted parameters hit the search boundary.
3. Run at least 5,000 independent replicates per primary stratum. Record effect bias, empirical SD, average reported SE, interval coverage, null rejection under zero effect, fit failures and joint delivery-and-coverage. Use the [existing per-panel rule](../evidence/inference-boundary/PROTOCOL.md). The 95% Wilson interval for conditional coverage must lie wholly within 93–97%, and the 95% upper failure bound must be at most 1%. A pooled pass cannot qualify a failed stratum.
4. If the known-covariance control fails, resolve the simulation or implementation discrepancy first. If matched pooling restores coverage, document the matching requirement. If voxelwise REML still misses under persistent noise, test an expanded search grid when boundary hits are frequent, or a parametric bootstrap that repeats covariance selection when plug-in SEs are too small. Evaluate the chosen remedy on untouched seeds, with the same accuracy, delivery and cost gates. Until it passes, label the affected interval conditional and publish the observed shortfall.

## 4. Measure cost and release the evidence

Benchmark repeated direct contrasts on one retained fit as well as whole-brain fitting. Use the [matched AFNI workload](https://github.com/bbuchsbaum/fmrimod-rs/blob/c16c254/evidence/afni-reml/benchmark.py) with 300 original scans, 288 retained, 32 regressors, 50,000 voxels and eight workers. Verify numerical output before comparing times. Report paired preparation and fit times, process peak RSS, factor-cache bytes and output retention. Measure the resident benchmark runner and the ordered block reader/sink separately to locate the observed memory difference. Agree on regression budgets from repeated baseline measurements before judging the candidate.

Run locked focused tests, the workspace suite and the repository checks on the integrated candidate. Replay the native AFNI smoke and public two-run BART case for numerical agreement. Update the first-level guide with the supported inference scenarios and link the receipts to the candidate SHA. The numerical repairs can ship as soon as their gates pass. Any broader interval recommendation depends on the confirmatory study.
