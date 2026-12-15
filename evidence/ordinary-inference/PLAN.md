# Ordinary-data inference study

Start at [9a420e6](https://github.com/bbuchsbaum/fmrimod-rs/commit/9a420e60ebaf054269a04d29db97e60800367e87).
Mote bd-01M9NFK6N60ZPHG6W9TYN5DD8A under R4. Estimate one pointwise,
two-sided, first-level contrast from the acquired data. No matched null
series, group estimates or known noise labels in any proposed estimator.
The aim is an interval with near-nominal coverage **and** useful precision.
The [earlier study](../afni-reml/calibrated/README.md) is the baseline.
Its held-out null rank method is unavailable here. Existing defaults remain
unchanged until qualification.

## Diagnostic and development stages

1. Separate covariance choice, scale estimation and dependence on the target.
   Use the earlier six generating pairs and sinusoidal design, plus the block
   and event predictors, seed family 3512001. On 10,000 paired targets per
   case compare true shape, a fixed AR(.51) proxy for the mixed pool, and
   AR(1) and ARMA(1,1) selected by restricted likelihood on the target or on
   one independent draw. Include each generating pair in the ARMA grid to
   remove discretization of truth. For a realized linear contrast g, record
   the known-scale sandwich sqrt(g' V_true g) and its Gaussian interval.
   This is an oracle for fixed or independent weights. For data-selected
   weights it is a diagnostic only. Record the empirical SD, mean model SE,
   RMS SE, studentized quantiles, tails and selection error. Separate
   underestimation of the SE from the cost of estimating weights.
2. Compare continuous likelihood and finite search, independent per-voxel
   fitting, spatial pooling of residual information, local regularization
   and a covariance-robust working-filter estimator. Explore higher orders,
   varying persistence, noise mixtures and differing spatial dependence.
   Include edge cases where a neighbor has a different spectrum or effect.
   Consider contrast-specific small-sample corrections, bootstrap with
   reselection and an expensive test over nuisance uncertainty. Use the
   same target observations to compare procedures. Screen on synthetic data
   only. Development uses seed families 35120xx, excluding confirmation.
3. Choose by risk, interval width and cost. Freeze an explicit confirmatory
   matrix and disjoint seeds **before** seeing held-out outcomes. Use at least
   5,000 independently generated datasets per primary cell. Use the existing
   [Wilson rules](../inference-boundary/PROTOCOL.md), mean SE within 5% of
   empirical SD, report failures, joint delivery and coverage, bias, interval
   widths, power, rejection at .05, .01 and .001 with uncertainty. Report
   sufficiently large tail studies separately. No selection by pooled pass.
   Fixed known covariance must pass as a positive control. Treat a change to
   the method after confirmation as a new candidate requiring fresh evaluation.

## External evaluation

Reserve resting scans from public UCLA ds000030 R1.0.5 fMRIPrep derivatives
for validation only. Use the first 24 public subject folders in ascending
SHA-256 order of UTF-8 ordinary1212 followed by folder name. Record missing
files and insufficient support. No replacing subjects based on outcomes.
Use deterministic spatial samples, a matched preprocessing mask, real
nuisance series, synthetic task timings independent of the scans, and
paired injected signals. Distinguish recovery of the increment from absolute
coverage under an assumed null. Treat subjects as independent clusters.
Use the three previously pinned public BART participants' two runs as an
independent repeated-task comparison with unknown truth. Do not estimate
coverage from repeatability. No individual images are committed.

## Deliverables

Publish reproducible source, scalar evidence and receipts, with explicit
data and provider hashes. Check candidate computations independently with
dense solves, analytic witnesses and R where equivalent. Benchmark the
public Rust path on 300 original scans, 288 retained, 32 columns and
50,000 features, eight workers, including preparation and memory accounting.
Identify unsupported scenarios, failure behavior and the next scientific
decision. This study cannot qualify group or spatial familywise inference.
