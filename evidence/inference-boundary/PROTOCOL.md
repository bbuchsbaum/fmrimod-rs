# Fixed-AR and group inference qualification

This protocol screens model-based two-sided 95% intervals at the first level
and for the group mean. Report all attempts and failure reasons. Use 5,000
replicates in each panel and fresh seed bases distinct from the archived
screen. Within scenarios, paired inputs across estimators are intentional.
The panels are point scenarios. The results do not interpolate to a general
range of designs, samples, or covariance models.

## Primary panels

- First-level specified stationary Gaussian AR(1), independent runs of 90
  scans, AR coefficient 0.4 and separately 0.95, one scan censored every 11
  rows, correct original-gap covariance, run intercepts and one sinusoidal
  predictor. Use the Student t interval with fitted residual df. This is the
  matched-model positive control. The stationary likelihood supplies the
  covariance conditional on the specified coefficient.
- First-level estimated stationary AR(1) with the same moderate-noise panel,
  using the same target feature to estimate noise, and separately a held-out
  feature with the same AR process. The order is one and the lag budget is 12.
  The fitted t interval conditions on the estimated AR parameter, and passing
  this screen would support only the corresponding simulation scenario.
- Group intercept-only random-effects meta-regression with 30 independent
  Gaussian participants, true between-subject variance 0.4, and heterogeneous
  first-level sampling variances 0.2 through 0.8. Use Paule–Mandel heterogeneity
  and modified Knapp–Hartung intervals. Include one panel with known sampling
  variances and one with independent scaled chi-square estimates with 20 df.

## Stress panels and decision rule

Report first-level persistence, short runs (20 scans each) and heavy censoring
(keep two of every five original rows), including unsupported lag cases. Report
group fits for eight participants, sampling variances estimated with four df,
and the other archived leverage, missingness and skew stress scenarios. Treat
other heterogeneity/inference choices as comparisons.

A primary panel passes only if its two-sided 95% Wilson interval for
conditional coverage lies wholly inside 93–97% and the two-sided 95% Wilson
upper bound for fit failure is at most 1%. Also report joint delivery and
coverage over attempted fits. Zero deliveries have undefined conditional
coverage and cannot pass. Keep a failed panel outside the supported inference
boundary, even when the solver returns usable effect estimates. Familywise
inference and promotion of higher-order or repeated models are separate work.

## Reproduction

Run from the repository root, with a fresh output directory.

    cargo run --release --locked -p fmri-reg --example completion_ar_calibration -- 5000 7618041 > /tmp/ar-screen.jsonl
    cargo run --release --locked -p fmri-group --example completion_group_calibration -- 5000 9127519 > /tmp/group-screen.jsonl
