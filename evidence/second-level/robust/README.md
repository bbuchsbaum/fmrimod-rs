# Stress tests before qualification

Do **not** promote either sensitivity estimator to a general default.
These are explicit research functions in [robust.py](robust.py). The
production API keeps the previous estimands. No observation is silently
omitted or downweighted on a failed fit.

* `separate(x,c,y,v)` fits a PM mean with mKH independently per group,
  combining variances by summation and using Welch–Satterthwaite df.
  It targets a difference of means assuming independent groups, each with
  its own common heterogeneity and valid, noninformative sampling precision.
  In the 10 vs 20 design, true heterogeneity 0.1 vs 0.9, null rejection
  rose from 2.0% to 3.4% and power from 29.4% to 37.6%. Worth more study,
  still conservative here. Require disjoint exhaustive indicators and at
  least two observations per group.
* `trimmed(x,c,y)` targets the central 60% trimmed location or difference
  using Yuen's test. Winsorize at the first and last retained ranks after
  trimming floor(n/5) per tail. Use winsorized sample variance times
  (n−1)/(h(h−1)) with h central observations and h−1 df per group. Combine
  as above. This location coincides with a mean under symmetry. No first-level
  precision weighting. No extension here to nuisance regression.

500 dev draws per arm, each with 30 independent participants before declared
exclusions. Entries are null rejection / power in percent from [counts](scores.json).
Native columns use actual FLAME 1 with --inferoutliers and 3dMEMA with
-model_outliers and -HKtest, single variance group only. Native p comparisons
use the same two-sided rules as [S1](../native/README.md). No native interval
claim. These exploratory runs do not establish calibration.

| Data | PM | REML | Trimmed | FLAME | MEMA |
|---|---|---|---|---|---|
| Clean | 5 / 60.2 | 5 / 59.2 | 5 / 51.6 | 5.4 / 60.8 | 6.4 / 63.4 |
| Student t(3) participant effects | 4.8 / 62.4 | 4.8 / 61.8 | 4 / 58.4 | 5.2 / 63.8 | 5.2 / 67.2 |
| Last effect shifted by ±6 | 4 / 31.6 | 3.6 / 30.8 | 5.2 / 50.6 | 4 / 35.2 | 5.4 / 37 |
| Also divide its reported variance by 1,000 | 4.8 / 32.8 | 3.2 / 27.6 | 5.6 / 46.6 | 3.2 / 27.6 | 76.8 / 69.8 |
| Variance 0.1 for positive random effect, 1.1 otherwise | 44.6 / 95.6 | 56.6 / 97 | 13.2 / 76.8 | 60.2 / 97.4 | 85.8 / 100 |
| Adjusted, last trend 8 before centering and last effect shifted by ±6 | 15 / 49.2 | 14.6 / 50 | — | 15 / 50.2 | 16 / 51 |

Precision tied to the random effect biases the weighted mean even with
correct individual variances. Here even the population trimmed location
differs from the mean, so its entry measures disagreement with the desired
mean null. High power under these conditions is misleading. A separate
missing-data case removes rows 3, 9 and 17 (zero-based) from every method
before fitting. [Diagnostics](diagnostics.json) retain first-draw conditional
weights, centered winsorized influence contributions and summaries, including
the last observation's absolute weight. Conditional weights hold estimated
heterogeneity fixed and do not measure full refit influence. For extreme
effects, the trimmed estimator reduced null RMSE from 0.267 to 0.196 at the
expense of 8.6 percentage points of clean-data power.

Replay at this revision using the S1 environment. The runner checks row
reversal, negative scaling, invalid groups and weight reconstruction. The
R audit checks first-draw estimates, SE, statistics, p and limits to 1e-8.

```sh
d=evidence/second-level/robust
shasum -a 256 -c "$d/SHA256SUMS"
cargo build -p fmri-group --release --locked --example second_level_study
python3 "$d/robust.py" "$(mktemp -d)"
Rscript --vanilla "$d/check.R"
```
