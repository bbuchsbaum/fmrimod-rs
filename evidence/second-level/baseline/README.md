# Second-level pre-change baseline

Protocol commit 459741b. The production trees for fmri-group, fmri-reg and fmri-data were unchanged from c16c254. Run from the root of the S0 commit with Rust 1.91.1, R 4.5.1, metafor 5.0.1, jsonlite and Python 3.10 or newer. Use a clean Git export of that commit for replay after further development. Source hashes cover each numerical crate, fixtures, scripts and captured data. The R oracle is run from source on every audit.

```sh
bash evidence/second-level/baseline/run.sh
bash evidence/second-level/baseline/run.sh --replay
```

The first command checks archived results. The second rebuilds and generates fresh results in a temporary directory. Replay requires identical discrete diagnostics on the reference platform. Differences on other platforms require review. SHA-256 checks assume LF line endings.

## Matched in-memory fits

Apple M3 Max macOS arm64, portable release build, one worker, one warm-up and median of five measured fits. No competing build during timing. Rows below report seconds. Inputs are independent centered Gaussian responses with variance v + 0.4 and known v uniform from 0.1 to 1.1, reproducing the legacy 30-person development fixture. Nuisance coefficients are zero in this timing fixture. The adjusted design includes centered trend and centered binary predictors. Each fit reads resident effects and, where applicable, variances. The sink consumes effect, SE, statistic, two-sided p, both 95% limits and heterogeneity. OLS limits use residual t quantiles. The tau field is a placeholder zero for OLS. FE and DL use normal inference. PM uses modified Knapp–Hartung. Feature construction, model preparation, image I/O, multiplicity, persistent output, process RSS and native peers are outside this measurement.

| Subjects × voxels | Columns | OLS | FE | DL | PM |
|---|---:|---:|---:|---:|---:|
| 30 × 100,000 | 1 | 0.030 | 0.082 | 0.136 | 0.474 |
| 30 × 100,000 | 3 | 0.029 | 0.141 | 0.257 | 0.857 |
| 100 × 200,000 | 1 | 0.122 | 0.413 | 0.729 | 2.287 |
| 100 × 200,000 | 3 | 0.105 | 0.709 | 1.360 | 4.448 |

All independent fits delivered. The adjusted 100-person PM model used 1,438,313 weighted evaluations in one pass. [Raw trials](fits.jsonl) include weighted evaluations, factorizations, working-byte estimates, component sums and the first 25 features for audit. [Independent R checks](check.R) use weighted linear regression, explicit projection trace and scalar root finding, plus metafor. Each of 400 samples matched base R and all 300 weighted samples matched metafor. Maximum error divided by one plus absolute reference was 3.20e-11. The 2e-8 limit allows differences in scalar root finding and inverse t evaluation at the existing group qualification tolerance. A deliberately incorrect residual denominator must fail.

## Three visits

The existing [repeated calibration example](../../../crates/fmri-group/examples/repeated_calibration.rs) ran 50 attempts for each of eight cases. [Raw results](visits.jsonl) retain 399 successes and one nonconvergence among 30-person interior random slopes. At n = 30 the mean interior attempt took 0.912 ms with a random intercept and 12.620 ms with correlated intercept and slope. The existing [independent checker](../../../scripts/repeated_calibration.R) verified 80 conditional likelihood and covariance fits at 1e-9 and 55 eligible analytic variance components at 2e-5. The latter permits the optimizer stopping tolerance near a flat maximum. This is a timing and numerical baseline. Treat the delivery counts as descriptive.
