# Choosing independent-subject inference before evaluation

Use PM with modified Knapp–Hartung (mKH) for mean30, small8, adj100 and
diff30. Use REML with mKH for est30 and its estimated-variance analogue
ar30. No automatic switch or fallback on individual voxels. Treat ar30
as extrapolation until evaluated. Retain the [balanced participant t](../repeated/README.md)
for both repeated targets, subject to successful REML delivery.

## Selection

Each row below uses 2,000 calibration cohorts per arm and reports null
rejection, signal coverage and power in percent. The [scores](calibration/scores.json)
also give bias, width, boundary counts, elapsed seconds and all denominators.
All methods delivered all 40,000 calibration fits each. These draws are for
selection. Monte Carlo SE at 5% is 0.49 percentage points.

| Cell | PM mKH | REML mKH |
|---|---|---|
| mean30 | 5.70 / 94.80 / 58.60 | 5.40 / 95.20 / 58.20 |
| est30 | 6.20 / 94.20 / 60.35 | 5.80 / 94.55 / 58.70 |
| small8 | 4.60 / 96.10 / 16.65 | 4.25 / 96.60 / 16.45 |
| adj100 | 4.75 / 95.05 / 99.05 | 4.55 / 95.35 / 99.00 |
| diff30 | 5.05 / 95.05 / 39.25 | 5.05 / 95.35 / 38.20 |

Only at est30 did the incumbent miss the nominal point bands while REML
met both. The [500 per arm development study](dev/scores.json) also gave
lower null rejection there with REML (5.2 vs 6.4%). The cost was about twice
the fit time and some sensitivity. At small8 neither method hit both bands,
so test the incumbent and withhold a recommendation unless it passes.
Normal plug-in inference rejected 8.2–8.3% at small8 and 12.0–12.2% at
df4. The information approximation gave only 2.75% and 3.25%. Full ML
profile rejected 7% at small8 and covered only 90.2% of leverage signals
in development. Drop it before calibration. At zero heterogeneity both
mKH tests rejected only 0.95% in calibration. The results caution against
generalizing even within intercept models.

## Exact choices

See [protocol](../PROTOCOL.md) and [generator](study.py). Additional
sensitivity cases are 8 participants at zero heterogeneity or 4 sampling df,
15 with last trend set to 8, a 5 vs 10 comparison and adjusted n=30.
No adjustment for variance estimation df is implied. At fitted nonnegative
variance u use W = diag(1/(v+u)), A = inverse(X'WX), s² = c'Ac and
P = W − WXAX'W. Normal uses s conditional on the fitted weights. mKH
uses s times sqrt(max(1,y'Py/(n−p))) with n−p t df, including u=0.
Satt uses REML s with t df s⁴ tr(P²) / ||WXAc||⁴ from expected information,
including a heuristic extension at the boundary. Its recorded cost is
incremental to REML-z. ML-profile uses a chi-square(1) likelihood ratio
after profiling u and nuisance coefficients, with interval endpoints from
projection of the accepted region. The search includes zero and refines
a logarithmic grid. The profile SE column is conditional and does not
determine the interval. All are two-sided. Rust times include consuming
fit blocks, Python times include vectorized calculations. Neither includes
file transfer. See [S5](../repeated/README.md) for Kenward–Roger checks.

## Recheck on this revision

Use the [native environment](../native/README.md), one compute thread,
R with jsonlite and metafor. Recreate scores in fresh directories, allowing
elapsed times to differ. R refits the first draw of every development arm
with metafor, dense projectors and independent profile inversion by root
finding. Compare at 2e-5 times one plus absolute reference, including zero
variance. [Observed errors](oracle.txt) were below 1.4e-8.

```sh
d=evidence/second-level/development
shasum -a 256 -c "$d/SHA256SUMS"
cargo build --locked --release -p fmri-group --example second_level_study
w=$(mktemp -d)
python3 "$d/study.py" dev "$w/dev"
python3 "$d/study.py" calibration "$w/calibration"
cmp "$w/dev/witnesses.json" "$d/dev/witnesses.json"
Rscript --vanilla "$d/check.R"
```
