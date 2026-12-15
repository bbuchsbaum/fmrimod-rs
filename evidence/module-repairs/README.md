# Non-AR module repairs

The [December review](../module-review-20261213/README.md) describes behavior at `c16c254`. The tests below are the regression checks for the repairs. The reference scripts and timing outputs are synthetic and local.

## Scientific checks

* [Group tests](../../crates/fmri-group/tests/permutation_origin.rs) independently enumerate integer cross-products for all 720 permutations. The example has 28 larger absolute statistics and 12 ties. Both unadjusted and single-feature max-T p must equal 40/720 across response offsets. The fix requires an explicit nonzero constant column with zero contrast weight. Tests also cover a scaled constant, additional nuisance column, exchangeability blocks, family maxima across feature batches and an intercept sign-flip control. This addresses arithmetic tie loss and leaves the assumptions behind the permutation scheme unchanged.
* [NIfTI tests](../../crates/fmri-data/tests/nifti.rs) and [subject loading](../../crates/fmrimod/tests/ingress.rs) reject a changed payload and a missing trailer without relying on an optional digest. The decoder checks the first member. Exact file identity including content beyond that member requires the expected SHA-256.
* [Event tests](../../crates/fmri-design/tests/trial_integrity.rs) require valid custom folds, no dropped tails, balanced stratification and aligned event counts. Truly simultaneous amplitudes add. At touching edges the new block owns the boundary sample. A caller is responsible for aligning trial identity across equal-length series.
* [Basis tests](../../crates/fmri-design/tests/fitted_basis.rs) compare new observations with R's training polynomial transformation within 1e-12. Separate fits need separate basis instances. Shared contrast validation is checked against an analytic aliased row space and the R calculation below.
* [Spline tests](../../crates/fmri-splines/src/basis/design_matrix.rs) check exact clamped cubic values and second derivatives under time rescaling to 1e-12. [HRF tests](../../crates/fmri-hrf/tests/temporal_integrity.rs) require affine reproduction to 1e-12 through the final point, agreement with a nonlinear R natural spline to 1e-11, zero extrapolation, correct bin labels and input length validation.
* [CompCor tests](../../crates/fmrimod/tests/compcor.rs) require the same full-gain winner, scores and receipt under tight and generous budgets. A stored best value prevents rounding the threshold above the winner. The existing independent R fixture also checks the final refit and no-gain case.

## Matched performance

The [original](before.txt) and [repaired](after.txt) releases were built from Git exports at `c16c254` and `443b972`. Later spline, event and HRF work does not enter these operations. The machine was an Apple M3 Max with Rust 1.91.1. The test harness, Rayon, Accelerate and OpenBLAS each used a one-thread setting. Values below are medians of five timed calls after one warm-up. This measures individual operations with warm filesystem cache. Neither total pipeline latency nor peak RSS was measured.

| Operation | Before | After | Evidence |
|---|---:|---:|---|
| File gather, 240 × 1,024 f64, omit row 120 | 146.872 ms | 2.357 ms | All 244,736 values checked exactly against independent indices |
| Validate 32 contrasts on 480 × 64 design | 22.932 ms | 0.832 ms | All fields checked for every contrast |
| CompCor selection, 4 MiB working budget | 19.396 ms | 18.652 ms | Same seven scores, same exclusions and selected rank |
| CompCor selection, 32 MiB working budget | 18.484 ms | 15.711 ms | Same results with cached targets |

The [file case](../module-review-20261213/data_speed.rs) uses an 8 MiB allowance. The two retained runs require 960 bytes of scratch at peak. The comparison measures the public gapped read itself. It does not use the extra copies made by the full-read and two-range controls.

The [contrast case](design_speed.rs) uses the original cosine design with a duplicated column. R retains 57 directions at relative tolerance 1e-8. The smallest unit-contrast projection error is about 0.0129, so none of the first 32 unit contrasts is estimable. Positive examples are covered in the separate analytic test.

The [rank case](rank_speed.rs) uses three runs of 80 scans, 2,048 scoring voxels, eight disjoint reference voxels, 64-feature blocks and ranks zero through six. The 4 MiB budget forces recomputation. The small timing difference there is consistent with run-to-run variation. At 32 MiB the selector can retain 3.75 MiB of drift-adjusted targets. This reduced median time by 15%. All runs selected rank zero. The separate two-run regression test selects rank one.

## Reproduction

Run these commands from the repository root at revision `4c949a6`. The manifest pins the sources measured there, before the first-level map and signed-onset changes. The [first R script](../module-review-20261213/reference.R) checks the spline and group examples. The [second](check.R) regenerates [the R design reference](reference.txt). The timing script uses local Git commits and temporary exports. Source and reference hashes are recorded in [SHA256SUMS](SHA256SUMS).

```sh
Rscript --vanilla evidence/module-review-20261213/reference.R
Rscript --vanilla evidence/module-repairs/check.R
bash evidence/module-repairs/measure.sh
shasum -a 256 -c evidence/module-repairs/SHA256SUMS
```
