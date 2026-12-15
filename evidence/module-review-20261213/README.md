# Module review, 13 December 2026

**Repair group permutation inference first.** A change of measurement origin turned an exact p of 0.05556 into 0.04861. The next priorities are compressed input integrity, cross-validation partitions and spline evaluation. These are independent repairs. This review leaves the implementation unchanged.

I reviewed selected public paths outside first-level AR and GLM in [main at c16c254](https://github.com/bbuchsbaum/fmrimod-rs/tree/c16c254873c9dbf702b1ce98122863329bc78c80). Line numbers below refer to that commit. The working checkout has other edits. In particular, local changes already address some out-of-window event handling. The examples use synthetic data. They show failure mechanisms and leave their frequency in real analyses open.

## 1. A group slope test changes its decision

[Group probe](group.rs) · [Independent R check](reference.R) · [Resampling implementation](https://github.com/bbuchsbaum/fmrimod-rs/blob/c16c254873c9dbf702b1ce98122863329bc78c80/crates/fmri-group/src/resampling.rs) lines 209–215, 279–290 and 331–364

Use six subjects, one feature, an intercept, predictor `0:5`, response `[1,2,4,8,7,6]` and a two-sided slope test. Use one exchangeability block and enumerate all 720 Freedman–Lane transformations. With only an intercept under the null, adding back the fitted mean after permuting residuals gives a permutation of the responses. Both centered sums of squares are invariant. The absolute t statistic increases monotonically with the absolute centered cross-product, so the integer score `abs(sum((2*i - 5) * y[i]))` ranks these permutations exactly.

| Response | Assigned count | Uncorrected and max-T p |
|---|---:|---:|
| Exact, any constant offset | 28 strictly larger + 12 tied | 0.055556 |
| Rust, original | 40 | 0.055556 |
| Rust, add 100 | 38 | 0.052778 |
| Rust, add 1,000 | 35 | 0.048611 |

R independently refit all 720 full models and found the same 40, including 12 ties at absolute tolerance 1e-10. The integer comparison uses no tolerance. The observed t remains about 3.07810242. The raw observations enter both the fit and each reconstructed permutation. Floating-point error breaks ties beyond the comparison tolerance. Subtracting the first response before fitting recovered the exact counts on four response vectors at five offsets each. Those 20 cases are diagnostic examples drawn from a search for ties near 0.05.

**Repair and test.** Remove numerically large nuisance offsets before computing statistics when the reduced model spans them. Preserve the contrast, allowed transformations and common family maxima. Blind centering would change intercept tests. Check exact counts for shifts, duplicates, block sizes, multiple features and a control testing the intercept. Check general nuisance designs separately before extending the change. This example says nothing about the validity of exchangeability in a particular dataset.

## 2. A damaged NIfTI file returns altered data

[File probe](data.rs) · [NIfTI reader](https://github.com/bbuchsbaum/fmrimod-rs/blob/c16c254873c9dbf702b1ce98122863329bc78c80/crates/fmri-data/src/nifti.rs) lines 54–86 and 182–254 · [Subject loader](https://github.com/bbuchsbaum/fmrimod-rs/blob/c16c254873c9dbf702b1ce98122863329bc78c80/crates/fmrimod/src/ingress.rs) lines 74–91

A valid two-frame, eight-value `.nii.gz` returns 1 through 8. Flipping one payload bit changed the first voxel from 1 to 17. The default reader returned all eight values successfully. Removing the eight-byte trailer from a clean file also succeeded. Reading the same streams to completion with the same gzip library reported checksum failure and premature EOF respectively. The frame loop stops after the declared frames. A trusted expected SHA-256 is a separate opt-in check.

**Repair and test.** Finish and verify the gzip member before returning a nonempty block. Keep memory bounded, define the trailing-data policy and test valid, damaged and truncated inputs through both the reader and subject loader. Keep explicit digest verification. No error was demonstrated in uncompressed NIfTI.

## 3. Cross-validation can discard trials or leak assignments

[Design probe](design.rs) · [Cross-validation](https://github.com/bbuchsbaum/fmrimod-rs/blob/c16c254873c9dbf702b1ce98122863329bc78c80/crates/fmri-design/src/crossval.rs) lines 91–109, 306–406 and 438–532

* Two folds with event A at 1 and 3 and event B at 2, 4, 6 and 8 included only 2 and 4 from B in either partition. The first event determines the length used for every event. Reject unequal axes until an explicit shared trial or run mapping is available.
* A custom split for three samples accepted train `[0,1]` and test `[1,2,99]`. Independent masks can put 1 on both sides and silently ignore 99. Validate disjointness, bounds and duplicate indices at construction and at the public fold application boundary.
* Stratifying `A,A,B,B` into three folds returned test sizes 2, 2, 0. Rotate the class remainders or reject infeasible requests. Require nonempty folds and verify identity coverage. This is the event splitter. CompCor has a separate leave-one-run-out implementation.

## 4. Spline evaluation fails simple analytic checks

[Spline probe](splines.rs) · [HRF probe](hrf.rs) · [R results](references.txt) · [Basis](https://github.com/bbuchsbaum/fmrimod-rs/blob/c16c254873c9dbf702b1ce98122863329bc78c80/crates/fmri-splines/src/basis/design_matrix.rs) lines 115–210 · [Evaluation](https://github.com/bbuchsbaum/fmrimod-rs/blob/c16c254873c9dbf702b1ce98122863329bc78c80/crates/fmri-splines/src/basis/evaluation.rs) lines 243–256 · [Interpolation](https://github.com/bbuchsbaum/fmrimod-rs/blob/c16c254873c9dbf702b1ce98122863329bc78c80/crates/fmri-splines/src/core/interpolation.rs) lines 244–272

* For a cubic clamped at 0 and h with no interior knots, the left second derivative row is `[6,-12,6,0]/h²`. Rust returns `[1,-2,1,0]` for both h = 1 and h = 2. At the unit midpoint the row sums to 1. Differentiating a basis that sums to a constant requires zero. R and the cubic Bernstein formula agree within 1e-12.
* With time and response both 0 through 5, scalar evaluation gives 4.559071 at 4.999999 then 5 at 5. Batch prediction disagrees with the scalar path and panics at 5. The [empirical HRF](https://github.com/bbuchsbaum/fmrimod-rs/blob/c16c254873c9dbf702b1ce98122863329bc78c80/crates/fmri-hrf/src/hrf/empirical.rs) lines 50–60 and 196–249 inherits the error when cubic interpolation is requested. Default linear interpolation reproduced the ramp.

**Repair and test.** Use one knot-span and derivative implementation for scalar and batch evaluation. Distinguish clamped and extended knots at the last sample. Require affine reproduction, left-limit continuity, scale-correct derivatives, R parity on uneven grids and errors for invalid knots. Then replace repeated dense one-row design construction with local basis evaluation.

## 5. CompCor can reject the best available rank

[Two-run probe](rank.rs) · [Selection](https://github.com/bbuchsbaum/fmrimod-rs/blob/c16c254873c9dbf702b1ce98122863329bc78c80/crates/fmrimod/src/confounds/rank.rs) lines 215–233

Adding known run-specific nuisance components to a task and a small contribution from the existing synthetic fixture yields median held-out R² of approximately −0.643785, 0.0000233244 and 0.00000838962 for ranks 0, 1 and 2. All three are valid. At a requested gain fraction of 1, the rank-1 score is 2.3324390693135744e-5. Reconstructing it as baseline plus gain produces 2.3324390693191255e-5. No candidate reaches that threshold. This fixture was selected to expose rounding. The scores themselves convey very little predictive accuracy.

**Repair and test.** At fraction 1 use the stored best score. For all smaller fractions keep the threshold bounded above by the best, preserve the first qualifying rank and the existing no-gain rule, and test negative baselines, ties and invalid candidates. The exact rounding depends on the build.

## 6. Event and prediction semantics need explicit contracts

* [EventVariable](https://github.com/bbuchsbaum/fmrimod-rs/blob/c16c254873c9dbf702b1ce98122863329bc78c80/crates/fmri-design/src/events/event_variable.rs) lines 300–338 assigns the last value in a bin. Simultaneous amplitudes 1 and 3 yield 3, or 1 in reverse order. Establish additive behavior or reject ambiguous collisions. Test overlaps and input permutations. [EventModel](https://github.com/bbuchsbaum/fmrimod-rs/blob/c16c254873c9dbf702b1ce98122863329bc78c80/crates/fmri-design/src/core.rs) calls this method directly. Other convolution paths need their own checks.
* [Neural input](https://github.com/bbuchsbaum/fmrimod-rs/blob/c16c254873c9dbf702b1ce98122863329bc78c80/crates/fmri-hrf/src/regressor/neural_input.rs) lines 21–89 bins at the requested step and labels points with an endpoint-inclusive grid. An impulse at 0.9 on 0–1 with step 0.3 appears under label 1.0. Two onsets and one duration are silently truncated. Use one grid for labels and bins, validate lengths and explicitly define edge behavior.
* [Orthogonal polynomial prediction](https://github.com/bbuchsbaum/fmrimod-rs/blob/c16c254873c9dbf702b1ce98122863329bc78c80/crates/fmri-design/src/basis/polynomial.rs) lines 61–115 and 164–183 recomputes the basis for each batch. For degree 1 and coefficient 1, x = 2 predicts about 0 among 0–4, −0.223607 among 1–4, and errors alone. Provide a fitted transformation for new observations or document the method as batch-local. Check row-subset invariance for fitted predictions.

## Where the time goes

These release microbenchmarks use an Apple M3 Max, Rust 1.91.1, one test thread, and Rayon, Accelerate and OpenBLAS thread limits of one. Each median covers five timed runs after one warm-up, varying the order. The files are warm in the OS cache. The figures cover the specified operations only. Neither peak RSS nor end-to-end pipeline speed was measured.

| Workload | Existing call | Matched alternative | How outputs were checked |
|---|---:|---:|---|
| [Feature-major f64 file](data_speed.rs), 240 scans × 1,024 features, omit row 120 | 149.766 ms | 2.312 ms for two contiguous ranges, 1.205 ms for a full read and filter | All 244,736 returned values agree exactly with independent row and column indices |
| [Validate 32 contrasts](design_speed.rs) in a 480 × 64 design with a duplicated column | 23.134 ms | 0.983 ms sharing one design SVD | All 32 validation records match, including rank and estimability flags |

1. **Coalesce file reads.** The [file reader](https://github.com/bbuchsbaum/fmrimod-rs/blob/c16c254873c9dbf702b1ce98122863329bc78c80/crates/fmri-data/src/array.rs) lines 442–509 falls back to a seek and an eight-byte read per cell when one internal row is omitted. Group contiguous runs within each feature and scatter to requested order. Both comparison paths temporarily keep a second buffer. The file is about 1.9 MiB, and the per-read allowance is 8 MiB. A production change needs bounded scratch, tests for duplicate, reordered and nested selections, and byte-budget checks. These ratios do not apply to compressed NIfTI.
2. **Prepare validation once per design.** [Contrast validation](https://github.com/bbuchsbaum/fmrimod-rs/blob/c16c254873c9dbf702b1ce98122863329bc78c80/crates/fmri-design/src/validation.rs) lines 37–168 decomposes the same design for every nonzero weight column. The [timing prototype](make_cache.py) moves that computation outside the loop for this finite, nonzero fixture and leaves the separate F rank check intact. Keep all production input checks, zero-vector handling and relative thresholds. This measures design validation alone.
3. **Profile before rewriting CompCor.** [Rank selection](https://github.com/bbuchsbaum/fmrimod-rs/blob/c16c254873c9dbf702b1ce98122863329bc78c80/crates/fmrimod/src/confounds/rank.rs) lines 161–209 and 312–399 rebuilds the same drift-adjusted held-out targets once for support selection and again per valid rank. Consider grouping candidate fits by fold and feature block when the budget permits. Preserve disjoint scoring support, fold failures and the zero-rank baseline. Savings remain unmeasured.

## How to reproduce

From a checkout containing the pinned Git object, run the following with Python 3.9+, R with splines, Rust, the workspace build dependencies, Git and tar.

```sh
python3 evidence/module-review-20261213/replay.py
```

The [runner](replay.py) exports a fresh tree, installs the review probes only there and runs the independent R checks and release probes. Use `--prepare-only NEW_DIR` to inspect that tree. [Observed output](observations.txt) records the review run. A probe marked `ok` means the diagnostic ran. The probes print current behavior and catch the spline panic deliberately. They do not enforce that existing bugs persist. The numerical comparisons and paired benchmark checks are separate assertions. The exact permutation count is portable. Floating-point tie losses, CompCor rounding and timings can vary.

The unmodified suite at the pinned commit ran separately with `cargo test --release --workspace --locked --all-features --offline -j 4`. It reported 1,067 passed, 0 failed and 20 ignored. Local verification covers the cases above. This review did not requalify AR, run hosted CI, measure the prevalence of these failures in participant data or test production repairs.
