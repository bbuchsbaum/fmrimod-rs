# GLM and AR fitting qualification

[Computational revision 068f037](https://github.com/bbuchsbaum/fmrimod-rs/commit/068f03739c234aa3bb3288a76372383c1b61bb10)
against
[fc0473c](https://github.com/bbuchsbaum/fmrimod-rs/commit/fc0473c5fc5d584a59c9e01ce024b252b2ac4414).
Mote `bd-01M9NB01Q8RGF08950JA7F20V1`. The comparison starts from the earlier
factorization and direct-contrast repairs on `glm-ar-qualification`. The later
calibration work on that branch is outside this comparison.

**Retain all seven changes.** The checked design factorization and independent
estimability test fix failures in the baseline. The other changes avoid
unnecessary work in preparation and fitting. With 50,000 synthetic features and
eight workers, the median fit time fell by 33% (0.638 → 0.425 s) and peak
resident memory fell by 20% (361 → 290 MiB). Every grid choice matched.

[Reproduce the runs](REPRODUCE.md) · [Protocol](PROTOCOL.md) ·
[Ledger with one row per issue](ledger.json) · [Checks and exclusions](checks.json).
Run `python3 evidence/glm-efficiency/verify.py` to verify the stored hashes,
bounds and matched comparisons. This reads the receipts. The reproduction
steps rerun the models and references.

The [hosted workspace checks](https://github.com/bbuchsbaum/fmrimod-rs/actions/runs/48994419066)
passed on Linux, macOS and Windows. The local locked release workspace suite
passed 1,093 tests and ignored 20. For diagnostic failures and discarded runs
see [the check record](checks.json).

## Numerical decisions

1. **Verify the decomposition before selecting rank.** The baseline REML cosine
   self-fit returned 0.9999999735581587 where the coefficient should be one.
   The [shared check](../../crates/fmri-noise/src/factor.rs) reconstructs each
   element before truncation, retries inaccurate factors with one-sided Jacobi,
   and returns an error on unresolved failure. The first traversal slowed OLS
   setup by about 18–22% in the [initial screen](receipts/preliminary-setup.json).
   The retained traversal reads 64 contiguous rows at a time, keeping the
   summation order and tolerance. Jacobi was needed in 155 of 490 stationary
   designs. Both backends recovered full rank throughout, with maximum identity
   error below 1.45e-11 against the 2e-8 limit. See the [independent QR and
   no-gap checks](../../crates/fmri-reg/tests/arp.rs) and [R cosine
   control](receipts/cosine.json).
2. **Separate estimability from the design rank cutoff.** At cutoff 0.1 the
   baseline accepted an individual duplicate in `[1, u, u]`. The new [row-space
   check](../../crates/fmri-reg/src/lib.rs) compares relative projection error
   with a roundoff floor. For nonzero discarded directions it allows at most
   the first discarded relative singular value capped at the square root of
   machine epsilon. A roundoff-only trial rejected an estimable sum after
   whitening a near-alias, which motivated the spectral bound. The individual
   coefficient now fails at 0.1 and 1e-12, and the sum passes. [Direct,
   prepared, map and GLS tests](../../crates/fmri-reg/tests/output.rs) and
   [REML](../../crates/fmri-reg/src/reml.rs) cover both decisions. The cutoff
   still determines the design and joint hypothesis ranks. [R and
   Nilearn](receipts/peer.json) independently check the repeated contrast and
   near-collinear witnesses.

The [fresh R fixtures](receipts/r-fixtures.json) use fmriAR 0.3.3 at
`ca27f277` and independent dense retained-row calculations. All 27 affected
tests passed with the regenerated fixtures. All 16 full-grid estimation
cases matched the stored numbers exactly. Across the five fixture sets
the maximum scaled difference was 4.59e-14 or less. The [dense REML
replay](receipts/dense.json) checked 16 targets on each of 12 panels, with
four panels also using expanded grids. Across 256 fits the maximum
objective error was 1.09e-12 or less. All selected grid points matched.

[AFNI 26.3.16](receipts/smoke.json) checked the common truncated-covariance
outputs, including a [7,780-voxel public BART replay](receipts/bart.json)
on subject 01. A [separate three-subject check](receipts/multirun.json)
compared known AR(1) fits with dense GLS for both gap policies. Effects
agreed within 9.1e-12 and variances within 1.1e-11. The largest effect
difference between the two policies was 0.224. Preserve the user's gap
choice, run starts, fixed orders and unsupported-lag errors.

## Matched kernels

Numbers are **before → after** in milliseconds unless otherwise indicated.
[All calls and batches](receipts/micro.json)
cover 300 and 1,200 scans, 8 and 32 regressors, and 128, 256 or 1,024 features
as specified by each key. The main table defaults to 300 × 32 × 1,024. Each warm entry
is the median of three process medians, each over five warm batch means in
milliseconds. The performance comparisons alternate order between pairs. Source
generation and preparation are outside warm fitting. Each process emitted
5,917,479 finite f64 values. The largest scaled error against the portable
baseline was 3.76e-13. All 512 REML grid choices per process agreed. The
comparison includes whitened design and data, coefficients, residual variances,
t effects, SEs, t statistics and p-values, estimated moments, and two REML fits
over 256 features.

The requested backend applies to known-model fitting. The
convenience AR estimation call uses the compiled default (Accelerate) for both
backend selections. Each process uses one worker and one thread for BLAS,
OpenMP and Rayon. The first-call column is the median of the first timed calls.
Output checks can warm the operation before measurement. The raw rows list
allocation count, requested bytes, first call and five warm batch means.

| Operation | Portable warm | Accelerate warm | Accelerate first |
| --- | ---: | ---: | ---: |
| OLS setup | 0.583 → 0.455 | 0.582 → 0.437 | 0.591 → 0.465 |
| OLS slice, width 128 | 0.254 → 0.180 | 0.202 → 0.087 | 0.200 → 0.095 |
| OLS slice, width 1,024 | 2.410 → 1.396 | 1.412 → 0.508 | 1.532 → 0.578 |
| OLS packed | 1.266 → 1.262 | 0.304 → 0.306 | 0.324 → 0.316 |
| OLS copy and fit | 1.363 → 1.396 | 0.424 → 0.406 | 0.663 → 0.665 |
| OLS slice, 1,200 × 8 × 128 | 0.689 → 0.424 | 0.580 → 0.285 | 0.670 → 0.474 |
| OLS slice, 1,200 × 32 × 256 | 1.871 → 1.503 | 1.517 → 0.635 | 1.590 → 0.645 |
| Contiguous AR(4) fit | 1.477 → 1.572 | 0.532 → 0.529 | 0.621 → 0.548 |
| Estimated AR(4) setup, 64 series | 4.545 → 3.857 | 4.679 → 3.726 | 6.195 → 3.844 |
| Exact REML, 256 features | 17.872 → 15.113 | 16.812 → 9.645 | 16.383 → 13.824 |
| Banded REML, 256 features | 19.507 → 19.663 | 19.290 → 14.202 | 19.237 → 16.136 |

The portable contiguous AR(4) and banded REML medians rose slightly.
Those cases show no speed gain. The selected-row and exact REML gains
hold on both backends. The [development samples](receipts/development.json)
record earlier individual changes. They are separate from these paired runs.

3. **Reserve the complete REML factor.** At refinement level 5 on two 150-scan
   runs and rank 32, 8 MiB and 8 MiB minus 8 KiB both hold 90 exact factors in
   8,297,280 bytes. Attempts fell from 1,585 to 90 at the larger limit. The
   smaller limit still takes 90 attempts. [Banded
   reservation](../../crates/fmri-reg/src/reml_band.rs) sizes each Cholesky row
   before computing coefficients. An oversized candidate can be skipped without
   losing a narrower later factor. Accelerate preparation took 193.139 → 10.861
   ms at 8 MiB and 11.260 → 10.869 ms at the smaller limit.
4. **Use direct lag kernels when all required history is known.** Complete runs
   and independent restarts share the contiguous implementation. [Preserved
   gaps](../../crates/fmri-noise/src/selected.rs) propagate innovations until
   enough consecutive samples are observed again. The two gapped cases drop
   original rows `i % 25 == 12`, leaving 288 samples. Stationary coefficients
   are 0.4 or (0.4, −0.15, 0.08, −0.04). Preparation below covers the
   transform. Fits include whitening. The first three timing columns are
   from the Accelerate process. The backend choice applies to fitting.

| Order and selection | Plan, ms | Whiten, ms | Fit, ms | Portable fit, ms |
| --- | ---: | ---: | ---: | ---: |
| AR(1), complete | 0.05396 → 0.00071 | 3.712 → 0.140 | 3.874 → 0.478 | 5.030 → 1.481 |
| AR(1), restart | 0.05308 → 0.00104 | 3.130 → 0.143 | 3.708 → 0.457 | 4.568 → 1.344 |
| AR(1), preserve | 0.04704 → 0.00496 | 3.483 → 0.133 | 3.955 → 0.441 | 4.770 → 1.284 |
| AR(4), complete | 0.12358 → 0.00154 | 5.578 → 0.237 | 5.916 → 0.523 | 6.488 → 1.446 |
| AR(4), restart | 0.12954 → 0.00179 | 5.013 → 0.207 | 5.432 → 0.508 | 6.212 → 1.416 |
| AR(4), preserve | 0.12283 → 0.03133 | 5.334 → 1.056 | 5.382 → 1.387 | 6.178 → 2.285 |

5. **Use legal CBLAS leading dimensions and transpose flags.** Column windows
   start at column 20 in an 8,192-column source. The [layout
   check](../../crates/fmri-reg/src/backend.rs) rejects unsupported strides and
   unrepresentable dimensions before FFI. The analytic [Walsh
   checks](../../crates/fmri-reg/tests/speed_contracts.rs) include padding,
   reversed views and tails. The separate [Q transpose
   projection](receipts/projection.json) took 553.90 → 63.87 μs for 300 × 32 ×
   1,024. The Accelerate slice requested zero Rust allocator bytes.
   In every tested Accelerate shape, copying and then fitting was still faster than the direct
   slice. That path needed an extra 2,457,600 bytes at width 1,024. Keep direct
   support for these views and leave packing optional.
6. **Share the retained basis.** The
   [session](../../crates/fmrimod/src/session.rs) gathers only representative
   rows and features and prepares GLS once on the requested fit rows.
   Independent instrumentation found three design decompositions with shared
   rows and four with distinct rows before, and two in each case after. The
   [setup experiment](receipts/session.json) uses the portable backend, 64
   representatives, global AR(4), lag 10 and preserved gaps. Each of three
   processes has one initial setup and five warm repeats. Every case rejects
   one byte below the declared budget and succeeds at it.

| Scans × columns, rows | Setup, ms | Peak extra live, B | Retained, B | Budget, B |
| --- | ---: | ---: | ---: | ---: |
| 300 × 32, shared | 4.872 → 3.735 | 1,426,144 → 881,120 | 340,340 → 283,188 | 2,898,080 → 1,961,184 |
| 300 × 32, distinct | 6.636 → 4.310 | 1,351,408 → 892,304 | 344,788 → 287,636 | 2,835,392 → 1,931,136 |
| 1200 × 8, shared | 4.922 → 3.902 | 3,148,560 → 1,575,072 | 608,894 → 373,566 | 6,598,112 → 2,850,336 |
| 1200 × 8, distinct | 5.432 → 3.592 | 2,914,704 → 1,453,920 | 626,590 → 391,262 | 6,402,656 → 2,785,440 |

Extra peak live bytes and retained bytes are measured above the session
baseline by the Rust allocator. Budget is the separate numerical reservation.
The representative path consumes its residual buffer. Ranks, pair counts
and residual df agree.

7. **Reuse worker buffers.** [REML](../../crates/fmri-reg/src/reml.rs) reuses
   the gather, whitening, innovation and projection space across candidates and
   blocks. Identity groups bypass gathering. Near cancellation and winning fits
   use explicit residuals. Tests include hot and empty caches, partial groups,
   tails, exact fits, invalid features, early budget rejection and reader and
   sink failure. For the 256-feature exact fit on Accelerate, Rust allocation
   calls fell from 5,680 to 3,563, requesting 85,371,552 → 4,144,072 bytes. The
   banded fit requested 85,292,784 → 4,119,520 bytes. These are cumulative
   requests including fit outputs. The hot 32 MiB factor cache was already
   prepared. Portable exact-fit requests fell from 85,837,472 to 31,266,760
   bytes. See [the full samples](receipts/micro.json).

## Eight-worker REML

The [paired run](receipts/paired.json) uses one input, 50,000 features,
300 original scans in runs of 158 and 142, 288 retained, 32 regressors, two tests,
a level-3 positive-correlation grid, bounds 0.8, cutoff 0.0001, 1,024
features per block, a final block of 848, and a 32 MiB cache limit.
For each run the script checked all 50 reported values per feature.
In all three alternating pairs, every feature retained its grid choice.
Each fit made 2,137,648 candidate evaluations, with residual df 256.
Both versions cached 109 factors and rebuilt none during fitting. The
largest absolute difference was 1.05e-11 and the largest scaled difference
was 1.59e-13. Medians below come from fresh child processes with
the data already staged. The eight Rust workers used Accelerate, with
the BLAS, OpenMP and Rayon limits set to one. Wall time includes reading
and writing. Peak RSS covers the child process, excluding the Python
comparison process that captured its output.

| Resident measurement | Before | After |
| --- | ---: | ---: |
| Design, grid and cache, ms | 18.20 | 17.72 |
| Fit, s | 0.638 | 0.425 |
| Wall, s | 0.898 | 0.676 |
| Peak RSS, MiB | 361.4 | 290.1 |
| Numeric cache, B | 14,854,248 | 13,115,816 |
| Fit throughput, features/s | 78,312 | 117,514 |

The resident runner reads 57.6 MB of staged f32 data and materializes
115.2 MB of selected f64 data. It holds the fitted records until
serialization. In the candidate, each worker reserves
`(2 × 288 + 32 + 1) × 1024 × 8` = 4,988,928 bytes of reusable numerical
buffers, plus up to 2,359,296 bytes of selected response. Search bookkeeping,
candidate factors, results, native scratch and allocator overhead also
contribute to RSS. The [reader](../../crates/fmri-reg/src/dataset.rs)
reserves the maximum read cost per worker before the first read.

In a separate [paired reader run](receipts/paths.json), streaming from
the original 300 rows produced exactly the same 50,000 records in order.
The reader used a 512 MiB working budget and passed each completed block
to the JSON sink. Peak RSS was 118.3 MiB versus 291.1 MiB resident,
with wall times of 0.528 and 0.673 s. The combined read, cache, fit
and sink stage took 0.498 s. Staging the 120 MB feature-major f64 file
from NIfTI and checking the selection took another 1.120 s once.

[Separate instrumented runs](receipts/io.json) measured median resident
read and decode times of 6.2 and 8.7 ms, respectively. Serializing
about 54 MB took 196.4 ms. The reader spent 76.8 ms across 49 reads
including layout conversion, with a maximum declared read cost of
2,523,136 bytes. Its sink took 235.4 ms including flush. These intervals
overlap other workers and are already included in wall time. The OS
file cache was uncontrolled. No output was synced to durable storage.

[AFNI before](receipts/before-afni.json) and [after](receipts/after-afni.json)
use the same data and design hashes. Each series has three trials with eight
OpenMP threads allowed and eight Rust workers. BLAS stays at one thread. In the
candidate series, the median AFNI setup, search and fit took 8.99 s and the
Rust design, cache and fit took 0.465 s. Median child RSS was 91.8 and 291.1
MiB, respectively. AFNI emits image files and Rust emits JSON. These are staged
comparisons of overlapping numerical outputs. Timed AFNI trials omit Rvar,
which is checked in a separate validation pass.

The [reader and contrast checks](receipts/paths.json) compare three alternating
resident/stream pairs
and five retained-fit edit pairs. On a retained 300 × 32 fit with 1,024
features, 250 t tests took 87.37 → 86.62 ms and 250 joint F tests took 21.62 →
21.58 ms. These are medians of five warm batches per process followed by the
median over pairs. Nilearn agreed on the first feature's statistic sums.

## Limits and remaining risks

* The ordinary fitted-value threshold of `2e-8 × max(1, |reference|)`
  allows small roundoff near zero and controls relative error above one.
  The independent checks use the tolerances in [the ledger](ledger.json).
  The f64 dense oracle uses a 1e-9 absolute floor plus 1e-8 relative
  error. The AFNI comparisons allow 3e-5 absolute plus 2e-4 relative for
  f32 image interchange. The relative variance test below is stricter
  for small residuals. Paired Rust model choices and ranks must agree.
  No timing is a pass/fail threshold. The Apple M3 Max was shared.
  These measurements do not predict throughput on a different machine.
* The [Decimal stress replay](receipts/algebra.json) matched the baseline
  byte for byte across both native backends and both shortcut experiments.
  Of 108 extreme cases, 90 were full-rank for the comparison. In 67
  Accelerate and 65 portable cases even the existing solver exceeded the
  **relative** variance limit of 2e-8. These are real limitations at large
  offsets or near dependence. Keep explicit residuals. The composed map
  broke one additional passing Accelerate case and two portable cases.
  In-place subtraction also lost unit residuals on exact cancellation.
  See [the original analysis](../../crates/fmri-reg/ALGEBRA.md).
* The [previous coverage study](../afni-reml/qualification/README.md)
  remains specific to its design, censoring and simulated noise. Its
  primary nominal REML intervals passed for white noise, AR(0.4) and
  ARMA(0.45, 0.25). The matched redraw shared AR(1) arm passed for white
  noise and AR(0.4). Treat estimates outside passing settings as
  conditional. Replaying numerical fits adds no new coverage guarantee.
* R6 (`bd-01M61EFA1H1RW1P6GA0VS33VS0`) remains open for the broader
  compressed and uncompressed input-to-durable-output matrix, including
  cold I/O and matched complete peer pipelines.
