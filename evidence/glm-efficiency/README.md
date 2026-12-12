# GLM and AR fitting qualification

[Computational revision a3907b6](https://github.com/bbuchsbaum/fmrimod-rs/commit/a3907b607ae596e22201e2212e3c2be129d5e88f)
against
[fc0473c](https://github.com/bbuchsbaum/fmrimod-rs/commit/fc0473c5fc5d584a59c9e01ce024b252b2ac4414).
Mote `bd-01M9NB01Q8RGF08950JA7F20V1`. The comparison starts from the earlier
factorization and direct-contrast repairs on `glm-ar-qualification`. The later
calibration work on that branch is outside this comparison.

**Retain all seven changes.** The checked design factorization and independent
estimability test fix failures in the baseline. The other changes avoid
unnecessary work in preparation and fitting. With 50,000 synthetic features
and eight workers, the first three pairs showed a 22% drop in median fit
time (0.697 → 0.546 s) and an 18% drop in median peak memory (352 → 290 MiB).
Including [nine more pairs](#how-much-did-the-timings-vary), the medians were
0.624 → 0.463 s and 356.5 → 290.3 MiB. Every grid choice matched.

[Reproduce the runs](REPRODUCE.md) · [Protocol](PROTOCOL.md) ·
[Ledger with one row per issue](ledger.json) · [Checks and exclusions](checks.json).
Run `python3 evidence/glm-efficiency/verify.py` to verify the stored hashes,
bounds and matched comparisons. This reads the receipts. The reproduction
steps rerun the models and references.

The [hosted workspace checks](https://github.com/bbuchsbaum/fmrimod-rs/actions/runs/48998279886)
passed on Linux, macOS and Windows. The local locked release workspace suite
passed 1,095 tests and ignored 20. For diagnostic failures and discarded runs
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

The requested backend applies to known-model fitting. The convenience
AR estimation call uses the compiled default (Accelerate) for both
backend selections. Each process uses one worker and one thread for BLAS,
OpenMP and Rayon. The first-call column is the median of the first timed calls.
Output checks can warm the operation before measurement. The raw rows list
allocation count, requested bytes, first call and five warm batch means.

| Operation | Portable warm | Accelerate warm | Accelerate first |
| --- | ---: | ---: | ---: |
| OLS setup | 0.493 → 0.395 | 0.496 → 0.395 | 0.529 → 0.413 |
| OLS slice, width 128 | 0.209 → 0.172 | 0.157 → 0.081 | 0.177 → 0.082 |
| OLS slice, width 1,024 | 1.495 → 1.126 | 1.155 → 0.441 | 1.198 → 0.562 |
| OLS packed | 1.035 → 1.044 | 0.252 → 0.262 | 0.286 → 0.336 |
| OLS copy and fit | 1.133 → 1.131 | 0.331 → 0.356 | 0.563 → 0.587 |
| OLS slice, 1,200 × 8 × 128 | 0.527 → 0.363 | 0.485 → 0.244 | 0.482 → 0.263 |
| OLS slice, 1,200 × 32 × 256 | 1.575 → 1.225 | 1.203 → 0.550 | 1.217 → 0.567 |
| Contiguous AR(4) fit | 1.223 → 1.225 | 0.437 → 0.433 | 0.468 → 0.505 |
| Estimated AR(4) setup, 64 series | 3.856 → 3.091 | 3.779 → 3.084 | 3.847 → 3.171 |
| Exact REML, 256 features | 14.213 → 12.615 | 14.016 → 8.322 | 13.948 → 8.483 |
| Banded REML, 256 features | 16.570 → 15.942 | 16.416 → 11.802 | 16.523 → 11.969 |

Contiguous AR(4) medians changed by less than 1% on both backends. For
the selected AR(4) fits shown below, both backends improved under both
gap policies. The smaller change for portable banded REML warrants
caution with only three pairs. The [development samples](receipts/development.json)
record earlier individual changes separately from these paired runs.

3. **Reserve the complete REML factor.** At refinement level 5 on two 150-scan
   runs and rank 32, 8 MiB and 8 MiB minus 8 KiB both hold 90 exact factors in
   8,297,280 bytes. Attempts fell from 1,585 to 90 at the larger limit. The
   smaller limit still takes 90 attempts. [Banded
   reservation](../../crates/fmri-reg/src/reml_band.rs) sizes each Cholesky row
   before computing coefficients. An oversized candidate can be skipped without
   losing a narrower later factor. Accelerate preparation took 162.085 → 8.802
   ms at 8 MiB and 9.312 → 8.891 ms at the smaller limit.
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
| AR(1), complete | 0.04238 → 0.00058 | 2.920 → 0.114 | 3.357 → 0.365 | 3.950 → 1.161 |
| AR(1), restart | 0.04258 → 0.00092 | 2.760 → 0.113 | 2.937 → 0.347 | 3.687 → 1.104 |
| AR(1), preserve | 0.03908 → 0.00396 | 2.793 → 0.111 | 3.119 → 0.354 | 3.793 → 1.086 |
| AR(4), complete | 0.10492 → 0.00117 | 4.279 → 0.175 | 4.556 → 0.431 | 5.334 → 1.224 |
| AR(4), restart | 0.10283 → 0.00154 | 4.188 → 0.173 | 4.437 → 0.414 | 5.195 → 1.165 |
| AR(4), preserve | 0.10117 → 0.02421 | 4.108 → 0.901 | 4.411 → 1.178 | 5.096 → 1.871 |

5. **Use legal CBLAS leading dimensions and transpose flags.** Column windows
   start at column 20 in an 8,192-column source. The [layout
   check](../../crates/fmri-reg/src/backend.rs) rejects unsupported strides and
   unrepresentable dimensions before FFI. The analytic [Walsh
   checks](../../crates/fmri-reg/tests/speed_contracts.rs) include padding,
   reversed views and tails. The separate [Q transpose
   projection](receipts/projection.json) took 485.49 → 55.84 μs for 300 × 32 ×
   1,024. The Accelerate slice requested zero Rust allocator bytes.
   For all five Accelerate shapes, copying and then fitting was faster than
   fitting the slice directly. At width 1,024 the copy required 2,457,600
   extra bytes. Keep the direct path for borrowed views and leave copying
   optional.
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
| 300 × 32, shared | 4.202 → 3.143 | 1,426,144 → 881,120 | 340,340 → 283,188 | 2,898,080 → 1,993,952 |
| 300 × 32, distinct | 5.677 → 3.675 | 1,351,408 → 892,304 | 344,788 → 287,636 | 2,835,392 → 1,963,904 |
| 1200 × 8, shared | 4.091 → 3.308 | 3,148,560 → 1,575,072 | 608,894 → 373,566 | 6,598,112 → 2,883,104 |
| 1200 × 8, distinct | 4.534 → 3.014 | 2,914,704 → 1,453,920 | 626,590 → 391,262 | 6,402,656 → 2,818,208 |

Extra peak live bytes and retained bytes are measured above the session
baseline by the Rust allocator. Budget is the separate numerical reservation.
The representative matrix is reused for residuals. Ranks, pair counts
and residual df agree.

The [first pass](initial/README.md) accumulated the projection directly
into the observations. A subsequent
[Walsh regression test](../../crates/fmri-noise/src/selected_estimation.rs)
isolated this operation with an exactly orthonormal basis for all
512-periodic sequences of length 1,024. Equal spikes of 2⁶⁰ belong to
that space. Opposite unit impulses at rows 0 and 512 are orthogonal to it.
The old operation lost the unit residual at row 0. Each prediction now
finishes in separate storage before subtraction. All 3,072 residual
entries match exactly. The buffer holds at most 64 rows. This adds 32,768 bytes
to the first-pass budget for each of the 64-feature cases above.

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
| Design, grid and cache, ms | 23.35 | 18.17 |
| Fit, s | 0.697 | 0.546 |
| Wall, s | 0.974 | 0.915 |
| Peak RSS, MiB | 352.2 | 290.0 |
| Numeric cache, B | 14,854,248 | 13,115,816 |
| Fit throughput, features/s | 71,735 | 91,575 |

The resident runner reads 57.6 MB of staged f32 data and materializes
115.2 MB of selected f64 data. It holds the fitted records until
serialization. In the candidate, each worker reserves
`(2 × 288 + 32 + 1) × 1024 × 8` = 4,988,928 bytes of reusable numerical
buffers, plus up to 2,359,296 bytes of selected response. Search bookkeeping,
candidate factors, results, native scratch and allocator overhead also
contribute to RSS. The [reader](../../crates/fmri-reg/src/dataset.rs)
reserves the maximum read cost per worker before the first read.

### How much did the timings vary?

In the first pair, the candidate fit was faster but its wall time was longer. To check
the effect of run order, we added [nine pairs](receipts/repeats.json)
with the same binaries and inputs, starting with the candidate. Each
version went first six times. The table above uses the original three pairs. All entries below
show baseline → candidate.

| Pair | Ran first | Fit (s) | Wall (s) | Peak RSS (MiB) |
| ---: | --- | ---: | ---: | ---: |
| 1 | Baseline | 0.697 → 0.601 | 0.959 → 1.110 | 350.7 → 289.6 |
| 2 | Candidate | 0.935 → 0.546 | 1.337 → 0.915 | 352.2 → 290.0 |
| 3 | Baseline | 0.653 → 0.504 | 0.974 → 0.770 | 365.4 → 290.5 |
| 4 | Candidate | 0.633 → 0.411 | 0.911 → 0.693 | 350.7 → 290.3 |
| 5 | Baseline | 0.595 → 0.477 | 0.860 → 0.733 | 363.2 → 289.9 |
| 6 | Candidate | 0.570 → 0.452 | 0.845 → 0.718 | 370.3 → 291.0 |
| 7 | Baseline | 0.628 → 0.420 | 0.896 → 0.676 | 352.0 → 290.1 |
| 8 | Candidate | 0.606 → 0.472 | 0.868 → 0.732 | 363.0 → 290.9 |
| 9 | Baseline | 0.620 → 0.497 | 0.879 → 0.770 | 360.4 → 290.3 |
| 10 | Candidate | 0.573 → 0.455 | 0.836 → 0.716 | 357.4 → 290.5 |
| 11 | Baseline | 0.667 → 0.414 | 0.926 → 0.673 | 352.8 → 290.0 |
| 12 | Candidate | 0.618 → 0.415 | 0.868 → 0.663 | 355.5 → 291.1 |
| **First 3** | Median | 0.697 → 0.546 | 0.974 → 0.915 | 352.2 → 290.0 |
| **Next 9** | Median | 0.618 → 0.452 | 0.868 → 0.716 | 357.4 → 290.3 |
| **All 12** | Median | 0.624 → 0.463 | 0.888 → 0.725 | 356.5 → 290.3 |

The candidate took less time to fit and used less peak memory in
all 12 pairs. Wall time fell in 11 of the 12 pairs.
The numerical output hash for each version was stable across its 12 runs.
Every model choice agreed between versions. The largest scaled difference
across all pairs was 1.59e-13. The added pairs measure timing variation on
one shared machine and the same staged input.

### Reading and writing

In a separate [paired reader run](receipts/paths.json), streaming from
the original 300 rows produced exactly the same 50,000 records in order.
The reader used a 512 MiB working budget and passed each completed block
to the JSON sink. Peak RSS was 116.7 MiB versus 290.5 MiB resident,
with wall times of 0.970 and 1.093 s. The combined read, cache, fit
and sink stage took 0.691 s. Staging the 120 MB feature-major f64 file
from NIfTI and checking the selection took another 1.863 s once.

[Separate instrumented runs](receipts/io.json) measured median resident
read and decode times of 7.6 and 10.8 ms, respectively. Serializing
about 54 MB took 495.9 ms. The reader spent 160.5 ms across 49 reads
including layout conversion, with a maximum declared read cost of
2,523,136 bytes. Its sink took 581.9 ms including flush. These intervals
overlap other workers and are already included in wall time. The OS
file cache was uncontrolled. No output was synced to durable storage.

[AFNI before](receipts/before-afni.json) and [after](receipts/after-afni.json)
use the same data and design hashes. Each series has three trials with eight
OpenMP threads allowed and eight Rust workers. BLAS stays at one thread. In the
candidate series, the median AFNI setup, search and fit took 9.37 s and the
Rust design, cache and fit took 0.458 s. Median child RSS was 92.6 and 290.3
MiB, respectively. AFNI emits image files and Rust emits JSON. These are staged
comparisons of overlapping numerical outputs. Timed AFNI trials omit Rvar,
which is checked in a separate validation pass.

The [reader and contrast checks](receipts/paths.json) compare three alternating
resident/stream pairs and five retained-fit edit pairs. On a retained 300 × 32 fit with 1,024
features, 250 t tests took 92.35 → 97.46 ms and 250 joint F tests took 22.94 →
22.79 ms. These are medians of five warm batches per process followed by the
median over pairs. The t tests took longer in three of five pairs. These
measurements do not establish a speedup for repeated contrast edits.
Nilearn agreed on the first feature's statistic sums.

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
  byte for byte on each native backend for both shortcut experiments.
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
