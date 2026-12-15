# Bounded feature workers and scalar sums

The new opt-in `plan.fit_parallel(&cohort, 8, sink)` builds one private
Rayon pool per call, limits workers to the tile size and feature count,
and reserves numeric working memory before reading. Each worker has its
own reusable plan. The main thread reads and delivers contiguous blocks in
order. Shared-weight batch fits stay serial and reject multiple workers.
Allocation metadata, strings, stacks and retained source data are outside
the numeric scratch budget. The receipt includes the worker limit.

For a nonzero constant column, normalize weights by the largest precision,
sum centered responses with compensation, then explicitly compute residual
squares and the weighted derivative. The normalized triangular factor has
magnitude sqrt(sum of weights). The REML score uses the same one-dimensional
projection. Return to pivoted QR at normalized weight below 1e-4, nonnormal
variance scale or nonfinite arithmetic. No precision is floored or binned.
Successful scalar solves still count as factorizations. Covariate models
retain pivoted QR.

## Profile

Apple M3 Max, 30 × 10,000 synthetic independent features, block 2,048,
one contrast including SE, test, p and interval. Each entry is median ms
for three release calls after a separate allocation-counting warm-up. The
baseline was collected before changing the solver. Development profiles
may overlap native stress tests. Use S8 for controlled comparisons.

| Method | Original QR | Scalar path | Eight workers | Original → scalar allocations | Evaluations |
|---|---:|---:|---:|---:|---:|
| PM mean | 48.37 | 28.47 | 6.65 | 490924 → 60281 | 70136 |
| REML mean | 97.00 | 64.64 | 11.20 | 841034 → 60281 | 90083 |
| PM adjusted | 88.00 | 88.67 | 16.79 | 488462 → 488462 | 69734 |
| REML adjusted | 179.55 | 179.83 | 32.63 | 826953 → 826953 | 88518 |

Process peak RSS increased from 19.45 to 21.22 MB with eight workers.
[Check](check.py) reports throughput, iteration counts and allocations,
comparing boundary counts exactly and sampled outputs plus sums at 2e-8
absolute or relative. [SIMD sensitivity](simd.py) isolated the actual
scalar update, replacing only the one-element matrix with an array.
Five paired warm runs of 200k calls at n=100 gave 124 vs 139 ms median
with LLVM vectorization enabled vs disabled, identical checksums. Leave
compiler vectorization enabled. No architecture-specific dependency.

## Reproduce

Use this revision. To rebuild the earlier QR baseline copy the benchmark
example into an export of 260d4f2, replacing `.fit_parallel(&c, workers,`
with `.fit(&c,`. Use /usr/bin/time -l for peak RSS. The no-argument
benchmark is serial, and arguments 30 10000 8 run the parallel profile.
Add a fourth argument for the six-call PM-only S8 mode.

```sh
d=evidence/second-level/parallel
shasum -a 256 -c "$d/SHA256SUMS"
python3 "$d/check.py"
python3 "$d/simd.py"
cargo test --locked --release -p fmri-group
cargo build --locked --release -p fmri-group --example second_level_bench
/usr/bin/time -l target/release/examples/second_level_bench 30 10000 8
```

[Tests](../../../crates/fmri-group/tests/parallel_meta.rs) compare every field
including status, diagnostics, joint covariance and row identity across
tile sizes and worker counts for missing observations, extreme weights,
offsets and multiple estimators. The [development](../development/README.md)
R audit rerun with the optimized study binary and regenerated development
witnesses passed 140 checks at a maximum scaled error of 1.31e-8 or less.
