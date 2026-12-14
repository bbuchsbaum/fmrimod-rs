# Independent-subject REML

The scalar model uses the same retained rows and variance inputs as PM. Set
`MetaRegressionOptions.heterogeneity` to `HeterogeneityEstimator::Reml`.
The standard error and degrees-of-freedom policy are still explicit choices.
See [the caller contract](../../../docs/GROUP_META_REGRESSION.md).
The solver does not consume the repeated-measures covariance layout.

## Why compare more than the boundary score?

Let K have orthonormal columns spanning the orthogonal complement of X.
Write λ for the eigenvalues of K' diag(v) K, and z for K'y rotated into
that eigenbasis. Up to a constant, twice the negative restricted log
likelihood at t = τ² is

    f(t) = sum(log(λ + t) + z²/(λ + t)).
    f'(t) = T(t) - D(t)
    T(t) = sum(1/(λ + t)), D(t) = sum(z²/(λ + t)²).

The [R oracle](generate.R) uses this decomposition directly. Rust obtains
the same likelihood differences from scaled weighted QR. It obtains T from
the weighted residual trace and D from explicit residuals. For positive
D the logarithmic derivative of D/T equals the decay rate of T minus the
decay rate of D. Each decay rate is a weighted mean of reciprocals times
the exponent. Both decrease because each reciprocal shrinks and the
relative weight on large reciprocals falls. With a = min(v) and b = max(v),
all λ lie in [a,b]. Thus for t ≥ max(0,b−2a) the ratio can only decrease.

Below that cutoff the search excludes intervals on which T and D cannot
meet, uses endpoint bounds on both decay rates to isolate monotone branches
and bisects unresolved intervals. A crossing from D > T to D < T is a
candidate minimum. Compare the objective at each such candidate and zero.
A log-ratio Newton step stays within the bracket or falls back to bisection.
Equal variances use the residual mean square minus the sampling variance,
truncated at zero. Exhausted searches yield no estimate. Finite precision,
rank decisions and evaluation limits still apply.

For two paired groups with independent means, v = (0.01, 0.01, 1, 1)
and y = (0, 0, −3, 3), f'(0) = 83. Stopping at zero misses the better
minimum at 7.43921454. Multiplying the derivative by the positive
denominator yields 2t² − 14.99t + 0.83. This analytic test distinguishes
global comparison from a local boundary check.

## Reproduction

Run from the repository root on the S2 revision. The manifest pins the
original source and fixture bytes. Regenerating on a different R version
may change serialized metadata. Compare numbers before replacing fixtures.

```sh
shasum -a 256 -c evidence/second-level/reml/SHA256SUMS
Rscript --vanilla evidence/second-level/reml/generate.R
cargo test --release --locked -p fmri-group --lib --test reml
```

[The fixture](../../../crates/fmri-group/tests/fixtures/reml.json) includes
12 designs at n = 8, 30 and 100 with one or three predictors and two
residual scales. Generation requires the dense optimum, coefficients and
covariance to agree with metafor REML within 2e-8. Rust checks each at
response scales 1e-8, 1 and 1e8 after undoing units. The error limit is
2e-8 × (1 + |reference|), allowing optimizer stopping differences.
Objective differences must agree within 1e-8, and numerical first and
second derivatives within 1e-7 × (1 + |reference|) with step 1e-5.
Tests also exercise leverage, extreme precision, row permutation, a
response offset, missingness, rank loss and deliberate evaluation exhaustion.
This verifies these numerical cases only. Statistical calibration and
comparative speed belong to S7 and S8.
