# fmri-reg

Reusable mass-univariate OLS/GLS factorization, contrasts, uncertainty, and
bounded block execution. Rust imports use `fmri_reg`.

Prepare a model once and fit multiple response blocks. `LinearModel` and
`GlsModel` separate model preparation from fitting; named output specifications
retain only the estimates and covariance required by downstream consumers.
See [output contracts](OUTPUTS.md) and [the workspace example](../../README.md).

Features are `dataset` for typed data adapters and `accelerate` for the optional
macOS system backend. Both are off by default. `fmrimod` enables `dataset` and
provides the identified analysis/session layer above these numeric solvers.

```sh
cargo test -p fmri-reg --all-features
cargo run -p fmri-reg --features dataset --example selected_arp
```

## Estimate temporal noise in a spatial field

The [spatial example](examples/spatial_noise.rs) fits two regions with
different persistence. It keeps each effect at the original voxel.
`TemporalDesign` uses one retained design space throughout the fit.
Supply retained rows in time order and voxel coordinates in column order.

- `spatial::SpatialAr` estimates a stationary AR(p) shape for each
  neighborhood. Supply an explicit order, lag budget and gap policy.
- `components::FastDesign` estimates one pooled shape from exponential
  covariance components. Use a group of features for which sharing a
  shape makes sense.
- `local_spectrum::LocalSpectrum` learns a set of covariance shapes from
  one contiguous run. It weights the shapes per voxel and can return an
  AR predictor of a specified order for that fitted correlation.

```sh
cargo run --release -p fmri-reg --example spatial_noise
cargo run --release -p fmrimod --example pooling
```

The second example uses the optional [within-run choice of pooling
method](../fmrimod/src/pooling.rs). All four procedures report uncertainty
conditional on the estimated covariance. See the [matched comparison](../../evidence/ar-comparison/README.md)
for prediction, pointwise coverage, power and the conditions that failed.

Performance evidence and numerical tradeoffs are documented in
[PERFORMANCE.md](PERFORMANCE.md), [ALGEBRA.md](ALGEBRA.md), and
[HILL_CLIMB.md](HILL_CLIMB.md). Raw historical artifacts are indexed under
[evidence](../../evidence/README.md).

License: MIT OR Apache-2.0; both license texts are included here. The optional
data dependency retains its own GPL-3.0-or-later declaration.
