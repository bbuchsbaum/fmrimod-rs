# Standalone first-level contrast maps

This replay uses one synthetic 24-frame run, a −2 s GO impulse, censoring of
original scan index 5, and specified stationary AR(1) with coefficient 0.3.
The four-voxel grid contains two valid fitted voxels, an in-support voxel with
an all-zero time series, and one excluded voxel. The support list is deliberately
out of spatial order. The affine rotates the x and y axes and includes translation.
The full design has ten independent columns and the fit has 13 residual
degrees of freedom.

The [original receipt](receipt.json) used NumPy 2.4.3 and NiBabel 5.3.2
with the pre-merge sources. The [integration replay](merged.json) used
NumPy 2.5.5 and NiBabel 5.5.0. Both use the tolerances below.
Use a fresh scratch directory. The Rust
example moves the **generated fixture's** BOLD file aside after the first fit.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python evidence/first-level-maps/check.py prepare /path/to/new-fixture
cargo run --release --locked -p fmrimod --features nifti --example first_level_maps -- \
    /path/to/new-fixture maps /path/to/new-result
python evidence/first-level-maps/check.py verify /path/to/new-fixture /path/to/new-result
```

The verifier reuses the analytic event regressors and dense covariance/QR fit
from the [stop-signal reference](../real-workflow/check.py). It recomputes the
covariance using original scan distances, solves both contrasts independently,
and separately computes their variance factors from the GLS information matrix.
NiBabel checks each exported layer's affine and placement, explicit analysis
support and statistic validity, t intent, and residual degrees of freedom. It
checks the original retained indices and the exact contrast weights against the
fit receipt. The second contrast has to complete with the admitted source path
unavailable, with zero reads, preparations, or retained-fit builds. The example
also runs the voxel-free diagnostics with the source unavailable.
The receipt lists source reads first, followed by model preparations,
retained-fit builds, and model reuses.

The design uses a combined absolute and relative tolerance of `1e-12`
in f64. Map values and variance factors use `5e-10` to allow for
different GLS factorizations on this small design. The verifier requires both
valid voxels to have comfortably positive contrast variance. The zero time
series and both masks use exact tests. Both receipts list measured errors
and input, source, and output hashes. The cancellation measurements below
belong to the original receipt.

## Cancellation measurement

Use a separate, full-size synthetic workload. The generator produces a gzip
NIfTI with 240 frames on a 64 × 64 × 32 grid, 81,920 supported voxels, and a
ten-column design. Each run uses the resident executor, one worker, and
2,048-feature fitting blocks. A timer requests cancellation roughly 10 ms
after dispatch of either the load batch or the fit batch. The benchmark checks
which progress callback observed the request and records the time until
`run_with_progress` returns.

```sh
python evidence/first-level-maps/check.py prepare-benchmark /path/to/new-large-fixture
cargo build --release --locked -p fmrimod --features nifti --example first_level_maps
for trial in 1 2 3; do
    for phase in loading fitting; do
        python evidence/first-level-maps/check.py benchmark /path/to/new-large-fixture \
            target/release/examples/first_level_maps "$phase"
    done
done
```

The timing receipt records each fresh process, the launch delay, progress
checkpoint, request-to-return time, and maximum RSS from `getrusage`. The
load batch includes SHA-256 source verification and gzip decoding.
File cache state is uncontrolled. This workload establishes observed latency
for the measured load and fit batches on one machine. Cancellation remains
cooperative at progress checkpoints.
