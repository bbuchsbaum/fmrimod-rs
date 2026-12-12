# GLM numerical and resource checks

Use the same locked release toolchain, example source, features and thread
limits on the baseline `fc0473c5fc5d584a59c9e01ce024b252b2ac4414` and
candidate. Keep the historical qualification evidence unchanged. Use
`glm_probe` with each backend in a separate process. Run at least three
matched pairs, alternating order. Retain all first calls and the five warm
batch means per process. Compare the median of the per-process warm medians.
The allocator records calls and total requested bytes on the first call,
including reallocations. This measures allocation traffic, not peak storage.
Measure peak resident memory separately.

Check the binary f64 output for equal size, finiteness and agreement within
2e-8 times max(1, absolute reference) before interpreting timings. Require
the same selected grid points. The dedicated regression tests and independent
oracles have their own tighter bounds. A self-fit of the full-rank cosine
design must depart from identity by at most 2e-8. Include the original
operation order, both independent runs and both backends. Report numerical
failures separately from clock variation. Do not use timing as a unit test.

Use a single thread for BLAS, OpenMP and Rayon in microbenchmarks. Keep the
eight-worker, 50,000-feature comparison separate, preserving input, outputs,
thread settings, covariance cutoff and search. Report preparation, warm
fitting, input and output residence, worker storage, cache, process RSS and
I/O where measured. Keep conditional inference limits in
[the earlier qualification](../afni-reml/qualification/README.md).
