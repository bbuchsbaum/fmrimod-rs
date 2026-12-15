# Frozen ordinary-data comparisons

This file and the [43-cell matrix](results/matrix.json) precede target
generation and external outcomes. The candidate is [4d61f11](https://github.com/bbuchsbaum/fmrimod-rs/commit/4d61f119811b63f3d570cb3deb3b4bd564bd59bf).
Use its released-optimization example with all features, 64 MiB for the
REML factor cache, six workers and single-threaded BLAS. No method changes
on these outcomes. Any replacement needs new data or seeds for confirmation.
The [prior plan](PLAN.md) and the [original Wilson decision
rule](../inference-boundary/PROTOCOL.md) apply. No pooling away a failure.

## Synthetic confirmation

The estimand is one predeclared contrast of the fixed retained design.
The unit is one independently generated dataset. The proposed method uses
one target time series. It neither borrows neighbors nor sees the generating
law. Compare known covariance, the same selected estimate with its original
conditional Student interval, and the calibrated interval. In multi-run
cases also fit the slope separately in each run using a prespecified working
AR(.51) and calculate the ordinary t interval across run estimates with
runs minus one degrees of freedom. That reference is exact under independent
identically distributed Gaussian slope estimates. Unequal run precision,
shared drift or heterogeneous effects can invalidate that argument.

Use [designs.py](designs.py) and [confirm.py](confirm.py), with the
zero-based cell indices as written. PCG64 seed vectors are [3602111, i]
for nuisance and task design, [3602112, i] for outcomes and [3602113, i, b]
for independent calibration banks. Banks have 2,048 draws per shape.
Reuse the same outcomes across estimators and banks. Outcomes are disjoint
across cells. Report all banks. Bank zero is the lead estimate. The other
two are prespecified replications of the preparation. There is no selection
or averaging among banks. Since a bank changes only the correction table,
reapply the table to the same selected fits and cross-check the first fit.

* The 21 primary cells each use 20,000 datasets. They include the eight
  discovery designs and noise combinations with fresh draws, near
  cancellation, high persistence, and between-grid laws. Vary TR from
  0.5 to 3 s, run length from 3 to 20 min, and run count from one to
  eight. Include mixed, rapid and slow event designs, blocks and an FIR
  contrast. The synthetic nuisance columns model drift, motion-like paths,
  five additional correlated time series and periodic physiological terms.
  They are generated independently of outcomes. Use original acquisition
  times across censor gaps. The legacy cases reproduce the original design
  generator exactly, including two 20-scan runs in the short stress case.
* The 19 stress cases also use 20,000 independent datasets each, one bank
  per cell. These include spectra outside the grid, mixed time scales,
  oscillations, changing covariance and run scale, outliers and heavy
  tails. The delayed HRF and unmodeled task-locked signal cases evaluate
  error about the intended amplitude. A known covariance cannot fix a
  wrong mean. A known shape is a positive control only for Gaussian cases
  with a correctly specified mean.
* The three independent precision studies each use 200,000 datasets.
  Evaluate both 1% and 0.1% tails. Report two-sided Wilson intervals for
  each rejection proportion. Require the full Wilson intervals inside
  [0.008, 0.012] and [0.0007, 0.0013], respectively, across the known
  control and all three banks to claim that tail in that cell. These
  additional precision criteria are study choices. No tail promotion
  from the smaller panels.

For a 95% interval, the two-sided 95% Wilson limits for coverage conditional
on delivery must be inside [0.93, 0.97] and the Wilson upper failure bound
at most 0.01. Mean reported SE divided by empirical effect SD must be in
[0.95, 1.05]. For the primary claim require all banks and the positive
control to pass in that cell. Report counts, delivery, joint success, bias,
width, rates at all three levels, fitted noise selections and optimization
diagnostics. Use at least 20,000 replicates from the start in all cases,
including borderline cases. Keep all stress cases descriptive. Under the
correct mean, reuse the error distribution to compute power at 1, 2.8
and 4 oracle SD by translation equivariance. Report measured rejection
at the generated amplitude separately. These are pointwise simulations,
with no claim for a whole family, map, design class or real scanner.

## Public data

Use the [pinned sources](results/sources.json) and [sampling script](stage.py)
without inspecting outcome maps or dropping protocols. The 24 public UCLA
subjects each supply one 152-volume resting run. Use all 256 presampled
centers per subject. Treat the subject as the independent unit. Use each
subject's arithmetic mean, equally weighted between subjects, with 10,000
paired subject bootstrap resamples (seed 3602120) and percentile 95% limits.
Retain individual scalar summaries. No pixelwise binomial uncertainty.

* Exclude the first four volumes, nonfinite framewise displacement and
  displacement above 0.5 mm. Use a constant, cosine drift through 128 s,
  the six motion parameters and five released aCompCor series. Require at
  least 30 residual df and full rank. Report exclusions and missing data.
  Use percent change about each retained time mean. Exclude nonfinite or
  zero-mean responses and count all unavailable results.
* Use three pseudo-tasks independent of the images. Use 20 s on and 20 s
  off, a jittered slow train, and a randomized rapid contrast. Convolve
  with the fixed synthetic HRF. For the rapid contrast use paired events,
  one A and one B with a fair coin determining order in each pair. Include
  the common event column as a nuisance. The signed amplitudes are ±0.5.
  Use seed vectors [3602121, subject index, task index]. Add 0.5 times
  each task predictor as a separate, paired injection. Test that the
  coefficient increment, selected shape and uncertainty obey equivariance.
  Report rejection under the pseudo-task, width and response to injection.
  Absolute coverage on real scans remains unknown.
* Compare the same selected REML fits before and after calibration, using
  2,048 draws per candidate from [3602122, subject index, task index].
  Include local pooled likelihood as a sensitivity analysis if possible.
  For randomized labels additionally compare direct assignment-based
  inference using independent draws from the actual assignment law,
  keeping the original time series intact. This comparator is unavailable
  for a fixed schedule or unknown assignment mechanism.
* Use the pinned two BART runs of three people, separately, with the
  [earlier BART conventions](../real-multirun/README.md). Fit the pumps
  minus control-pumps coefficient, fixed SPMG1 impulses, run intercept,
  linear drift and six motion covariates. Compare signed effects, absolute
  differences, widths and standardized discrepancies in the same spatial
  locations. Use seeds [3602123, subject index, run number] for calibration.
  Three people support a descriptive check only. Run disagreement can
  include genuine changes in activation. Do not infer coverage or accuracy
  from repeatability.

Keep simulation and external reports separate. A passing simulated
scenario does not certify an unknown spectrum in a particular scan. Do
not use the selected shape as a label for the true generating regime.
