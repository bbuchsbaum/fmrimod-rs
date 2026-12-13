# Candidate lock for the temporal covariance comparison

This is the second lock specified by the [protocol](PROTOCOL.md). The
[implementation](https://github.com/bbuchsbaum/fmrimod-rs/commit/57ec76f)
and [development results](results/development.json) precede this decision.
No qualification, calibration, transfer, or public prediction score has been
examined. Native programs are already running on the locked inputs. Public
staging has been checked for file integrity, geometry and numerical support.

## Choice

The single candidate is `adaptive`, implemented in
[local_spectrum.rs](../../crates/fmri-reg/src/local_spectrum.rs).
Use the same parameters for every acquisition and dataset. Use only one
complete, regularly sampled run at a time. No shape labels, noise fractions,
test signals, baseline intensities as covariates or held-out runs are inputs.
The library covers white, signed AR(1), ARMA(1,1), exponential mixtures,
power-law backgrounds and damped oscillations across the whole sampled
frequency grid. It does overlap the classes deliberately included in the
simulator. The public comparison and transfer experiments matter for that
reason. It is a spatially adaptive covariance estimator with AR prediction,
not a claim to have found the true AR order.

1. Project off the retained design. Normalize each residual vector separately.
   For initialization use lags 1–18 divided by the square root of lag. Average
   85% from neighbors with a Gaussian kernel of standard deviation 2.4 mm and
   radius 6.48 mm. Exclude the target from the neighbor kernel. Seed at the
   observation nearest the mean, then use farthest-point sampling. Use at most
   18 components, six Lloyd updates and five alternating shape/assignment steps.
2. For each component pool the squared DCT coordinates with the current
   assignment and inverse restricted residual energy weights. Profile out
   scale and average the finite library using its prior and one tenth of
   the pooled log likelihood. Weight each frequency by its retained leverage
   and calculate its expected energy after design projection. This is a
   composite likelihood. Neighboring voxels and DCT frequencies are dependent.
3. Solve the short-lag projection equations for discrepancies from the
   fitted shape at lags 0–13. Taper by exp(−1.5 (lag/14)²) and multiply
   by mass/(mass+20), where mass sums the assignment weights. Halve the
   correction if necessary for a positive definite result after reserving
   5% of the base covariance. Normalize to unit diagonal.
4. For each voxel use the exact Gaussian residual-direction likelihood
   for each shape. Add 1.25 times the log of the mixture of local (70%)
   and global (30%) assignment frequencies with a 1e−8 floor added.
   Use normalized weights to average the final correlation sequences.
   Fit GLS with the full correlation. Treat the Student interval as
   conditional on the fitted shape.

Development included exploratory positive-basis fits, AR regularization,
DCT or Fourier spectra, clustering and likelihood weighting, correction
strength, spatial weight, component count and iteration count. The choice
favored lower autocorrelation and prediction error across both designs with
limited complexity. The recorded development comparison covers 25 fresh
development maps per acquisition, indices 100–124. Its role is selection.
Short runs, shared shapes, classification uncertainty, gaps and the possibility
that a design removes an entire component are limitations.

## Other estimators

- `REML` is the prespecified Rust peer, the existing exact stationary
  voxelwise search at level 3 with 0.8 bounds and nonnegative AR and lag one.
  The secondary `REML-wide` uses level 4 with signed AR/MA up to 0.98/0.90.
- `voxel-AR6`, `local-AR1` and `local-AR6` use lag budget round(32/TR)
  clamped to [8,18]. The local AR variants include the center in the same
  spatial kernel. Check corrected variance after pooling. A single invalid
  neighborhood does not invalidate the others. Use stationary startup.
- `FAST-Rust` uses the exponential-polynomial dictionary, white term,
  residual normalization, and ridge and log-determinant penalties of 0.01.
  A verification map exposed a singular boundary in the earlier fit with
  only a ridge. The new objective was independently optimized in R.
  A slow acquisition also exposed negative individual corrected variances.
  Strict fits still reject those. These were verification-only changes.
- Secondary comparisons use one component (`shared-shape`), empty neighbor
  lists (`nonspatial`, still learns across the volume), and no short-lag
  correction (`library`). None can replace the primary candidate.
- [earlier.py](earlier.py) compares the original 106-shape selected fit with
  and without directional calibration, the 19-shape interval envelope and
  the fixed and population physiological families. These are inference
  comparisons on the two primary designs and descriptive public sham tests.
  Use one preparation per design, the previous budgets and seeds derived from
  5126000, the design index (100 plus person index on public scans), and
  the procedure index (0, 1, 2). No second-run or calibration-map tuning.
  The fixed and envelope families include some exact simulated noise laws.
  No assignment inversion is applicable to these fixed schedules.

## Decisions

[metrics.py](metrics.py) defines the numerical scores. Average within each
independent map. Report the primary combined difference (candidate minus
peer) using equal acquisition weights and Welch limits. Also report each
acquisition, each regime and location, prediction losses, empirical missingness
and unit loss for missing ACFs. Primary comparisons use paired common targets
and a sensitivity analysis penalizing failures. Use two-sided 95% and 99%
intervals (five comparisons per endpoint) with independent map or participant
units. For a lead require all five simultaneous upper bounds below zero on
the primary score and **on each public dataset**. Require comparison support
on every participant. No conclusion about all packages, spatial thresholding
or other versions follows. The separate transfer acquisitions are descriptive.

For nominal 95% coverage check both null and active targets against the
protocol. Report every cell. Use a two-sided t interval on paired map
differences in detection, with failures treated as no detection. Flag where
the upper 95% limit of the known-shape power advantage exceeds 10 points.
Also report width relative to known GLS. The size-matched power diagnostic
uses the higher empirical 95th percentile of absolute midpoint/half-width
among delivered null intervals in the independent calibration stream. This
is equivalent to calibrating absolute t when the nominal multiplier is
constant, and accommodates varying SPM degrees of freedom and asymmetric
envelopes. Show achieved rejection with it. No empirical multiplier is used
to construct the nominal intervals or recommended for real analyses.

Use all 54 locked pairs. Pick up to 512 central target coordinates without
replacement by seed [5127000, person index] before looking at either run's
outcomes. Apply a common image offset only if needed for positive baseline
intensity and record it. Use the six motion columns of each run and the same
28 s sham period at TR 1, 40 s at TR 3. Fit the full SPM image pipeline for
these scans. Train only on the first run. Never substitute a white model
for an invalid prediction. Report paired scores on common locations with
participant weights and all failure counts. Training-run sham rejection
rates are descriptive, with no interpretation as verified false positive rates.

The [manifest](results/candidate.json) binds code, earlier procedures and
the actual executable hashes. [The runner](rust_batch.py) checks this lock
before qualification. Changes to pipeline mechanics required after the lock
must be disclosed with input hashes, cause and any affected comparison.
