# Limiting excessive width across a continuous frequency range

The [task-peak comparison](ALIGNMENT.md) failed its transfer test.
The largest loss on the 40 s task was at a pulse fraction of .21 and
frequency 1.0341 Hz. Simple [exploratory power calculations](alias_pilot.py)
against a dozen alternative null frequencies did not exclude the
target. This left room to improve the estimator. Neither an upper
bound nor a development calculation demonstrates achievable power.

## Development and freeze

After the failed transfer, use [density.py](density.py) to explore
frequency spacing on the **folded** band. Use the oscillator decay
time to set a scale 1/(2πτ) in Hz. Check grid choices also at the
midpoints. Then compare the original mean squared width objective
with an objective charging for excessive width at the worst training
shape in [minwidth.py](minwidth.py). For these screens only, use
finite checkpoints and integrate the conditional noncentral Student
power by Gaussian quadrature for the residual length. These scores
reuse directions in development and do not protect a continuum.
Seeds are [4610090–92, design index]. Retain every result and
nonconvergence in the [development records](results/folded_pilot.json).

Choose unit spacing and ordinary likelihood weights. The .75-spacing
development fit on the 30 s design had an optimizer failure. Do not
choose another spacing, temperature or bank on the test data.
The remaining specifications are fixed before the next simulations.
This is a new, exploratory comparison. The earlier outcome stands.

## Two objectives on exactly the same support

Keep the [original controls and drift](VALIDATION.md) and
[separate continuous bands](BANDS.md). Use .286 ± .05 Hz for breathing
and 1.016 ± .075 Hz for pulse. For each oscillator project its frequency
interval onto the sampled cosine band. Divide that interval into the
fewest equal subintervals with spacing at most 1/(2πτ). Use all
boundaries as fitting frequencies, each at the original nonzero
amplitude knots. Include the two zero-line backgrounds only once each.
Add the maximum-amplitude frequency midpoints as training constraints
without adding their GLS estimators.

Use 2,048 training draws. With H the proposed half-width, sᵢ the
known-shape GLS SE including the fitted scale, and t the usual
Student cutoff, let Rᵢ = H/(t sᵢ). Train on all fitting shapes and
the added constraints. Impose the same training conditional risk
limit of .0475 per shape for each method. Keep the box [.35,3.5]
for z = q/t. Use the same interpolated Student probabilities during
training. Allow 500 iterations for the worst-width fit. The comparison
uses the original 125-iteration optimizer. Report a failure of either.
All final risk checks use direct Student probabilities.

- **Mean** minimizes mean(Rᵢ²) + .02 mean((z−1)²), as before.
- **Balanced** minimizes .8 maxᵢ mean(Rᵢ) + .2 mean(Rᵢ²) +
  .01 mean((z−1)²). Introduce a single variable above each shape's
  estimated mean width ratio. Minimize the resulting expression
  subject to the original risk constraints. The optimization changes
  the initial width rule. It does not confer coverage.

Calibrate each rule separately with 2,048 independent draws, at level
.048. Use the [proof for frequency bands](BANDS.md) with .001 allowance
for each of amplitude and frequency. Use [the original amplitude
subdivision](MATH.md) with that allowance. For each band use the
latent curvature K and step at most
sqrt(8 × .001 × (1−10⁻⁶)/(K sqrt(.05 × .95))).
Include every fitting shape and the end of every resulting cell.
Protect the entire drift path with amplitude allowance .001 as well.
No new model for simultaneous components is implied.

## Efficient paired calibration

The following identity saves most of the repeated projections.
For a frequency path with endpoints A and B draw two independent
Gaussian matrices U and V of their respective covariances. Then
Y(t) = √(1−t) U + √t V has covariance (1−t) A + t B at every
fraction t. For each fixed fitting shape, evaluate its GLS map at
the two endpoints. Its estimate is linear. If P is its whitened
residual map, the residual sum of squares at each target is

    (1−t) ‖PU‖² + t ‖PV‖² + 2√(t(1−t)) (PU)′PV.

Use that quadratic to evaluate all fitting likelihoods and widths,
and a direct fit for the true covariance along the path. At each
fixed t the calibration columns remain iid and independent of training
and the evaluated datasets. The joint draws across t need not be
independent. Check the paired implementation against fresh dense
fits using exactly the same generated outcomes before simulation.
Record the highest required inflation, number of nodes, maximum
interpolation allowances, optimizer diagnostics and time per bank.

## Evaluation

Use the two earlier block designs and one new schedule. The latter
is one run with 224 observations, TR 1 s, 14 s on and 14 s off,
the same HRF and maximum normalization as the 30 s task, with
the same fixed nuisance procedure and scattered 10% gaps, followed
by removing the first four rows. Seed its nuisance and censoring
with [4620103,2]. All designs use both methods on the same data.

Use two banks per design with SeedSequence children of [4620100,
design index, bank index] in order for learning, the first endpoint
and the second endpoint. Use the first calibration innovation source
for the individual fitting shapes. Generate 40,000 independent targets
per design and case with [4620101, design index, case index] and the
original 2,048-column blocks. Keep the first 29 cases in
[alignment order](ALIGNMENT.md), using each design's task period
in the seven task-centered cases. Add 16 new scenarios. For each
oscillator use eight equal strata of its full physical frequency band
and eight equal strata of its amplitude range. Draw one frequency per
stratum, then one amplitude per stratum, then randomly permute
amplitudes, with PCG64 [4620104, design index, oscillator index].
Breathing is first. These draws test intermediate conditions and
are independent of training and target series.

The primary question in this supplement concerns the 19 frequency
and task-centered checks on each of the first two schedules.
Require **both balanced banks** to satisfy the [same per-cell
coverage, delivery and precision criteria](VALIDATION.md) in every
one. Separately require success on all 16 new cases per design
and all 19 cases on the new schedule to claim transfer. Report
the full table of 45 cases × 3 designs, including the five original
examples and controls and the five outside-family stresses.
Distinguish any partial improvement from a pass. No subsequent
retuning on these results. No changes to the earlier acquisition test.
