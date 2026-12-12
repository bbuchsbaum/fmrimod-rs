# A frequency chosen from the design before observing outcomes

On the 40 s block task in the [band study](BANDS.md), the largest
multiplier was needed for a pulse aliased to about .02523 Hz.
The task frequency is .025 Hz. A single poorly represented location
on the curve widened every interval. A [development check](peaks.py)
with [4610060,0] compared adding just one peak per band, adding
shoulders and adding only a training constraint. Adding a peak to
the fitting grid at the original nonzero weights reduced the maximum
inflation on that screen from about 11% to below 1%.

This is a new experiment informed by that finding. It leaves the
first comparison intact. No new confirmation targets have been used.
Fix the method, the changed design and the following checks before
drawing those targets.

## Adding a knot

For each band use the fixed GLS contrast influence vector a for
its zero-line background. For the corresponding decay time τ,
maximize a′ L(τ,f) a on 1,025 equally spaced frequencies in the
folded band. This is the contribution of a unit-strength oscillator
to the variance of that estimate. Use the first maximizing point.
If no existing frequency aliases to within .00001 Hz, add that
one frequency at the nonzero fitting amplitudes for that line.
No residuals, observed outcomes, true labels or calibration results
enter this selection. Keep the original anchors, including the
original zero-line components. Apply the same two-stage training
and [full continuous protection](BANDS.md) for every frequency,
including the added fitting frequencies and their amplitude paths.
The bound does not depend on finding the exact peak.

## Frozen comparisons

Use the earlier 40 s block design at TR 2 s and a second, unseen
30 s block design at TR 3 s. For the latter use 180 scans in one
run, a 15 s on and 15 s off block convolved with the same synthetic
HRF and normalized to maximum absolute amplitude one. Use the
original intercept, cosine and six independent simulated motion
regressors from designs.py. Generate nuisance first, then scatter
10% censoring with PCG64 [4620075,0]. Also omit the first four rows.
The added test changes both timing and sampling, with no target data.

Use one uniform-grid bank and two peak-augmented banks per design.
For each use 1,536 training and 1,024 independent protection directions.
Use [4620070, design index, bank index] with independent SeedSequence
children and pair bank zero across methods. Compare the discrete
and fully protected intervals from each bank, and known-shape Student
GLS. The primary comparison here is the two **fully protected**
methods. A good result with discrete lines alone gives no intermediate
frequency guarantee. The paired diagnostic bank and the new targets
are independent of the data that suggested the addition.

Generate 40,000 new outcomes per case in blocks of 2,048, seeds
[4620071, design index, row index]. Retain all 22 [previous truths](BANDS.md)
in the same order. Add seven cases of a 30% pulse with physical
frequency 1 + 1 / period + offset in Hz, with offsets −.009, −.004,
−.002, 0, .002, .004, .009. One Hz is an integer multiple of both
sampling rates. Cases on either side of task resonance check that
any improvement extends beyond one favorable location.

Report all rows. Use the same [per-case gates](VALIDATION.md).
For transfer require that both peak-augmented banks pass the coverage,
delivery and precision criteria on all 12 frequency checks (rows
5–16) and all seven task-centered checks (22–28) on **each** design.
Report controls and misses separately. This is an exploratory
simulation test of the mechanism, not external qualification.
