# Frozen validation of the physiological interval

This follows [the prescreen plan](PLAN.md), [external rules](PUBLIC.md)
and development at 5b044bf. The separate [first power study](POWER.md)
has already run. No held-out target simulations or public pseudo-task
fits have run. Freeze these decisions before those outcomes.

## Methods

The candidate is [Prepared](interval.py) in fixed mode. Apply
[continuous amplitude protection](MATH.md) with 1,536 training and
2,048 independent calibration draws at each shape, shared innovations
across shapes and a single fitted rule per design and bank. Endpoints
are calibrated at .0485. Compare every method on the same targets.
Never pass truth labels to the fit. Do not select a method after seeing
a target's residuals.

Use white noise and the six [ARMA controls](physical.py), two
[log-spaced multiscale backgrounds](../ordinary-inference/broader.py)
and the following union of paths. S(t) denotes exp(−|lag in seconds|/t),
W denotes identity, and L(t,f) is S(t) times the cosine at f Hz.
Set between-run covariance to zero. All amplitudes are fractions of
the marginal noise variance.

| Path | Covariance | Amplitude | Fitting knots |
|---|---|---|---|
| Drift | (1−w)S(3) + w S(50) | 0 to .60 | 0, .15, .30, .40, .60 |
| Breathing | (1−w)(.6W + .4S(4)) + w L(12,b) | 0 to .40 | 0, .12, .25, .40 |
| Pulse | (1−w)(.5W + .5S(5)) + w L(18,h) | 0 to .30 | 0, .15, .30 |

Set b = .286 and h = 1.016 Hz in fixed mode for direct comparison
with the earlier failures. These values are deliberately aligned with
the synthetic benchmarks. They are not independent measurements of
typical BOLD frequencies. Use the same frequencies under all truths.
Include the following comparisons as specified in [panel.py](panel.py).

- **population** uses seven respiratory and six cardiac frequencies
  from [physical.py](physical.py), discrete with continuous amplitude
  along each one. Compare against the fixed template and actual errors
  in frequency, even when both miss.
- **no_lines** removes both periodic paths. **cap45** reduces the
  drift maximum to .45 with proportionally spaced knots. **wider**
  adds two backgrounds with a white component and slow time constants
  of 60 and 90 s. Retain the original errors on those backgrounds.
- **earlier** applies the new construction to exactly the old 19 shapes
  as a finite list, keeping the same margin, without a continuum claim.
  Compare to the original [likelihood-allocated hull](../ordinary-inference/finite.py)
  on those 19 shapes and on just the new fixed knots. Each hull only
  protects a finite list. Compare to the compiled directional method
  using 2,048 innovations. Include these reference fits on both
  primary designs for the two main failures and the five controls.
- Every cell includes Student GLS using the true covariance shape
  and estimating a common residual scale. Test all cases in panel.py,
  including altered amplitudes, time constants, aliasing, simultaneous
  components and changes within the observation period.

## Decision

The two co-primary cases are the original two-run slow sinusoid with
40% long drift and the fast-sampled mixed task with 25% respiratory
noise. Preserve their designs byte-for-byte. Do not pool results or
declare a common solution if either fails. Report controls separately
and require the same criteria for any additional case recommended.
For design sensitivity use a fourfold faster sine on the original
rows, four or eight independent runs repeating the original waveform
and gaps with separate run intercepts and a shared effect, and the
existing event design. The altered schedules change the estimand or
acquisition requirements. Evaluate at standardized effects. Also report
power at the **same absolute effect** of 2.8 times the original GLS SD
under 40% drift across these designs.

Use 40,000 independent Gaussian datasets per design and law, generated
in columns of at most 2,048 with PCG64 [4620001, design index, law
index within design] in [panel order](panel.py). Use independent
SeedSequence children of [4620002, design index, bank index] for the
two phases of fitting and the same innovation sources across methods.
Use banks 0 and 1 for fixed mode, and bank 0 for diagnostic methods.
Use [4620003, design index] for the compiled comparison. Indices are
zero-based. Refit no rule based on a test result. Count reanalysis
twice only as a check on calibration variability, never as additional
independent observations. Apply the original [criteria](PLAN.md) to
each bank. A case for fixed mode must pass both.

Use two-sided 95% Wilson intervals for failures and conditional
coverage. Report joint coverage per attempt, bias, SD, mean reported
SE divided by empirical SD when defined, width and rejections at
1, 2.8 and 4 true GLS SD. Obtain alternatives by translation, verified
by actual refits. For the width ratio R use paired influence values
(width − R × oracle width) / mean(oracle width). For power loss use
oracle rejection minus procedure rejection at 2.8 SD. Use estimates
plus or minus 1.959964 times the empirical SD of each influence or
difference divided by the square root of the paired sample count.
Use shared successful targets for both comparisons. Report delivery
separately and require a passing known-shape control. No SE criterion
for direct intervals. No qualification based on rejection gains from
undercoverage. These limits measure per-cell simulation uncertainty,
without a simultaneous familywise claim.

## External checks

Use all [frozen paired scans](results/staged.json) and
[processing rules](PUBLIC.md). Compare fixed, population and the
individually informed fixed mode using only session 1 measurements.
Include the 19-law hull, compiled directional fit and, for the
randomized predictor, assignment inversion. Use [4620023, index,
task index] for training and calibration and [4620024, index, task
index] for directional fitting. Task index 0 is block, 1 randomized.
Compare paired participant differences against fixed mode. Record
agreement of the injected effect, endpoints and widths, and absolute
session-to-session frequency errors before and after sampling.
Bootstrapped intervals only describe this cohort and pipeline.

## Separate wider-null power sensitivity

The earlier bound was too close to decide the ten-point question.
After development including [4610008,0], fix a **different** null
with .4 S(2.75) + .6 S(50). Keep the alternative at .6 S(3) + .4 S(50)
and all other assumptions of [POWER.md](POWER.md). Use K = 3.82,
4,000,000 fresh independent directions and PCG64 [4620030,1] in
[sensitivity.py](sensitivity.py). Use a separate one-sided 99.9%
Hoeffding upper limit. This is a bound for tests required to protect
this wider null. It cannot settle the narrower original question or
a test given an informative independent measurement of drift.
