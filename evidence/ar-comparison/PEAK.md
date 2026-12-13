# A design-based check for noise near the task frequency

This is a follow-up to the first 40 s simulation. The population
[physiological interval](../physiology-inference/MATH.md) missed the
coverage criterion at all three locations with a damped oscillation
close to the task. A separate control tests one response to that failure.
The method is motivated by the observed failure. It cannot strengthen
any of the [original tests](PROTOCOL.md) or certify the adaptive estimator.

## Preselect the frequency without outcomes

For a specified contrast c and full-rank design X let g = X (X'X)⁻¹ c.
The OLS contrast is g'y. A unit-variance damped oscillation with
frequency f contributes g' L(f) g to its variance, where L has entries
exp(−|tᵢ−tⱼ| / 18) cos(2π f (tᵢ−tⱼ)) and time is in seconds.
Maximize that expression over the nonnegative frequencies of an
8,192-point Fourier transform through Nyquist. Take the first maximum.
Use [an independent R calculation](peak.R) to check the frequency
and variance for all four complete designs.

The control, `population`, is the original set of drift, breathing,
pulse and background components. The alternative, `with-peak`, adds
a path to that set. At the chosen frequency combine 0–30% L with a
background of equal parts white noise and a 5 s exponential. Include
15% and 30% as fitting knots and use the original continuous-amplitude
calibration for the entire path. No target data select the frequency.
This protects a model of noise **at one frequency**. It assumes neither
that a physiological measurement is available nor that all possible
frequencies are covered. Treat the amplitude and time constant as
sensitivity assumptions.

## Frozen extension

- Use [peak.py](peak.py) and the unchanged physiological optimizer.
  Use two training and calibration banks per design. Each bank shares
  innovations across both rules. Use 1,536 training and 2,048 calibration
  draws, seeded by independent children of [5132162, design index, bank].
  Assess both banks against the same test data without choosing a seed.
- Test the two primary block schedules, event and slow transfer schedules
  in this order. For each, use all nine original laws in their original
  order, then 20% and 30% at the chosen peak, 30% displaced by .006 Hz,
  a 45% 36 s component at the peak, and an additive mixture of 75% of
  the 30% peak model with 25% of the 60% drift model. The last three
  are stress cases beyond the stated path. The 20% case lies between
  fitting knots. Include the original near-task law as generated.
- Use 40,000 new independent Gaussian series per law and design,
  seed [5132163, design index, law index] in columns of 2,000. Calibrate
  no parameter on these series. No spatial sample enters the analysis.
  Compare against GLS with known shape and estimated scale. Translate
  by 1, 2.8 and 4 known-GLS standard deviations for power. Verify
  translation and positive scaling by direct fits.
- Apply the [previous precision and coverage criteria](../physiology-inference/PLAN.md)
  separately per case. Require both conditional and joint 95% Wilson
  coverage limits inside 93–97%, failure upper bound at most 1%, and a
  passing known-shape control in both banks. Require the upper paired
  95% limits for width ratio and power loss at 2.8 SD to be at most
  1.25 and .10. Include results for both banks, bias, detection changes
  and extra width on other laws. No standard error or general coverage
  recommendation follows from this experiment.
