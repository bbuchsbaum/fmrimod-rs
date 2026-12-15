# Simultaneous drift, respiration and pulse

The primary fixed template missed the two simultaneous-mixture stresses
on the original slow design. Allowing a single line to move within a
band still missed one of them. This new, exploratory study asks whether
a **sum** of components changes the answer. It uses fresh outcomes.
The study retains all [earlier](VALIDATION.md) and [frequency-band](BANDS.md)
decisions.

## New assumption and reason

Let B = .6 W + .4 S(4), using the independent, exponential and periodic
components in [VALIDATION.md](VALIDATION.md). Assume a covariance
proportional to

    B + u S(50) + v L(12,.286) + w L(18,1.016).

The three coefficients are **variance relative to the background**.
Use 0 ≤ u ≤ .25, 0 ≤ v ≤ .50 and 0 ≤ w ≤ .35. Divide by
1 + u + v + w for unit marginal variance. The same common scale
is estimated for all retained observations. The maxima cover ratios
suggested by the earlier composite stresses. They are sensitivity
assumptions chosen after seeing those failures. The frequencies,
short background and three time constants are fixed. The separate
frequency-band result cannot be applied simultaneously with this one.

Retain the fixed template's fitting knots and continuous amplitude
paths. Add the 3 × 3 × 3 lattice using zero, half the maximum and the
maximum on each new axis, omitting the duplicate all-zero background.
Use the identical profile-weighted estimator. Train with 1,536 draws
and a .0455 preliminary tail target. Use a separate bank of 1,024
draws and a .046 endpoint level. Use SeedSequence children of
[4620060, design index]. Keep both the discrete lattice plus original
paths and the continuous box as nested calibrations of **one** fit.
The default output of this research experiment uses the full box.

## A uniform three-dimensional check

For one nonnegative component A the covariance is B + x A. At a
left endpoint a, the eigenvalues of its normalized derivative are
λ/(1+aλ), where λ are the nonnegative generalized eigenvalues
of A against B. Their absolute values are nonincreasing, so the
left endpoint bounds curvature throughout the cell. Adding the
remaining two independent Gaussian components at any fixed weights
is an observation map independent of x. By conditional expectation
as in [the frequency argument](BANDS.md), it cannot increase the
normalized second derivative norm. The same one-dimensional bound
therefore works everywhere on that axis. Do not rescale individual
endpoints before adding other components.

Allocate .004/3 to each axis. Pick successive steps ℓ so that
K(a) ℓ² sqrt(.05 × .95) / 8 ≤ (.004/3)(1−10⁻⁶), using the
[affine curvature formula](MATH.md). Calibrate the corners of every
resulting cell. Starting from level .046 at these vertices, interpolate
along one axis, then a second, then the third. At each step use the
rescaled-rule argument at its new level with the conservative .05
variance factor. This protects the entire box in exact arithmetic.
It does not imply that the actual spectrum belongs to it.

## Frozen evaluation

Use the white, faster, event, cardiac and respiratory geometries, in
that order. Check each case on each design. Generate 40,000 independent
datasets per row in columns of 2,048 with [4620061, design index,
row index] and compare against the original fixed template with
[4620062, design index], and true-shape GLS on the same targets.
Use the [paired acceptance checks](VALIDATION.md) throughout.
This is a one-bank supplementary comparison. Preserve all failures.

| Row | Truth |
|---|---|
| 0–5 | Original slow, respiratory and cardiac examples, white, AR(.4) and AR(.95) |
| 6–10 | (u,v,w) equal (.25,.50,.35), (.125,.25,.175), (.11,.46,.28), (.24,.46,.30), (.04,.10,.23) |
| 11–13 | (.22,.09,.06), (.08,.38,.07), (.14,.12,.34) |
| 14–17 | Earlier combined, combined2, white_slow and white_both stresses from panel.py |
| 18–20 | (.11,.46,.28) with frequencies (.274,1.039), (.236,.941), (.336,1.091) Hz |
| 21–22 | (.40,.50,.35) and the original slow mixture with 60% long variance and a 2.75 s short component |

The two earlier composite stresses are still outside the exact box
because at least one background component differs. Treat them as
repeat tests of the mechanism used to design the new model.
Use fresh in-box mixtures to evaluate interpolation. The altered
frequencies distinguish sensitivity to incorrect centers from
sensitivity to the presence of simultaneous components.
