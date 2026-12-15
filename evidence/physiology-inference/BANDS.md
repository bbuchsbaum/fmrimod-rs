# Supplementary continuous frequency ranges

The primary comparison in [VALIDATION.md](VALIDATION.md) has been
launched. This question is separate and exploratory. The 32 paired
recordings show absolute session-to-session changes with medians
.0125 Hz for respiration and .025 Hz for pulse. The corresponding
90th percentiles are .05 and .07375 Hz. These are descriptions of the
selected peripheral recordings. They do not measure BOLD covariance,
establish future limits, or validate a new method on these people.
Use them to set a **new** synthetic sensitivity analysis. Do not refit
the public data, amend the fixed rules or reuse the primary simulations.

## Freeze before evaluating fresh targets

1. Keep the drift path, seven ARMA controls, two multiscale backgrounds,
   respiratory and pulse covariance definitions and amplitude limits.
   Protect every variance fraction for every frequency inside a band,
   separately for the respiratory and pulse paths. A mixture of both
   lines simultaneously is a stress. Center both bands on the original
   benchmark frequencies (.286 and 1.016 Hz). Use exactly one common
   preliminary fit, including all seven controls, both multiscale
   shapes, five drift knots and the two zero-line backgrounds,
   respiratory frequencies spaced .0125 Hz from −.05 through +.05 and
   pulse frequencies spaced .025 Hz from −.075 through +.075 relative
   to their centers, with the original nonzero amplitude knots.
2. Compare calibration for (i) those discrete frequency lines at all
   amplitudes, (ii) continuous bands of ±.0125 and ±.025 Hz and
   (iii) continuous bands of ±.05 and ±.075 Hz. Retain the discrete
   lines also in both continuous models. Use the same training and
   calibration draws and same nominal cutoff for all three to isolate
   the additional protection cost. Require nested calibration sets.
   Check the three primary acquisition geometries named white,
   respiratory and cardiac, in that order. Use 1,536 training and
   1,024 independent calibration directions, two SeedSequence
   children of [4620040, design index]. Fit preliminary widths at .0455,
   calibrate at .046, reserving .002 each for amplitude and frequency.
   This is a single-bank exploratory check. Report computational cost.
3. Use new targets with PCG64 [4620041, design index, row index],
   40,000 columns per row, in blocks of 2,048. Compare the fixed
   template with seed [4620042, design index], the three new methods
   and the exact shape on identical data. Keep [the same coverage,
   delivery and paired precision checks](PLAN.md). Use these ordered
   truths on **every** design, with indices starting at zero.

| Row | Truth |
|---|---|
| 0–4 | 40% slow drift, original 25% respiratory and 30% pulse mixtures, white noise, AR(.4) |
| 5–8 | Breathing (fraction, Hz) at (.33,.2751), (.18,.2943), (.37,.2437), (.30,.3303) |
| 9–12 | Pulse at (.27,.9973), (.21,1.0341), (.28,.9509), (.25,1.0797) |
| 13–16 | Breathing at (.40,.236), (.40,.336) and pulse at (.30,.941), (.30,1.091) |
| 17–21 | Outside the band at (.32,.364) for breathing and (.27,1.123) for pulse, the combined and white-plus-slow stresses from panel.py, and the 2.75-second short time scale at 60% slow drift |

The supplemental family has its own precision costs. It cannot earn a
general nominal interval recommendation from one bank or extend the
primary protocol. Keep all failures and the individual records.

## Frequency interpolation argument

Follow the [amplitude derivation](MATH.md). When V is smooth in
frequency, put D = V^(−1/2) V′ V^(−1/2), E = V^(−1/2) V″ V^(−1/2).
Differentiating the density twice adds a second-order Gaussian
polynomial, (z′ E z − tr E)/2 with z standard normal, to the
fourth-order term for an affine path. They are orthogonal by Gaussian
integration. Thus the squared norm of the normalized density derivative is

    K² = ½ tr(D²)² + tr(D⁴) + ½ tr(E²).

This norm must be bounded **throughout** each frequency interval.
For a path V(w,f) = (1−w) B + w L(f), 0 ≤ w ≤ W, use a two-channel
latent process. Let S be the damped line's exponential correlation
without modulation, in the retained time order. A lower bound b on
the smallest eigenvalue of B is its white fraction. Set
η = (1−W)b/W. Start with two independent copies of covariance S + ηI.
At each time rotate the two channels by 2π f t. Multiply the first
channel by sqrt(w) and add independent noise of covariance
(1−w) B − w ηI. This is positive semidefinite by construction. The
observed covariance is precisely V(w,f). For fixed w the observation
map after rotation is independent of f. The observed normalized
second density derivative is the conditional expectation of the
latent one, so its squared norm cannot increase.

Frequency translation is an orthogonal change of basis on the latent
pair. Its K is therefore constant. At frequency zero take the Hermitian
generalized eigenvalues d and e of i2π Δ ⊙ S and −(2π Δ)² ⊙ S,
respectively, against S + ηI. Here Δ is signed elapsed time in seconds,
⊙ is elementwise multiplication and the square of Δ is elementwise.
The real two-channel representation duplicates each eigenvalue, giving

    K_lat² = 2 (Σ d²)² + 2 Σ d⁴ + Σ e².

For a frequency cell of full length ℓ, the interpolation allowance is
sqrt(.05 × .95) K_lat ℓ² / 8. Use an additional numerical margin of
10⁻⁶. Cosine on a regular sampling lattice is invariant under sign
and integer multiples of 1/TR. Fold the interval exactly at Nyquist
boundaries to avoid redundant cells. Never compress gaps.

First apply the amplitude bound at each frequency boundary, with
endpoint risk at most .046 and amplitude interpolation allowance .002.
This gives risk at most .048 for **each** amplitude there. Then apply
the frequency bound at that amplitude with allowance .002. Apply the
rescaled-rule contradiction in MATH.md separately for each step. This
gives risk at most .05 throughout the rectangle, marginal over the
independent calibration. No mixed derivative is required. The result
does not cover a misspecified damping time, background or center error
outside the stated range, multiple simultaneous lines or data-dependent
choices of a favorable stimulus, frequency range or seed.
