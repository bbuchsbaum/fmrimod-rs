# Can another test regain the power lost to an aliased pulse?

The [balanced study](FOLDED.md) is complete. Both preparations met
the precision and coverage criteria at all 35 frequency probes for
40 s and 30 s blocks. On the 28 s schedule only 17 passed. Each of
the seven probes near the task frequency missed the power objective.
Keep all of those results. Do not change the estimator, ranges,
decision rules or experimental data. This separate post hoc calculation
asks whether any comparable procedure could meet the power goal
**uniformly across the pulse probes**. It uses only the three designs
and the proposed laws. It does not learn from any target observations.

## Fixed question

Use the [invariance, sign symmetry and unknown scale assumptions](POWER.md).
For the effect use the individual pulse laws at indices 2, 9–12, 15–16,
22–28 and 37–44 of [the last panel](folded_study.py). All are in the
protected band. Each effect is ±2.8 times the true GLS SD for its law.
Require size at most α for each of those shapes. Also impose this size
at pulse fractions .15, .225 and .30 with frequencies 1 + 1/T plus
offsets −.006, −.003, 0, .003 and .006 Hz, where T is the task period
in seconds. Omit the duplicate .30 at zero offset. This restricts
the null to a finite subset of the band. Study α = .05 and .07
separately on each design. Record all six answers.

## A bound over multiple covariances

Let fᵢ be the two-sign density under effect i and gⱼ a null density.
Use the common direction after Euclidean projection away from all
nuisance columns. With C the projected covariance, x the projected
regressor and u the direction, put

    v = (u′ C⁻¹ x) / sqrt((x′ C⁻¹ x) (u′ C⁻¹ u)).
    g(u) = det(C)^(−1/2) (u′ C⁻¹ u)^(−q/2).
    f(u) = g(u) exp(−δ²/2) 1F1(q/2, 1/2, δ² v²/2).

Here q is residual df plus one, and δ = 2.8. Whitening makes v
the cosine in [the single-pair calculation](POWER.md). Its angular
change of measure is g. Take weights aᵢ ≥ 0 summing to one and
arbitrary nonnegative kⱼ. Let F = Σ aᵢ fᵢ and G = Σ kⱼ gⱼ. For
any admissible test φ,

    minᵢ E_fᵢ φ ≤ E_F φ ≤ α Σ kⱼ + E_F (1 − G/F)₊.

The last inequality follows by integrating φ(F−G) ≤ (F−G)₊.
Thus one valid choice giving an upper bound below the reference
power minus .10 rules out meeting the target at **all** listed
alternatives. It does not identify a particular impossible case.
An upper bound above the threshold leaves feasibility open. A method
with extra information about the true shape need not obey this bound.

## Numerical procedure frozen before integration

Use 32,768 independent pilot draws per design from the uniform
mixture of effect laws with PCG64 [4610096, design index]. Fit the
weights for each size on this pilot by minimizing a smooth approximation
to the displayed bound via importance sampling. Keep coefficients
above 10⁻⁶, enforce nonnegativity and normalize a again. Check the
resulting constraints. The bound needs feasibility only. Retain solver
status and any failure. No weight is fitted to the final integrals.

Use 1,048,576 fresh draws from each chosen F with seed [4620106,
design index, size index] and the exact positive part. Each summand
lies in [0,1]. Positive shifts suffice by even symmetry. The one-sided
Hoeffding allowance sqrt(log(6000)/(2 × 1048576)) gives at least
99.9% joint confidence for all six numerical upper bounds by the
union bound. This excludes systematic model and floating-point errors.
Check relative directional densities using the earlier pairwise
transform, generalized least squares with the original nuisance columns,
and the single-law known-shape Student identity. Compare to the exact
two-sided noncentral Student power for that design minus .10.
No conclusions about other task schedules, actual human spectra, or
spatial inference follow from this calculation.
