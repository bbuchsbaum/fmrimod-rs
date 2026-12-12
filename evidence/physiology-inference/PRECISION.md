# A closer look at power at 40% drift

The original [power bound](POWER.md) differed from the 69.464684%
minimum power by less than 0.06 percentage points. It did not settle
that comparison. The [other drift pairs](FOCUS.md) ruled out uniform
power for the entire path but used a different alternative.
This supplement addresses the original alternative alone.

## Two prespecified questions

Keep the original x, sign symmetry, invariance, unknown noise scale,
test of zero and shift of 2.8 true GLS SD. Use the same directions
and densities as in the [first calculation](POWER.md). Write f for
the two-sign effect at 40% drift and g for zero effect at 60% drift.
All percentages here are variance fractions of the 50 s exponential,
with the remainder at 3 s. The first question still imposes just
E_g φ ≤ .05 for a rejection probability φ.

The study also seeks to avoid overly conservative intervals. For
a **separate, stronger requirement**, ask what happens if coverage
must also be at most 97% at 15% drift. Denote this last zero-effect
directional density by h. This adds E_h φ ≥ .03. Requiring 95–97%
coverage on the original continuous path would imply both constraints.
This is stronger than allowing 93–97% throughout. These are population
constraints, without sampling error from any evaluation of coverage.

For any nonnegative K and L, integration over uniform directions gives

    E_f φ ≤ .05 K − .03 L + ∫ (f + Lh − K g)₊.
    Y(K,L) = (1 − K g / (f + Lh))₊.
    ∫ (f + Lh − K g)₊ = E_f Y(K,L) + L E_h Y(K,L).

For the first question keep K₀ = 3.82 and L = 0. For the second
use K₁ = 3.86 and L = .023. The second pair and additional constraint
were chosen after exploratory simulations in the 4610070–74 seed
families, including null rejection rates under the test for the first
pair. No revised tests will be chosen based on the new results.
Evaluate both on fresh draws. A bound above the minimum cannot
establish attainability.

## A control variate with a computable mean

There are n = 156 projected coordinates, with d = n − 1 = 155.
Let P be the precision for g normalized to determinant one. Then
g(u) = (u′ P u)^(−n/2). Under f write the unit direction as
u = (±√s, √(1−s) v) with v uniform in d dimensions independent of
s = t²/(d+t²). Here |t| has the law of the absolute noncentral
Student variable with d df and noncentrality 2.8. The signs are equally
likely under the two-sided alternative. Evaluate both signs and average
for draws under f. For h evaluate the sampled direction unchanged.

Define A = s P₁₁ I + (1−s) P₂:ₙ,₂:ₙ and H = (K₀/f(u))^(2/n).
Since f depends only on s, the following control drops the cross term
and uses exponent d/2. It only reduces simulation variance.

    J = (1 − (H / (v′ A v))^(d/2))₊.

With independent standard normal vector z of dimension d, write
D(M) = Pr(z′ M z > 0). Conditional on s,

    E[J | s] = D(A − H I) − H^(d/2) / √det(A) × D(I − H A⁻¹).

The first term is the uniform-direction probability. For the second
term the weight √det(A) (v′ A v)^(−d/2) is the angular density of
A^(−1/2) z. Substituting its direction in v′ A v > H gives the
displayed expression. Compute D by [Imhof's inversion of the
characteristic function](https://doi.org/10.1093/biomet/48.3-4.419).
For eigenvalues λ the integral is

    D = 1/2 + ∫₀^∞ Im ∏ (1 − 2 i x λ)^(−1/2) dx / (π x).

Check it against the beta law for two groups of repeated eigenvalues.
Integrate over |t| using its central Student density times 2f.
For |t| > 16 bound the omitted probability by the sum of Pr(χ²_d <
.4 d) and Pr(|N(2.8,1)| > 16√.4). Require agreement of three
quadrature settings to 10⁻⁹ and add 10⁻⁸ for numerical sensitivity.
This is a numerical check, without a proof of all floating-point
errors. The actual simulated integrands use the full cross term
and exponent. Subtract J from each and add back its integrated mean.

## Fresh numerical experiment

Use PCG64 [4620080,0] for 33,554,432 independent draws under f
and [4620080,1] for 4,194,304 independent draws under h, in blocks
of 8,192. Signs in a pair count as one draw. Independently check
both likelihoods against the original dense calculation and radial
integrals. Check the shifted Student density, the two-eigenvalue
case and the analytic mean under identity precision. Report both
bounds whatever the outcome.

For each of the three means, let R be the simulated integrand,
N the sample size and b the width of its range. For Y − J, b = 2.
For Y under h, b = 1. All R² are in [0,1]. Put a = log(6000).
Use Hoeffding's inequality to upper bound the second moment by
V = mean(R²) + √(a/(2N)). Use Bernstein's inequality to upper bound
the expectation by

    mean(R) + √(2Va/N) + 2ba/(3N).

The second inequality first uses the fixed population variance.
On the event from the first inequality that variance is bounded by V.
A union bound over the six one-sided events gives joint confidence
at least 99.9% for the two Monte Carlo bounds. This confidence concerns
numerical integration only. Neither interval width nor a new estimator
is assumed in the bound.
