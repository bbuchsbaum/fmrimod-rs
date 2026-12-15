# Protection for a fixed contrast over continuous variance fractions

This is an experimental single-contrast procedure. It works with a
fixed, full-rank design X on retained rows, a nonzero contrast c and
a **prespecified** list of positive definite covariance shapes and
one-dimensional paths. Noise is multivariate Gaussian with an unknown
common positive scale. Independent run starts are part of each shape.
Here "protection" means coverage **at least** 95%, including randomness
in independent calibration. It says nothing by itself about useful
power, excessive coverage, a reported SE, or an unlisted spectrum.

## Combining the fits

For each fitting shape j, compute the GLS estimate b_j of c'β and
s_j, its usual SE including the residual scale estimate with d = n − p
degrees of freedom. Let U be any orthonormal basis of the Euclidean
residual space. With y the outcome and B_j = U'V_j U, use weights w_j
proportional to

    det(B_j)^(−1/2) ((U'y)' inv(B_j) (U'y))^(−d/2).

These are restricted profile likelihoods with equal prior weights.
[Library](physical.py) evaluates equivalent Cholesky and QR formulas.
The point estimate m is Σ w_j b_j. The preliminary half-width H is
Σ q_j w_j s_j. Report m ± r H. The q_j are positive and common across
outcomes. The scale r ≥ 1 is also common. A separate weighted estimate
Σ a_j w_j s_j of repeated-sampling SD is a diagnostic. It does **not**
determine the interval or define a Student pivot.

To choose q, [optimizer.py](optimizer.py) minimizes mean squared H/s_i
over equal numbers of training samples per fitting shape i plus .02
times mean squared deviation of q_j/t(0.975,d) from one. Bound those
ratios in [.35,3.5] and target ≤ .048 conditional-tail average at each
fitting shape. SLSQP uses tabulated Student probabilities and gradients
only during training. The final check below uses fresh Gaussian draws,
direct Student CDFs and a conservative bisection bracket. The protection
argument holds for any fixed positive q chosen without the calibration
or target data. The ridge fit for a targets a mean SE matching the SD
implied by the simulated directions. Neither optimization guarantees
that its objective is achieved on new data.

## Calibration at a fixed shape

If i is true, whiten by its covariance and decompose the noise into the
design component, residual length and unit residual direction. These
are independent. The true contrast error divided by s_i is Student(d)
and independent of that direction. Adding Xγ shifts all contrasts by
c'γ and leaves weights and widths unchanged. Multiplying y by a positive
constant rescales m and H. Thus Δ = (m − b_i)/s_i and R = H/s_i
depend only on the residual direction. Conditional noncoverage is

    p_i(u,r) = F_d(Δ − rR) + F_d(−Δ − rR),

where F_d is the Student CDF. This integrates over the unknown effect
error and residual length, and includes the disagreement of the centers.
No measurement from another voxel is required.

For a calibration bank of B fresh draws and α₀ = .05 − .0015, choose
an upper root r_i ≥ 1 satisfying

    Σ p_i(u_j,r_i) ≤ (B+1) α₀ − 1.

Take the maximum across all fitting shapes and subdivision points.
To see why this works, append the unobserved target direction. Define
the smallest multiplier ≥ 1 making the sum over **all B+1** at most
(B+1) α₀. It is symmetric in the B+1 independent directions. The
expected last summand at this augmented multiplier is at most α₀ by
exchangeability. The original multiplier is at least this large for
every possible appended direction, since the last summand is at most
one. The final maximum can only further reduce the tail. Reusing
common calibration innovations across shapes is allowed. Only the
true shape's bound is needed, so no union over shapes is taken.

This is a marginal statement over calibration and the target, given
independent training. It gives no per-bank guarantee. Do not try banks
until the answer is favorable. The new simulations keep the bank
fixed within a panel and show all prespecified replications.

## Between endpoints

On an affine covariance cell V_t = V₀ + t(V₁ − V₀), 0 ≤ t ≤ 1,
let p(t) be noncoverage of the **same rule** under that law, integrating
over calibration randomness. It is the expectation of a fixed bounded
function φ(y) in [0,1]. Let f_t denote the Gaussian density and let

    D = V_t^(−1/2) (V₁ − V₀) V_t^(−1/2).
    E_t[(f″_t/f_t)²] = ½ tr(D²)² + tr(D⁴) = K(t)².

For example, whiten at t, diagonalize D and multiply the one-dimensional
normal integrals. For sufficiently small a,b,

    E_t[(f_(t+a)/f_t)(f_(t+b)/f_t)] = det(I − ab D²)^(−1/2).

The coefficient of a²b² times 2!2! gives the identity. The normalized
second derivative has zero mean. Cauchy–Schwarz therefore gives
|p″(t)| ≤ sqrt(p(t)(1−p(t))) K(t). The eigenvalues of D are
(λ−1)/(1+t(λ−1)), where λ are generalized eigenvalues of the two
endpoint matrices. Their squares are nonnegative convex functions of
t. The squared norm K(t)² is convex and bounded by its endpoint maximum.

[protection.py](protection.py) subdivides until that maximum norm times
sqrt(.05 × .95)/8 is below δ = .0015 with a relative numerical margin
of 10⁻⁶. Within each cell one endpoint is rescaled so the geometric
mean generalized eigenvalue is one. This only reparameterizes the
same rays of covariances, because overall scale is irrelevant. All
endpoints have p ≤ .05 − δ by the bank argument. Linear interpolation
has error at most max|p″|/8 on a unit interval.

One must avoid assuming the desired bound inside the cell. If the maximum
M exceeded .05, consider the randomized rule (.05/M)φ. Its maximum
noncoverage is exactly .05, so the interpolation error for **that** rule
is at most δ. Its endpoints are strictly below .05 − δ. This contradicts
a maximum of .05. The original p is therefore at most .05 everywhere
on the cell.

This proof is for exact arithmetic, independent ideal Gaussian draws
and the stated shapes. The numerical margin, reference calculations
and simulated coverage are checks, not certified interval arithmetic.
A union of paths allows any **one** path. It does not include all convex
combinations across different paths. Damping, frequency and background
choices stay fixed within a path. Sampling frequency aliases are handled
by evaluating the covariance at the original elapsed times. Choosing
a path from the outcome, unmodelled run changes, unknown task-related
confounds, rank changes and simultaneous map inference require separate
justification.
