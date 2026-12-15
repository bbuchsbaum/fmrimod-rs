# Power limit for the legacy slow contrast

This is a separate question from choosing an estimator. Can **any**
two-sided test using the original slow measurement guarantee at most 5%
size over a specified range and attain power within 10 percentage points
of the known-shape Student test? We give an upper bound applicable to a
broad class of tests. Freeze the following pair and Monte Carlo design
after exploration under seeds 4610003 and before the numerical bound.

## Scope

Use [the original two-run sinusoid](../ordinary-inference/designs.py)
with two intercepts, 158 retained observations and 155 residual df.
Let S and L be within-run exponential correlations with time constants
3 and 50 seconds. At the alternative use A = .6 S + .4 L. At the
null use B = .4 S + .6 L. The residual scale is unknown.
Test zero versus a shift of ±2.8 true GLS SD under A.

Require invariance under positive rescaling and adding an arbitrary
combination of the nuisance columns. Compare the average power for
the two signs. For sign-symmetric tests this is also the positive
power in the primary criterion. Independent randomization and
simulation inside a test are allowed. A test using additional
measurements whose distribution changes between A and B is outside
the bound. Requiring size at most .05 under B is enough. A procedure
that only meets the looser Monte Carlo equivalence band need not have
this size.

## Argument

Project out the run intercepts, whiten the remaining q = 156 dimensions
by their covariance under A, and orient the first axis along the
transformed contrast regressor. The length of this transformed regressor
is the reciprocal of the unit-scale GLS SD. The normalized vector u
is a maximal invariant. Let C be the transformed covariance under B.
Relative to a uniform direction, the central law under B has density

    g(u) = det(C)^(-1/2) (u' inv(C) u)^(-q/2).

Under A the two-sign alternative has mean shifts ±δ along the first
axis in standard units, δ = 2.8. Its directional density is

    f(u) = exp(−δ²/2) 1F1(q/2, 1/2, δ² u_1²/2).

Indeed, take the standard normal likelihood ratio and average its
two signs. Integrating cosh(δ r u_1) against the independent chi radius
gives the displayed series since E(r^(2k)) = 2^k (q/2)_k.

For any rejection probability φ(u) in [0,1] with E_g φ ≤ .05 and
any nonnegative K,

    power = E_f φ ≤ .05 K + E_f max(0, 1 − K g/f).

This bound holds even when the test knows the pair of shapes. The last
summand is bounded by one. Evaluate the expectation under f on 12,000,000
fresh independent directions with PCG64 [4620030, 0] and fixed K = 3.82.
Either sign gives the same expectation by symmetry. A one-sided 99.9%
Hoeffding upper limit adds sqrt(log(1000)/(2n)). Compare to the exact
two-sided noncentral Student power at 155 df minus .10. The confidence
statement concerns numerical integration over these synthetic draws,
not uncertainty about scanner physics. Report the result on either side
of the threshold. Check both density ratios independently through the
residual sums of squares and determinant identities and direct radial
quadrature before interpreting a close result.
