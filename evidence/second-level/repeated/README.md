# Repeated visit profile and development checks

For the common balanced layout in [the guide](../../../docs/REPEATED_GROUP.md),
retain the analytic covariance profile and advance the **participant t test**
for evaluation of scalar contrasts. The latter is a separate opt-in calculation.
The original plug-in normal uncertainty remains available for comparison. No
change to the general covariance optimizer or its supported layouts.

## Computation

Write the common visit design as Z = UR, with orthonormal columns of U
spanning the constant and optionally centered time. Sampling covariance is
a I + b 11' with b ≥ 0. Set u = a + eta. On the span of U the covariance
is H = B + R G R', where B = diag(u + m b, u) for m visits and two
random coefficients. Omit the second coordinate for an intercept alone.
The orthogonal complement has variance u.

Compute the centered score scatter C once from the U coordinates, divided
by r = subjects minus one for REML, or subjects for ML. Retain the residual
sum of squares E in the remaining d = subjects × (m − columns of Z)
directions. At fixed u, whiten C by B and replace eigenvalues below one
with one to obtain the constrained optimum for H in the whitened space.
Transform the excess over identity back to G using the inverse of R.
This respects rank-one and zero random covariances without a variance floor.

Twice the negative log likelihood, up to constants, is

    r [log|H| + tr(C H⁻¹)] + d log u + E/u.

For estimated eta, search a ≤ u ≤ max(a,E/d). The profile derivative
equals d/u − E/u² plus the nonnegative derivative from binding eigenvalues.
In w = 1/u and J = H⁻¹ this objective is convex, with the convex constraint
J ≤ diag(w/(1+mbw), w) in the semidefinite order. The scalar bracket
therefore suffices. The code uses at most 50 interval halvings before
checking the projected gradient against the original dense likelihood.
An unsupported layout or unsuccessful score check uses the general solver.
The search counts profile and full evaluations against one total budget.

This replaces repeated subject Cholesky and tall design factorizations by
one reusable score scatter and low-dimensional eigenproblems. The full
model evaluator still supplies the reported estimates, uncertainty and
objective. A fixed covariance requested through evaluate_fixed never takes
this shortcut. Distinct covariance blocks continue to require separate work.

## Matched runtime

Apple M3 Max, macOS arm64, Rust 1.91.1 release, one thread. The [paired
runner](measure.py) alternates order and records six processes per method,
discarding the first pair for timing. Each cell reports the median across
five process means, each covering 50 fit attempts. Failed attempts remain
in the denominator. Generation, model preparation and the additional
participant test are outside fit time. Each process holds only one small
fixture at once. [Raw timings](timing.json) include preparation and RSS.

| Participants | Scenario | S0 ms | Profile ms |
|---:|---|---:|---:|
| 8 | Intercept boundary | 0.17129 | 0.00838 |
| 8 | Intercept interior | 0.88339 | 0.00737 |
| 8 | Slope boundary | 0.91761 | 0.01455 |
| 8 | Slope interior | 3.08448 | 0.01491 |
| 30 | Intercept boundary | 0.46883 | 0.01881 |
| 30 | Intercept interior | 0.92236 | 0.01798 |
| 30 | Slope boundary | 3.02790 | 0.03256 |
| 30 | Slope interior | 12.56742 | 0.03256 |

Baseline delivered 399/400 versus 400/400 [profile fits](visits.jsonl)
per process. The paired run checks every stored sample against the old
implementation at 2e-5 × (1 + |baseline|), consistent with the existing
optimizer comparison. Median peak RSS was 3,833,856 versus 3,784,704 bytes.
Treat memory as comparable for this harness. Larger resident covariance
arrays require 8 × features × sum of squared visit counts bytes for values
alone. The new preflight checks this separately. No whole-brain RSS claim.

## Small samples

In the balanced Gaussian model, separate participant visit coefficients
are independent with a common covariance. Studentizing each prespecified
contrast with its empirical across-participant standard deviation gives
a t reference with subjects minus one df. This avoids treating an estimated
covariance as known. The [development run](development.jsonl) used the
existing eight scenarios with 1,000 null replicates each. All 8,000 fitted
models passed the dense score check. For interior slopes, coverage changed
from 92.2% to 94.7% at n = 8 and from 94.1% to 95.0% at n = 30.
At the eight-person intercept boundary it fell from 94.4% to 93.2%.
These are legacy development draws, separate from SL1 qualification.

The [R audit](check.R) verified 120 participant tests at 1e-10, 80 dense
conditional fits at 1e-9 and 55 analytic optima at 2e-5. For slope cases
with positive eta and positive definite G, lme4 absorbs 0.25 into residual
variance and 0.05 into the random intercept variance. Only these compatible
interiors were compared. Across 12 such fixtures, the largest parameter or
covariance error was 7.88e-8. Kenward–Roger slope df, SE and p agreed with
the participant calculation to 1.75e-8 (acceptance 2e-5). See [oracle
output](oracle.txt) for versions, build warnings and all counts. No general
Kenward–Roger implementation is implied. Unequal visits, missing effects,
changed sampling covariance, scale, rank and exhausted budgets have separate
[regressions](../../../crates/fmri-group/tests/repeated_numerics.rs).

## Replay

From the S5 revision, use the pinned S0 revision for the earlier binary.
The timing harness uses macOS /usr/bin/time -l and Python 3.10 or newer.

```sh
d=evidence/second-level/repeated
shasum -a 256 -c "$d/SHA256SUMS"
Rscript --vanilla "$d/check.R"
w=$(mktemp -d)
git archive 42022c3 | tar xf - -C "$w"
(cd "$w" && cargo build -p fmri-group --locked --release --example repeated_calibration)
cargo build -p fmri-group --locked --release --example repeated_calibration
python3 "$d/measure.py" "$w/target/release/examples/repeated_calibration" target/release/examples/repeated_calibration "$w/results"
cargo test -p fmri-group --locked --release --test repeated --test repeated_numerics
```
