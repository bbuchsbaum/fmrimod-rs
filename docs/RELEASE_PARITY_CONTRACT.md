**Mandatory release parity and independent-test contract**

This contract implements the user's 2026-10-28 requirement: explicit parity tests
against R, Nilearn or other relevant implementations wherever there is a suitable
peer; stronger independent evidence where there is no suitable peer. It applies
to release epic `bd-01M61E519H4YJ61HPTH8G90HE8` and every applicable child in
[the release plan](RELEASE_READINESS_PLAN.md). It is an acceptance requirement,
not a claim that the additional tests have been implemented or passed.

Numerical/behavioral parity or stronger no-peer qualification is required for
every computational branch shipped or exposed by the release, including optional
and experimental APIs. Experimental status may limit an inference/calibration
claim; it does not waive correctness tests. Only explicitly deferred, unshipped
capabilities are outside this gate. The stricter statistical promotion criteria
apply to methods whose nominal inference the release recommends.

**Evidence classification and required receipt**

Each supported computational capability must have a row in a machine-readable
qualification ledger identifying its public entry points, responsible Mote issue,
support scope, oracle, executable command, input and provider hashes, tolerances,
result artifact and exact candidate SHA. Classify the reference as:

- **Equivalent peer:** the same estimand and mathematical model, with explicit
  convention mapping. An executable differential test is mandatory.
- **Partial peer:** parity is mandatory on the equivalent subset; independently
  qualify the remainder under the no-peer requirements below.
- **No suitable peer:** record investigated implementations and why each cannot
  express the required contract. Lack of an installed package, network access,
  license access or convenient API is an execution blocker, not proof of no peer.

Freeze reference package versions/source commits, installed binary or environment
identity, numerical libraries and relevant thread settings. R fixtures must come
from isolated recorded providers, not an arbitrary ambient installation. Pin
Python environments for Nilearn/NiBabel peers. Preserve fixture-generation scripts
and hashes, including shared preprocessing, and identify any code inherited from
the same source: a close port alone is a weak independent witness.

Map acquisition times, HRF scale and derivative conventions, column identities,
intercepts, nuisance terms, centering/scaling, run boundaries, selection/gaps,
startup covariance, rank policy, pooling, optimization objective, inference
distribution, variance denominator and degrees of freedom before comparison.
Document deliberate differences; do not change the requested Rust model merely
to match a peer's defaults. Compare intermediate quantities as well as final
effects, SEs, covariance, statistics, p-values and intervals where defined.

Use justified absolute-plus-relative tolerances per quantity and conditioning
regime, with explicit nonfinite handling and useful failure diagnostics. For rank-
deficient designs, compare fitted projections and estimable contrasts rather than
demanding an arbitrary nonunique coefficient parameterization. For nonidentifiable
covariance parameters, compare implied covariance and likelihood as appropriate.
Neither high correlation nor equal dimensions is a parity pass. Tolerances cannot
be widened after failure without a mathematical justification and recorded review.

**Initial peer matrix**

This is the required investigation/implementation map. The V1 task must turn it
into an executable ledger; provider suitability is assessed per case, not assumed
for an entire package. Reuse valid existing fixtures and scripts after verifying
their source binding and coverage; do not regenerate evidence solely for volume.

| Capability | Required peer/reference route | Outputs and stress cases | Delivery ownership |
| --- | --- | --- | --- |
| HRFs, convolution, sampled regressors | Source-built R `fmrihrf`/`fmridesign`; an additional Nilearn HRF/design comparison for an explicitly matched common model | HRF samples, raw/normalized scale, derivative bases, fractional onset/duration, acquisition offsets, multibasis columns, run isolation, endpoint behavior | V1 harness; R1/R2 behavior and integration |
| Formula, polynomial/spline bases, nuisance and contrast construction | R `fmridesign`, `stats::model.matrix`, `stats::poly`, `splines` where conventions coincide; Nilearn for a declared common event/drift subset | Full numeric matrices and column/contrast identities; clone equivalence; invalid syntax/variables; contrasts under rank deficiency; formula output versus independent direct construction | R1; V1 provider plumbing |
| OLS, known covariance GLS, t/F contrasts | R QR/`lm.fit` plus independent dense covariance solves; Nilearn OLS on identical design/data for a common first-level case | Coefficients where identifiable, fitted values/residuals, RSS/variance, rank/df, effects, SE/covariance, t/F and tails; extreme scaling, near-singularity, dependent contrast rows | V1; R2 integration |
| AR estimation, whitening, selected rows, gap/startup policies | Recorded source-built `fmriAR` for its equivalent branches; dense covariance/Cholesky references for selected original rows; Nilearn only for demonstrably matched AR cases | Estimated coefficients/ACVF and correction maps, transformed X/Y, fitted outputs, run/censor separation, missing lag pairs, near-boundary stationarity, orders and short segments | V1; R2; R4 calibration |
| ARMA, order selection, parcel pooling and innovation scales | Audit `fmriAR` and relevant R time-series routines for exact objective/startup equivalence; retain independent base-R QR/recurrence witnesses | Entire criterion score vector and chosen order, coefficients, ACVFs, innovation sequences/scales; shared estimation samples; explicit failures | V1 numerical qualification regardless of tier; R4 inference promotion; partial/no-peer branches use V2 |
| Independent-subject OLS, FE/DL/PM and meta-regression | R `metafor::rma.uni`, recorded `fmrigds` and independent QR/root-finding witnesses | Beta, tau, covariance, SE, df, Q, normal/mKH intervals and p-values; known/estimated variance, leverage, missingness, boundaries; all options must match | V1; R4 inference qualification |
| Repeated models | R `metafor::rma.mv` with the same supplied sampling covariance and expressible random covariance; `lme4` only for genuinely equivalent submodels; independent dense ML/REML and analytic boundaries | Implied covariance, objective including normalization, optimum/boundary status, beta/covariance and convergence; ragged layouts, singular PSD boundaries, parameter scaling and nonidentifiability | V1/V2 numerical qualification regardless of tier; R4 inference promotion; unsupported mappings remain explicit |
| Multiplicity, permutation and influence | R `stats::p.adjust` for BH/BY; `metafor` or explicit independent leave-one-out refits; independent exhaustive R transformation enumeration, plus an established resampling peer where its null/nuisance/exchangeability contract matches | Whole-family adjustment/max distribution, marginal/max-T p-values, exact schedule and tie/counting rules; fixed/refitted heterogeneity; prohibited exchangeability; MC error rates separate from parity | V1 candidate-peer audit; V2 exact enumeration; R4 calibration |
| NIfTI read/write, geometry, scaling and masks | Independent NiBabel writer/reader in both directions, plus existing independent R interchange where applicable | Values, axis order, affine/qform/sform, units, scaling, mask placement, endian and gzip paths; malformed/truncated input and unsupported header semantics | R3; V1 fixture/environment support |
| Portable scalar bundles | Existing independent R round trips plus an independent format decoder; schema specification | IDs, precision, variance provenance, payload order/checksums, missing/invalid values, version handling and atomic completion | R3 and V2 fault tests |
| Session/cache/cohort/streaming/budget contracts | No direct whole-API peer presumed: use a separate state-machine model, analytic resource accounting and independently solved numerical fixtures | Selection/design/noise invalidation, contrast-only reuse, exact identities, serial/parallel/block equivalence, cancellation, partial writes, failures and reservation accounting | R2/R3/R7 with V2 |
| End-to-end real data and performance | R complete matched pipeline; a Nilearn overlap workflow with common options; peers timed only for equal completed work | Input/design/fit/export chain, numeric maps and identity; compilation/setup/cold/warm/I/O distinctions; same outputs and thread counts | R5/R6 using V1/R3 |

Nilearn documents separate design and GLM APIs, including model choices and
parameters that must be explicitly reconciled in a comparison:
[design matrix API](https://nilearn.github.io/stable/modules/generated/nilearn.glm.first_level.make_first_level_design_matrix.html),
[GLM API](https://nilearn.github.io/stable/modules/generated/nilearn.glm.first_level.run_glm.html),
[first-level model](https://nilearn.github.io/stable/modules/generated/nilearn.glm.first_level.FirstLevelModel.html).
For repeated estimates, `metafor::rma.mv` accepts supplied sampling covariance;
its presence does not establish equivalence for every Rust random-effect model.
See [the primary reference](https://wviechtb.github.io/metafor/reference/rma.mv.html).
NiBabel independently exposes NIfTI geometry and scaling conventions in
[its NIfTI guide](https://nipy.org/nibabel/nifti_images.html).
These documentation pages were checked on 2026-10-28; executable providers still
need immutable version pins under V1.

**Stronger requirements for a no-peer branch**

V2 owns the independent oracle/test framework; the feature owner owns applying it
to the actual public behavior. Every applicable no-peer branch needs the following
layers, with a reason recorded if a layer is inapplicable:

1. An independent specification and analytic limiting cases: hand-computable small
   problems, identity/zero-noise limits, exact boundary solutions and invariances
   implied by the model. Do not merely translate Rust helpers into another language.
2. A structurally different reference: high-precision arithmetic, a slower dense
   solve, independent quadrature, exhaustive enumeration, or a separately written
   decoder/state machine. Higher precision alone does not fix shared faulty logic.
3. Metamorphic properties derived from the contract: joint row/feature permutations
   with identities, unit changes, invertible design reparameterization, contrast
   rescaling, decomposition/run isolation, block/worker changes and save/reload.
   Do not impose invariances the estimator does not actually promise.
4. Generated valid and adversarial inputs with reproducible seeds and useful
   shrinking: minimal sizes, rank boundaries, near-singular covariance, dynamic
   range, short runs, missing lag pairs, censor geometry and invalid identities.
5. Negative/fault cases and targeted mutation sensitivity: deliberately remove a
   censor gap, swap a feature ID, drop a basis, alter a df denominator, reuse stale
   noise, corrupt a payload or miscount a budget; demonstrate the responsible
   tests fail. Choose plausible faults for each branch, not a global mutation quota.
6. For statistical inference, independently generated data, null/alternative
   scenarios, bias and coverage/type-I/FWER estimates, Monte Carlo uncertainty,
   and all attempted/failed fits. A successful numerical oracle is not calibration.

Dense-versus-streamed, Rust-versus-R ports sharing the same formulas, and
serial-versus-parallel comparisons remain useful integration checks; they cannot
alone discharge this independent-evidence requirement. For an established peer
that disagrees, preserve both outcomes and adjudicate against the mathematical
contract and an independent witness. Peer software is not infallible.

**CI and epic closure**

Fast committed fixtures, analytic properties and defect regressions run in ordinary
CI. A reproducible qualification job reruns pinned peers and the heavier generated,
mutation and calibration suites for the candidate SHA. Fixture-only CI must not be
reported as a fresh peer execution. A changed relevant source, provider, adapter,
semantics or tolerance invalidates the affected evidence until reconciled.

The ledger uses explicit states such as PASS, FAIL, BLOCKED and NOT_APPLICABLE,
with reasons and artifact links. Missing providers cannot silently skip a required
case. R8 gates the supported release on complete applicable coverage; R9 verifies
the ledger is attached to the candidate. Experimental methods retain truthful
evidence limits and explicit failures; they may not silently change requested
scientific meaning. No supported capability can close on self-comparison alone.
