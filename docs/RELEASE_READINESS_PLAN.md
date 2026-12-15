**fmrimod-rs release-readiness assessment and proposed plan — 2026-10-28**

The project has a valuable numerical core and a credible developer preview. It is
not yet ready for a broadly supported scientific release. The next investment
should be semantic hardening, an integrated real-data workflow, and qualification
of a deliberately bounded support contract. A rewrite or another expansion of the
model catalogue would make the release harder to finish.

This is an assessment and execution plan, not a declaration that its gates have
passed. It supersedes neither historical receipts nor accepted scope. The original
assessment changed no implementation or tracker state. The subsequent user-authorized
Mote epic and mandatory parity requirements are recorded in section 7 below;
implementation and release qualification remain outstanding.

**2026-11-27 implementation checkpoint**

The first supported workflow target is identified, preprocessed task fMRI with
explicit events, timing and nuisance covariates, and one scalar contrast per
independent participant in a common space. Release qualification remains tracked
under the existing Mote epic.

| Surface | Public path and scope | Acceptance evidence |
| --- | --- | --- |
| Design | Explicit HRF/event and nuisance assembly. Formula construction enforces a limited grammar and rejects unapplied options. | Formula-to-design regression cases and source-bound reference fixtures. |
| First level | SubjectSession and CohortAnalysis accept original-row selection and OLS, known AR(p), or stationary estimated AR(p). Correlated fits carry a gap policy. | Independent covariance fixtures, selected-session integration and unequal-run AR(2) walkthrough. Estimated-noise uncertainty remains conditional. |
| Group handoff | Scalar effects, optional marginal variance, fitted named weights, row identity and variance origin. Independent-subject OLS and explicit meta-regression policies. | Reversed-weight rejection, reordered-column acceptance, scalar bundle round trip, and retained independent group fixtures. |
| Spatial output | Explicit mask and transform, scalar NIfTI-1 effect/statistic maps, and an analysis sidecar. | Independent NiBabel readback of support, affine, units and values. |
| Operational envelope | Bounded batches load one full masked subject per active job. The release candidate still needs compressed-input and larger resource scenarios. | The public stop-signal run records read–fit–write runtime, process RSS, and an independent dense GLS and group OLS comparison. |

Repeated models, wider resampling, automatic noise-order selection and nominal
coverage claims for plug-in uncertainty remain separate qualification work.
The October findings below describe the baseline. They remain useful as
regression witnesses.

**Follow-up qualification**

A clean detached checkout replayed the pinned stop-signal workflow. A separate
compressed two-run public BART case verified preserve-gap and restart fixed AR(1)
GLS and the weighted group handoff against independent dense and
Paule–Mandel references. Local receipts record the commands, sources and
measured workload. Independent operator replay and the broader capacity
envelope remain separate gates.

The prespecified simulation screen supports model-based t intervals in the
matched specified-AR covariance cases, with conditional moderate-panel
evidence for estimated AR. Coverage under persistent estimated noise, shorter
runs and heavy censoring limits a general estimated-noise recommendation.
The two primary 30-person intercept-only Paule–Mandel/modified Knapp–Hartung
panels passed. The results do not establish a general group calibration claim
or calibration of the end-to-end plug-in first-level to group pipeline.

## First-level contrast map milestone

Qualify the standalone Rust path from run-local events and a masked BOLD
series to a typed contrast result and a portable NIfTI map. This work advances
the existing R1–R3 gates. The acceptance fixture uses a single run, specified
stationary AR(1), and a scalar t contrast. Group inference and spatial
correction retain their own qualification gates.

1. **Freeze the acceptance case.** Add a small synthetic volume with a
   nontrivial affine, an out-of-mask voxel, an in-mask all-zero time series,
   a −2 s event, and an interior censored frame. Reuse the independent analytic
   HRF and dense NumPy GLS calculation in the
   [stop-signal replay](../evidence/real-workflow/check.py). Fix the input hashes,
   tolerances, design columns, two distinct estimable contrasts, and expected
   voxel validity. Compare the full design, original retained row indices,
   residual df, effects, contrast variances, and t values. Use the original row
   distances to form the selected covariance.
2. **Accept signed event onsets.** Trace validation through `fmri-hrf` and
   `fmri-design`, including the public event constructors. Accept finite signed
   onsets on the same run-local clock as the sampling grid. For BIDS timing,
   zero is the first stored sample. Keep durations finite and nonnegative.
   Evaluate on the original sampling grid before selecting fit rows. Test
   pre-scan impulses and blocks, including a block spanning time zero,
   across Loop, Direct, FFT, and Auto with tolerances appropriate to their
   sampling. Check that an event in one run cannot affect another run's design.
3. **Evaluate contrasts with voxel-level validity.** Add a map-oriented path
   using `fmri-reg`'s existing estimability and uncertainty calculations. A
   zero residual variance leaves a finite effect and zero variance available
   and marks the t or F statistic undefined at that voxel. Keep the strict
   contrast calls available. Test mixed valid and degenerate voxels for t and F,
   check results across block sizes, and verify that non-estimable contrasts
   still fail at model level. Expose the scalar map through `fmrimod` using
   the same output path for fresh and retained fits.
4. **Export typed results and close the fixture.** Carry statistic kind and df,
   contrast ID and weights with their column identities, fit provenance, spatial
   geometry, analysis support, and statistic validity in the facade result.
   Keep NIfTI serialization in `fmri-data`. Use the standard t intent and
   residual df for the first export, and carry support, validity, and provenance
   with the map. Read back with NiBabel and assert affine, mask placement,
   intent, df, and values. Make the staged BOLD file unavailable after the
   initial fit and change only the contrast weights. Verify the new result
   against NumPy with zero source
   reads or fit rebuilds. Reuse the existing retained-fit counters for this check.

Run focused tests with
`cargo test --locked -p fmri-hrf -p fmri-design -p fmri-reg -p fmri-data -p fmrimod --all-features`.
Before landing, run `cargo test --locked --workspace --all-features`,
`cargo fmt --all --check`, and `python scripts/check_repository.py`. Record the
independent replay command, fixture and source hashes, tolerances, and observed
errors alongside the fixture.

**Design diagnostics and cancellation follow-up.** Expose a design-only check
through the facade using the same selected rows, rank tolerance, and contrast
preparation as the fit. Report rank, residual df, and each contrast's estimability
and variance factor. Use the supplied whitening for specified covariance and
identify the unwhitened pre-fit report as provisional for estimated AR. Check
fixed-model agreement with fitted results and prove zero voxel reads. Instrument
the Rust executor on a representative full-size run and measure elapsed time
from a cancellation request to return during load and fit. Record input size,
compression, workers, batching, and peak memory. Use the measurements to decide
whether finer cancellation checkpoints are warranted.

**2026-11-28 milestone result.** The standalone replay in
`evidence/first-level-maps/` matched both contrasts against NumPy and recovered
t intent and 13 residual degrees of freedom with NiBabel. The contrast edit
required zero source reads, preparations, or fit rebuilds. The full-size
synthetic run measured cancellation at the next progress checkpoint during
compressed load and fitting. Keep the cooperative contract. A subsecond
response target for this workload would require a checkpoint within loading.

**1. Assessed state and release objective**

Assessed checkout: `d000f0f4be974feb215ebf6c635682bd6f46c9a0`, initially clean.
The published `v0.1.0-alpha.1` tag targets
`fc1895f19cb2fdd0303457be72a93832e19fe26f`; the intervening commit adds evidence
and tracker records, not product source. Local environment: ARM64 macOS,
Rust/Cargo 1.91.1. GitHub API checks confirmed the preview exists and its Rust
and documentation workflows succeeded at the tagged source revision.

The recommended next target is **v0.1.0 as a supported Rust research library**,
preceded by an alpha repair checkpoint and a release candidate. This is not a
1.0 promise of long-term API stability, a preprocessing package, or a clinical
product. Installation can remain through a pinned Git tag. Crates.io is a separate,
optional distribution gate requiring explicit publication authorization.

The release should let a Rust analysis developer independently:

1. Load preprocessed, identified fMRI data and explicitly supplied timing,
   events, nuisance variables, and censor decisions.
2. Construct and inspect the design and named contrasts; fit OLS or a specified
   run-aware AR-GLS model with explicit startup and gap semantics.
3. Obtain effects, uncertainty, diagnostics, identities and provenance under
   a declared memory policy; save and reload supported results.
4. Carry a compatible scalar estimand into an independent-subject group analysis.
5. Reproduce a supplied real-data example from an immutable release, without
   developer intervention or unrecorded local R installations.

Keep the distinction between **supported estimation**, **supported inference under
stated assumptions**, and **experimental inference** visible in APIs and outputs.
A numerically correct conditional covariance is useful even when it does not
justify a nominal repeated-sampling coverage claim.

Recommended support allocation:

| Surface | Proposed v0.1 contract |
| --- | --- |
| Identified arrays, HRF/event core, explicit nuisance construction, rank-aware OLS, known-noise GLS, named contrasts, bounded block fitting | Supported after the integration and regression gates below |
| Fixed-order estimated AR(p) | Supported estimation in qualified regimes; uncertainty explicitly conditional; any nominal-coverage recommendation requires its own calibration gate |
| Independent-subject OLS/meta-regression and scalar bundles | Supported for declared estimands, variance provenance and assumptions; select and document the inference policy explicitly |
| Formula frontend | Only an enumerated, executable subset; unsupported syntax must error rather than alter the requested model |
| Repeated models, ARMA estimation, automatic order selection, parcel pooling, run-scale plug-ins, nuisance-adjusted permutation | Retain existing work, but keep experimental unless separately promoted with evidence; experimental status never excuses silent semantic failures |
| General repeated-covariance interchange, spatial cluster/TFCE, reduced-rank models, new robust/LSS engines, distributed scheduling, GUI, new language bindings, full BIDS orchestration | Deferred; not prerequisites for this release |

**2. Evidence supporting that judgment**

| Claim | Implementation / evidence state | Current evidence and implication |
| --- | --- | --- |
| Useful modular numerical engine | Connected; demonstrated on bounded synthetic cases | Reusable rank-aware preparation, explicit noise plans, named outputs, reference fixtures and analytic checks already exist. Preserve them. |
| Integrated facade and NIfTI orchestration | Connected; freshly demonstrated on synthetic fixtures | 34 facade tests passed with `nifti`, including reuse, cancellation, budgeting, identity and sink failures. This is meaningful integration evidence, not real-data acceptance. |
| Data/noise/regression contracts | Connected; freshly demonstrated on existing fixtures | 102 tests passed across `fmri-data`, `fmri-noise`, and `fmri-reg`, with all features. |
| Events-to-group guide | Connected; freshly demonstrated | The guide ran for 12 synthetic participants and four group estimates. It labels conditional first-level uncertainty. |
| Formula semantics | Partial; contradicted by public API probes | Invalid filters succeed, cloning discards a basis, and polynomial formulas silently become raw one-column designs. See findings below. |
| Broadly calibrated inference | Implemented conditional procedures; broad claim contradicted by retained studies | Persistent-noise and short-run AR cases and several small-cohort models materially undercover. No new calibration study was run for this assessment. |
| Cross-platform source distribution | Demonstrated at preview SHA; refreshed remote status | Rust CI and docs succeeded at `fc1895f`; retained logs report 2,079 passes per platform across overlapping default/all-feature invocations, with 36 explicit ignores. These are not unique test counts. |
| Reference currency | Freshly checked against recorded local checkouts | Five R reference trees show zero changed reference files and unchanged recorded heads. This is not a claim about all remote upstream branches. |
| Real-data operational acceptance | Unverified | Existing release documentation explicitly limits qualification to synthetic data. This is an intentional earlier scope boundary, now a prerequisite proposed for the supported release. |
| Registry distribution | Not enabled or qualified | Workspace `publish = false`; package listing and Git consumer tests do not prove extracted registry-package usability. |

Fresh checks, commands, logs and the public-API probe are retained in
[the assessment evidence](../evidence/release-readiness/2026-10-28/receipt.json).
The complete historical scientific results remain in
[COMPLETION_REPORT.md](COMPLETION_REPORT.md) and
[calibration-summary.json](../evidence/completion/calibration-summary.json).

**3. Release-blocking findings and important limits**

**F1 — Formula construction can silently change the requested model.** Through
`formula::event_model`, `poly(x, 3)` on five distinct numeric values produces a
`(5, 1)` matrix exactly equal to the matrix for `x`. Parsing stores `poly_degree`,
but `build_event_spec` constructs the raw event and applies only the HRF.
See `crates/fmri-design/src/formula/parser.rs:508` and
`crates/fmri-design/src/formula/event_model.rs:102`.
The direct polynomial basis implementation exists; reuse it rather than inventing
another. Parser tests checking stored parameters cannot establish model behavior.
Other parsed transformations need the same end-to-end audit; they have not all
been proven defective by this review.

**F2 — Public filtering accepts invalid or partially understood requests.**
`FormulaContext::evaluate_where_clause("missing > 3", ...)` and an unparseable
string both return `Ok([true, true, true])`. A conjunction of mutually exclusive
conditions is partially matched and returns `Ok([true, true, false])` for
`[A, AA, B]`. See `formula/context.rs:372–456`. There is also a separate contrast
filter evaluator with documented substring/regex semantics; these are distinct
entry paths and must not be assumed to share the same bug or contract. Define
each supported grammar, consume the full expression, and reject unsupported input.

**F3 — Cloning a public term discards scientific configuration.** A term with an
attached polynomial basis has `basis.is_some() == true`; its clone has `false`.
`formula/term.rs:24–33` explicitly drops the trait object. Preserve basis semantics
through cloning, or remove the infallible `Clone` contract and supply a deliberate
replacement. Verify matrices as well as metadata.

These are confirmed public-API counterexamples, not a claim that all formula or
HRF workflows are broken. They block shipping the affected APIs unchanged even
under an experimental label. Implementing every formula extension is unnecessary:
an explicit unsupported-operation error is an acceptable release repair.

**F4 — Censor-aware fitting is stronger in the components than in the main session API.**
`fmri-reg` already provides selected-observation AR GLS with `ObservationSelection`
and `GapPolicy`. The session `NoisePolicy` exposes OLS, fixed AR and estimated AR;
it has a noise-valid mask but no corresponding original-row selection/gap-policy
contract. `PreparedModel` contains OLS and `GlsModel<ArPlan>`. The cohort adapter
records “all declared loaded observations.” The complete selected-row example
therefore does not establish a connected `CohortAnalysis` censoring workflow.
Simply deleting rows before fitting can destroy the original time-gap meaning.
This is an integration gap, not missing selected-row numerical machinery.

**F5 — Statistical limitations are material, not documentation polish.** Retained
500-replicate-per-strategy AR studies report persistent-noise coverage of 85.6%
for nominal 95% intervals; short-run results are about 90%. The declared heavy
censor pattern rejects every attempt because required lag pairs are unavailable.
Small-sample repeated-model and estimated-variance meta-analysis intervals also
undercover in several scenarios. Failures are correctly retained in denominators,
and the code does not silently substitute IID. Keep that behavior. A release
must narrow the recommendation or qualify an improved inference procedure; it
cannot convert these outcomes into nominal coverage by adding a disclaimer alone.

**F6 — File batching is not arbitrary-size out-of-core fitting.**
`NiftiSubject::load` requests all rows and supported features. File batches bound
the number of concurrently resident subjects, and lower-level readers/solvers
support blocks, but the main file-session route still materializes a full subject.
For 1,200 scans and 200,000 supported features, the f64 data alone are 1.92 GB
(about 1.79 GiB). This is a documented memory-contract boundary, not evidence of
an allocation-accounting failure. Decide whether that envelope meets the target
workflow before adding a disk-backed staging adapter.

**F7 — Durable identity and results need a user-level contract.** The existing
scalar group bundle is a substantial asset: schema, identities, variance origins,
checksums, bounded payloads and completion publication are implemented. It is not
a complete first-level analysis record or a repeated-covariance format. Session
source versions are caller assertions; NIfTI revalidation detects header changes,
not same-header voxel replacement. Public NIfTI ingress exists; no map-writing
entry point was found in the inspected data/facade modules. Choose a supported
output profile and connect it to execution, rather than claiming all persistence
or export is absent.

**F8 — Release automation is good preview automation with remaining gaps.**
CI tests current stable on three operating systems; it does not pin an MSRV job
to the declared 1.91.1. Numerical-library Clippy covers three crates, not all
public adapters. Default plus all-features does not isolate each optional feature.
`check_repository.py` lists packages; it does not install every extracted package.
The docs workflow's manual-dispatch path can deploy without a successful core
workflow prerequisite. These are inspection findings, not observed failures on
those untested configurations. The current frontend also includes ignored examples
and a `test_full_convolution_workflow` that constructs inputs without executing
convolution or asserting a result; stronger convolution tests elsewhere remain valid.

**4. Dependency-ordered work packages**

Each item below has an acceptance gate and a Mote ticket mapped in section 7.
The additional [mandatory parity contract](RELEASE_PARITY_CONTRACT.md) applies
to every relevant item: equivalent peers require executable differential tests;
genuinely no-peer branches require stronger independent oracle, invariant,
adversarial and fault-sensitivity evidence. Retain command, source SHA,
fixture/provider hashes, environment, exit status and meaningful outputs for
every release qualification run. Mote is authoritative for work state.

**R0 — Freeze the support contract and reconcile current work. Priority P0.**

Agree the target workflows and support table above, including the first-level
output profile and memory envelope. Reconcile existing Mote issues rather than
creating a second roadmap. The original consolidation issue
`bd-01M5X3ZYVXXXSG1P7ATRB1HXRN` is still `doing` with early handoff text; the preview
issue `bd-01M5ZZ9H9JBEEXYS2T8T81B99K` is closed. Audit the completion issue
`bd-01M5ZDMBSFQ69V0TCT480QV3YT` before proposing overlapping work. Preserve historical
plans, but make one current release gate table authoritative.

Acceptance: every advertised capability has a support tier, public entry point,
scope exclusions, an evidence owner role, and an executable gate. No percentage
complete inferred from feature or test counts. This decision unlocks R2–R9;
the already confirmed R1 repairs can begin immediately.

**R1 — Eliminate silent frontend semantic failures. Priority P0.**

Repair or explicitly reject polynomial/spline transformations throughout parser,
term, binding and event-model construction. Correct clone semantics. Make filter
parsing fail closed on unknown variables, unsupported operators, trailing tokens,
type/length mismatches and malformed expressions. Audit aliases, defaults and
unknown keyword arguments in the supported formula subset. Preserve intentional
compatibility changes explicitly.

Acceptance: the three retained counterexamples become regression tests with
scientifically meaningful expected outputs/errors. Every supported syntax form
has a formula-to-final-matrix witness against direct constructors and an independent
analytic/R reference where appropriate. Include interactions, basis column names,
run boundaries and contrast resolution. Run both context and contrast filter entry
paths; test copying/cloning through callers. Unsupported transformations cannot
produce a successful altered model. Replace the vacuous workflow test with real
assertions or remove its misleading claim.

**R2 — Connect a complete first-level path through the facade. Priority P0. Depends on R0.**

Extend the existing session/prepared-model machinery to carry original observation
identity, fit selection, noise-estimation selection and gap policy separately.
Reuse `SelectedArPlan` and existing selected estimators. Carry original run lengths
and timing into preparation, reuse keys, diagnostics and cohort receipts. Ensure
selected outputs still bind to exact feature/estimand identities. Provide a named
design assembly path without forcing users to translate between partially
overlapping timing concepts by hand; tested adapters are preferable to a broad
sampling-type rewrite.

Acceptance: one public workflow covers two unequal runs, fractional events,
multiple HRF columns, drift/motion nuisance, explicit censoring, estimated AR,
named contrasts and a group-ready result. Preserve and restart policies match
their independent covariance references. Wrong row order, unknown contrasts,
unsupported lag pairs, nonfinite input and insufficient df fail explicitly.
Changing selection, design or noise invalidates reuse; contrast-only edits retain
the intended reuse. Dense, block and session results agree at justified tolerances.

**R3 — Make first-level results durable and traceable. Priority P0. Depends on R0/R2.**

Choose a versioned first-level result profile with effects, variances/covariance
as requested, df, estimand definition/units, feature support and geometry, exact
selection/run/gap policies, rank settings, estimated noise diagnostics and source
identity. Reuse scalar bundle machinery where its contract fits. Do not squeeze
repeated covariance into scalar bundle v1. Supply a standard map exporter or an
explicit supported adapter, with metadata sidecars, for the recommended NIfTI
workflow. A documented array-only release is an alternative scope decision,
but must not advertise a complete map-output workflow.

Establish content-bound file identity at admission or a documented immutable
staging policy. Avoid repeated full-file hashing on every warm contrast edit.
Distinguish claimed labels from verified fingerprints in persisted provenance.

Acceptance: save/reload preserves feature order, spatial transforms, units,
estimands, variance provenance and numerical results. A same-header source
replacement cannot be reported as verified unchanged input. Interrupted writes,
truncation, corruption, unsupported schema versions and incompatible estimate
bindings fail without publishing apparently complete results. Verify exported
maps with an independent reader, including mask placement and qform/sform behavior.

**R4 — Qualify the inference we intend to recommend. Priority P0 for inference claims.**

Separate implementation parity from bias, interval coverage, rejection rates and
familywise error. Keep fixed-known covariance, fitted covariance, and estimated
first-level sampling variances separate. Screen a prespecified matrix of run
lengths, persistence, AR order, censor patterns, representative-feature pooling,
same-feature/held-out noise estimation, leverage, group size and variance df.
Use the existing harnesses and preserve their adverse cases.

Before running a release study, declare a small primary supported scenario matrix
and the intended inferential claims. A proposed promotion gate for nominal 95%
intervals is a 95% Monte Carlo interval wholly within 93–97% coverage, with at
least 5,000 independent replicates per primary scenario. Report attempted,
delivered and failed fits, conditional coverage and the joint probability of
delivery and coverage. Proposed supported-regime numerical failure budget: at
most 1%, assessed with uncertainty. Deliberately unsupported inputs instead need
reliable explicit rejection, not a low rejection rate. For a 5% familywise claim,
predeclare an upper confidence-bound criterion, such as a one-sided 95% bound
no greater than 6%, on null experiments with the actual feature-family procedure.
These are proposed release tolerances, not universal scientific standards; freeze
them before observing the new results and justify the selected scenarios.

Decision branch: if a method misses its gate, investigate estimator/inference
changes against the pinned provider and analytic witnesses, or narrow its support
claim and keep it experimental. Bootstrap, small-sample corrections or covariance
regularization are research candidates, not preselected fixes. No IID substitution,
post-hoc removal of difficult cases, or silent change of estimand. Repeated-model
promotion can wait; it need not delay a first-level/independent-group release.

**R5 — Run independent real-data acceptance. Priority P0. Depends on R2/R3.**

Select an accessible, redistributable or separately downloadable preprocessed
task-fMRI fixture after verifying its actual files and usage terms. Use a compact
single-subject/multirun case and a small independent-subject cohort, including a
case with nuisance covariates and censoring. Record dataset release, preprocessing,
checksums, timing, masks, events and covariate provenance. Do not import private
lab data into tests. Earlier authorization was synthetic-only; this plan does not
start new data acquisition.

Match design scaling, HRFs, temporal sampling, censor interpretation, covariance,
rank tolerance, contrasts and variance/df conventions against a pinned independent
R/dense reference. Compare designs, coefficients, residual variance, effects,
SEs and statistics—not only pictures or correlations. Every material discrepancy
needs a convention explanation or a defect. Check residual diagnostics and mapped
voxel identity. A subject effect is not a known biological ground truth.

Acceptance: a clean external consumer can reproduce the supplied results and
receipts from the candidate revision using only documented steps. A separate
developer completes the workflow without hidden paths or manual correction.
Real-data agreement establishes operational validity in those cases; it does not
replace R4's simulation evidence for repeated-sampling inference.

**R6 — Establish the realistic memory and performance envelope. Priority P1. Depends on R2/R3.**

Measure from compressed/uncompressed NIfTI admission through requested durable
outputs. Separate metadata/preparation, first fit, subsequent fit, contrast edit,
decompression and writes. Include 300/1,200 scans, 8/32 regressors, small and
whole-brain feature counts; one and several workers; portable and macOS Accelerate
backends; several block sizes. Keep thread settings and requested outputs equal
for comparisons. Reuse prior valid kernel evidence, but do not label it end-to-end
disk throughput.

Acceptance: publish repeated timing distributions and process peak RSS, source
and model residency, working buffers and sink retention. Verify every optimized
path's equivalent outputs first. Set numerical and performance regression budgets
from a reproducible baseline before changing kernels; do not gate shared CI on
unstable wall-clock thresholds. Demonstrate early budget rejection and no partial
success after reader/sink errors.

Decision branch: if full-subject residency misses R0's declared envelope, implement
a one-pass conversion to the existing feature-major file source or another bounded
adapter, then reuse block fitting. Benchmark staging disk/time and cold/warm
access. Avoid repeatedly decompressing a whole NIfTI once per feature block.
If the declared one-subject envelope is acceptable, document it and defer staging.

**R7 — Freeze a coherent public API. Priority P1. Depends on R1/R2/R3 decisions.**

Review the facade from a clean consumer: constructors, explicit defaults, units,
rank tolerance, errors with subject/run/feature context, feature flags, ownership,
callback cancellation, and partial-output behavior. Keep numerical kernels
independent of formula/dataframes and file formats. The facade's `formula` feature
currently gates the entire design reexport, while `fmri-design` unconditionally
depends on Polars; determine whether explicit nuisance/design construction deserves
a lighter path. Make a focused dependency split only if the supported workflow
needs it. Do not redesign the whole crate graph for aesthetic consistency.

Acceptance: recommended examples compile from an external project; mutation/reuse
contracts are tested; unsupported model combinations error; public support tiers
and feature dependencies match actual builds. Record intentional pre-0.1 breaks
and migration examples. Low-level components remain useful independently.

**R8 — Turn qualification into repeatable release gates. Priority P1. Depends on R0; final run after R1–R7.**

Keep the three-platform matrix and external Git consumers. Add an explicit MSRV
job; test isolated relevant feature combinations and portable/Accelerate behavior.
Make ordinary CI fast with committed independent fixtures, and run full seeded
calibration/reference regeneration in a separately invoked qualification workflow
with pinned providers and artifact receipts. Keep fresh independent numerical
evidence distinct from dense/streamed implementations sharing code.

Triage public-adapter lint debt and ignored doctests. Make every recommended example
executable; retain explicit reasons for remaining intentionally ignored examples.
Audit public parsing/I/O for panic and malformed-input paths with bounded property
tests or fuzz smoke where they add value. Review dependency advisories and declared
licenses; preserve the current per-crate license map. No speculative blanket
relicensing or wholesale dependency upgrades.

Acceptance: exact candidate SHA passes the required platform/MSRV/feature matrix,
formatting, affected lint checks, docs and external-consumer tests. Fresh checkout
reproduction needs no ignored local reference installation unless explicitly
provisioned by the qualification workflow. A release manifest links each required
claim to its result and scope. Any manual release-docs deployment verifies an
appropriate successful source qualification, rather than bypassing that gate.

**R9 — Documentation, packaging and release candidate. Priority P1. Depends on all applicable gates.**

Build one recommended journey: install → input/timing → design inspection → censor
and noise policy → fit → inspect diagnostics → save/reload/map output → group
analysis. Put scientific assumptions next to the operation, and distinguish
estimation from nominal inference. Explain memory limits with an actual workload.
Link historical reports as history and current results as current. In particular,
the older publication document still calls the now-published preview a future step.

For Git distribution, install and execute from the exact candidate tag in a fresh
consumer; verify release assets and documentation bind to that revision. For an
optional registry release, first qualify all extracted packages, bundled fixture
and license files, internal version requirements, dependency-order staging and
clean-consumer resolution without workspace paths. Adapt the checker that currently
asserts publication is disabled. Do not simply toggle `publish` and upload eight
crates. Registry availability and publication authorization are separate decisions.

Acceptance: release candidate has no unresolved silent-semantic defects; supported
workflow and inference gates pass; API/format migration notes and support policy
are complete; a non-author can reproduce the example. Only then create the final
release with checksums, exact-SHA qualification and an explicit limitations record.
If a candidate fails, repair and issue a new candidate rather than rewriting an
existing published tag. Define issue triage and patch-release expectations without
promising an unsupported service level.

**5. Execution sequence and stop conditions**

| Checkpoint | Work | Exit condition |
| --- | --- | --- |
| Repair alpha | R0 and R1 | Supported scope recorded; all confirmed silent semantic failures fixed or rejected; public API regression witnesses pass |
| Integrated beta | R2 and R3; begin R4 and R5 | Main API handles selected original rows and durable identified outputs; one complete real-data path works; inference promotion decisions have evidence |
| Release candidate | Finish R4/R5; R6–R9 | Declared resource envelope, external usability, API/schema choices and exact-SHA CI/qualification all pass |
| Supported 0.1.0 | Candidate acceptance and authorized publication | Immutable tag, installable distribution, matched docs/assets and inspectable release receipt |

Once contracts are decided, scientific qualification and packaging work can run
independently of frontend repairs. A failed inference experiment should hold back
that inferential claim, not force a solver rewrite. Failed selected-row integration,
wrong matrix semantics or lost identity holds back the recommended workflow itself.
Avoid calendar promises until the inference scope and real-data discrepancies are
known; R4 is an experiment, while R1 is bounded implementation work.

The first executable action is to turn the retained formula probe into focused
regression tests and correct the affected semantics. Then implement the selected-row
session adapter using existing plans. These address known wrong behavior and a
central integration gap before adding any new estimator.

**6. Completion boundary of this assessment**

This review inspected the workspace manifests, public/release guides, CI, facade,
NIfTI admission, formula paths, regression preparation, selected estimation,
portable results, relevant tests and retained numerical qualification. It ran
136 focused tests, the public guide, repository checks, local-reference drift
checks and the formula counterexample consumer. It refreshed GitHub workflow and
release status. It did not rerun the full workspace, group calibration, every
R oracle, benchmarks, browser checks or real-data studies; it did not audit every
public numerical branch or perform a fresh dependency-security audit.

The strongest reason to shorten this plan is that an explicitly provisional,
synthetic-qualified library is already legitimately releasable as a developer
preview. That milestone has been achieved. If that is still the intended release
standard, repair the silent failures and issue another preview. For a supported
scientific library, the real-data, inference-scope, integration and release gates
above are the work that changes the judgment.

**7. Authorized Mote epic and explicit parity gates — 2026-10-28 follow-up**

Epic: `bd-01M61E519H4YJ61HPTH8G90HE8` — **Release fmrimod-rs v0.1.0 with
independent parity and scientific qualification**. The user requested this epic
and explicit peer parity or stronger tests where no peer exists. All twelve child
issues are open at creation. Existing completed tickets remain intact.

| Work | Mote issue | Blocking prerequisites |
| --- | --- | --- |
| R0: scope and qualification ledger | `bd-01M61EF71D9YCQ18TSS3YWYMW5` | None |
| R1: silent semantic repairs | `bd-01M61EF7H0YD40DBV5R3C8VANY` | None |
| V1: pinned R/Nilearn/other peer harness and matrix | `bd-01M61EFC970NW49BXEHDEF6H1G` | R0 |
| V2: stronger no-peer oracles and fault-sensitive tests | `bd-01M61EFCXFGV5YRSRT6F70AZDA` | R0 |
| R2: selected-observation session integration | `bd-01M61EF807E4TFZ2VK99PA910G` | R0 |
| R3: durable results and spatial export | `bd-01M61EF8FANAG70JQ3TTMKEF6H` | R2 |
| R4: inference qualification | `bd-01M61EF8Z21QZF4QBB5BGA1ZP0` | V1, V2 |
| R5: real-data acceptance | `bd-01M61EF9G6CWEM9QYJ1GH9BWR7` | R3, V1 |
| R6: resource/performance qualification | `bd-01M61EFA1H1RW1P6GA0VS33VS0` | R3, V1 |
| R7: supported API freeze | `bd-01M61EFAM1YTEVQM64CFXDY9KQ` | R1, R3 |
| R8: automated release evidence gates | `bd-01M61EFB6JT3VH4YCA69KTBYVQ` | R4, R5, R6, R7, V1, V2 |
| R9: documentation/distribution/release candidate | `bd-01M61EFBQPM8WEKK5PY4VZQF7W` | R8 |

The epic is blocked on R9, which transitively requires every child. These edges
encode prerequisite acceptance; preparatory work may overlap where ownership and
contracts are clear. R0 and R1 are the initial ready work. V1 owns pinned reference
environments and the ledger; V2 owns independent oracle and fault-test machinery;
the feature work packages own applying those tests to actual public behavior.

The [peer matrix and test contract](RELEASE_PARITY_CONTRACT.md) cover the existing
HRF/spline/design, regression/noise, group/inference, I/O and orchestration
capabilities as well as new work. Supported branches cannot pass on self-comparison,
parser metadata, output correlation, or unavailable peers silently skipped.
No-peer classification requires a recorded search and an exact scope rationale;
partial peers still require parity on their equivalent subset. Statistical
calibration is required separately from numerical agreement.

Numerical correctness gates apply to all shipped/exposed computational APIs,
including optional and experimental ones. Experimental inference may retain
explicit calibration limitations; it does not exempt the method from numerical
peer parity or stronger no-peer qualification.

The original assessment receipt's plan hash refers to its original document
snapshot; this follow-up adds tracking and stronger acceptance requirements and
does not retroactively change the earlier executed evidence. Epic creation does
not itself implement tests or authorize publication or private-data acquisition.
