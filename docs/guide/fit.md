# Fit subjects with AR noise

A `SubjectSession` holds a loaded subject and its prepared model. Preparation
validates row identity and model metadata, estimates the requested noise model,
and prepares reusable fitting state. Output requests can then reuse that state.

Inside the synthetic subject loop, the example prepares:

```rust,ignore
{{#include ../../crates/fmrimod/examples/guide_workflow.rs:prepare}}
```

The two declared design columns follow the matrix order exactly. Signal units
and coding describe the model the caller actually built; metadata does not
supply a missing design or silently repair a mismatch.

The noise request uses one run, AR order 1, a design-correction lag limit of 12,
and all four features as its representative noise sample. It assumes one shared
run-level AR plan for these features. The sample data were generated with that
shared structure. For heterogeneous noise, choose a representative set and a
modelling strategy whose assumptions fit your data.

`EstimateAr` uses design-corrected residual noise estimation. It is a feasible
GLS procedure. Inference remains conditional on the resulting whitening plan;
noise-parameter estimation uncertainty is not added to the reported t/F intervals.
`ZeroHistory` specifies the filter's initial condition, matching this simulation.
Known coefficients can instead be supplied through `FixedAr` with an explicit
startup/reset policy.

All scans are retained here. A noise-validity mask controls noise estimation;
it does not itself remove scans from the regression objective. The
[complete selected-row example](https://github.com/bbuchsbaum/fmrimod-rs/blob/main/crates/fmrimod/examples/complete_first_level.rs)
shows explicit censor selection and gap handling.

Unsupported lag pairs, nonstationary estimates, invalid ranks and insufficient
budgets produce errors. Inspect those causes when adapting the example. The
requested AR model does not silently become an IID fit.

## When to use the usual Student interval

The [stratified coverage study](https://github.com/bbuchsbaum/fmrimod-rs/blob/18eef8dd8e57f9c014e321a88134df4c45dc6ae5/evidence/afni-reml/qualification/README.md)
tested one sinusoidal slope under a Gaussian null, with two 90-scan runs,
run intercepts and 158 retained observations. Each noise regime had 5,000
independent targets. Known covariance passed in all six regimes.

* With selected-row shared AR(1), use the nominal interval only for the
  tested white noise and AR(.4) cases with 64 independent representatives
  matched to the target noise. A mixed pool failed in all six regimes.
* With exact stationary voxelwise REML at Grid 3 and bounds .8, white noise,
  ARMA(.45,.25) and AR(.4) passed. At ARMA(.80,.60), coverage was 91.54%.
  At AR(.95), it was 62.74%. Wider bounds on fresh targets still fell
  short of the coverage requirement in both regimes.
* For other settings report the interval as conditional on the fitted noise
  model. The example above estimates noise from its own four features.
  It does not reproduce the independent representative experiment.

For nearly collinear designs use the prepared estimands or direct contrast
methods. They compute uncertainty from the design pseudoinverse. Forming
a quadratic product from rounded coefficient covariances can lose precision.
For maps, `Summary::t_map_sample` and `Fit::f_contrast_map` mark a zero
residual scale with an absent statistic while retaining other voxels.

## Calibrate a single contrast

The optional methods in
[`fmrimod::regression::output::calibration`](https://github.com/bbuchsbaum/fmrimod-rs/blob/4947997e80881e01a47af382c19a7edded195b07/crates/fmri-reg/src/output/calibration.rs)
return 95% endpoints and a two-sided p-value for zero. Use these endpoints
directly. The returned `model_se` still describes the fitted model. The
session example above does not automatically use either correction.

**With independent matched controls**, put the target in the first column
and zero-contrast controls in the remaining columns, in retained scan order.
The study used 39 controls per target. To justify the rank calculation,
each control's absolute t statistic must be interchangeable with the
target's absolute estimation error divided by its model SE.

* For shared AR(1), estimate the filter on a separate training sample.
  Apply `matched_gls` to the frozen model, the contrast and the panel.
* For voxelwise REML, call `matched_reml` with the prepared search, the
  index of a single-row contrast and the panel. Each column gets a full
  noise search.

Both procedures passed all six primary noise regimes in the
[calibration study](https://github.com/bbuchsbaum/fmrimod-rs/blob/6cbedb21778d5a769056339fd19324a893b9ab59/evidence/afni-reml/calibrated/README.md).
Matching matters. When AR(.95) targets were paired with white noise
controls, coverage fell to 17.88% for shared AR and 63.16% for REML.
Nearby voxels, model residuals or voxels selected by low observed
statistics do not by themselves supply valid controls.

**Without suitable controls**, keep shared AR inference conditional.
For voxelwise REML, use `BootstrapDesign` and `persistent_search()` for
a sensitivity analysis. Supply independent standard Gaussian draws
in retained rows by simulation columns. The study used 1,999 draws per
selected covariance and repeated the search within every simulation.
Reuse the prepared bootstrap across target blocks with the same design.
A fresh AR(.95) repeat covered only 92.82%, so a general nominal 95%
claim remains unsupported. All these intervals are pointwise.

Next, [request the outputs the group model needs](outputs.md). See the
[session API](api/fmrimod/session/index.html) for reuse and detachment.
