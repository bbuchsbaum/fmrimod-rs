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

## When noise varies across voxels

An AR estimate for the whole run can miss persistent noise in a small
region. Pooling nearby voxels can help when they have similar noise. At a tissue
boundary, check whether the nearby time series have different patterns.
[How adaptive noise estimation works](adaptive-noise.md) explains how
the model shares information across voxels and when simpler fits win.

The [spatial example](https://github.com/bbuchsbaum/fmrimod-rs/blob/961f97d9789eec43a702fcd61ba434dd13c26e71/crates/fmri-reg/examples/spatial_noise.rs)
shows how to estimate the noise at a voxel while retaining its own
observed signal for the contrast. Run it from the workspace root.

```sh
cargo run --release -p fmri-reg --example spatial_noise
```

1. Give `TemporalDesign` the retained design, including nuisance columns.
   Keep exactly the same row order in the responses. For a volume, pass
   `VoxelGrid` the integer coordinates in response-column order and the
   spacing in millimeters. Mask out unusable time series before fitting.
2. For one contiguous run, the adaptive model `LocalSpectrum` estimates a mixture of temporal
   covariance shapes at each voxel. Use `autocorrelation` to inspect the
   result or `predictor(voxel, 6)` for the six weights predicting the
   next observation, most recent lag first.
3. If an explicit AR order or retained gaps matter, use `SpatialAr`
   with a declared lag budget and gap policy. Check `retained_fraction`
   for shrinkage needed to keep the recursion stable. For a single common
   shape, `FastDesign` fits an exponential covariance model across all
   supplied columns.
4. Fit the contrast using the target series in its original units.
   Report that the SE conditions on the fitted noise. These opt-in APIs
   leave the `SubjectSession` workflow above unchanged.

The [matched comparison](https://github.com/bbuchsbaum/fmrimod-rs/blob/961f97d9789eec43a702fcd61ba434dd13c26e71/evidence/ar-comparison/README.md)
found 62.5% lower mean squared autocorrelation error for the adaptive
model than for AFNI across two simulated block designs. The adaptive
interval met coverage, delivery and power requirements in 44 of 54
conditions. Near the task frequency, even this method sometimes rejected
a true null about twice as often as intended. Local AR(6) was more
accurate for smoothly varying AR(6) fields.

If a pooled FAST-style fit reaches its iteration limit, increasing
`max_iterations` on `FastOptions` can help. In a [motor diagnostic](https://github.com/bbuchsbaum/fmrimod-rs/blob/961f97d9789eec43a702fcd61ba434dd13c26e71/evidence/ar-comparison/TRANSFER_RESULTS.md#a-failed-fit)
one fit needed 52 updates, exceeding the default cap of 48.

The experimental [pooling example](https://github.com/bbuchsbaum/fmrimod-rs/blob/961f97d9789eec43a702fcd61ba434dd13c26e71/crates/fmrimod/examples/pooling.rs)
compares three models on two segments of one run. Choose assessment
locations without consulting activation estimates. `PoolingPlan` selects
one model for the mask and refits the complete run. The segments can
still be correlated. This procedure cannot establish 95% coverage.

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

## When matched controls are unavailable

Keep shared AR(1) inference conditional on the fitted filter. Nearby
voxels can have very different temporal noise. The two opt-in methods
below give pointwise intervals for one prespecified effect. Neither
changes the session defaults or controls errors across a map.

**If the experiment randomized the task**, first consider
[`RandomizedContrast`](https://github.com/bbuchsbaum/fmrimod-rs/blob/ed055f87509de56f37a1914ffe26908b0c18a5df/crates/fmri-reg/src/output/randomization.rs).
It assumes that changing the assignment adds the same coefficient
times the change in the task predictor to an otherwise fixed time
series. Nuisance terms, preprocessing and censoring must be invariant
to assignment under that model. It requires no temporal noise model.

Put the observed predictor in column zero of `schedules`. Draw the
other columns independently from the actual assignment mechanism,
including repetitions, counterbalancing and convolution with the
chosen response. A complete uniform enumeration also works. Keep the
scan order intact. A fixed task or an unknown assignment mechanism
cannot support this calculation.

```rust,ignore
use fmrimod::regression::output::randomization::RandomizedContrast;

let test = RandomizedContrast::new(nuisance.view(), schedules.view(), 1e-12)?;
for fit in test.fit_block(targets.view())? {
    let result = fit?;
    // None means every coefficient is accepted.
    println!("{:?} p={}", result.interval_95, result.p_value);
}
```

**For a fixed design**, the experimental
[`DirectionalDesign`](https://github.com/bbuchsbaum/fmrimod-rs/blob/4d61f119811b63f3d570cb3deb3b4bd564bd59bf/crates/fmri-reg/src/output/ordinary.rs)
accounts for voxelwise covariance selection by simulation. It assumes a
correct mean and models independent runs with stationary Gaussian ARMA
noise of common shape and scale. Use the same retained rows for the
design, simulated draws and targets. Preserve original scan indices
and run boundaries in `selection`.

```rust,ignore
use fmrimod::regression::output::ordinary::{arma_grid, DirectionalDesign};

let design = DirectionalDesign::new(x.view(), selection, c.view(), 1e-12, arma_grid()?)?;
// The study used 2,048 independent standard normal columns, independent of the data.
let prepared = design.prepare(innovations.view(), 32 << 20, 4)?;
println!("{:?}", prepared.diagnostics());
for fit in prepared.fit_block(targets.view())? {
    let result = fit?;
    println!("{} {:?}", result.effect, result.interval_95());
}
```

Reuse the preparation across voxel blocks with the same design, retained
times, contrast and grid. Repeat with fresh draws to check stability.
Use the endpoints directly. The separate `adjusted_se` targets average
sampling variability. Applying a Student cutoff to it changes the test.

In the [ordinary-data study](https://github.com/bbuchsbaum/fmrimod-rs/blob/e8a813a5f561c92fb7f13087f51f8ebfb5a3784c/evidence/ordinary-inference/README.md),
calibration passed all 21 primary cases. Coverage fell to 85.54% with
mixed time scales and 89.85% with a respiratory component. The selected
model alone cannot establish that a particular scan meets the assumptions.
Treat these intervals as model-based sensitivity analyses when uncertain.

For a planned fixed contrast, [check power under several noise
models](https://github.com/bbuchsbaum/fmrimod-rs/blob/c87295149c814ba1d983a85c9ba8c3b775318e22/evidence/physiology-inference/USE.md)
before looking at the outcomes. A [follow-up study](https://github.com/bbuchsbaum/fmrimod-rs/blob/c87295149c814ba1d983a85c9ba8c3b775318e22/evidence/physiology-inference/README.md)
tested a separate experimental interval with drift, breathing and
pulse components. In simulations it covered about 95% in both examples
above. With power near 80% for GLS using the true covariance shape,
the new interval retained about 78% power on the rapid task and 63%
on the slow task.
The model assumptions matter. A peak in a pulse recording alone cannot
establish the covariance of the fMRI signal.

The earlier `BootstrapDesign` with `persistent_search()` also remains
available for sensitivity analysis. It repeats covariance selection
within each simulation. With 1,999 draws per selected covariance, a
fresh AR(.95) repeat covered only 92.82%.

Next, [request the outputs the group model needs](outputs.md). See the
[session API](api/fmrimod/session/index.html) for reuse and detachment.
