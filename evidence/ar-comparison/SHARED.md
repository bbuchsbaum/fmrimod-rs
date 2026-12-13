# Should the selector allow a single shared shape?

A separate exploratory extension of the [three-way rule](SELECTION.md).
On the [homogeneous control](results/homogeneous.json), fitting a single
shape to all voxels gave much lower error than estimating a mixture.
A single shape also beat every external package on this control. It was
poor on the heterogeneous maps. Can a within-run choice distinguish
these cases?

We added this question after seeing that control, the continuous-field
experiment, and the resting and BART replays. It precedes opening the
3,500 new simulated and ten motor evaluation scores. The original studies
and the Rust API stay fixed. The fourth choice is a research comparison.
No tuning or interval recommendation follows.

## Decision and checks

Use exactly the original segment boundaries, assessment coordinates,
designs, mask and angular losses. Add one option with `components = 1`
in [LocalSpectrum](../../crates/fmri-reg/src/local_spectrum.rs), as in
the frozen `shared-shape` fit. This estimates a common correlation
sequence. Effect estimates and residual scales stay voxel specific.
It differs from a common AR(1) assumption.

1. The [extra run](shared_check.py) uses only the training images for
   each map or first motor visit. In each direction fit the single shape
   on the training segment and score the other segment at all 256
   coordinates. Represent each segment's design by an orthonormal basis
   for its retained columns. Use the same relative cutoff of 1e−12.
2. Verify a common correlation at every requested location on seven
   separate verification fields. Check the two scores against a full
   projected Gaussian calculation to absolute tolerance 1e−8. On study
   fields, check equality at two sites before using the common sequence.
3. Require 256 valid sites in each direction for all four models.
   The archived three-way choices retain the counts and averages, so
   partial support would prevent checking exact equality of support.
   Count such cases as failed four-way selections. The existing three-way
   rule retains its original 95% threshold in its own evaluation.
4. Select the shared shape only if its equally weighted mean over
   directions is strictly smaller than the three alternatives. Otherwise
   retain the three-way decision. Join to the original full-run predictions
   by verified input, assessment sample and map or person. Do not use any
   full-run score in selection.
5. Report the number of changes, failures, autocorrelation and excess
   prediction MSE, unit penalty for missing correlations and null
   rejection by setting. The motor outcome is repeat-visit angular loss.
   Use paired differences with descriptive 95% t intervals over maps or
   people, giving each unit the same weight. Use differences of mean
   losses only on complete common sites. Retain the previous fits and
   error counts. No changes to the five planned comparisons.
