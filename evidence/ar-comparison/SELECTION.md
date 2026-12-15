# Choosing a pooling strategy within one run

This is an exploratory follow-up. The [prespecified candidate](CANDIDATE.md)
stays fixed for all primary comparisons. Early [continuous AR(6)](CONTINUOUS.md)
results suggested that a local AR(6) fit might outperform it with smoothly
varying coefficients, and struggle when neighbors differ. Test whether a
single-run decision rule can adapt to this distinction without knowing
the underlying noise. No activation labels or independent controls enter
selection. No defaults change.

## Selection rule

The [Rust implementation](../../crates/fmrimod/src/pooling.rs) compares
the same adaptive spectrum, local AR(6), and spectrum learned across the
whole mask without spatial priors as in the main study. Each training set
is one contiguous segment. Use floor((n − 4)/2) frames from either end.
Drop the four or five middle frames only from selection.

1. Use the same 256 spatial locations in both directions, or all locations
   for a smaller field. Choose without replacement by seed 5133012 in
   ascending response-column order. Include each sampled voxel in the field.
2. Estimate each covariance on the first segment, then predict the direction
   of the residual on the last segment using the full correlation sequence
   and that segment's retained design. Reverse the roles. Use the
   [main angular loss](PROTOCOL.md). Dependence across segments and locations
   precludes treating these scores as independent validation observations.
3. Average only where all three forecasts were possible. Require 95% common
   support in each direction. Otherwise record a failure. Give each direction
   equal weight. Choose the lowest mean, breaking exact ties in the order above.
   Make one decision for the whole mask. Refit using every observation.
   Treat inference as conditional on the choice and fitted correlation.
4. Check the projection identity against [direct R contrasts in residual
   coordinates](pooling.R). For each verification field compare all six
   scores with an independent orthonormal-basis implementation and six
   full refits with the frozen runner. Absolute loss tolerance 1e−6,
   absolute and relative refit tolerance 1e−8. In the study, use each
   full fit once, retrieving the selected output by its recorded method.

Development used 12 maps per setting from the separate development stream
at indices 700–711 and verification pairs 2100–2111. Alternatives considered
were squared lag discrepancies after residual projection, 128 locations,
and a two-method comparison. Choose the three-way directional score at
256 locations. The method and additional test data are bound by a
[separate lock](results/selection-inputs.json).

## Independent test

- [Run](selection.py) 500 fresh maps per setting. Use transfer indices
  10000–10499 on each of the five original designs and continuous pairs
  10000–10499. None overlap selection, calibration or the original
  comparisons. The two continuous layouts are paired. Run all 17 comparators.
  Each independent map contributes its mean across 54 locations.
  Evaluate autocorrelation MSE, excess one-step prediction MSE given 12
  lags, availability, unit penalty for missing correlations and descriptive
  null rejection. Report selection frequencies and descriptive paired
  95% intervals within each setting. No confirmatory pooled winner,
  calibration adjustment or interval recommendation.
- [Stage](motor_data.py) the public motor task from
  [OpenNeuro ds000114](https://doi.org/10.18112/openneuro.ds000114.v1.0.2),
  [Gorgolewski et al. (2013)](https://pmc.ncbi.nlm.nih.gov/articles/PMC3641991/).
  The local release description says 1.0.1. All 20 images and the motor
  event and imaging sidecars match the public 1.0.2 repository. The
  [manifest](motor-pairs.json) pins those inputs. Use all ten people.
- Retain all 184 frames per visit at TR 2.5 s. Use two-pass AFNI rigid
  registration to the first frame of the test session, heptic interpolation
  and eight slices of padding. Use the central nine-slice training slab,
  nominal 4 mm voxels, all three task regressors (32 midpoint samples per
  epoch), an intercept, seven cosine drifts and six motion columns. Keep
  the finger term last. Report mask overlap and mean-image agreement for
  quality review. Never filter locations or subjects using the later visit.
- Select only within the test visit. Score the retest at 512 prespecified
  locations per subject or all if fewer are available, drawn from the middle
  three slices of the first visit using seed 5133033 and subject index.
  Compare paired mean angular loss by person with descriptive 95% intervals.
  Sessions can differ in motion, physiology, registration and behavior.
  This is a test of repeat-session prediction, with no truth labels.
