# Supplementary task transfer test

The [primary protocol](PROTOCOL.md) names two resting datasets. This extension
adds real task regressors. It is exploratory. The [estimator](CANDIDATE.md)
and all its settings remain unchanged. Some resting and 40 s simulation results
were already available when adding this test. The BART comparison is specified
before looking at any task prediction scores. It cannot rescue a failed primary
criterion.

## Data

Use all 16 participants and three runs each in the public
[Balloon Analog Risk Task](https://doi.org/10.18112/openneuro.ds000001.v1.0.0)
from OpenfMRI, made available through OpenNeuro. See
[Schonberg et al. (2012)](https://doi.org/10.3389/fnins.2012.00080) and the
[original README](https://github.com/OpenNeuroDatasets/ds000001/blob/master/README)
for the task and attribution, including NSF OCI-1131441. Three participants'
preprocessed derivatives were used for [earlier software checks](../real-multirun/README.md).
This analysis starts from raw functional images. It makes no use of anatomical
images, prior fitted values or behavioral outcomes beyond the event table.

[Manifest](bart-pairs.json) pins the 48 public image sizes and git-annex MD5
hashes and SHA-256 hashes of the event tables and metadata. [Download](bart_cache.py)
uses the public OpenNeuro S3 objects and records a SHA-256 manifest at the
destination. Keep scans outside Git.

## Procedure

- [Preparation](bart_data.py) uses all 300 volumes per run at TR 2 s. Register
  each run to the first frame of run one with the pinned AFNI 3dvolreg.
  Use a central nine-slice run-one 3dAutomask slab. Select at most 512
  locations in its middle three slices with seed 5130401 and participant
  index. No spatial smoothing or censoring. As in the main study, shift
  the common intercept only if necessary to keep training inputs positive.
- Fit separate designs per run. Use an intercept, nine cosine drifts,
  six rigid motion series, four event types and their centered modulators
  when supported. Integrate each trial over its recorded duration with eight
  midpoint samples and the same double-gamma response as in simulation.
  Standardize nonconstant terms. Retain the pump main effect, skipping
  nuisance terms that are constant or bring the condition number to 1e6.
  The task model is a common working model. Unmodeled responses may remain.
- [Test](bart_test.py) fits all 14 main estimators and the three
  [additional estimators](SUPPLEMENT.md) on the first run. For runs two
  and three, score the residual direction under all 299 estimated lags
  after projection off that run's design. No refitting of autocovariance.
  Lower is better, with zero for a white working model.
- Average common-target differences between the frozen candidate and
  each comparator separately within a test run, then equally across
  the two runs for each person. Both must contribute. Include individual
  run means, available and common counts, paired means and descriptive
  95% and 99% t intervals over participants. Retain all failures.
  These measures concern prediction across runs. Neither activation
  truth nor the true task-noise covariance is observed.
