# Task prediction across three runs

On the [BART task](BART.md), the adaptive model gave the lowest mean
prediction loss of the 17 configurations. It gave lower loss than AFNI
for 15 of 16 people. Its lead over the same model without the short-lag
correction is uncertain. All methods produced scores for all 16,384
held-out locations across the two test runs.

Each model estimates temporal dependence on run one. The [loss](METHODS.md#scores)
measures how well the resulting shape predicts the residual direction
in later runs, in nats per dimension relative to white noise. More
negative values indicate better prediction. The mean gives the same weight
to each test run within a person, then to each of the 16 people. The
intervals use 16 paired differences, one per person.

| Model | Mean loss | Adaptive minus model | Descriptive 95% interval | People favoring adaptive |
|---|---:|---:|---:|---:|
| Adaptive | −0.010397 | — | — | — |
| Without short-lag correction | −0.010255 | −0.000142 | [−0.000307, +0.000023] | 10 |
| Without spatial priors | −0.010136 | −0.000261 | [−0.000402, −0.000119] | 12 |
| Local AR(6) | −0.009415 | −0.000982 | [−0.001326, −0.000638] | 14 |
| Rust voxelwise REML | −0.009091 | −0.001306 | [−0.001774, −0.000838] | 15 |
| AFNI | −0.009090 | −0.001306 | [−0.001773, −0.000839] | 15 |
| SPM FAST | −0.007670 | −0.002727 | [−0.003794, −0.001659] | 15 |
| SPM AR | −0.005683 | −0.004713 | [−0.006625, −0.002801] | 16 |
| FILM | −0.001850 | −0.008547 | [−0.010653, −0.006441] | 16 |

See [all 17 methods](results/bart.json), [individual scores](results/bart.csv),
[staging checks](results/bart-staged.json) and [execution receipts](results/bart-execution.json).
This was a separate test of the already chosen model on a public task.
Activation, physiology and motion can differ between runs. The experiment
supplies no direct observation of covariance truth, coverage or detection
power.

## Execution note

The first batch stopped while processing the seventh participant.
Octave 11.1 reported `S(_,5): out of bound 4 (dimensions are 9x4)`
at normest1 line 209, called by condest line 238 and spm_reml line 181.
No completed files were available for participants 07 and 08. The
worker pool reported only the first exception. Participants 14–16
still needed processing when the pool stopped.

Both missing fits completed in fresh Octave processes using the original data,
models, Octave and SPM sources and tolerances. The remaining three
were processed with the same protocol. The [original runner](bart_test.py)
validated the input records, method order, output shapes and score
hashes for all 16 participants before aggregation. All scores here use
the first complete output for each person. Reported availability describes
completed outputs after recovery. The implementation of normest1 uses
random draws, so retrying an unchanged fit can follow a different
numerical path.

As a sensitivity check, leaving out both interrupted cases gives
an adaptive minus AFNI difference of −0.001482. The means still favor
adaptive against each of the five planned peers in this 14-person subset.
The full 16-person result remains the comparison of interest.
