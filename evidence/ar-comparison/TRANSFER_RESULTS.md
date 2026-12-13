# When does sharing noise estimates help?

**Local AR(6) was the best estimator on a smoothly varying AR(6)
field.** Rearranging the neighbors while keeping each target unchanged
more than quadrupled its autocorrelation error. At the opposite extreme,
estimating one common shape worked best when the entire image had the
same noise.

The [primary comparison](PRIMARY_RESULTS.md) used two block designs
with nine noise laws per volume. The following tests keep that estimator
fixed. They are descriptive and have no authority to change the primary
decision or recommend nominal intervals.

## Changing the acquisition

The [protocol](PROTOCOL.md) reserved 1,000 new maps for each of three
settings. Rapid events used 240 scans at TR 0.72 s. Slow blocks used
192 scans at TR 3 s and a 72 s period. Both included negative lag-one
correlation, highly persistent noise, an order-eight process and
oscillations with changed parameters. The homogeneous control used
128 scans at TR 2 s, 40 s blocks and one white plus exponential
mixture everywhere.

| Method | Rapid events | Slow blocks | Homogeneous |
|---|---:|---:|---:|
| Adaptive | 0.008091 | 0.015468 | 0.004188 |
| No spatial prior | 0.010239 | 0.013416 | 0.001728 |
| No short-lag correction | 0.009126 | 0.014498 | 0.003802 |
| Local AR(6) | 0.047805 | 0.042793 | 0.001350 |
| One shared shape | 0.101609 | 0.108172 | 0.000036 |
| Rust FAST-style | 0.070694 | 0.069840 | 0.003928 |
| Rust voxelwise REML | 0.054057 | 0.038772 | 0.002830 |
| AFNI | 0.054058 | 0.038769 | 0.002829 |
| FILM | 0.069072 | 0.063953 | 0.004747 |
| SPM AR | 0.087606 | 0.063982 | 0.003930 |
| SPM FAST | 0.063279 | 0.050666 | 0.000302 |

These are mean squared errors at lags 1–24. Each map contributes equally.
[All 17 estimates](TABLES.md#dependence-on-the-design) and the
[event](results/event.json), [slow](results/slow.json) and
[homogeneous](results/homogeneous.json) reports retain paired differences,
forecast errors, missing fits and interval results.

The adaptive estimator had lower error than all five planned peers on
rapid events and slow blocks. The neighborhood prior had opposite effects
on the two schedules.

- On the [rapid-event maps](results/event-accuracy.csv), adding the prior
  reduced average error by 0.00215, with a descriptive paired 95% interval
  of [0.00202, 0.00228]. It helped in interiors and at edges, but increased
  error at isolated voxels by 0.00249 [0.00228, 0.00271].
- On the [slow maps](results/slow-accuracy.csv), adding the prior increased
  error by 0.00205 [0.00193, 0.00218]. All three location types favored
  learning shapes across the field without favoring nearby voxels. Excess
  prediction error was almost unchanged at 1.93% versus 1.92%. The designs
  differ in several respects, so this comparison cannot identify a TR
  threshold for switching.
- On the [homogeneous control](results/homogeneous-accuracy.csv), a
  single shape learned from the whole field was most accurate. SPM FAST
  was the best of the external fits. Estimating several shapes where
  only one was needed cost accuracy. One shape means one correlation
  sequence. The contrast and residual variance still vary voxel by voxel.

Average adaptive coverage was 94.71% for rapid events and 94.53% for slow
blocks. The lowest cell in the latter experiment covered 90.4% of null
effects at an isolated ARMA voxel. The 1,000 maps per acquisition are
insufficient for the primary qualification rule.

## Holding the target data fixed

In [1,000 additional pairs](CONTINUOUS.md), we generated a different
stationary AR(6) process at each voxel. In the first volume its coefficients
varied smoothly over space. In the second, we randomly rearranged the
coefficient vectors everywhere except at the 54 measured locations. We
kept the target time series exactly the same across the two volumes.
A method that fits each voxel independently should give the same answer
in both. A method that uses other voxels can change.

![Errors in two arrangements of the same AR coefficients, evaluated at identical target series.](borrowing.svg)

On the smooth fields, local AR(6) had the lowest mean autocorrelation
error, the lowest squared error in the six AR coefficients and the best
one-step prediction among the 17 methods. Its autocorrelation error was
0.00348 versus 0.00842 for adaptive. Permuting the other voxels raised
the local AR(6) error to 0.01603. The mean increase was 0.01255, with a
paired 95% interval of [0.01233, 0.01277]. The adaptive increase was
0.00031 [0.00007, 0.00054]. The voxelwise controls remained unchanged
within numerical tolerance.

**Different scores can favor different methods.** After permutation,
Nilearn AR(6) gave the smallest mean squared coefficient error, 0.00953.
The spectrum without a neighborhood prior had the smallest mean
autocorrelation error, 0.00869, and excess one-step MSE with six lags,
5.61%. Adaptive was close on autocorrelation, 0.00873. The paired
difference was 0.00003 [−0.00015, 0.00022]. Coefficient error weights
the six coordinates equally. Prediction error also depends on the
covariance of the observations being combined.

The [continuous-field table](TABLES.md#changing-only-the-neighbors)
and [full scores](results/continuous.json) include negative controls,
missing predictions and paired differences. Neighboring innovations
remain correlated in both layouts. Even a method without spatial weights
can change if it learns from the whole field.

## Choosing how much to share

The [within-run selector](SELECTION.md) compares three estimates on
two disjoint temporal segments. It chooses one strategy for the mask and
refits the entire run. The segments can remain dependent. We therefore
tested the decision on new simulated maps, 500 per setting, and on
ten people scanned twice during a motor task.

The [three-way rule](../../crates/fmrimod/src/pooling.rs) made a choice
on all 3,500 maps. Its mean autocorrelation error was lower than each
of the six external configurations on six of the seven settings. SPM
FAST did better on the homogeneous maps. These are comparisons of
means on the additional maps, with no claim of a new overall winner.

- On both block designs and the rapid events, it chose adaptive on
  all 1,500 maps. On slow blocks, it chose adaptive on 499 of 500.
  Here omitting spatial priors would have been better on average.
- On smooth AR(6) fields it chose local AR(6) on 303 of 500 maps.
  Mean error fell from 0.00857 for adaptive to 0.00540. Choosing local
  AR(6) in advance would have done still better at 0.00359.
- When the other voxels were permuted it omitted the neighborhood prior
  on 474 of 500 maps. Mean error was 0.00871 versus 0.00874 for adaptive.
  The difference was small and uncertain.

The [choice tables](TABLES.md#choosing-a-model-from-the-first-run) include
all settings and paired comparisons. The [map records](results/selection.json)
also give unit penalties for missing correlations and null rejection rates.

### Would one shared shape help?

After the first homogeneous control, we [added a fourth option](SHARED.md)
to an independent analysis of those same 3,500 new maps and the ten motor
participants. We required complete assessment data for this comparison.
That requirement excluded 230 of 500 maps for the 40 s design, 11 of 500
slow maps, 144 of 500 homogeneous maps and two motor participants.
The shared option improved the mean error among complete homogeneous
maps. Lost decisions dominated its performance once we counted a missing
estimate as unit error. The [original four-way results](results/shared-results.json)
retain these failures.

We then [recomputed all four validation fits](shared_support.py) in
the 387 incomplete cases. All losses of support came from the local AR(6)
fit on a shortened segment. At least 248 of the 256 locations remained
available in each direction. On their exact intersection, the largest
change from the original three validation losses was below 1.3 × 10⁻⁹.
This **retrospective** analysis uses the three-way rule’s original 95%
minimum and keeps the same assessment locations for every method.

The [replay](results/shared-support.json) delivered all decisions. The
shared fit won in 409 of 500 homogeneous maps. Mean error fell from
0.00173 to 0.00034, compared with 0.00031 for SPM FAST. The paired
difference from SPM FAST was +0.000031 [−0.000048, +0.000109].
The other six simulations had no changes from the three-way choices.
At the motor retest the shared fit was chosen in three of ten people.
The mean loss increased by 0.00105 [−0.00044, +0.00253] across all ten.
These results support using one shape when there is independent reason
to expect homogeneity. They give little reason to enable a fourth choice
routinely. The Rust selector retains its three original alternatives.

## Predicting another visit

The [motor experiment](SELECTION.md#independent-test) used all ten
participants in OpenNeuro ds000114. Coverage of the brain mask at the
second visit ranged from 495 to 512 of the 512 prespecified coordinates.
We kept all 5,120 locations, including the 38 outside that visit's mask.
Whole-brain mask Dice overlap ranged from 0.973 to 0.989. The correlation
of the two mean images within the union of the masks ranged from 0.852
to 0.963. Registration and changes between sessions remain sources of
error. See the [staging records](results/motor-staged.json).

The fixed adaptive fit had the smallest mean loss among the methods
with complete results. It predicted better than AFNI in eight of ten
people. The mean difference was −0.00346, with a descriptive paired
95% interval from −0.00777 to +0.00085. It predicted better than SPM FAST
in nine of ten, with mean difference −0.00607 [−0.00926, −0.00289].
The ten people give limited precision.

The three-way selector chose adaptive for five people and the model
without the neighborhood prior for five. Its loss relative to fixed
adaptive was +0.00059 [−0.00005, +0.00124]. Across all 5,120 locations
both methods supplied predictions. See [participant scores](results/motor.csv),
[decisions](results/motor-choices.csv) and the
[task comparison](TABLES.md#prediction-during-tasks).

### A failed fit

The pooled Rust FAST-style estimator reached its 48-step limit for
one participant, losing 512 predictions. The [original results](results/motor.json)
retain that failure. Native SPM FAST completed all ten fits.

After scoring, a [separate diagnostic](fast_budget.py) reproduced all
ten original outcomes. Raising the cap to 256 with the same convergence
tolerance let the missing fit converge after 52 steps and left the other
nine outputs byte-identical. Across all ten, tightening the tolerance
from 1e−9 to 1e−11 with a 1,024-step limit changed autocorrelations by
at most 0.000019 and relative SEs by less than 0.000008. The
[diagnostic results](results/motor-fast-budget.json) suggest raising
`FastOptions.max_iterations` when fitting this kind of data. They have
no effect on the ranking or the original settings.

## Replaying the choice on the earlier cohorts

The [replay](selection_replay.py) uses only the original run-one data
to choose a method, followed by a separate join to the completed test
scores. We added this analysis after seeing the original comparisons.
It uses the same three choices, 256 assessment locations and selection
rule. It supplies no additional independent participants.

At TR 1 s the rule selected adaptive in 26 of 27 resting participants.
At TR 3 s it selected adaptive in 17 of 27. For BART the count was 15 of
16. The remaining choices all omitted the neighborhood prior. In the
TR 3 s cohort, omitting the prior hurt predictions for eight of those ten
people. Mean selected minus fixed adaptive loss was +0.000261 across
all 27 people, with a descriptive 95% interval of [+0.000061, +0.000462].
For TR 1 s and BART only one person per cohort changed, providing
little evidence about repeat performance. The slow-block simulation
alone would have given a misleading reason to remove the neighborhood
prior from slow acquisitions.

See [all decisions](results/pooling-replay-choices.json) and
[paired comparisons](TABLES.md#replaying-selection-on-previously-seen-cohorts).
