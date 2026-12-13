# When noise follows the schedule

**Choosing a noise frequency from the design repaired the original
near-task coverage failures on both block schedules. The protected tests
lost too much power to recommend as a default.** This is a separate,
single-contrast sensitivity analysis. The adaptive covariance estimator
and its reported standard errors are unchanged.

An oscillation close to the task period can inflate apparent task effects.
Estimating noise only after regressing out the task can obscure this
oscillation. We used the planned design to identify the frequency that
would contribute the most variance to the OLS contrast, before observing
a time series. We added that frequency to the population model's ranges,
with an 18 s decay constant and a 0–30% share of total variance. These
are modeling assumptions. They do not follow from the task alone.

## A direct test on new observations

For each design and noise pattern we generated 40,000 independent Gaussian
series. Two independently trained and calibrated versions of each rule
used the same series. The ranges below span those two versions. The
[full ledger](results/peak.csv) contains sampling intervals. Power is
the probability of detecting an effect 2.8 true GLS standard deviations
from zero. Known-shape GLS still estimates residual scale.

| Original near-task noise | Population coverage | Coverage with extra frequency | Power with extra frequency | Power lost vs known shape | Width vs known shape |
|---|---:|---:|---:|---:|---:|
| 40 s blocks | 92.63–92.73% | 95.58–95.60% | 68.01–68.17% | 11.12–11.28 points | 1.147–1.149× |
| 28 s blocks | 84.22–84.35% | 95.49–95.57% | 61.66–62.65% | 16.55–17.54 points | 1.214–1.228× |

Both coverage improvements came with a loss exceeding ten percentage
points. The extra protection also costs power in some settings with no
near-task oscillation. With the pink background on the 28 s task, power
was 62.17–62.58%, about 17 points below the reference.

## How often did both requirements hold?

Each row contains 14 scenarios, including the nine original laws and five
additional stresses. Each count requires passing both calibration banks.
The counts summarize this chosen panel. Applicability to real scans
remains unknown.

| Schedule | Population coverage | Extra frequency coverage | Population coverage and precision | Extra frequency coverage and precision |
|---|---:|---:|---:|---:|
| 40 s blocks | 9 | 12 | 9 | 8 |
| 28 s blocks | 7 | 11 | 7 | 6 |
| Rapid events | 12 | 13 | 12 | 13 |
| Slow blocks | 11 | 12 | 11 | 12 |

A narrower oscillation with 36 s decay and 45% variance lies outside the
added range. Coverage then fell to 90.27–90.36% and 90.31–90.64% in the two
primary designs. Extending the model in one direction leaves other
departures possible. A failure here establishes a limit of this rule. It
does not establish that a more efficient solution is impossible.

The [protocol](PEAK.md) and [source hashes](results/peak-inputs.json)
precede these fresh draws. [Calibration records](results/peak.json) retain
the optimization, inputs and controlling shapes. The
[checker](check_extensions.py) reconstructs the peak variance, the score
tests for coverage, the paired decisions and known-shape power against
the noncentral t distribution. The earlier [mathematical argument](../physiology-inference/MATH.md)
specifies what is protected under the declared Gaussian paths. A coverage
lower bound allows conservative intervals. The empirical requirement here
also rules out excessive coverage and excessive cost.
