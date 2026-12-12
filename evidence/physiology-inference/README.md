# How much power does protection against physiological noise cost?

**It depends on the contrast.** The new intervals covered the true effect
about 95% of the time in both original problem cases. On the rapidly
sampled task the new rule cost about one percentage point of power
relative to knowing the covariance shape. For the slow two-run task
it cost about 17 points. Even an ideal test in the [class studied](POWER.md)
cannot stay within ten points of known-shape power
throughout the proposed drift range. Continuous frequency bands
also worked on two block schedules. [The third exposed a power
limit](#a-limit-on-pulse-protection) even within the assumed model.

**Recommendation.** Check the exact task schedule, censor pattern and
noise assumptions before analyzing outcomes. For very slow contrasts,
consider more independent runs or faster task timing if the scientific
question permits. For existing scans, report sensitivity to prespecified
alternatives. Earlier pulse and breathing measurements did not give a
clear detection benefit in our paired recordings. They cannot justify a
tight cap on drift. The methods remain experimental. The Rust API and
defaults are unchanged.

[Try the design and power checks](USE.md) · [See all comparisons](TABLES.md) ·
[Download estimates](results/estimates.csv) · [Reproduce the study](REPRODUCE.md)

## Two failures and a control

The [previous study](../ordinary-inference/README.md) found two failures
of the directional ARMA interval. An envelope over 19 covariance shapes
restored coverage there and sometimes more than doubled the width elsewhere.
We compared the methods on the same fresh draws. Directional ARMA again
fell short, with 90.21% coverage for breathing noise and 85.68% for drift.

The reference is generalized least squares (GLS) using the true
covariance shape and estimating the noise scale. We measure power as
the fraction of intervals excluding zero when the effect is 2.8 true
GLS standard deviations. That gives about 80% reference power.
Percentages of drift, breathing or pulse refer to shares of noise
variance. The [fixed template](VALIDATION.md) allows each component
separately. It includes drift up to 60%, breathing up to 40% at .286 Hz
and pulse up to 30% at 1.016 Hz. We chose these two frequencies to
match the earlier synthetic examples.

![Comparison on mixed drift, white noise and respiratory noise](results/summary.svg)

The [prespecified tolerances](PLAN.md) require the full 95% Wilson
coverage interval inside 93–97%, a failure upper limit of at most 1%,
mean width at most 1.25 times the reference and power loss at most ten
percentage points. Both cost criteria use paired upper 95% limits.
We set these tolerances for this investigation. Each preparation uses
a fresh set of calibration draws, called a bank. The fixed template
must pass in both banks. The table gives the range across those two
preparations. [Paired uncertainty limits](TABLES.md) are reported separately.

| Fixed template, both preparations | Coverage | Width ratio | Power | Reference power |
|---|---|---|---|---|
| Rapid task, 25% breathing noise | 95.36–95.42% | 1.014–1.017 | 78.38–78.61% | 79.40% |
| Slow task, 40% long drift | 95.48–95.53% | 1.218–1.221 | 62.68–62.82% | 79.51% |
| Slow task, white noise | 95.46–95.66% | 1.076–1.084 | 73.56–73.99% | 79.63% |

The 19-shape envelope **performed better on the original drift
mixture**, with 95.84% coverage, 1.177 times the reference width and
71.14% power. With white noise on the same design it covered 39,990
of 40,000 true coefficients, cost 2.54 times the width and detected
only about 4% of effects. Choosing the better method for a given
scan would require knowing more about its noise.

The [new interval](MATH.md) combines GLS estimates using restricted
likelihood weights. It learns a common rule for half-widths, then
calibrates that rule on independent simulated residual directions before
seeing the target. This avoids taking the outer limits of many separate
intervals. On the respiratory example, using the new construction with
the old 19 shapes already gave 78.68% power. Removing the periodic
components from the new template reduced coverage to 91.77%. The gain
cannot be attributed solely to individualized physiology.

## Why slow drift is difficult

The slow regressor spans roughly one cycle per run. There are only two
runs and 158 retained observations. A long fluctuation can resemble the
effect of interest. [Targeted training](FOCUS.md) with a 45% drift cap
met both original benchmarks on fresh draws, reaching 71.0% power at
40% drift. But power was only 51.8–52.7% at 11% drift and 57.8–58.8%
at AR(.4). At 60% drift, outside that cap, coverage fell to 92.95–93.03%.

The [power calculation](results/path_bound.json) explains why adjusting
the estimator alone cannot solve the general problem. Take the noise
to be a mixture of short and long exponential correlations with time
constants of 3 and 50 seconds. Under an effect with only the **short**
component, the target is 69.465% power. Requiring 95% coverage under
zero effect with 25% long drift limits that power to **59.60%**.
Even allowing 93% coverage gives an upper bound of **68.98%**.
Zero long drift here means the short exponential alone, distinct from
the white-noise control.

This bound concerns tests invariant to nuisance shifts and positive
rescaling with unknown scale, averaging power over both signs or using
a symmetric test. It assumes no extra observation informative about
the competing covariances. Its joint 99.9% limit concerns numerical
integration. It does not measure uncertainty about actual scanner noise.

For the **40% alternative itself**, the [original upper bound](results/bound.json)
and [refined calculation](PRECISION.md) with a 60% drift null leave the
target open. The refined limit is 69.4735%. Also requiring coverage
of at most 97% at 15% drift gives [69.4550%](results/refine.json).
This tiny shortfall has little practical significance. Changing the
short time constant under the null to 2.75 seconds gives a separate
[68.87% upper bound](results/sensitivity.json).

The [design comparisons](TABLES.md#changing-task-timing-or-run-count)
offer a more consequential change. At 40% drift, doubling to four
independent runs yielded 70.8–72.2% power. Making the sinusoid four
times faster on the original rows yielded 77.4–77.5%. Both passed
on this mixture. These percentages compare effects standardized for
each design. At the **same coefficient** as in the slow two-run task,
four runs gave 94.9–95.4% power. The faster task reached 99.96%,
though changing the timing can change the scientific question.

## Where frequency information helps

A physiological frequency can appear much slower when sampled. In the
[continuous-band study](BANDS.md), moving the true pulse to 1.091 Hz
on the slow design left the fixed template at 87.66% coverage.
Protecting a band of ±.075 Hz restored 95.74% coverage at 73.80%
power. Continuous bands passed 12 of 12 frequency checks on the rapid
task and 8 of 12 on the slow one. On the 40 s block design all 12
became too conservative.

![Projection of a pulse component onto the 40 and 30 second tasks](results/alias.svg)

The curve uses only the design. On the left, the original grid misses
the variance maximum near the task frequency. Continuous protection
required an extra 10.9% in width. [Adding a fitting frequency selected
from the task](ALIGNMENT.md) reduced that increase to 1.1–1.7% on fresh
preparations. Each revised bank passed 18 of 19 checks. At a 21% pulse
component of 1.0341 Hz the loss was still 11.1–11.3 points. On the
30 s design the original grid already came close to the peak.
Each method passed 13 of 19. The transfer criterion failed.

[Simultaneous drift, breathing and pulse](JOINT.md) was a separate
test with fixed frequencies. Its continuous model passed all eight
in-range mixtures for the faster sinusoid, event task and 40 s blocks,
seven for the rapid task and two for the slow task. A different
pulse or breathing frequency can invalidate this protection. The
frequency-band and simultaneous-component results cannot be combined
into one guarantee.

## Can the same rule handle a new schedule?

We [froze one further comparison](FOLDED.md). Within each sampled
frequency band, we spaced the fitted frequencies according to the
decay time of that oscillator. We also asked the optimizer to limit
the largest expected width ratio across training shapes. This
**balanced** rule used the same fitting grid as a comparator minimizing
average squared width. Both used the same calibration draws,
independent of training and evaluation.

The [balanced results](TABLES.md#balancing-the-worst-expected-width)
below require both banks to pass on the same case. The 35 checks per
design comprise 19 fixed probes and 16 fresh combinations of frequency
and amplitude. The last three columns show the range or worst observed
cost across these probes and both banks.

| Block period / TR | Passed | Coverage | Largest width ratio | Largest power loss |
|---|---|---|---|---|
| 40 s / 2 s | 35/35 | 95.23–96.32% | 1.115 | 8.44 points |
| 30 s / 3 s | 35/35 | 95.20–96.52% | 1.134 | 9.43 points |
| 28 s / 1 s | 17/35 | 95.09–97.36% | 1.307 | 21.57 points |

The two earlier schedules met the criterion. On the 40 s design,
minimizing average squared width still missed one probe. On the 30 s
design both objectives passed. **Transfer failed.** On the new 28 s
schedule all seven probes near the task frequency missed the power
goal. With simultaneous drift, breathing and pulse at different decay
times, outside the model, coverage fell to 82.31%.
The schedules also differ in run length and censoring. This comparison
cannot isolate the effect of TR.

### A limit on pulse protection

The [post hoc calculation](PULSE_POWER.md) uses only the proposed noise
models and the three designs. With one scan per second, a pulse at
1 + 1/28 Hz has the same sampled cosine as the 28 s task frequency.
A random fluctuation can then resemble a task effect. How much power
can *any* test with the stated invariances attain at its least favorable
pulse example?
We considered 22 alternatives and 36 null entries per schedule. For a
test to meet our objective, its minimum power would have to reach the
second column. The last two columns give
[numerical upper bounds](results/pulse_power.json)
assuming the stated false positive ceiling for every listed null.

| Period | Power required | Bound at 5% | Bound at 7% |
|---|---|---|---|
| 40 s | 69.65% | 74.96% | 80.09% |
| 30 s | 69.44% | 73.98% | 79.32% |
| 28 s | 69.55% | **65.07%** | 72.07% |

For the 28 s schedule a test in this class controlling false positives
at 5% must miss the power target on at least one pulse example. The bound is higher
than the worst observed power of 57.96%, so the size of any attainable
improvement is still unknown. The other five power bounds are
inconclusive. The six bounds have joint numerical confidence of 99.9%
under ideal simulation. A [separate R calculation](results/pulse_checks.json)
using 131,072 fresh signals and a different likelihood formula
confirmed the exclusion with a 65.25% upper limit.

## What the recordings show

We used [32 paired public recordings](PUBLIC.md) from
[OpenNeuro ds003592](https://openneuro.org/datasets/ds003592/versions/1.0.13)
at TR 3 s. The first session supplied peripheral peaks. The second
supplied motion-corrected resting data and a check on peak stability.
Among valid pairs, median absolute changes were .0125 Hz for breathing
and .025 Hz for pulse. Illustrative bands centered on the benchmark
frequencies contained only 16 of 30 breathing peaks and 14 of 32
pulse peaks at the next session.
Centering the same bands on each person's first session increased
the counts to 28 of 30 and 30 of 32. This comparison is descriptive.
We used those session differences to choose the band widths.

All participants contributed 256 locations each. With the same added
signal, using each person's first-session **point estimates** in place
of the two fixed frequencies changed detection by −0.02 percentage
points for blocks (paired 95% limits −0.38 to +0.31) and +0.29 for
randomized events (−0.09 to +0.71).
The [participant summaries](TABLES.md#public-recordings) also show
pseudo-task detections and interval widths. These are descriptive
sensitivity checks. They do not establish real task coverage, clinical
performance or spatial error control.

## Evidence and scope

The [core protocol](VALIDATION.md) covers 111 cases. Five separate
follow-ups retain the earlier failures. Together these six panels
cover **537 cases with 40,000 independent datasets each**, 21.48 million
datasets in total. All known-shape controls passed. All 2,848 method
comparisons delivered every fit. Paired methods and shifts reuse draws.
Intervals for individual results do not control error across the entire
study. Some exploratory panels have only one calibration bank.

The [mathematical lower bound of 95% coverage](MATH.md) assumes a
fixed full-rank design, correct mean, independent run starts, one Gaussian covariance
shape in a specified family and a common unknown scale. It averages
over fresh calibration randomness. It cannot guarantee near-nominal
coverage, useful power, or performance for an arbitrary fixed bank.
The [physiological literature](PLAN.md) motivates the form of these
models. Amplitudes and decay times are study assumptions. On the rapid
task, a change in the noise regime during the run gave 91.45–91.53%
coverage and a white-plus-slow mixture gave 90.59–90.71%.

- A [fresh R comparison](results/checks.json) checked 21 covariance
  matrices and 58 calibration points. Maximum absolute differences were
  below 4.1 × 10⁻¹⁵ for the estimate, half-width and diagnostic SE and
  1.31 × 10⁻⁸ for the calibration roots. A [second independent R
  calculation](results/refine_checks.json) checked the refined control
  integral and power reference.
- [Replay checks](REPRODUCE.md) reproduce every synthetic input hash
  and known-shape decision. The [last audit](results/audit_folded.json)
  also checked 12 calibration roots by direct dense fits and reproduced
  960,000 outputs through the separate one-bank implementation.
  [External checks](results/audit_external.json)
  reproduced 128 peak measurements or missingness flags and 16,384
  direct assignment decisions. No images or physiological traces are
  included here.
- [Fixed-template cost](results/cost.json) for 50,000 preloaded targets
  on a shared Apple M3 Max with one worker, medians of three warm repeats,
  was 3.88 s preparation and 0.79 s application on the slow design,
  19.87 s and 2.78 s on the rapid one. Whole-process peaks including
  inputs were 222 and 297 MiB. Reloading the preparation reproduced the
  outputs exactly.
  [Continuous extensions](TABLES.md#computation-for-the-continuous-extensions)
  took minutes to prepare and remain research tools.

[Source and result hashes](results/ledger.json) ·
[Step-by-step replay](REPRODUCE.md) · [Research CLI](USE.md)
