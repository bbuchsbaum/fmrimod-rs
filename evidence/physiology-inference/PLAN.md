# Can physiological information protect intervals without wasting power?

Starting point [e2fbcba](https://github.com/bbuchsbaum/fmrimod-rs/commit/e2fbcba8b00be17bb596d2dc56a117e2f97e08c3).
Mote bd-01M9NWRX43ZEJB628BCZ5B6T10 under R4. Preserve the
[previous experiment](../ordinary-inference/README.md). This is a new
investigation of the same single prespecified first-level contrast,
with fixed retained times and no matched nulls. Do not change defaults.

## Decisions before screening

1. Repeat the exact 3 s plus 50 s time-scale mixture and respiratory failure
   using fresh outcomes. Keep the earlier white, moderate and persistent
   AR controls and fit the [19-law hull](../ordinary-inference/SUPPLEMENT.md)
   on the same outcomes. Add independent, between-grid mixtures, respiration,
   cardiac aliasing, combinations and multiple task designs. Distinguish
   knowledge of population ranges from an independently measured frequency.
   Never choose the family by looking at a target fit. Include severe
   departures and errors in the measurement as explicit stresses.
2. Consider stationary Gaussian sums of white, short and slow exponential
   components and damped periodic terms. Evaluate in **seconds**, using the
   actual TR, original within-run lag and independent restarts. Aliasing
   then follows from sampling. Background on [autonomic and aliased
   frequencies](https://pmc.ncbi.nlm.nih.gov/articles/PMC3720818/) and
   [slower systemic fluctuations](https://pmc.ncbi.nlm.nih.gov/articles/PMC6702789/)
   motivates the components. No physiological measurement establishes
   their amplitudes, time constants or Gaussianity. Treat the ranges as
   study assumptions. Include a comparison changing the family alone
   and one changing the statistical method. Look for avoidable cost from
   taking an outer envelope of many intervals.
3. Develop with seed families 46100xx only. Evaluate frozen contenders
   on untouched outcomes and fresh calibration draws with 46200xx seeds.
   Record the actual cases, method and comparison rules in a second
   protocol before confirmation. Count independent datasets, never count
   reanalyses as new observations. Preserve all failed scenarios. Include
   dense linear algebra, an analytic limiting case and a fresh base R
   calculation. Check invariant shifts, scaling, elapsed time, ranks,
   residual divisor and units. Benchmark the cost of preparation and
   repeated application separately. Keep any useful procedure experimental.
4. For a 95% interval require the full 95% Wilson coverage interval to
   lie in [93%,97%] and the upper Wilson limit on failure to be at most
   1%, using at least 20,000 datasets per primary case. Require the
   known-shape control as well. Report conditional and joint coverage,
   attempts, failures and bias. For an SE recommendation also require mean
   SE divided by empirical SD to lie in [.95,1.05]. Direct confidence
   sets without an SE cannot earn that recommendation.
5. Define **useful precision** relative to GLS with the true covariance
   shape, scale estimated using residual df. Mean full width must be at
   most 1.25 times that reference. At a positive shift of 2.8 true GLS
   SD, power loss must be at most ten percentage points. Require both
   paired upper 95% limits to meet these thresholds. The reference has
   about 80% power, so this rules out losing more than about one
   detection in eight. These are proposed study tolerances. Report
   measured trade-offs even on failure, including effects of 1 and 4 SD.
   No averaging away a failure or claiming power from a liberal test.
6. Separate exact finite-family arguments, empirical between-grid checks
   and descriptive external diagnostics. A lower coverage bound alone
   does not establish near-nominal coverage. No spatial or group claims.

## External reservation

Use [OpenNeuro ds003592](https://openneuro.org/datasets/ds003592/versions/1.0.13)
([descriptor](https://doi.org/10.1038/s41597-022-01231-7)) as a different
acquisition from the earlier UCLA experiment. Sort public subject folder
names by SHA-256 of UTF-8 range20261212 followed by the folder name.
Use the first 32 with session 1 and 2 pulse and respiration files and
session 2 echo 2 rest BOLD available. Record unavailable files. Do not
replace people based on time series, motion, signal quality or outcomes.
Use only session 1 peripheral waveforms to set individualized frequencies.
Session 2 waveforms check transfer. Preserve missing/invalid measurements.
Freeze processing, sampling, pseudo-task and fallback rules before target
analysis. Use motion-corrected native-space series, fixed nuisance and
censor processing, synthetic designs independent of data, and paired
injections. Treat people as independent clusters. Recovery of an added
coefficient or agreement with a pseudo-task null cannot certify coverage
of unknown task activation.
