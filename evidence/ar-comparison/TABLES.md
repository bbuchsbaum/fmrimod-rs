# Detailed comparison tables

Read the [interpretation](README.md), [methods](METHODS.md) and [decision rules](CANDIDATE.md) first. [Regenerate these tables](tables.py) from the [numerical receipts](results/). A dash indicates no estimate.

## Estimation on the two primary designs

Each of the 10,000 independent maps has equal weight. Error is the mean squared autocorrelation error at lags 1–24. Excess is one-step prediction MSE above the optimal 12-lag MSE, as a percentage of the optimum. Both favor smaller values. Missing counts use 540,000 attempted locations. The penalty column assigns unit error to every missing autocorrelation. The paired differences use common sites in each map.

The first five differences use 99% intervals, which control the planned family of five comparisons at 5%. The other differences use descriptive 95% intervals. Negative differences favor the adaptive model.

| Method | Error | Adaptive − method | Penalty | Missing ACF | Excess | Missing predictions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| adaptive | 0.00759 | — | 0.00759 | 0 | 1.36% | 0 |
| AFNI | 0.02026 | −0.01267 [−0.01272, −0.01262] | 0.02026 | 0 | 5.02% | 0 |
| FILM | 0.03645 | −0.02885 [−0.02891, −0.02880] | 0.03645 | 0 | 21.47% | 0 |
| SPM-AR | 0.04199 | −0.03440 [−0.03445, −0.03435] | 0.04199 | 0 | 30.49% | 0 |
| SPM-FAST | 0.02910 | −0.02151 [−0.02156, −0.02146] | 0.02910 | 0 | 15.30% | 0 |
| REML | 0.02026 | −0.01267 [−0.01272, −0.01262] | 0.02026 | 0 | 5.02% | 0 |
| REML-wide | 0.02738 | −0.01979 [−0.01990, −0.01968] | 0.02738 | 0 | 5.08% | 0 |
| voxel-AR6 | 0.02269 | −0.01510 [−0.01518, −0.01503] | 0.02269 | 0 | 13.62% | 0 |
| local-AR1 | 0.02885 | −0.02126 [−0.02131, −0.02121] | 0.02885 | 0 | 15.08% | 0 |
| local-AR6 | 0.02414 | −0.01654 [−0.01660, −0.01649] | 0.02414 | 0 | 11.54% | 0 |
| FAST-Rust | 0.04162 | −0.03402 [−0.03406, −0.03399] | 0.04162 | 0 | 25.10% | 0 |
| shared-shape | 0.03251 | −0.02492 [−0.02501, −0.02483] | 0.03251 | 0 | 13.92% | 0 |
| nonspatial | 0.01032 | −0.00273 [−0.00276, −0.00269] | 0.01032 | 0 | 1.93% | 0 |
| library | 0.00801 | −0.00042 [−0.00043, −0.00041] | 0.00801 | 0 | 1.68% | 0 |
| Nilearn-AR1 | 0.02596 | −0.01837 [−0.01841, −0.01833] | 0.02596 | 0 | 9.06% | 0 |
| Nilearn-AR6 | 0.03122 | −0.02362 [−0.02367, −0.02358] | 0.03122 | 0 | 11.79% | 0 |
| smoothed-YW6 | 0.03724 | −0.02964 [−0.02969, −0.02960] | 0.03724 | 0 | 22.96% | 0 |

## Dependence on the design

Autocorrelation error. The last three columns use 1,000 new maps each and are descriptive. The homogeneous maps give all regions one common covariance.

| Method | 40 s | 28 s | Event | Slow | Homogeneous |
| --- | ---: | ---: | ---: | ---: | ---: |
| adaptive | 0.00813 | 0.00705 | 0.00809 | 0.01547 | 0.00419 |
| AFNI | 0.01756 | 0.02296 | 0.05406 | 0.03877 | 0.00283 |
| FILM | 0.03274 | 0.04015 | 0.06907 | 0.06395 | 0.00475 |
| SPM-AR | 0.03492 | 0.04906 | 0.08761 | 0.06398 | 0.00393 |
| SPM-FAST | 0.02495 | 0.03326 | 0.06328 | 0.05067 | 0.00030 |
| REML | 0.01756 | 0.02296 | 0.05406 | 0.03877 | 0.00283 |
| REML-wide | 0.02912 | 0.02564 | 0.02648 | 0.04766 | 0.02363 |
| voxel-AR6 | 0.02467 | 0.02072 | 0.02639 | 0.04070 | 0.01149 |
| local-AR1 | 0.02371 | 0.03400 | 0.06573 | 0.04724 | 0.00215 |
| local-AR6 | 0.02063 | 0.02765 | 0.04781 | 0.04279 | 0.00135 |
| FAST-Rust | 0.03952 | 0.04371 | 0.07069 | 0.06984 | 0.00393 |
| shared-shape | 0.02978 | 0.03525 | 0.10161 | 0.10817 | 0.00004 |
| nonspatial | 0.01106 | 0.00958 | 0.01024 | 0.01342 | 0.00173 |
| library | 0.00867 | 0.00735 | 0.00913 | 0.01450 | 0.00380 |
| Nilearn-AR1 | 0.02342 | 0.02851 | 0.04906 | 0.04995 | 0.00481 |
| Nilearn-AR6 | 0.03184 | 0.03059 | 0.04177 | 0.06470 | 0.00707 |
| smoothed-YW6 | 0.03506 | 0.03941 | 0.06375 | 0.06779 | 0.00596 |

## Dependence on location

Autocorrelation error by position, including both targets at each position. An island is a voxel with noise unlike its neighbors. Each design has 90,000 attempted targets per position and method. The [40 s](results/block40-accuracy.csv), [28 s](results/block28-accuracy.csv) and [additional](results/supplement-positions.csv) tables retain missing counts.

| Method | 40 s interior | Edge | Island | 28 s interior | Edge | Island |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| adaptive | 0.00542 | 0.00627 | 0.01271 | 0.00423 | 0.00511 | 0.01181 |
| AFNI | 0.01761 | 0.01752 | 0.01757 | 0.02296 | 0.02298 | 0.02295 |
| FILM | 0.02890 | 0.02985 | 0.03946 | 0.03423 | 0.03575 | 0.05048 |
| SPM-AR | 0.03492 | 0.03492 | 0.03492 | 0.04906 | 0.04906 | 0.04906 |
| SPM-FAST | 0.02495 | 0.02495 | 0.02495 | 0.03326 | 0.03326 | 0.03326 |
| REML | 0.01761 | 0.01752 | 0.01757 | 0.02296 | 0.02298 | 0.02295 |
| REML-wide | 0.02904 | 0.02920 | 0.02912 | 0.02564 | 0.02567 | 0.02560 |
| voxel-AR6 | 0.02468 | 0.02470 | 0.02464 | 0.02075 | 0.02071 | 0.02070 |
| local-AR1 | 0.01543 | 0.02027 | 0.03542 | 0.02227 | 0.03114 | 0.04858 |
| local-AR6 | 0.01169 | 0.01502 | 0.03517 | 0.01386 | 0.02071 | 0.04837 |
| FAST-Rust | 0.03952 | 0.03952 | 0.03952 | 0.04371 | 0.04371 | 0.04371 |
| shared-shape | 0.02978 | 0.02978 | 0.02978 | 0.03525 | 0.03525 | 0.03525 |
| nonspatial | 0.01101 | 0.01104 | 0.01114 | 0.00944 | 0.00961 | 0.00968 |
| library | 0.00609 | 0.00692 | 0.01300 | 0.00459 | 0.00541 | 0.01206 |
| Nilearn-AR1 | 0.02344 | 0.02342 | 0.02339 | 0.02852 | 0.02851 | 0.02851 |
| Nilearn-AR6 | 0.03184 | 0.03181 | 0.03187 | 0.03051 | 0.03057 | 0.03070 |
| smoothed-YW6 | 0.03005 | 0.03369 | 0.04143 | 0.02881 | 0.03762 | 0.05180 |

## Inference on the primary designs

Each design has 27 cells, from nine noise laws and three positions. A pass requires both null and active targets, both coverage checks, delivery and a valid known-shape control. The last column adds the ten percentage point power requirement. The range spans the 54 conditional coverage estimates. Mean width is relative to known-shape GLS after standardization. Null and power use all attempts, including failed fits as no rejection. A high power value with excessive null rejection does not demonstrate useful sensitivity.

### 40 second period

| Method | Missing | Coverage | Joint | Range | Null | Power | Width × | Pass / 27 | With power |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| oracle | 0 | 95.01% | 95.01% | 94.4%–95.8% | 4.99% | 79.4% | 1.00 | 27 | 27 |
| adaptive | 0 | 94.47% | 94.47% | 89.7%–96.4% | 5.54% | 79.4% | 0.99 | 21 | 21 |
| AFNI | 0 | 93.46% | 93.46% | 88.3%–96.1% | 6.55% | 80.0% | 0.97 | 16 | 16 |
| FILM | 0 | 88.60% | 88.60% | 73.1%–99.1% | 11.40% | 83.3% | 0.88 | 1 | 1 |
| SPM-AR | 0 | 89.72% | 89.72% | 73.6%–99.9% | 10.29% | 77.3% | 0.97 | 2 | 2 |
| SPM-FAST | 0 | 93.14% | 93.14% | 78.3%–99.9% | 6.84% | 70.9% | 1.09 | 4 | 4 |
| REML | 0 | 93.46% | 93.46% | 88.3%–96.1% | 6.55% | 80.0% | 0.97 | 16 | 16 |
| REML-wide | 0 | 92.97% | 92.97% | 88.4%–95.0% | 7.05% | 80.6% | 0.96 | 14 | 14 |
| voxel-AR6 | 0 | 89.99% | 89.99% | 83.9%–93.1% | 10.00% | 82.0% | 0.91 | 0 | 0 |
| local-AR1 | 0 | 92.79% | 92.79% | 78.7%–99.3% | 7.22% | 76.3% | 1.03 | 12 | 12 |
| local-AR6 | 0 | 93.20% | 93.20% | 79.4%–99.5% | 6.80% | 76.4% | 1.02 | 12 | 10 |
| FAST-Rust | 0 | 92.54% | 92.54% | 77.7%–99.9% | 7.45% | 72.8% | 1.06 | 9 | 9 |
| shared-shape | 0 | 94.35% | 94.35% | 80.2%–100.0% | 5.63% | 66.8% | 1.17 | 6 | 6 |
| nonspatial | 0 | 94.18% | 94.18% | 89.4%–96.5% | 5.83% | 79.5% | 0.99 | 17 | 17 |
| library | 0 | 94.39% | 94.39% | 89.9%–96.3% | 5.62% | 79.3% | 0.99 | 19 | 19 |
| Nilearn-AR1 | 0 | 89.98% | 89.98% | 81.7%–93.9% | 10.05% | 85.0% | 0.87 | 0 | 0 |
| Nilearn-AR6 | 0 | 89.10% | 89.10% | 83.2%–92.3% | 10.92% | 85.2% | 0.86 | 0 | 0 |
| smoothed-YW6 | 0 | 89.21% | 89.21% | 75.6%–98.7% | 10.87% | 82.9% | 0.89 | 0 | 0 |
| directional-base | 0 | 93.02% | 93.02% | 88.4%–94.6% | 7.00% | 80.3% | 0.97 | 11 | 11 |
| directional | 0 | 94.51% | 94.51% | 91.4%–96.0% | 5.48% | 76.3% | 1.03 | 18 | 18 |
| envelope | 0 | 97.37% | 97.37% | 93.2%–99.3% | 2.67% | 64.2% | 1.22 | 1 | 1 |
| fixed | 0 | 95.28% | 95.28% | 91.8%–96.6% | 4.72% | 75.8% | 1.05 | 23 | 23 |
| population | 0 | 95.31% | 95.31% | 92.2%–96.5% | 4.68% | 75.0% | 1.06 | 24 | 23 |

### 28 second period

| Method | Missing | Coverage | Joint | Range | Null | Power | Width × | Pass / 27 | With power |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| oracle | 0 | 95.03% | 95.03% | 94.4%–95.7% | 4.99% | 79.5% | 1.00 | 27 | 27 |
| adaptive | 0 | 94.61% | 94.61% | 89.6%–96.4% | 5.35% | 79.0% | 1.00 | 23 | 23 |
| AFNI | 0 | 92.99% | 92.99% | 82.2%–96.2% | 7.01% | 80.2% | 0.97 | 17 | 17 |
| FILM | 0 | 88.42% | 88.42% | 67.8%–99.8% | 11.61% | 81.4% | 0.92 | 4 | 2 |
| SPM-AR | 0 | 86.37% | 86.37% | 66.0%–100.0% | 13.68% | 79.0% | 0.92 | 6 | 6 |
| SPM-FAST | 0 | 91.49% | 91.49% | 72.1%–100.0% | 8.52% | 67.8% | 1.14 | 6 | 6 |
| REML | 0 | 92.99% | 92.99% | 82.2%–96.2% | 7.01% | 80.2% | 0.97 | 17 | 17 |
| REML-wide | 0 | 93.00% | 93.00% | 82.7%–95.5% | 7.03% | 80.1% | 0.97 | 18 | 18 |
| voxel-AR6 | 0 | 92.31% | 92.31% | 83.1%–94.5% | 7.73% | 80.5% | 0.95 | 3 | 3 |
| local-AR1 | 0 | 91.65% | 91.65% | 71.3%–99.9% | 8.43% | 74.3% | 1.06 | 12 | 10 |
| local-AR6 | 0 | 92.51% | 92.51% | 73.1%–99.9% | 7.52% | 73.5% | 1.08 | 10 | 10 |
| FAST-Rust | 0 | 90.53% | 90.53% | 71.1%–100.0% | 9.48% | 70.8% | 1.08 | 2 | 2 |
| shared-shape | 0 | 92.94% | 92.94% | 73.6%–100.0% | 7.06% | 62.4% | 1.25 | 3 | 3 |
| nonspatial | 0 | 94.44% | 94.44% | 90.8%–96.3% | 5.53% | 78.8% | 1.00 | 19 | 19 |
| library | 0 | 94.62% | 94.62% | 89.6%–96.8% | 5.34% | 78.8% | 1.00 | 22 | 22 |
| Nilearn-AR1 | 0 | 90.36% | 90.36% | 74.2%–96.1% | 9.70% | 83.8% | 0.89 | 8 | 8 |
| Nilearn-AR6 | 0 | 89.79% | 89.79% | 79.3%–92.5% | 10.21% | 84.7% | 0.87 | 0 | 0 |
| smoothed-YW6 | 0 | 88.99% | 88.99% | 68.6%–99.9% | 11.07% | 80.6% | 0.94 | 3 | 1 |
| directional-base | 0 | 92.95% | 92.95% | 82.4%–95.6% | 7.09% | 79.8% | 0.97 | 17 | 17 |
| directional | 0 | 94.09% | 94.09% | 86.6%–96.4% | 5.91% | 76.8% | 1.02 | 21 | 19 |
| envelope | 0 | 98.23% | 98.23% | 95.3%–99.5% | 1.77% | 55.6% | 1.35 | 3 | 3 |
| fixed | 0 | 94.40% | 94.40% | 85.3%–97.2% | 5.63% | 77.1% | 1.02 | 21 | 21 |
| population | 0 | 94.47% | 94.47% | 84.5%–97.1% | 5.58% | 76.1% | 1.04 | 21 | 21 |

### Sensitivity at approximately matched size

A separate set of 2,000 calibration maps per design supplies the threshold for each method, law and position. The columns give the resulting rejection rates on new maps. The calculation uses knowledge of the true regime unavailable to an analyst. These rates serve only to interpret the power differences.

| Method | 40 s null | 40 s power | 28 s null | 28 s power |
| --- | ---: | ---: | ---: | ---: |
| oracle | 5.17% | 79.83% | 5.02% | 79.54% |
| adaptive | 5.21% | 78.84% | 4.97% | 78.33% |
| AFNI | 5.23% | 77.15% | 4.93% | 76.71% |
| FILM | 5.11% | 74.93% | 4.88% | 73.99% |
| SPM-AR | 5.17% | 77.27% | 4.97% | 78.07% |
| SPM-FAST | 5.13% | 77.61% | 4.98% | 78.41% |
| REML | 5.21% | 77.14% | 4.93% | 76.71% |
| REML-wide | 5.20% | 76.62% | 4.98% | 76.62% |
| voxel-AR6 | 5.03% | 69.58% | 4.91% | 74.33% |
| local-AR1 | 5.06% | 73.85% | 4.87% | 72.33% |
| local-AR6 | 5.09% | 75.17% | 4.84% | 73.64% |
| FAST-Rust | 5.15% | 77.73% | 5.03% | 78.49% |
| shared-shape | 5.10% | 77.29% | 4.95% | 78.14% |
| nonspatial | 5.19% | 78.48% | 4.96% | 77.63% |
| library | 5.16% | 78.53% | 4.92% | 77.95% |
| Nilearn-AR1 | 5.17% | 76.74% | 4.95% | 76.50% |
| Nilearn-AR6 | 5.08% | 74.48% | 5.01% | 75.21% |
| smoothed-YW6 | 5.07% | 74.02% | 4.86% | 72.96% |
| directional-base | 5.18% | 76.24% | 4.96% | 75.93% |
| directional | 5.14% | 75.62% | 5.01% | 75.41% |
| envelope | 5.16% | 75.96% | 5.04% | 74.84% |
| fixed | 5.18% | 77.41% | 4.95% | 76.86% |
| population | 5.17% | 76.76% | 5.02% | 76.27% |

See every noise law, position and effect in the [40 s](results/block40-intervals.csv), [28 s](results/block28-intervals.csv) and [additional](results/supplement-intervals.csv) intervals. The [task-frequency experiment](PEAK_RESULTS.md) has a separate calibration bank.

## Where the procedures disagree

Each row compares the same 54 combinations of design, noise and position. A pass includes delivery, coverage and power. These descriptive counts do not give a rule for choosing between methods in a new voxel.

| Other method | Both pass | Only adaptive | Only other | Neither |
| --- | ---: | ---: | ---: | ---: |
| AFNI | 32 | 12 | 1 | 9 |
| FILM | 3 | 41 | 0 | 10 |
| SPM-AR | 8 | 36 | 0 | 10 |
| SPM-FAST | 9 | 35 | 1 | 9 |
| REML | 32 | 12 | 1 | 9 |
| REML-wide | 31 | 13 | 1 | 9 |
| voxel-AR6 | 3 | 41 | 0 | 10 |
| local-AR1 | 21 | 23 | 1 | 9 |
| local-AR6 | 20 | 24 | 0 | 10 |
| FAST-Rust | 10 | 34 | 1 | 9 |
| shared-shape | 8 | 36 | 1 | 9 |
| nonspatial | 35 | 9 | 1 | 9 |
| library | 41 | 3 | 0 | 10 |
| Nilearn-AR1 | 8 | 36 | 0 | 10 |
| Nilearn-AR6 | 0 | 44 | 0 | 10 |
| smoothed-YW6 | 1 | 43 | 0 | 10 |
| directional-base | 27 | 17 | 1 | 9 |
| directional | 33 | 11 | 4 | 6 |
| envelope | 3 | 41 | 1 | 9 |
| fixed | 39 | 5 | 5 | 5 |
| population | 39 | 5 | 5 | 5 |

### All conditions where the adaptive interval missed the requirements

The adaptive columns give null rejection, active coverage and active interval width relative to known-shape GLS. The last column lists every estimated-noise procedure meeting all the requirements in that condition. An empty set means none did. The [criteria](PROTOCOL.md) apply to the uncertainty limits as well as the observed proportions.

| Design | Noise | Location | Null | Coverage | Width × | Passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| block28 | near_task | edge | 6.88% | 93.46% | 0.948 | None |
| block28 | near_task | island | 9.78% | 89.62% | 0.871 | None |
| block28 | persistent | edge | 6.02% | 93.56% | 0.971 | directional, fixed, population |
| block28 | persistent | island | 7.50% | 91.90% | 0.921 | directional, fixed, population |
| block40 | arma | island | 6.34% | 93.90% | 0.950 | AFNI, REML, REML-wide, directional-base, directional, fixed, population |
| block40 | near_task | edge | 6.22% | 93.48% | 0.947 | envelope |
| block40 | near_task | interior | 6.40% | 94.14% | 0.967 | None |
| block40 | near_task | island | 10.28% | 90.14% | 0.878 | None |
| block40 | order_six | interior | 6.42% | 94.24% | 0.972 | SPM-FAST, local-AR1, FAST-Rust, shared-shape, nonspatial, fixed, population |
| block40 | persistent | island | 7.18% | 92.12% | 0.943 | directional, fixed, population |

### Null rejection near the task frequency

Each value is the fraction of 5,000 attempts excluding zero for the damped oscillation close to the block frequency. The true effect is zero. These simulations use a common design and heterogeneous images. The rates apply only to these fits and settings.

| Design | Location | adaptive | AFNI | FILM | SPM-AR | SPM-FAST | REML | Population | Envelope |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| block40 | interior | 6.40% | 11.66% | 17.52% | 18.12% | 12.36% | 11.68% | 7.84% | 6.52% |
| block40 | edge | 6.22% | 10.56% | 17.56% | 18.14% | 11.98% | 10.58% | 6.86% | 5.48% |
| block40 | island | 10.28% | 11.26% | 21.08% | 19.02% | 12.60% | 11.26% | 7.36% | 6.76% |
| block28 | interior | 5.94% | 17.80% | 23.38% | 30.08% | 20.46% | 17.80% | 15.50% | 3.04% |
| block28 | edge | 6.88% | 16.66% | 23.38% | 29.56% | 19.80% | 16.66% | 14.98% | 2.50% |
| block28 | island | 9.78% | 17.32% | 27.68% | 29.48% | 20.28% | 17.32% | 15.52% | 2.50% |

## Prediction at rest

Fit one run and predict residual directions in a separate run. Loss is relative to a white shape, in nats per residual dimension. Smaller is better. Within each cohort, average over 27 people. Differences are paired on common locations and then by person. The first five differences use the planned 99% intervals, the rest use descriptive 95% intervals. Sham is the average rejection rate on run one for an arbitrary block regressor. Its true coefficient is unknown.

### ds003673 at TR 1 s

| Method | Loss | Adaptive − method | Pairs | Common sites | Missing forecasts | Missing tests | Sham |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| adaptive | −0.01011 | — | 27 | 13824 | 0 | 0 | 5.38% |
| AFNI | −0.00833 | −0.00178 [−0.00230, −0.00127] | 27 | 13824 | 0 | 0 | 5.24% |
| FILM | −0.00228 | −0.00782 [−0.01008, −0.00556] | 27 | 13824 | 0 | 0 | 9.22% |
| SPM-AR | −0.00169 | −0.00841 [−0.01037, −0.00645] | 27 | 13824 | 0 | 0 | 4.81% |
| SPM-FAST | −0.00542 | −0.00468 [−0.00637, −0.00300] | 27 | 13824 | 0 | 0 | 3.19% |
| REML | −0.00833 | −0.00178 [−0.00230, −0.00127] | 27 | 13824 | 0 | 0 | 5.24% |
| REML-wide | −0.00707 | −0.00303 [−0.00334, −0.00273] | 27 | 13824 | 0 | 0 | 5.29% |
| voxel-AR6 | 0.00750 | −0.01761 [−0.01826, −0.01695] | 27 | 13824 | 0 | 0 | 7.17% |
| local-AR1 | −0.00687 | −0.00323 [−0.00407, −0.00240] | 27 | 13824 | 0 | 0 | 5.89% |
| local-AR6 | −0.00944 | −0.00066 [−0.00107, −0.00026] | 27 | 13824 | 0 | 0 | 4.71% |
| FAST-Rust | −0.00532 | −0.00479 [−0.00577, −0.00381] | 27 | 13824 | 0 | 0 | 5.61% |
| shared-shape | −0.00570 | −0.00441 [−0.00526, −0.00355] | 27 | 13824 | 0 | 0 | 5.28% |
| nonspatial | −0.00964 | −0.00047 [−0.00059, −0.00035] | 27 | 13824 | 0 | 0 | 5.23% |
| library | −0.00996 | −0.00014 [−0.00023, −0.00005] | 27 | 13824 | 0 | 0 | 5.40% |
| Nilearn-AR1 | −0.00342 | −0.00669 [−0.00781, −0.00556] | 27 | 13824 | 0 | 0 | 7.54% |
| Nilearn-AR6 | 0.00900 | −0.01911 [−0.02083, −0.01739] | 27 | 13824 | 0 | 0 | 10.94% |
| smoothed-YW6 | 0.00026 | −0.01036 [−0.01225, −0.00847] | 27 | 13824 | 0 | 0 | 10.65% |
| directional-base | — | — | — | — | — | 0 | 6.16% |
| directional | — | — | — | — | — | 0 | 4.82% |
| envelope | — | — | — | — | — | 0 | 0.81% |
| fixed | — | — | — | — | — | 0 | 4.91% |
| population | — | — | — | — | — | 0 | 4.42% |

### ds003592 at TR 3 s

| Method | Loss | Adaptive − method | Pairs | Common sites | Missing forecasts | Missing tests | Sham |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| adaptive | −0.03356 | — | 27 | 13824 | 0 | 0 | 5.01% |
| AFNI | −0.03113 | −0.00242 [−0.00399, −0.00085] | 27 | 13824 | 0 | 0 | 4.56% |
| FILM | −0.01877 | −0.01479 [−0.01831, −0.01128] | 27 | 13824 | 0 | 0 | 6.44% |
| SPM-AR | −0.02123 | −0.01233 [−0.01486, −0.00979] | 27 | 13824 | 0 | 0 | 4.86% |
| SPM-FAST | −0.02509 | −0.00846 [−0.01019, −0.00674] | 27 | 13824 | 0 | 0 | 4.85% |
| REML | −0.03113 | −0.00243 [−0.00400, −0.00086] | 27 | 13824 | 0 | 0 | 4.56% |
| REML-wide | −0.03022 | −0.00334 [−0.00428, −0.00240] | 27 | 13824 | 0 | 0 | 4.85% |
| voxel-AR6 | −0.00494 | −0.02862 [−0.03190, −0.02534] | 27 | 13824 | 0 | 0 | 6.57% |
| local-AR1 | −0.02971 | −0.00384 [−0.00560, −0.00208] | 27 | 13824 | 0 | 0 | 4.32% |
| local-AR6 | −0.03121 | −0.00235 [−0.00295, −0.00174] | 27 | 13824 | 0 | 0 | 4.99% |
| FAST-Rust | −0.02427 | −0.00929 [−0.01070, −0.00788] | 27 | 13824 | 0 | 0 | 5.08% |
| shared-shape | −0.02483 | −0.00873 [−0.01019, −0.00727] | 27 | 13824 | 0 | 0 | 4.81% |
| nonspatial | −0.03302 | −0.00054 [−0.00075, −0.00033] | 27 | 13824 | 0 | 0 | 4.93% |
| library | −0.03365 | 0.00009 [−0.00035, 0.00054] | 27 | 13824 | 0 | 0 | 4.81% |
| Nilearn-AR1 | −0.02185 | −0.01171 [−0.01453, −0.00889] | 27 | 13824 | 0 | 0 | 7.08% |
| Nilearn-AR6 | −0.00668 | −0.02687 [−0.03031, −0.02344] | 27 | 13824 | 0 | 0 | 6.92% |
| smoothed-YW6 | −0.01382 | −0.01974 [−0.02290, −0.01657] | 27 | 13824 | 0 | 0 | 6.60% |
| directional-base | — | — | — | — | — | 0 | 4.75% |
| directional | — | — | — | — | — | 0 | 4.51% |
| envelope | — | — | — | — | — | 0 | 1.78% |
| fixed | — | — | — | — | — | 0 | 4.07% |
| population | — | — | — | — | — | 0 | 4.00% |

Methods reported only for sham inference do not supply a forecast in this experiment. Participant rows are in the [main](results/public.csv) and [supplementary](results/supplement-public.csv) tables.

## Prediction during tasks

These tests are exploratory. For [BART](BART.md) the first run predicts both later runs. The two test runs have equal weight within each of 16 participants. The [motor](SELECTION.md) test has ten people with repeat sessions. Differences use common locations and descriptive 95% intervals over people. The comparison method for the motor task is the within-run selector.

| Method | BART loss | Adaptive − method | Missing | Motor loss | Selected − method | People | Missing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| adaptive | −0.01040 | — | 0 | −0.05449 | 0.00059 [−0.00005, 0.00124] | 10 | 0 |
| AFNI | −0.00909 | −0.00131 [−0.00177, −0.00084] | 0 | −0.05103 | −0.00287 [−0.00722, 0.00148] | 10 | 0 |
| FILM | −0.00185 | −0.00855 [−0.01065, −0.00644] | 0 | −0.03352 | −0.02038 [−0.03267, −0.00808] | 10 | 0 |
| SPM-AR | −0.00568 | −0.00471 [−0.00663, −0.00280] | 0 | −0.03496 | −0.01894 [−0.02738, −0.01050] | 10 | 0 |
| SPM-FAST | −0.00767 | −0.00273 [−0.00379, −0.00166] | 0 | −0.04842 | −0.00548 [−0.00861, −0.00235] | 10 | 0 |
| REML | −0.00909 | −0.00131 [−0.00177, −0.00084] | 0 | −0.05105 | −0.00285 [−0.00720, 0.00149] | 10 | 0 |
| REML-wide | −0.00807 | −0.00232 [−0.00275, −0.00190] | 0 | −0.04930 | −0.00460 [−0.00927, 0.00006] | 10 | 0 |
| voxel-AR6 | 0.00262 | −0.01302 [−0.01391, −0.01213] | 0 | −0.03147 | −0.02243 [−0.03236, −0.01249] | 10 | 0 |
| local-AR1 | −0.00853 | −0.00186 [−0.00283, −0.00090] | 0 | −0.04740 | −0.00650 [−0.00999, −0.00300] | 10 | 0 |
| local-AR6 | −0.00941 | −0.00098 [−0.00133, −0.00064] | 0 | −0.05313 | −0.00077 [−0.00304, 0.00151] | 10 | 0 |
| FAST-Rust | −0.00728 | −0.00312 [−0.00438, −0.00186] | 0 | −0.04502 | −0.00957 [−0.01682, −0.00232] | 9 | 512 |
| shared-shape | −0.00732 | −0.00307 [−0.00425, −0.00189] | 0 | −0.04885 | −0.00505 [−0.00791, −0.00219] | 10 | 0 |
| nonspatial | −0.01014 | −0.00026 [−0.00040, −0.00012] | 0 | −0.05364 | −0.00025 [−0.00067, 0.00016] | 10 | 0 |
| library | −0.01025 | −0.00014 [−0.00031, 0.00002] | 0 | −0.05352 | −0.00038 [−0.00323, 0.00247] | 10 | 0 |
| Nilearn-AR1 | −0.00375 | −0.00665 [−0.00834, −0.00495] | 0 | −0.03256 | −0.02134 [−0.03265, −0.01003] | 10 | 0 |
| Nilearn-AR6 | 0.00554 | −0.01594 [−0.01815, −0.01373] | 0 | −0.02372 | −0.03018 [−0.04236, −0.01800] | 10 | 0 |
| smoothed-YW6 | 0.00019 | −0.01058 [−0.01282, −0.00835] | 0 | −0.02936 | −0.02454 [−0.03717, −0.01191] | 10 | 0 |
| selected | — | — | — | −0.05390 | — | 10 | 0 |

[BART run scores](results/bart.csv) and [motor session scores](results/motor.csv) retain participant-level results. One Rust FAST-style fit reached the iteration limit, so that row has nine motor participants. The [diagnostic rerun](results/motor-fast-budget.json) does not replace the missing forecasts. No scan supplies the true activation or covariance.

## Participant sensitivity

An additional descriptive check compares the original adaptive model with each planned peer on the same complete locations. Ahead counts people for whom the adaptive model has smaller loss. The last column gives the range of the mean difference after omitting each person in turn. The 14-person BART rows also omit the two cases with a missing first attempt. The primary analysis keeps all participants.

| Cohort | Peer | Ahead | Mean difference | Median | Leave one out |
| --- | ---: | ---: | ---: | ---: | ---: |
| ds003673 | AFNI | 26/27 | −0.00178 | −0.00196 | −0.00186 to −0.00170 |
| ds003673 | FILM | 27/27 | −0.00782 | −0.00701 | −0.00804 to −0.00734 |
| ds003673 | SPM-AR | 27/27 | −0.00841 | −0.00817 | −0.00864 to −0.00803 |
| ds003673 | SPM-FAST | 26/27 | −0.00468 | −0.00466 | −0.00500 to −0.00438 |
| ds003673 | REML | 26/27 | −0.00178 | −0.00196 | −0.00186 to −0.00170 |
| ds003592 | AFNI | 23/27 | −0.00242 | −0.00172 | −0.00259 to −0.00201 |
| ds003592 | FILM | 27/27 | −0.01479 | −0.01381 | −0.01518 to −0.01421 |
| ds003592 | SPM-AR | 27/27 | −0.01233 | −0.01158 | −0.01263 to −0.01191 |
| ds003592 | SPM-FAST | 27/27 | −0.00846 | −0.00809 | −0.00865 to −0.00817 |
| ds003592 | REML | 23/27 | −0.00243 | −0.00173 | −0.00259 to −0.00201 |
| BART | AFNI | 15/16 | −0.00131 | −0.00130 | −0.00141 to −0.00123 |
| BART | FILM | 16/16 | −0.00855 | −0.00734 | −0.00893 to −0.00796 |
| BART | SPM-AR | 16/16 | −0.00471 | −0.00365 | −0.00502 to −0.00410 |
| BART | SPM-FAST | 15/16 | −0.00273 | −0.00251 | −0.00298 to −0.00240 |
| BART | REML | 15/16 | −0.00131 | −0.00130 | −0.00141 to −0.00123 |
| Motor | AFNI | 8/10 | −0.00346 | −0.00209 | −0.00434 to −0.00216 |
| Motor | FILM | 9/10 | −0.02097 | −0.01251 | −0.02331 to −0.01835 |
| Motor | SPM-AR | 10/10 | −0.01954 | −0.01678 | −0.02120 to −0.01750 |
| Motor | SPM-FAST | 9/10 | −0.00607 | −0.00645 | −0.00699 to −0.00511 |
| Motor | REML | 8/10 | −0.00345 | −0.00209 | −0.00432 to −0.00216 |
| BART, 14 | AFNI | 13/14 | −0.00148 | −0.00155 | −0.00161 to −0.00141 |
| BART, 14 | FILM | 14/14 | −0.00801 | −0.00734 | −0.00841 to −0.00745 |
| BART, 14 | SPM-AR | 14/14 | −0.00507 | −0.00424 | −0.00545 to −0.00439 |
| BART, 14 | SPM-FAST | 14/14 | −0.00304 | −0.00314 | −0.00322 to −0.00269 |
| BART, 14 | REML | 13/14 | −0.00148 | −0.00155 | −0.00162 to −0.00141 |

## Changing only the neighbors

These 1,000 paired [continuous AR(6) fields](CONTINUOUS.md) hold the observed series at all 54 targets fixed. They change the spatial arrangement of coefficients elsewhere. Change is permuted minus smooth autocorrelation error, with a paired 95% interval over maps. AR error is coefficient MSE for the implied six-lag linear predictor. Null is rejection among delivered tests.

| Method | Smooth | Permuted | Change | AR error smooth | AR error permuted | Null smooth | Null permuted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| adaptive | 0.00842 | 0.00873 | 0.00031 [0.00007, 0.00054] | 0.00945 | 0.01044 | 5.4% | 5.4% |
| AFNI | 0.01037 | 0.01037 | 0.00000 [0.00000, 0.00000] | 0.01987 | 0.01987 | 4.5% | 4.5% |
| FILM | 0.01247 | 0.01739 | 0.00492 [0.00479, 0.00505] | 0.01446 | 0.03319 | 6.8% | 7.4% |
| SPM-AR | 0.02190 | 0.02190 | 0.00000 [0.00000, 0.00000] | 0.04420 | 0.04421 | 7.2% | 7.2% |
| SPM-FAST | 0.01931 | 0.01931 | 0.00000 [−0.00002, 0.00002] | 0.04601 | 0.04603 | 6.4% | 6.4% |
| REML | 0.01036 | 0.01036 | 0.00000 [0.00000, 0.00000] | 0.01987 | 0.01987 | 4.5% | 4.5% |
| REML-wide | 0.02253 | 0.02253 | 0.00000 [0.00000, 0.00000] | 0.01702 | 0.01702 | 5.7% | 5.7% |
| voxel-AR6 | 0.00907 | 0.00907 | 0.00000 [0.00000, 0.00000] | 0.01272 | 0.01272 | 7.3% | 7.3% |
| local-AR1 | 0.01108 | 0.01923 | 0.00815 [0.00793, 0.00837] | 0.02605 | 0.04033 | 5.1% | 6.2% |
| local-AR6 | 0.00348 | 0.01603 | 0.01255 [0.01233, 0.01277] | 0.00448 | 0.03930 | 5.2% | 6.5% |
| FAST-Rust | 0.02141 | 0.02140 | −0.00002 [−0.00003, −0.00001] | 0.04518 | 0.04517 | 6.9% | 6.9% |
| shared-shape | 0.02376 | 0.02359 | −0.00016 [−0.00053, 0.00020] | 0.04675 | 0.04673 | 5.6% | 5.5% |
| nonspatial | 0.00867 | 0.00869 | 0.00002 [−0.00018, 0.00023] | 0.01014 | 0.01011 | 5.4% | 5.3% |
| library | 0.00924 | 0.00951 | 0.00027 [0.00005, 0.00048] | 0.01339 | 0.01429 | 5.4% | 5.5% |
| Nilearn-AR1 | 0.01299 | 0.01299 | 0.00000 [0.00000, 0.00000] | 0.02620 | 0.02620 | 6.7% | 6.7% |
| Nilearn-AR6 | 0.01211 | 0.01216 | 0.00005 [−0.00001, 0.00011] | 0.00947 | 0.00953 | 7.4% | 7.3% |
| smoothed-YW6 | 0.01018 | 0.02235 | 0.01217 [0.01196, 0.01237] | 0.00498 | 0.03338 | 6.2% | 7.9% |

See [all continuous-field scores](results/continuous.json) for availability, common support, paired comparisons and prediction errors at orders six and twelve.

## Choosing a model from the first run

Each simulated setting has 500 fresh maps. The two continuous layouts are paired. The last row uses the first visit from ten motor participants. Choices use two within-run segments and precede fitting the complete run.

| Setting | Adaptive | Local AR(6) | No spatial prior | Failed |
| --- | ---: | ---: | ---: | ---: |
| block40 | 500 | 0 | 0 | 0 |
| block28 | 500 | 0 | 0 | 0 |
| event | 500 | 0 | 0 | 0 |
| slow | 499 | 0 | 1 | 0 |
| homogeneous | 1 | 0 | 499 | 0 |
| smooth | 197 | 303 | 0 | 0 |
| permuted | 26 | 0 | 474 | 0 |
| motor | 5 | 0 | 5 | 0 |

The next table gives autocorrelation error for the selected and fixed fits, the paired difference with a descriptive 95% interval, and the selector’s excess prediction MSE and nominal null rejection. These experiments do not qualify inference.

| Setting | Selected | Adaptive | Local AR(6) | No spatial prior | Selected − adaptive | Excess | Null |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| block40 | 0.00823 | 0.00823 | 0.02073 | 0.01100 | 0.00000 [0.00000, 0.00000] | 1.82% | 5.53% |
| block28 | 0.00719 | 0.00719 | 0.02760 | 0.00960 | 0.00000 [0.00000, 0.00000] | 0.98% | 5.46% |
| event | 0.00807 | 0.00807 | 0.04751 | 0.01012 | 0.00000 [0.00000, 0.00000] | 0.74% | 5.53% |
| slow | 0.01545 | 0.01546 | 0.04295 | 0.01334 | 0.00000 [−0.00001, 0.00000] | 1.92% | 5.39% |
| homogeneous | 0.00173 | 0.00421 | 0.00138 | 0.00173 | −0.00248 [−0.00260, −0.00235] | 0.23% | 5.35% |
| smooth | 0.00540 | 0.00857 | 0.00359 | 0.00849 | −0.00317 [−0.00357, −0.00278] | 3.71% | 5.21% |
| permuted | 0.00871 | 0.00874 | 0.01615 | 0.00863 | −0.00003 [−0.00028, 0.00023] | 5.63% | 5.27% |

[All results](results/selection.json) include each comparator, missing values, paired contrasts and failure penalties. [Choices](results/selection-choices.csv) retain the validation losses in both directions.

## Allowing a single common shape

The [separate four-way comparison](SHARED.md) adds the option of learning one shape for the whole field. Each simulation row uses 500 maps and reports mean autocorrelation error. The motor row uses ten people and reports angular loss. A negative paired difference favors four choices over three. The intervals are descriptive 95% intervals. The failed column counts assessments with incomplete support or a selection failure. Four-choice means and paired differences use delivered decisions. Penalty assigns unit autocorrelation error on each missing target in simulation.

| Setting | Single shape chosen | Failed | Penalty | Four choices | Four minus three |
| --- | ---: | ---: | ---: | ---: | ---: |
| block40 | 0 | 230 | 0.46418 | 0.00775 [0.00756, 0.00794] | 0.00000 [0.00000, 0.00000] |
| block28 | 0 | 0 | 0.00719 | 0.00719 [0.00702, 0.00736] | 0.00000 [0.00000, 0.00000] |
| event | 0 | 0 | 0.00807 | 0.00807 [0.00784, 0.00830] | 0.00000 [0.00000, 0.00000] |
| slow | 0 | 11 | 0.03710 | 0.01544 [0.01522, 0.01565] | 0.00000 [0.00000, 0.00000] |
| homogeneous | 291 | 144 | 0.28824 | 0.00033 [0.00025, 0.00041] | −0.00139 [−0.00150, −0.00129] |
| smooth | 0 | 0 | 0.00540 | 0.00540 [0.00506, 0.00574] | 0.00000 [0.00000, 0.00000] |
| permuted | 0 | 0 | 0.00871 | 0.00871 [0.00827, 0.00916] | 0.00000 [0.00000, 0.00000] |
| motor | 2 | 2 | — | −0.05069 [−0.07027, −0.03111] | 0.00104 [−0.00087, 0.00296] |

[Choices](results/shared-choices.csv) retain both decisions. See the [scores](results/shared-results.json) for comparison to all fixed methods, null rejection and prediction error. This option has no effect on the Rust three-way selector.

### Matched locations after replay

This additional analysis recomputes the [incomplete assessments](results/shared-support.csv). It uses the exact common locations in all four models, subject to the original 95% minimum. The [scores](results/shared-support.json) include all 500 maps in each setting and all ten people. The motor values are losses on a later visit. The simulation values are autocorrelation errors.

| Setting | Single shape chosen | Four choices | Four minus three | Four minus SPM FAST |
| --- | ---: | ---: | ---: | ---: |
| block40 | 0 | 0.00823 | 0.00000 [0.00000, 0.00000] | −0.01670 [−0.01686, −0.01654] |
| block28 | 0 | 0.00719 | 0.00000 [0.00000, 0.00000] | −0.02608 [−0.02625, −0.02591] |
| event | 0 | 0.00807 | 0.00000 [0.00000, 0.00000] | −0.05524 [−0.05547, −0.05501] |
| slow | 0 | 0.01545 | 0.00000 [0.00000, 0.00000] | −0.03520 [−0.03543, −0.03497] |
| homogeneous | 409 | 0.00034 | −0.00139 [−0.00148, −0.00129] | 0.00003 [−0.00005, 0.00011] |
| smooth | 0 | 0.00540 | 0.00000 [0.00000, 0.00000] | −0.01400 [−0.01446, −0.01354] |
| permuted | 0 | 0.00871 | 0.00000 [0.00000, 0.00000] | −0.01068 [−0.01108, −0.01029] |
| motor | 3 | −0.05285 | 0.00105 [−0.00044, 0.00253] | −0.00443 [−0.00790, −0.00096] |

## Replaying selection on previously seen cohorts

After seeing the original results, we applied the same rule to run one of the resting and BART data. This is exploratory. Differences are selected minus fixed loss on the later run or runs. The intervals are descriptive 95% intervals over people. Exact agreement with the fixed method contributes a zero difference.

| Cohort | Adaptive | Local AR(6) | No spatial prior | Failed | Selected − adaptive | Selected − AFNI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ds003673 | 26 | 0 | 1 | 0 | 0.00003 [−0.00003, 0.00009] | −0.00175 [−0.00213, −0.00137] |
| ds003592 | 17 | 0 | 10 | 0 | 0.00026 [0.00006, 0.00046] | −0.00216 [−0.00323, −0.00110] |
| ds000001 | 15 | 0 | 1 | 0 | 0.00000 [−0.00001, 0.00000] | −0.00131 [−0.00178, −0.00084] |

The [first-run decisions](results/pooling-replay-choices.json) are separate from the [joined participant scores](results/pooling-replay.csv). See the [full comparisons](results/pooling-replay.json) for all 17 fits.

## Matched 50,000-voxel workload

One 128-frame synthetic image, eight columns, one effect, standard error, degrees of freedom and 24 correlations per voxel. Medians of three runs in randomized order. One worker, single-threaded BLAS and OpenMP. Times in seconds and maximum resident sizes in MiB. The delivery column gives the minimum complete row count and change is the maximum absolute change from the first run.

| Method | Elapsed | Child CPU | Driver CPU | Child RSS | Driver RSS | Delivered | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| adaptive | 8.85 | 8.81 | 0.03 | 570 | 183 | 50000 | 0 |
| AFNI | 9.69 | 9.33 | 0.07 | 42 | 188 | 50000 | 0 |
| FILM | 4.58 | 4.41 | 0.06 | 195 | 188 | 50000 | 0 |
| SPM-AR | 3.29 | 2.99 | 0.05 | 435 | 196 | 50000 | 0 |
| SPM-FAST | 3.84 | 3.63 | 0.04 | 414 | 189 | 50000 | 0 |
| REML | 1.21 | 1.16 | 0.03 | 629 | 210 | 50000 | 0 |
| local-AR6 | 2.00 | 1.94 | 0.03 | 367 | 184 | 50000 | 0 |
| FAST-Rust | 0.35 | 0.32 | 0.03 | 371 | 215 | 50000 | 0 |

[Receipts](results/cost.json) include each repetition and machine load. Elapsed time starts after loading inputs into Python and includes provider startup and data exchange. Child CPU sums child processes. Child RSS measures the largest child high-water mark. Driver RSS includes the Python process, imports and inputs. Peaks can occur at different times. The runner prepares geometry even for methods that do not use neighborhoods. File formats, full image processing and host load differ. Use these figures for planning, with no claim of equal I/O costs or process-tree peak memory.
