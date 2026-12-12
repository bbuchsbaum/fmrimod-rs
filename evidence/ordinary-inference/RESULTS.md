# Pointwise interval results

The [matrix](results/matrix.json) defines each case. [All counts](results/confirmation.json) include the three calibration banks for each primary case, all independent tail runs and the separate-run comparison. See the [frozen rules](CONFIRMATION.md).

Coverage and power are percentages. The tables show the first calibration bank with Wilson limits. Width is mean full interval width divided by the corresponding known-covariance mean width. Power is the rejection rate at 2.8 known-covariance SD. The primary gate requires the known control and all three calibrated banks to pass on coverage, delivery and mean SE. Known, conditional and calibrated fits delivered every synthetic target.

## Primary Gaussian cells

![Coverage and Wilson limits for each primary case](coverage.svg)

| Case | Known | Conditional | Calibrated [95% limits] | Mean SE / SD | Width ratio | Power | Gate |
|---|---:|---:|---:|---:|---:|---:|:---:|
| white | 94.89 | 93.36 | 95.28 [94.98, 95.57] | 1.005 | 1.31 | 59.2 | pass |
| low | 94.76 | 94.05 | 94.55 [94.22, 94.85] | 0.981 | 1.05 | 75.7 | pass |
| cancel | 94.75 | 93.21 | 94.65 [94.33, 94.95] | 0.985 | 1.17 | 67.4 | pass |
| memory | 95.02 | 92.90 | 95.05 [94.74, 95.34] | 1.002 | 1.18 | 66.1 | pass |
| moderate | 94.76 | 94.27 | 94.88 [94.56, 95.17] | 0.998 | 1.09 | 72.6 | pass |
| persistent | 95.21 | 90.39 | 95.05 [94.74, 95.34] | 1.003 | 1.12 | 70.5 | pass |
| block | 95.07 | 93.97 | 95.02 [94.71, 95.31] | 1.007 | 1.03 | 77.6 | pass |
| event | 95.08 | 94.63 | 95.10 [94.80, 95.40] | 1.001 | 1.01 | 78.5 | pass |
| offgrid | 94.99 | 89.96 | 94.73 [94.42, 95.04] | 0.989 | 1.09 | 72.8 | pass |
| near_white | 95.23 | 93.30 | 95.37 [95.07, 95.65] | 1.005 | 1.31 | 59.0 | pass |
| edge | 95.10 | 91.25 | 95.01 [94.70, 95.30] | 0.998 | 1.05 | 75.3 | pass |
| brief | 94.94 | 92.77 | 94.84 [94.53, 95.14] | 0.998 | 1.05 | 74.6 | pass |
| rapid | 95.14 | 93.82 | 94.95 [94.64, 95.25] | 0.996 | 1.02 | 77.9 | pass |
| slow | 94.99 | 94.58 | 94.92 [94.60, 95.21] | 0.999 | 1.01 | 79.1 | pass |
| multiband | 95.12 | 94.51 | 95.20 [94.89, 95.49] | 1.010 | 1.04 | 76.8 | pass |
| mixed | 94.94 | 94.01 | 94.80 [94.49, 95.10] | 1.003 | 1.02 | 78.0 | pass |
| longrun | 94.85 | 94.99 | 95.19 [94.88, 95.47] | 1.013 | 1.02 | 78.5 | pass |
| tenmin | 94.87 | 94.69 | 94.86 [94.55, 95.16] | 0.992 | 1.00 | 79.2 | pass |
| fir | 95.01 | 94.79 | 95.07 [94.76, 95.36] | 1.009 | 1.01 | 79.4 | pass |
| four | 95.38 | 95.21 | 95.62 [95.33, 95.90] | 1.021 | 1.02 | 78.1 | pass |
| eight | 94.97 | 94.99 | 94.97 [94.66, 95.26] | 1.003 | 1.00 | 79.9 | pass |

## Stress cells

Each stress row used one bank. The last column applies the same numerical criteria for comparison only. For hrf_delay and task_locked the reference is the intended effect under a deliberately wrong fitted mean. Correct covariance cannot correct that bias.

| Case | Known | Conditional | Calibrated [95% limits] | Mean SE / SD | Width ratio | Power | Gate |
|---|---:|---:|---:|---:|---:|---:|:---:|
| above | 94.97 | 91.53 | 95.09 [94.78, 95.38] | 1.005 | 1.06 | 75.1 | pass |
| short | 95.09 | 93.08 | 96.23 [95.96, 96.49] | 1.005 | 1.74 | 35.7 | pass |
| heavy | 95.16 | 95.72 | 94.96 [94.65, 95.25] | 1.005 | 1.22 | 63.4 | pass |
| multi_scale | 95.28 | 82.64 | 85.54 [85.04, 86.02] | 0.750 | 0.91 | 79.5 | fail |
| pink_slow | 95.08 | 87.03 | 91.38 [90.98, 91.76] | 0.905 | 1.14 | 65.6 | fail |
| pink_event | 94.75 | 94.41 | 95.04 [94.73, 95.33] | 1.012 | 1.04 | 76.9 | pass |
| respiratory | 94.84 | 89.12 | 89.85 [89.43, 90.27] | 0.829 | 0.89 | 83.4 | fail |
| cardiac | 95.17 | 93.12 | 94.45 [94.12, 94.75] | 0.972 | 1.00 | 79.3 | pass |
| oscillatory | 94.89 | 97.36 | 97.86 [97.64, 98.05] | 1.182 | 1.28 | 61.5 | fail |
| second | 95.03 | 94.87 | 95.06 [94.75, 95.35] | 1.007 | 1.03 | 77.4 | pass |
| mixed_time | 94.75 | 93.99 | 94.62 [94.29, 94.92] | 0.992 | 1.03 | 77.0 | pass |
| alternating | 94.60 | 93.06 | 94.55 [94.22, 94.85] | 0.983 | 1.03 | 76.1 | pass |
| state | 95.08 | 94.57 | 94.60 [94.28, 94.90] | 0.986 | 1.34 | 54.2 | pass |
| variance | 95.06 | 95.08 | 95.24 [94.94, 95.53] | 1.000 | 1.67 | 39.1 | pass |
| high_motion | 95.21 | 93.32 | 95.12 [94.81, 95.41] | 1.003 | 1.04 | 76.1 | pass |
| tails | 95.25 | 94.62 | 95.25 [94.95, 95.54] | 0.994 | 1.02 | 79.0 | pass |
| motion_burst | 94.96 | 94.20 | 95.03 [94.71, 95.32] | 0.973 | 1.02 | 79.6 | pass |
| hrf_delay | 2.75 | 2.97 | 3.18 [2.95, 3.43] | 1.084 | 1.03 | — | fail |
| task_locked | 49.24 | 49.10 | 51.55 [50.86, 52.25] | 1.010 | 1.03 | — | fail |

## Tail probabilities

Each row uses 200,000 targets. Percentages in brackets are Wilson limits. Each calibrated column reuses the outcomes with a fresh calibration bank. A pass also requires the known-shape positive control.

| Case | Nominal | Known | Conditional | Bank 1 | Bank 2 | Bank 3 | Gate |
|---|---:|---:|---:|---:|---:|---:|:---:|
| tail_white | 1% | 1.030 [0.986, 1.075] | 2.037 [1.976, 2.099] | 0.874 [0.835, 0.916] | 0.933 [0.892, 0.977] | 0.912 [0.872, 0.955] | pass |
| tail_white | 0.1% | 0.091 [0.079, 0.105] | 0.478 [0.449, 0.509] | 0.112 [0.098, 0.127] | 0.126 [0.111, 0.143] | 0.114 [0.101, 0.130] | fail |
| tail_persistent | 1% | 0.963 [0.921, 1.007] | 3.943 [3.859, 4.030] | 1.042 [0.998, 1.087] | 0.992 [0.949, 1.036] | 0.942 [0.900, 0.985] | pass |
| tail_persistent | 0.1% | 0.080 [0.069, 0.093] | 1.429 [1.377, 1.481] | 0.136 [0.121, 0.153] | 0.110 [0.096, 0.126] | 0.100 [0.087, 0.115] | fail |
| tail_event | 1% | 1.004 [0.961, 1.048] | 1.157 [1.111, 1.204] | 1.002 [0.959, 1.046] | 0.997 [0.955, 1.042] | 0.999 [0.956, 1.043] | pass |
| tail_event | 0.1% | 0.104 [0.091, 0.119] | 0.134 [0.118, 0.150] | 0.103 [0.090, 0.118] | 0.105 [0.092, 0.120] | 0.103 [0.090, 0.118] | pass |

## Public resting data

All 24 subjects contributed. Subject-weighted percentages use paired subject bootstrap limits. The selected GLS fit was repeated after adding 0.5 times the task regressor to each target. Local pooling and assignment inversion use the equivalent translated interval. Widths use the percent-change coefficient scale for each task.

| Pseudo-task | Method | Rejection [95% limits] | After injection [95% limits] | Mean width |
|---|---|---:|---:|---:|
| block | conditional | 6.35 [5.39, 7.41] | 49.48 [45.49, 53.40] | 2.099 |
| block | directional | 5.37 [4.61, 6.20] | 45.95 [41.85, 49.93] | 2.237 |
| block | local | 4.87 [3.99, 5.85] | 48.32 [44.24, 52.34] | 2.163 |
| slow | conditional | 4.95 [4.36, 5.53] | 48.27 [45.20, 51.25] | 1.959 |
| slow | directional | 4.65 [4.09, 5.24] | 47.10 [44.24, 49.85] | 1.982 |
| slow | local | 4.66 [4.01, 5.29] | 47.88 [44.82, 50.85] | 1.969 |
| randomized | conditional | 5.29 [4.67, 5.96] | 48.19 [44.76, 51.38] | 1.938 |
| randomized | directional | 5.05 [4.44, 5.71] | 46.94 [43.39, 50.20] | 1.965 |
| randomized | local | 4.87 [4.36, 5.42] | 47.19 [43.77, 50.38] | 1.954 |
| randomized | assignment | 4.92 [4.43, 5.42] | 45.49 [41.98, 48.81] | 2.047 |

Directional means calibrated selected GLS. Local means common restricted likelihood on a 13-voxel patch. One patch had no usable local comparison in each task. All other methods delivered every eligible target. Assignment inversion was used only with the genuine randomization of the synthetic labels. [Public summaries and paired differences](results/external.json).

## Separate finite-family experiment

The [supplement](SUPPLEMENT.md) uses a prespecified covariance list. These 18 cases use fresh synthetic outcomes after the original failure analysis. Coverage is a percentage. Width is relative to the known-scale Student width. The guarantee is limited to the listed Gaussian shapes.

| Design | Generating law | Listed | Coverage | Width ratio | Power |
|---|---|:---:|---:|---:|---:|
| sinusoid | ARMA(0.0, 0.0) | yes | 99.97 | 2.54 | 4.28 |
| sinusoid | ARMA(0.4, 0.0) | yes | 99.98 | 2.20 | 10.02 |
| sinusoid | ARMA(0.95, 0.0) | yes | 97.95 | 1.22 | 64.56 |
| sinusoid | ARMA(0.8, 0.6) | yes | 97.38 | 1.17 | 67.58 |
| sinusoid | long | yes | 95.79 | 1.17 | 70.91 |
| sinusoid | pink | yes | 96.68 | 1.11 | 73.07 |
| sinusoid | long_short | yes | 99.48 | 1.47 | 45.17 |
| sinusoid | ARMA(0.965, -0.13) | no | 98.61 | 1.27 | 61.11 |
| rapid mixed | resp | yes | 95.39 | 1.04 | 77.36 |
| rapid mixed | pink | yes | 95.80 | 1.05 | 75.60 |
| rapid mixed | ARMA(0.45, 0.25) | yes | 96.16 | 1.12 | 71.53 |
| rapid mixed | ARMA(0.95, 0.0) | yes | 97.28 | 1.12 | 72.59 |
| rapid mixed | ARMA(0.765, 0.34) | no | 99.78 | 1.73 | 29.77 |
| block | osc | yes | 95.92 | 1.03 | 77.45 |
| block | alias | yes | 95.55 | 1.01 | 79.59 |
| block | resp | yes | 95.34 | 1.02 | 78.64 |
| block | ARMA(0.4, 0.0) | yes | 98.37 | 1.28 | 60.42 |
| block | ARMA(0.76, -0.41) | no | 97.02 | 1.12 | 72.12 |
