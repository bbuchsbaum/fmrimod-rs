# First-level GLM qualification, December 12, 2026

[Candidate 4bc1b0b](https://github.com/bbuchsbaum/fmrimod-rs/commit/4bc1b0b1e0d21efcafc6569c9efd05ee8e904a66)
includes the [contrast repair](../../../crates/fmri-reg/tests/output.rs),
[AR correction](../../../crates/fmri-reg/tests/arp.rs) and benchmark runners.
[Ledger](ledger.json) records source and provider binding. Compare with
[c16c254](https://github.com/bbuchsbaum/fmrimod-rs/commit/c16c254873c9dbf702b1ce98122863329bc78c80).
The [plan](../../../docs/GLM_AR_REMEDIATION.md) and
[protocol](../STRATA.md) were committed before the new simulation.

## What the intervals cover

Each cell reports the percentage of 5,000 independent Gaussian target series
whose interval included the true zero slope. Bold cells passed both primary
gates. The 95% Wilson interval for coverage must be wholly within 93–97%
and the Wilson upper bound for fit failure at most 1%. All primary arms
delivered 5,000 fits, so joint and conditional coverage agree and the upper
failure bound is 0.077%. Click the regime for counts, bounds, bias, empirical
SD, mean SE, null rejection, failures, seeds and hashes.

| Generating AR, MA | Known | Shared, one pool | Shared, redraw pool | Shared, redraw matched | Voxelwise REML |
| --- | ---: | ---: | ---: | ---: | ---: |
| [0, 0](0-0.json) | **94.64** | 100.00 | 100.00 | **94.78** | **95.50** |
| [.45, .25](0-1.json) | **95.28** | 93.04 | 93.60 | 97.44 | **94.66** |
| [.70, −.20](0-2.json) | **95.10** | 87.84 | 88.06 | 91.40 | 93.54 |
| [.80, .60](0-3.json) | **95.02** | 57.02 | 57.08 | 97.64 | 91.54 |
| [.40, 0](0-4.json) | **95.24** | 98.00 | 98.22 | **95.18** | **94.68** |
| [.95, 0](0-5.json) | **95.04** | 34.02 | 34.04 | 90.94 | 62.74 |
| [Short runs](0-6.json) | 94.94 | 97.78 | 97.44 | 94.76 | 93.44 |
| [Heavy censoring](0-7.json) | 94.96 | — | — | — | 94.96 |

The last two rows are descriptive. Heavy censoring left unsupported lag
pairs for the 12-lag correction. Each shared arm delivered zero intervals.
The fixed-pool comparison conditions on the first representative draw in
each panel. Repeated-use arms estimate noise anew from 64 independent
series per target. The pooled set uses 16 series from each of the first
four regimes. Matched sets use 64 from the target regime. Matching restored
coverage for white noise and AR(.4). It did not generally compensate for
fitting AR(1) to ARMA noise. At (.80,.60) the pooled mean SE was .129
against empirical SD .324. Matching raised mean SE to .384 against SD .328.

These conclusions apply to one sinusoidal predictor, two run intercepts,
the specified retained times, a zero slope and pointwise Student intervals.
They do not qualify arbitrary designs, estimated intervals for real data,
simultaneous inference, or the full-grid session example.

## Testing wider bounds

Every failed primary REML panel exceeded the prespecified 10% boundary
trigger. Each row below uses 5,000 **fresh** targets, paired across grids.
The boundary column counts an upper AR or either MA limit. All fits succeeded.
The last column is the ratio of expanded to original preparation plus fit time.

| Regime | Original boundary % | Expanded boundary % | Original coverage % | Expanded coverage % (95% Wilson) | Time ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| [.70, −.20](1-2.json) | 28.58 | 0.50 | 93.78 | 94.00 (93.31–94.63) | 1.03 |
| [.80, .60](1-3.json) | 81.03 | 2.02 | 92.04 | 92.92 (92.18–93.60) | 1.06 |
| [.95, 0](1-5.json) | 99.74 | 81.40 | 62.34 | 90.64 (89.80–91.42) | 1.08 |
| [Short runs](1-6.json) | 21.40 | 12.16 | 93.14 | 93.48 (92.76–94.13) | 1.05 |

Only (.70,−.20) passed all expanded-grid gates. The original grid also
passed on those fresh targets, so the difference does not establish a
benefit. Both bounds changed from .80 to .96 at level 3, which changes
spacing as well. At (.80,.60) the expanded mean SE (.326) already exceeded
empirical SD (.321). At AR(.95), the upper boundary remained frequent.
Neither result met the protocol's low-boundary, low-SE bootstrap trigger.
Keep the defaults and label the affected intervals conditional.

[Independent check](check.py) regenerated every target hash and verified
all Wilson decisions with SciPy. It compared the first 16 targets per panel
and grid against independent dense Cholesky fits and rescored the coarse and
local candidates. [All 256 comparisons](dense.json) agreed on selection
within 1e-12. Maximum absolute errors were 1.1e-12 in score, 8.5e-15 in
residual variance, 1.5e-11 in effect and 8.5e-13 in SE.

## Contrast and rank witnesses

The two near-collinear Walsh problems give p = .056752207 and SE =
sqrt(.064/128) with 125 residual df. The sum of the slopes tests the
coefficient of u. Independently rescaling and reversing the two joint rows
preserves F(2,125) = 4250. [Base R nested QR fits and Nilearn](peer.json)
verify the targets, with Nilearn using the equivalent well-conditioned
[1,u,w] basis. The [Rust tests](../../../crates/fmri-reg/tests/output.rs)
also cover dense AR(1) coloring, aliases, F = t², both backends, retained
maps and feature-specific zero variance.

For the 160-row AR fixture, the initial design spans [1,u] at tolerance
1e-6 and [1,u,w] at 1e-12. The R generator residualizes by QR on those
analytic columns, estimates noise with source-built fmriAR 0.3.3, then
solves stationary GLS independently with ARMAacf, dense Cholesky and QR.
Both AR(1) entry points and the AR(2) fit give 158 residual df at rank
two and 157 at rank three. The largest coefficient discrepancy
was 2.77e-12. See [per-order differences](rank.json) and the
[fixture](../../../crates/fmri-reg/tests/fixtures/rank_ar.json).

The first direct comparison used a uniform 1e-10 bound at rank two and
1e-6 at rank three. That ignored conditioning. The near-parallel design
has a singular-value ratio near 1e8. Double precision times this ratio
is about 2e-8 in effect units. Dividing by SE near .01 can magnify this to
several parts in 1e6 in t. The recorded review therefore uses separate
absolute limits for coefficients, effects, SEs and studentized quantities.
The maximum observed rank-three effect error was 2.81e-8 and t error
2.41e-6. The analytic contrast gates remain unchanged. Regenerating the
existing AR(4) reference gave exact numerical agreement for both pooling
choices in coefficients, transformed X and Y, beta and variance.

An additional stationary GLS test uses two equal runs and cosine columns.
Fitting X to itself previously returned off-diagonal coefficients of
−.000416 at n=128 and −.000819 at n=1200. The default SVD did not
reconstruct the input. Both designs have condition numbers below 1.43
in [independent dense R fits](cosine.json). The linear model now verifies
reconstruction before truncating rank. A failed check invokes one-sided
Jacobi rotations and the same check again. An unresolved failure returns
an error. The direct F factor uses that check too. Both backends recover
the identity to 1e-11 and keep the tested t below 1e-8 in magnitude after
adding a nuisance column scaled by 1,000.

## Cost on this Mac

[Before](base-afni.json) and [after](cand-afni.json) each contain three
alternating native AFNI and Rust runs on identical hashed inputs, 288 of
300 scans, 32 columns, 50,000 voxels, two hypotheses, eight workers, 1,024
features per block. Grid 3 used AFNI bandwidth truncation at .0001.
The coverage study used full stationary covariance. The two protocols
answer different questions.

| Median | Upstream | Candidate |
| --- | ---: | ---: |
| Native AFNI setup through GLS | 11.69 s | 11.84 s |
| Rust preparation plus fit | 1.047 s | 1.001 s |
| Rust resident peak RSS | 344.7 MiB | 351.3 MiB |
| t on one retained 300 × 32 fit, 1,024 features | 380.5 µs | 393.6 µs |
| Two-row F on that fit | 85.4 µs | 98.5 µs |

The median cost rose 3% for t and 15% for F. Five alternating process pairs each
contributed five timed rounds of 250 calls per test after warmup.
[Independent peer checks](peer.py) confirm the first feature's accumulated
statistics. AFNI times on the shared host ranged from
11.47 to 13.50 s. The pre-comparison checks were median time ≤1.5 times
baseline and resident RSS ≤1.15 times. Treat these as local regression
screens. AFNI writes NIfTI and Rust writes JSON. Fitting times exclude
those unequal output costs.

[Three reader/sink pairs](paths.json) agreed exactly on every serialized
voxel field in order. Median process peak RSS fell from 346.6 to 186.5 MiB.
Median wall time including output was 1.185 versus 1.108 s. Staging all
original rows as feature-major f64 cost 120,000,000 bytes and 0.774 s
including a sample check. The resident path holds 115,200,000 bytes of
selected f64 inputs and retains all outputs including 12,800,000 bytes of
betas. It also reads 57,600,000 input bytes during conversion. Streaming
reads blocks and releases results after delivery. The resident cache held
109 factors in 14,854,248 numeric bytes. Both paths reserved 32 MiB and
rebuilt zero factors. The streaming working budget was 512 MiB. RSS includes
allocator and thread overhead. This comparison changes input and retention
together and cannot assign every byte to one cause.

The [native smoke](smoke16.json) and [public BART replay](bart.json)
used AFNI 26.3.16 on arm64, pinned by executable hashes. The current
archive differed from the historical 26.3.12 pin. The original default
check remains. BART used 588 of 600 scans and 7,780 masked lattice voxels.
The largest absolute task t difference was 4.76e-7. This checks numerical
agreement on one public subject.

See [reproduction instructions](REPRODUCE.md).
