# Whole-image cost and public-data checks

The five-second prepared target passed for both designs. The 10×
image-to-output target passed on three of four synthetic designs versus
FLAME 1 and all four versus 3dMEMA. It did not hold across all sizes or
methods. In particular the adjusted 30-person case reached 7.82× versus
FLAME 1. The contrast-only SPM fit was faster for the adjusted 100-person
case. FLAME used less memory on the synthetic images.

## Prepared fits

Apple M3 Max, macOS 27.2 arm64, Rust 1.91.1 release, one numerical library
thread per worker. PM with modified Knapp–Hartung (mKH), one target with
SE, statistic, p and 95% interval. Values are medians in seconds of five
calls following one allocation-counting warm-up. Times include block
consumption. Construction, source generation and disk transfer are separate.
The first and all warm values are in [memory.json](memory.json). Peak
RSS is for the entire process including resident inputs and both designs.

| Participants × features | Design | One worker | Eight workers | Eight-worker peak MB |
|---|---|---:|---:|---:|
| 30 × 100,000 | Mean | 0.279 | 0.066 | 126 |
| 30 × 100,000 | Adjusted | 0.874 | 0.159 | 126 |
| 100 × 200,000 | Mean | 1.338 | 0.306 | 697 |
| 100 × 200,000 | Adjusted | 4.459 | 0.767 | 697 |

## Disk input through durable maps

The [harness](bench.py) starts the primary timer immediately before
reading the image mask. It includes the estimator process, input reads,
group fit, native auxiliary outputs and writing and syncing three float32
NIfTI maps. Endpoints are effect, signed statistic and two-sided p.
The statistic is t or z as indicated by [S1](../native/README.md).
No comparison assumes t and z have identical numerical meaning.
NIfTI generation, adapter interpreter startup and receipt collection
are excluded. Timing covers format conversion, including the Rust bridge
and the AFNI effect/t verification. These are complete workflow costs
for these adapters. They are not isolated solver speeds.

The first process and five warm trials ran in rotating order. File caches
were not flushed. Every table entry gives median seconds followed in
parentheses by the median of paired peer/Rust ratios. The host was
shared. SPM and FSL were run with a single compute worker. Their selected
adapters have no tested internal eight-worker mode. We make no multicore
claim against them. AFNI uses -jobs 8 and Rust uses a private pool.

| Method | 30 mean | 30 adjusted | 100 mean | 100 adjusted |
|---|---:|---:|---:|---:|
| Rust, 1 worker | 0.280 | 0.854 | 1.479 | 4.568 |
| FLAME 1 | 4.517 (16.24×) | 6.689 (7.82×) | 71.740 (48.56×) | 99.809 (21.85×) |
| 3dMEMA, 1 worker | 13.911 (49.62×) | 24.659 (28.87×) | 50.088 (33.56×) | 81.559 (17.86×) |
| SPM, contrast only | 1.451 (5.21×) | 1.464 (1.69×) | 4.243 (2.78×) | 4.130 (0.91×) |
| Rust, 8 workers | 0.134 | 0.237 | 0.594 | 1.090 |
| 3dMEMA, 8 workers | 5.948 (46.23×) | 7.770 (32.62×) | 15.666 (26.38×) | 21.274 (19.78×) |
| Rust, 1 worker paired with refinement | 0.279 | 0.884 | 1.789 | 4.499 |
| FLAME 1+2 | 379.96 (1365×) | 580.84 (667×) | 2357.59 (1318×) | 2776.52 (616×) |

The [summary](summary.json) gives cold, minimum, maximum, median and
launch-inclusive ratios. Including Python startup and process monitoring
reduced the single-worker FLAME 1 ratios to 5.47, 4.82, 33.91 and 19.22×.
With eight workers the 3dMEMA launch-inclusive ratios were 7.96, 9.35,
11.48 and 11.87×. Comparisons change when startup dominates. The FLAME
1+2 timings include its MCMC stage. They cannot establish equivalent
inference. [Calibration](../qualification/README.md) is a separate gate.

Peak sampled aggregate RSS in decimal MB, including the image adapter.
Read across in the same design order. The monitor samples descendants
about every 25 ms. It also finds detached snow processes about every
150 ms by session, working directory and worker command. All eight were
observed in every multicore AFNI trial. Sampling can miss transient peaks
and summed RSS can count shared mappings more than once.

| Method | 30 mean | 30 adjusted | 100 mean | 100 adjusted |
|---|---:|---:|---:|---:|
| Rust, 1 worker | 269 | 268 | 976 | 977 |
| FLAME 1 | 196 | 202 | 546 | 554 |
| 3dMEMA, 1 worker | 874 | 892 | 2872 | 3788 |
| SPM | 434 | 430 | 1162 | 1167 |
| Rust, 8 workers | 270 | 270 | 977 | 978 |
| 3dMEMA, 8 workers | 2315 | 2339 | 5981 | 6307 |
| Rust paired with refinement | 268 | 268 | 978 | 977 |
| FLAME 1+2 | 186 | 191 | 465 | 474 |

See [synthetic receipts](cost-raw.json) for each command, input and output
hashes, input bytes, scratch bytes, worker and process details, workspace,
wall time and trial order identifiers. Files were staged on local scratch
and receipts and first-trial maps retained on external storage. The
preparation step generated both t and variance images for all methods.
Only relevant inputs are consumed. Scratch bytes describe retained files
at exit, excluding transient scratch removed by a native program.
[Repeated visit timings](../repeated/README.md) use their own model,
likelihood outputs, fit attempts and memory measurement.

## Public cohorts

See [locked sampling and controls](../qualification/LOCK.md) and
[per-participant hashes](../qualification/pins.json). The first-run
design column at index 1 was adjusted for all other columns. All methods
used the same retained participants and common support. Rust used REML
with mKH. One-worker median seconds and paired ratios follow.

| Method | BART, 15 participants, 10,661 voxels | Motor, 9 participants, 6,555 voxels |
|---|---:|---:|
| Rust | 0.109 | 0.049 |
| FLAME 1 | 0.342 (3.14×) | 0.160 (3.02×) |
| 3dMEMA | 5.125 (46.57×) | 2.073 (42.54×) |
| SPM | 1.771 (16.52×) | 0.888 (17.33×) |
| FLAME 1+2 | 28.339 (260×) | 15.340 (314×) |
| Rust, 8 workers | 0.072 | 0.031 |
| 3dMEMA, 8 workers | 6.713 (94.28×) | 3.097 (101.26×) |

The initial BART image had shape 7 × 1523 × 1. AFNI dropped a singleton
axis during mask validation and exited before fitting. We reproduced the
error on synthetic inputs. [public.py](public.py) reruns every method
on two compact, disjoint images of 5,187 and 5,474 voxels, verifying exact
reassembly of inputs. Sum the times and take maximum RSS for the two
serial calls. Motor needed one image. No participant or voxel was dropped.
The first synthetic refinement preflights stopped on JSON geometry and
then a script hash mismatch before any timing. We checked the original
hash at 77bcd5c, normalized geometry to JSON lists and recorded the
[resume revision](bench.py) separately. No trial was selected for speed.

The public data are in native index order without anatomical registration.
Effect correlations between Rust and SPM were 0.743 and 0.978 respectively.
For the single sign-randomized maps, Rust detected 476 and 164 voxels.
For separate signs and positive injections it detected 5,549 and 1,929.
These are descriptive workflow checks. Correlated voxels do not provide
independent replications or a known population truth. See [public
receipts](public-raw.json) for controls and per-block hashes and the
[summary](summary.json) for all pairwise map differences.

## Reproduction

Use the [native environment](../native/README.md), psutil 7.2.2 and the
environment variables in [qualification](../qualification/README.md).
The archive holds staged data, not raw BIDS scans. A different host or
rebuilt executable needs a separate validated pin set. Do not edit the
original pins. Review archived timing with Python alone using audit.py.
Run the remaining steps on macOS in a new SLROOT for a fresh experiment.

```sh
d=evidence/second-level/whole-brain
shasum -a 256 -c "$d/SHA256SUMS"
python3 "$d/audit.py"
export PYTHONPATH="$PWD/$d:$PYTHONPATH"
cargo build -p fmri-group --release --locked --example second_level_images --example second_level_bench
python3 "$d/bench.py" memory
python3 "$d/bench.py" primary
python3 "$d/public.py"
python3 "$d/bench.py" refine
python3 "$d/report.py" "$(mktemp -d)"
```

The [reconciliation](report.py) checks output geometry and first-trial
hashes, identical repeat maps for deterministic methods and agreement
across thread counts within 2e-6 absolute plus relative tolerance. The
prepared outputs agree exactly on sampled features, aggregate sums,
boundary counts and evaluation counts. The audit independently computes
paired medians and validates 348 image runs and 48 prepared fits.
