# Native second-level comparisons

S1 verifies the adapters on development images. It does not measure calibration or speed. No simulation or reimplementation stands in for a native executable. The 20 runs use 16 subjects, 216 included voxels, one contrast per image and a two-sided uncorrected test.

| Implementation | Inputs and settings | Returned columns in results/*.txt |
|---|---|---|
| SPM26 via Octave | Contrast images only, independent equal variance second-level GLM, explicit mask, no implicit threshold | Contrast, t, p from SPM residual df |
| AFNI 3dMEMA | Effect and signed t per subject, Hartung–Knapp, equal group heterogeneity, no outlier model | Named effect, corresponding t, p using header-verified df |
| FSL FLAME 1 | COPE and VARCOPE, one variance group, no outlier model | COPE, signed z, two-sided normal p |
| FSL FLAME 1+2 | Same, with MCMC, seed 16483, df smoothing disabled | COPE, signed z, two-sided normal p |

Each row corresponds to one masked voxel in NumPy boolean index order. [Commands and input hashes](results/runs.json) retain each comparison with absolute executable paths removed. Group difference is B minus A. The adjusted mean uses two centered covariates. All image inputs have 2 mm voxels and the same orientation. No missing measurements are allowed. The t adapter checks recovery of the supplied variance, rejecting zero t or an unrepresentable conversion. These adapters qualify detection and effect outputs. Native confidence intervals and repeated likelihood models are outside this matrix. Never infer a standard error from an FSL z score.

## Checks and limitations

For equal first-level variances the independently computed OLS target checks all three designs. The fourth image jointly reorders participants and design rows and reverses the effect sign. The deliberate image/design identity mismatch must be rejected. With float32 storage, require absolute effect and p errors ≤2e-6 and t errors ≤2e-5 for SPM and 3dMEMA. Check FLAME 1 effect at 2e-6 and p within 0.002, allowing numerical variance fitting and native tail conversion. These are smoke limits. FLAME 1+2 uses sampling, so check orientation and scale (effect correlation >0.98 and maximum deviation ≤0.2), without requiring deterministic OLS equality. The fifth case changes sampling variances for the same effects. Only SPM must remain equal to OLS. AFNI and FLAME 1 must respond to the precision change.

Largest absolute effect discrepancies on the four equal-variance fixtures were 9.45e-8 or less for SPM, 3dMEMA and FLAME 1. Largest FLAME 1 p discrepancy was 0.000767. FLAME 1+2 effects differed by up to 0.0486, and p by up to 0.083. On the unequal fixture 3dMEMA and FLAME 1 both shifted some effects by about 0.12. These differences say nothing about which method is better calibrated.

On this R build, 3dMEMA prints warnings. A diagnostic rerun of the mean fixture with immediate warnings showed a data.table build-version warning and deprecated length-one array recycling in v + tau2. With zero padding outside the mask this AFNI build can print an internal noMoM error even when returning status zero. The retained synthetic runs use full rectangular support with no padding. Use compact, fully populated support or explicitly audit any excluded voxels and reject invalid in-mask results before expansion to participant data. Octave emitted its exit exception message after successful SPM saves. The adapter validates real output geometry, df, labels and finite results. No claims for empty or incomplete support.

## Replay on Apple silicon

Install the programs separately under their own terms. The [pins](pins.json) include executable and provider source hashes, R, Octave and Python package versions. Use Python 3.12 with NumPy 2.5.5, SciPy 1.18.1 and NiBabel 5.5.0. AFNI 26.3.16 used the [macos_13_ARM distribution](https://afni.nimh.nih.gov/pub/dist/tgz/) with archive SHA-256 2034403bfde711afba01fafd58a03bed60885db000b9a1a8b773124e586dc87a, tcsh, R 4.5.1, data.table and snow. Put the distribution directory first on PATH. Use [SPM commit 489515f](https://github.com/spm/spm/tree/489515f8cac23ad02487b0473d97ac36c258b6d0) built with PLATFORM=octave and GNU Octave 11.1.0. Set SPM_DIR to its root. Use micromamba 2.10.0 with the supplied explicit lock for FLAME 2111.3. Set FSLDIR to that prefix.

```sh
cd evidence/second-level/native
shasum -a 256 -c SHA256SUMS
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export AFNI_DONT_LOGFILE=YES AFNI_COMPRESSOR=NONE AFNI_NIFTI_TYPE_WARN=NO AFNI_VERSION_CHECK=NO FSLOUTPUTTYPE=NIFTI
python3 check.py results
work=$(mktemp -d)
python3 native.py "$work/replay"
python3 check.py "$work/replay"
```

The fresh run keeps the full input images, native result directories and process logs in the designated work directory. For distribution we retain unthresholded effect, statistic and p arrays for every in-mask voxel, plus the exact command and input identities. A changed pin requires a separately documented run.
