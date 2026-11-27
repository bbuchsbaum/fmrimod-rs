# Public stop-signal workflow qualification

This fixture uses the public ds000030 R1.0.5 fMRIPrep derivatives for three
participants in MNI152NLin2009cAsym space. The source files and SHA-256
fingerprints are recorded in this directory. Keep downloaded data and generated
maps outside the repository.

- [Dataset and derivative archive](https://github.com/OpenNeuroDatasets/ds000030/blob/master/README)
- [Dataset license](https://github.com/OpenNeuroDatasets/ds000030/blob/master/dataset_description.json)

The preparation script checks hashes, exact across-subject image geometry and
brain masks, then stages uncompressed NIfTI files with millimetres set
explicitly for the released MNI grid. The original spatial units are unspecified.
Only voxels present in all three masks enter the analysis. The Rust reader
checks the staged SHA-256 on the descriptor used for each read.

Use Python 3.11 or newer with NumPy 2.4.3 and NiBabel 5.3.2. Choose a new scratch
directory. The downloads total roughly 342 MiB and staged images add roughly
520 MiB.

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    python evidence/real-workflow/check.py prepare /path/to/raw /path/to/staged
    cargo run --release --locked -p fmrimod --features nifti --example real_cohort -- /path/to/staged /path/to/new-result
    python evidence/real-workflow/check.py verify /path/to/staged /path/to/new-result

The model uses one run per participant, a 2 s TR with the first fitted scan
at 0 s, separate GO and STOP impulse columns using unnormalized SPMG1, a linear
trend, and six motion covariates. Scans with undefined framewise displacement or
FD above 0.5 mm are excluded. The stationary AR(1) coefficient is specified as
0.3 so the independent dense covariance is fixed and observable. The group fit
uses an intercept-only unweighted OLS on the STOP-minus-GO effects.

NumPy independently evaluates the analytic event regressors, constructs the
selected-row covariance, solves dense GLS by Cholesky whitening and QR, and
computes the group mean and t statistic. It compares all supported voxels,
including first-level variances and degrees of freedom. NiBabel checks each map's
geometry, support and value placement. Population inference calibration,
estimated AR on these images, multirun real-data acceptance, and other file or
resource envelopes require separate evidence.
