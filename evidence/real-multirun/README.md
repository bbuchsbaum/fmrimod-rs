# Compressed multirun BART qualification

Three independent participants from the public CC0 OpenNeuro ds000001 BART
dataset contribute runs 1 and 2. The derivative metadata identifies fMRIPrep
21.0.1. The six MNI152NLin2009cAsym res-2 runs, all masks and confounds, raw
events and TR metadata are pinned by SHA-256 in source-files.json. Initial
acquisition also checked derivative bytes against their pinned git-annex
records. Downloaded data and generated results belong outside the repository.

- [Pinned raw metadata and license](https://github.com/OpenNeuroDatasets/ds000001/blob/f8e27ac909e50b5b5e311f6be271f0b1757ebb7b/dataset_description.json)
- [Pinned fMRIPrep derivative metadata](https://github.com/OpenNeuroDerivatives/ds000001-fmriprep/blob/91d44e6193a609acaa07fe6632baec16773d0a6a/dataset_description.json)

Stage two original runs per participant along time in a compressed NIfTI.
Use every third voxel on each spatial axis, transform the affine accordingly,
and restrict to the intersection of the six released brain masks. The sparse
lattice is a performance and geometry fixture with no smoothing or inference
across space. Source acquisition takes roughly 2.7 GB, and staged files take
roughly 150 MB. Use a fresh scratch directory and NumPy 2.4.3 with NiBabel 5.3.2.

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    python evidence/real-multirun/check.py prepare /path/to/raw /path/to/staged
    cargo run --release --locked -p fmrimod --features nifti --example real_multirun -- /path/to/staged /path/to/new-result
    python evidence/real-multirun/check.py verify /path/to/staged /path/to/new-result

The four trial types use raw SPMG1 impulses at their listed onsets. Durations
and parametric amplitudes are intentionally omitted in this qualification
model. The task coefficients are shared across runs. Intercepts, linear
drift and six motion parameters are run-specific. Censor undefined or
greater-than-0.5-mm framewise displacement, the first and last two rows of
each run, and two interior rows near the midpoint. The two deliberate interior
omissions ensure that the preserve-gap and restart models are distinguishable.

The independent reference evaluates the HRF directly, constructs stationary
AR(1) block covariance with rho 0.3, whitens by dense Cholesky, and solves by
QR. At group level it solves intercept-only Paule–Mandel weighted
meta-regression with an independently bracketed bisection and computes
modified Knapp–Hartung SEs from the final weights and Q. The group result
columns are effect, SE, and tau-squared in the bundle's feature order.
The three-participant fit tests the handoff and numerical implementation.
It does not supply evidence of group interval calibration or establish a
whole-brain performance envelope.
