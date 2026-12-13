# Additional comparators

These checks were added **after** [candidate selection](CANDIDATE.md) and
the first public prediction fits. They cannot change the five confirmatory
comparisons. We hold the candidate, designs, public participants, simulated
maps and endpoints fixed. None of these extra methods trained the candidate.

- Run [Nilearn](https://nilearn.github.io/stable/modules/generated/nilearn.glm.first_level.run_glm.html)
  0.14.1 with the common design and all image columns, 100 bins, one job
  and fixed seed 5128100. Compare AR(1) and AR(6). Use the actual fitted
  coefficients, effect, standard error and residual degrees of freedom,
  including Nilearn's startup convention. For the estimation score, reconstruct
  the stationary correlation implied by each fitted AR and retain failures.
- Compare a volume implementation of the **strategy** of smoothing
  Yule–Walker AR(6) coefficients, motivated by
  [Parlak et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9847678/)
  and [the BayesfMRI estimator](https://rdrr.io/cran/BayesfMRI/man/pw_estimate.html).
  Estimate each AR separately from demeaned residuals with denominator n
  at every lag. Apply a mask-normalized Gaussian with 5 mm FWHM, truncated
  at four standard deviations per axis. Fit GLS with stationary initialization
  and voxelwise residual scale. This is a separate numerical implementation
  on regular voxels. It does not reproduce a cortical surface pipeline,
  Workbench smoothing, or a complete BayesfMRI analysis.

[Verification](results/supplement.json) covers all five independent
verification designs. Compare the fitted AR correlations with R's ARMAacf,
raw Yule–Walker coefficients with R's ar.yw, and native GLM estimates and
standard errors with independent dense transforms. The [R code](supplement.R)
reads numerical inputs from a temporary directory. Use the separate
[Python environment](nilearn.lock) for the [comparison](supplement.py).

Run all 17,000 maps and all 54 people. Check map fingerprints and coordinate
hashes against the original jobs. Report descriptive paired 95% intervals on
the independent units with the candidate unchanged. Include missing outputs,
power and nominal coverage on the primary acquisitions. These comparisons
are exploratory even if the differences appear large.
