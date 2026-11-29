# Inference boundary from the prespecified screen

All six primary panels met the prespecified coverage and delivery gates.
Each row has 5,000 independent Gaussian simulation replicates. The qualification
commit and raw-input hashes are in results.json. The independent metafor audit
checked 1,800 fits and recounted coverage over the complete group simulation.

| Primary panel | Coverage | Fits delivered |
| --- | ---: | ---: |
| Specified AR(1), rho 0.4 | 95.12% | 5,000 / 5,000 |
| Specified AR(1), rho 0.95 | 95.24% | 5,000 / 5,000 |
| Estimated AR(1), rho 0.4, same-feature estimation | 94.36% | 5,000 / 5,000 |
| Estimated AR(1), rho 0.4, held-out noise feature | 94.10% | 5,000 / 5,000 |
| Paule–Mandel and modified Knapp–Hartung, 30 subjects, known first-level variances | 95.46% | 5,000 / 5,000 |
| Same group fit, first-level variances estimated independently with 20 df | 94.68% | 5,000 / 5,000 |

Use the specified-covariance Student t interval under the corresponding fixed
design, stationary Gaussian errors, and correctly specified covariance up to a
common scale. Estimated-noise intervals condition on fitted coefficients.
Publish the moderate panel as bounded evidence. Keep nominal calibration
claims limited to the tested model and do not use the fitted-noise interval
as a general default recommendation. For estimated AR at rho 0.95, coverage
fell to 85.40% and 84.60%. In the short-run panels, 4,997 fits delivered with
roughly 90–91% conditional coverage. Heavy censoring delivered zero estimated-AR
fits because the selected data could not support the requested lag budget.
The specified-covariance positive control there delivered all fits at 94.94%
coverage. No fallback covariance was used.

Limit the weighted group interval evidence to the tested 30-person,
intercept-only settings with between-person variance 0.4 and the specified
independent sampling-variance scenarios. The eight-person zero-heterogeneity
case yielded 98.50% coverage and illustrates that these settings do not imply
a general small-sample recommendation. Treat covariate models, the full
first-level-estimated-noise to group inference chain, and familywise error as
separate qualification claims.

Run summarize.py on the two simulation outputs using the protocol commit as
its third argument. It checks panel and seed identities and applies the
prespecified Wilson gates, retaining joint delivery-and-coverage and error
counts. The existing scripts/completion_calibration.R accepts the group
simulation output and an output filename for independent verification.
