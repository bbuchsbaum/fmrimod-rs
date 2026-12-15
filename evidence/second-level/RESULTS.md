# Second-level mixed effects — SL1 decisions

**Use explicit mixed-effects options for the six supported settings below.**
Every nominated method delivered all 160,000 primary cohort fits across
the eight settings. The 8-person mean and 15 vs 15 group difference remain
inconclusive. Keep the common-effect normal API default for compatibility.
It estimates a different model and cannot stand in for a population model
with between-participant variation.

Mote bd-01M9TF762G90RWX0X7NSHBD33B. [Protocol](PROTOCOL.md) at 459741b,
[evaluation lock](qualification/LOCK.md) at 41d87cf, [held-out results](qualification/README.md)
at 68d83b3 and [image benchmarks](whole-brain/README.md) at debbdf2.
The design and variance regime determine the selection before fitting.
No per-voxel switching or post-hoc choice of a faster method.

## Model decisions

Each primary row has 10,000 independent null and 10,000 independent
signal draws. Entries are null rejection and signal coverage percentages.
PM means Paule–Mandel and REML means restricted maximum likelihood.
Both scalar methods use modified Knapp–Hartung (mKH). The last column
lists the native tests that qualified for power comparison. Every listed
comparison passed the two-point margin after multiplicity adjustment.
The remaining native comparisons and their failed or inconclusive gates
are in the [full table](qualification/README.md) and [paired scores](qualification/scores.json).

| Target | Variance regime | Nominated method | Null / coverage | Decision | Eligible power peers |
|---|---|---|---:|---|---|
| Mean, 30 | Known sampling variance | PM | 5.14 / 94.85 | Support | FLAME 1, 3dMEMA, SPM |
| Mean, 30 | Estimated with 20 df | REML | 5.04 / 94.97 | Support | FLAME 1, SPM |
| Mean, 30 | Estimated AR(1), rho 0.4, 148 retained scans | REML | 5.11 / 95.20 | Support for this pipeline | FLAME 1, SPM |
| Adjusted mean, 100 | Two centered covariates, estimated with 20 df | PM | 5.36 / 94.87 | Support | FLAME 1, 3dMEMA, SPM |
| Mean, 8 | Known | PM | 4.23 / 95.73 | Withhold | SPM |
| Difference, 15 vs 15 | Known, equal heterogeneity | PM | 5.81 / 94.61 | Withhold | SPM |
| Intercept, 30 × 3 | Common known sampling covariance | REML and participant t | 5.22 / 94.80 | Support | Separate repeated track |
| Slope, 30 × 3 | Same, correlated random coefficients and extra residual variance | REML and participant t | 4.85 / 94.86 | Support | Separate repeated track |

Use independent, identically distributed participants with comparable
effects and units. Sampling precision must be informative about measurement
error without selecting participants by their underlying effect. In one
[stress setting](qualification/README.md) tying precision to the sign of
the random effect raised null rejection to 43.6%. Severe leverage, weak
variance estimates, unequal group variability and high persistence also
limited performance. The rho=0.95 stress case lost 91 of 2,000 cohorts.
Neither the [separate-variance prototype nor trimmed location](robust/README.md)
advances to production. The trimmed estimand can differ from the mean.

For repeated visits, the tested method requires complete balanced visit
times, common compound-symmetric sampling covariance and Gaussian
participant coefficients. Its sampling unit is a participant. Normal
plug-in uncertainty, unbalanced visits and arbitrary random-effect
designs do not inherit the recommendation. Three unequal-visit null fits
failed and 72 of 1,000 attempts rejected. No test here qualifies spatial
or familywise error control. The public images establish workflow behavior
only. No recommendation extends to all ordinary fMRI acquisitions.

## Cost and deployment decisions

The fastest verified path for independent features here uses bounded
parallel blocks, keeping the prespecified estimator. The [development
comparison](development/README.md) found little benefit from changing
the incumbent for known sampling variances. For estimated-variance means,
the selection favored REML despite its additional cost. The [balanced
profile](repeated/README.md) reduced median attempted fit time on the
30-person interior slope development case from 12.57 to 0.033 ms.
This timing excludes the separate t test and does not describe irregular visits.

| Target | Observed | Decision |
|---|---|---|
| Below 5 s prepared, 100 × 200,000, eight workers | 0.306 s mean, 0.767 s adjusted | Both pass |
| At least 10× vs 3dMEMA, image input through synced output | 17.86–49.62× at one worker, 19.78–46.23× at eight | All four synthetic designs pass |
| At least 10× vs FLAME 1 at one worker | 16.24× and 48.56× means, 7.82× and 21.85× adjusted | Miss at adjusted 30 |
| Smaller public images, one worker | 3.02–3.14× vs FLAME 1 and 42.54–46.57× vs 3dMEMA | Miss vs FLAME 1 |
| Contrast-only SPM | 0.91–5.21× on synthetic images | SPM faster for adjusted 100 |
| FLAME 1+2 | 616–1,365× on synthetic images | Separate computational comparison, no calibrated power claim |
| Memory | At 100 × 200,000 adjusted, one worker, Rust 977 MB, 3dMEMA 3,788 MB, FLAME 1 554 MB | Lower than AFNI, higher than FSL |

See [whole-brain costs](whole-brain/README.md) for all time distributions,
startup sensitivity, peak resident memory and public controls. Prepared
fits include intervals. Matched disk trials save only effects, test
statistics and two-sided p. The timing fixtures use known variance even
for adjusted designs. The adjusted qualification uses estimated variance.
A timing result does not extend statistical support to another cell.

## Using the APIs

Given a validated independent cohort, matching design and named group
contrast, the 30-person estimated-variance example uses

```rust
use fmri_group::*;

let options = MetaRegressionOptions {
    heterogeneity: HeterogeneityEstimator::Reml,
    inference: MetaInference::ModifiedKnappHartung,
    execution: FitOptions { block_features: 2048, ..Default::default() },
    ..Default::default()
};
let request = MetaOutputSpec {
    contrasts: vec![contrast],
    uncertainty: MetaUncertainty::Marginal,
    p_values: true,
    confidence_level: Some(0.95),
};
let mut plan = PreparedMetaRegression::new(&design, request, options)?;
let receipt = plan.fit_parallel(&cohort, 8, |block| {
    for feature in block.features {
        match feature.estimates {
            Some(e) => println!("{:?} {:?}", feature.feature, e.effects),
            None => eprintln!("{:?} {:?}", feature.feature, feature.status),
        }
    }
    Ok(())
})?;
```

Select `HeterogeneityEstimator::PauleMandel` for the indicated PM rows.
For repeated data, keep each participant's supplied covariance intact.
Given an eligible prepared REML model and a feature index, use

```rust
let fit = repeated.fit_feature(index)?;
if fit.status == fmri_group::RepeatedStatus::Estimated {
    let tests = repeated.balanced_student_t(index)?;
    println!("{:?}", tests);
} else {
    eprintln!("{:?}", fit.status);
}
```

Use the empirical participant SE and t critical value with participants
minus one df for these repeated intervals. The examples show control
flow. See [independent](../../docs/GROUP_META_REGRESSION.md) and
[repeated](../../docs/REPEATED_GROUP.md) for runnable examples, restrictions
and migration. Account for the added Reml enum variant, receipt workers
field and balanced_solution diagnostic in exhaustive downstream code.
The existing serial fit and explicit inference choices remain available.
No release, merge or change of defaults is part of this study.

## Independent review

Use a full checkout with LF line endings. Install the [native Python
versions](native/README.md), R with jsonlite, metafor, lmerTest, lme4
and pbkrtest. Set PY to the Python interpreter. From the root run

```sh
bash evidence/second-level/replay.sh
cargo test --locked -p fmri-group --release
```

The [replay](replay.sh) verifies the original manifests at each producing
commit in a full Git history. An export without history can still run
the numerical checks and current manifests. To rescore every saved
array and reassemble timing summaries, also set SLROOT to the archived
second-level-SL1 directory and FSLDIR as in S1, then run

```sh
bash evidence/second-level/replay.sh --raw
```

The large native arrays and public inputs remain on external storage.
The repository contains the native smoke outputs, counts, hashes, cost
receipts and deterministic generators. Fresh simulation and timing
instructions are in [S7](qualification/README.md) and [S8](whole-brain/README.md).
Use the [S0 export](baseline/README.md) for the original binary, the
[REML reference](reml/README.md) for likelihood derivatives and the
[worker checks](parallel/README.md) for allocation and numerical parity.
The scalar reference tolerance is 2e-8 times one plus absolute reference,
the dense visit likelihood tolerance is 1e-9, and the R gate reconstruction
tolerance is 1e-10. [Native checks](native/README.md) apply method-specific
criteria. Changing a method after SL1 requires a new study and new data.
