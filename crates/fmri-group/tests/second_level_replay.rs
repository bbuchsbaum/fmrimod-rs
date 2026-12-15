//! SL1 check against independent equal-variance formulas for disjoint features.
mod common;
use fmri_group::*;
use ndarray::{Array2, Axis};

#[test]
fn sparse_reordered_features_match_analytic_mean_and_joint_uncertainty() {
    let y = Array2::from_shape_fn((8, 257), |(i, j)| {
        // Vary both location and scale, with some exact zero tau² estimates.
        j as f64 / 500. + (i as f64 - 3.5) * (1. + (j % 9) as f64) / 10.
    });
    let columns = [256, 0, 81, 31, 129, 4, 72];
    let selected = y.select(Axis(1), &columns);
    let c = common::cohort(selected, Some(Array2::from_elem((8, columns.len()), 0.5)));
    let d = GroupDesign::new(
        c.frame().observations().ids().to_vec(),
        vec!["mean".into()],
        Array2::ones((8, 1)),
    )
    .unwrap();
    let spec = MetaOutputSpec {
        contrasts: vec![
            GroupContrast::named("mean", &d, &[("mean", 1.)]).unwrap(),
            GroupContrast::named("reverse", &d, &[("mean", -2.)]).unwrap(),
        ],
        uncertainty: MetaUncertainty::Joint,
        p_values: true,
        confidence_level: Some(0.95),
    };
    for heterogeneity in [
        HeterogeneityEstimator::PauleMandel,
        HeterogeneityEstimator::Reml,
    ] {
        let options = MetaRegressionOptions {
            heterogeneity,
            inference: MetaInference::ModifiedKnappHartung,
            execution: FitOptions {
                block_features: 4,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut plan = PreparedMetaRegression::new(&d, spec.clone(), options).unwrap();
        for workers in [1, 3] {
            let mut seen = 0;
            let receipt = plan
                .fit_parallel(&c, workers, |block| {
                    assert_eq!(block.start, seen);
                    for row in block.features {
                        let j = columns[seen];
                        let b = j as f64 / 500.;
                        // Sample variance of 0..7 is 6. Equal sampling variance
                        // makes both estimators reduce to max(0, s² - v).
                        let s2 = 6. * ((1. + (j % 9) as f64) / 10.).powi(2);
                        let var = s2.max(0.5) / 8.;
                        let h = 2.364624251592784_f64 * var.sqrt(); // R qt(.975, 7)
                        assert_eq!(row.status, MetaStatus::Estimated);
                        assert_eq!(row.feature, c.frame().features().axis().ids()[seen]);
                        let diag = row.diagnostics.unwrap();
                        assert_eq!(diag.residual_df, 7);
                        let e = row.estimates.unwrap();
                        let ci = e.confidence_intervals.unwrap()[0];
                        let cov = e.joint_covariance.unwrap();
                        for (a, expected) in [
                            (diag.tau_squared, (s2 - 0.5).max(0.)),
                            (e.effects[0], b),
                            (e.effects[1], -2. * b),
                            (cov[(0, 0)], var),
                            (cov[(1, 0)], -2. * var),
                            (cov[(1, 1)], 4. * var),
                            (ci[0], b - h),
                            (ci[1], b + h),
                        ] {
                            assert!((a - expected).abs() < 2e-9, "{a} vs {expected}");
                        }
                        let p = e.p_values.unwrap();
                        assert!((p[0] - p[1]).abs() < 1e-12);
                        seen += 1;
                    }
                    Ok(())
                })
                .unwrap();
            assert_eq!(seen, columns.len());
            assert_eq!(receipt.run.blocks, 2);
        }
    }
}
