mod common;
use fmri_group::*;
use ndarray::Array2;

fn fixture(p: usize) -> (IndependentCohort, GroupDesign, MetaOutputSpec) {
    let mut y = Array2::from_shape_fn((12, 47), |(i, j)| ((11 * i + j * 7) as f64).sin());
    let mut v = Array2::from_shape_fn((12, 47), |(i, j)| {
        0.01 + ((i * 31 + j * 7) % 17) as f64 / 10.
    });
    y[(2, 3)] = f64::NAN;
    v[(6, 13)] = 1e-16;
    v.column_mut(41).fill(0.);
    y.column_mut(39).mapv_inplace(|a| a + 1e11);
    let cohort = common::cohort(y, Some(v));
    let d = GroupDesign::new(
        cohort.frame().observations().ids().to_vec(),
        (0..p).map(|i| format!("x{i}")).collect(),
        Array2::from_shape_fn((12, p), |(i, j)| if j == 0 { -2. } else { i as f64 }),
    )
    .unwrap();
    let spec = MetaOutputSpec {
        contrasts: vec![
            GroupContrast::named("a", &d, &[("x0", -2.)]).unwrap(),
            GroupContrast::named("b", &d, &[(d.columns()[p - 1].as_str(), 3.)]).unwrap(),
        ],
        uncertainty: MetaUncertainty::Joint,
        p_values: true,
        confidence_level: Some(0.95),
    };
    (cohort, d, spec)
}
#[test]
fn ordered_outputs_and_failures_are_invariant() {
    for p in [1, 2] {
        let (c, d, spec) = fixture(p);
        for heterogeneity in [
            HeterogeneityEstimator::CommonEffect,
            HeterogeneityEstimator::DerSimonianLaird,
            HeterogeneityEstimator::PauleMandel,
            HeterogeneityEstimator::Reml,
        ] {
            for missingness in [Missingness::RejectFeature, Missingness::OmitObservation] {
                let run = |workers, block_features| {
                    let mut plan = PreparedMetaRegression::new(
                        &d,
                        spec.clone(),
                        MetaRegressionOptions {
                            execution: FitOptions {
                                block_features,
                                missingness,
                                ..Default::default()
                            },
                            heterogeneity,
                            inference: MetaInference::ModifiedKnappHartung,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                    let mut out = vec![];
                    let receipt = plan
                        .fit_parallel(&c, workers, |b| {
                            assert_eq!(b.start, out.len());
                            out.extend(b.features);
                            Ok(())
                        })
                        .unwrap();
                    assert_eq!(out.len(), 47);
                    assert_ne!(out[41].status, MetaStatus::Estimated);
                    assert_eq!(out[0].status, MetaStatus::Estimated);
                    assert_eq!(receipt.workers, workers.min(block_features));
                    (
                        format!("{out:?}"),
                        receipt.weighted_evaluations,
                        receipt.run.factorizations,
                    )
                };
                let serial = run(1, 17);
                for (w, b) in [(2, 7), (8, 19), (4, 2)] {
                    assert_eq!(serial, run(w, b));
                }
            }
        }
    }
}
#[test]
fn budget_is_checked_before_delivery() {
    let (c, d, spec) = fixture(1);
    let serial = PreparedMetaRegression::new(&d, spec.clone(), Default::default())
        .unwrap()
        .fit(&c, |_| Ok(()))
        .unwrap()
        .run
        .numeric_working_bytes;
    let mut plan = PreparedMetaRegression::new(
        &d,
        spec,
        MetaRegressionOptions {
            execution: FitOptions {
                max_working_bytes: serial,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    assert!(matches!(
        plan.fit_parallel(&c, 2, |_| panic!()),
        Err(Error::Budget)
    ));
    assert!(plan.fit_parallel(&c, 0, |_| panic!()).is_err());
}
