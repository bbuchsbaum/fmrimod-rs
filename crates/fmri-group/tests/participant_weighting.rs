mod common;
use fmri_group::{participant_mean_95, Status};
use ndarray::{array, s};

#[test]
fn exact_symmetric_reduction_and_failures() {
    let values = array![-1., 0., 1., 2., 3.];
    let fit = participant_mean_95(values.view()).unwrap();
    assert_eq!(fit.skewness, 0.);
    assert_eq!(fit.n, 5);
    assert_eq!(fit.mean, 1.);
    assert!((fit.standard_error - 0.5_f64.sqrt()).abs() < 1e-14);
    // Independent t(4) critical value and two-sided probability from R.
    let width = 2.776445105197798 * 0.5_f64.sqrt();
    assert!((fit.interval_95[0] - (1. - width)).abs() < 1e-10);
    assert!((fit.interval_95[1] - (1. + width)).abs() < 1e-10);
    assert!((fit.p_value - 0.230199641080499).abs() < 1e-12);
    for (a, why) in [
        (array![1., 2.], Status::InsufficientObservations),
        (array![0., 0., 0.], Status::DegenerateVariance),
        (array![1., 2., f64::NAN], Status::MissingObservation),
        (array![-f64::MAX, 0., f64::MAX], Status::NumericalFailure),
    ] {
        assert_eq!(participant_mean_95(a.view()).unwrap_err(), why);
    }
}

#[test]
fn skewed_interval_inverts_test_and_respects_sign_and_units() {
    let y = array![-6., 1., 2., 1., 1., 3., 0., 1., 2., 0., 2., 2.];
    let a = participant_mean_95(y.view()).unwrap();
    assert!(a.skewness < -1.);
    for endpoint in a.interval_95 {
        let shifted = &y - endpoint;
        let b = participant_mean_95(shifted.view()).unwrap();
        assert!((b.p_value - 0.05).abs() < 1e-10);
    }
    for factor in [1e-95, 1., 1e95] {
        let flipped = &y * (-factor);
        let b = participant_mean_95(flipped.slice(s![..;-1])).unwrap();
        assert!((a.statistic + b.statistic).abs() < 1e-11);
        assert!((a.p_value - b.p_value).abs() < 1e-11);
        for i in 0..2 {
            assert!((a.interval_95[i] + b.interval_95[1 - i] / factor).abs() < 1e-10);
        }
    }
    let large = &y + 2_f64.powi(40);
    let b = participant_mean_95(large.view()).unwrap();
    assert!((a.standard_error - b.standard_error).abs() < 1e-15);
}

// Three orthogonal columns with a fourth orthogonal vector as residual.
// Unit sampling variance, RSS 32 and 5 df give tau squared 5.4.
#[test]
fn adjusted_pm_matches_known_orthogonal_solution() {
    use fmri_group::*;
    use ndarray::Array2;
    let x = Array2::from_shape_fn((8, 3), |(i, j)| match j {
        0 => 1.,
        1 if i % 2 == 0 => -1.,
        2 if i % 4 < 2 => -1.,
        _ => 1.,
    });
    let y = Array2::from_shape_fn((8, 1), |(i, _)| {
        7. + 3. * x[(i, 1)] - 4. * x[(i, 2)] + if i < 4 { 2. } else { -2. }
    });
    let cohort = common::cohort(y, Some(Array2::ones((8, 1))));
    let design = GroupDesign::new(
        cohort.frame().observations().ids().to_vec(),
        vec!["mean".into(), "u".into(), "v".into()],
        x,
    )
    .unwrap();
    let con = GroupContrast::named("mean", &design, &[("mean", 1.)]).unwrap();
    let mut plan = PreparedMetaRegression::new(
        &design,
        MetaOutputSpec {
            contrasts: vec![con],
            uncertainty: MetaUncertainty::Marginal,
            p_values: true,
            confidence_level: None,
        },
        MetaRegressionOptions {
            heterogeneity: HeterogeneityEstimator::PauleMandel,
            inference: MetaInference::ModifiedKnappHartung,
            ..Default::default()
        },
    )
    .unwrap();
    let mut seen = false;
    plan.fit(&cohort, |block| {
        let row = &block.features[0];
        let diag = row.diagnostics.as_ref().unwrap();
        let e = row.estimates.as_ref().unwrap();
        assert!((diag.q_fixed.unwrap() - 32.).abs() < 1e-10);
        assert!((diag.q_final - 5.).abs() < 1e-10);
        assert!((diag.tau_squared - 5.4).abs() < 1e-10);
        assert!((e.effects[0] - 7.).abs() < 1e-10);
        assert!((e.standard_errors.as_ref().unwrap()[0] - 0.8_f64.sqrt()).abs() < 1e-10);
        seen = true;
        Ok(())
    })
    .unwrap();
    assert!(seen);
}
