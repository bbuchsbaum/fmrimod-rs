mod common;
use fmri_group::*;
use ndarray::{array, Array2};
use serde_json::Value;

fn numbers(v: &Value) -> Vec<f64> {
    if let Some(scalar) = v.as_f64() {
        return vec![scalar];
    }
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn check(x: f64, y: f64) {
    assert!((x - y).abs() < 2e-8 * (1. + y.abs()), "{x} vs {y}");
}

fn run(x: Array2<f64>, y: Vec<f64>, v: Vec<f64>) -> MetaRegressionFeature {
    let n = y.len();
    let cohort = common::cohort(
        Array2::from_shape_vec((n, 1), y).unwrap(),
        Some(Array2::from_shape_vec((n, 1), v).unwrap()),
    );
    let d = GroupDesign::new(
        cohort.frame().observations().ids().to_vec(),
        (0..x.ncols()).map(|i| format!("x{i}")).collect(),
        x,
    )
    .unwrap();
    let outputs = MetaOutputSpec {
        contrasts: d
            .columns()
            .iter()
            .map(|name| GroupContrast::named(name, &d, &[(name.as_str(), 1.)]).unwrap())
            .collect(),
        uncertainty: MetaUncertainty::Joint,
        p_values: true,
        confidence_level: Some(0.95),
    };
    let options = MetaRegressionOptions {
        heterogeneity: HeterogeneityEstimator::Reml,
        execution: FitOptions {
            missingness: Missingness::OmitObservation,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut rows = vec![];
    fit_meta_regression(&cohort, &d, outputs, options, |b| {
        rows.extend(b.features);
        Ok(())
    })
    .unwrap();
    rows.pop().unwrap()
}

#[test]
fn matches_error_contrast_likelihood_and_metafor_in_original_and_rescaled_units() {
    let doc: Value = serde_json::from_str(include_str!("fixtures/reml.json")).unwrap();
    let cases = doc["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 12);
    for r in cases {
        let n = r["n"].as_u64().unwrap() as usize;
        let p = r["p"].as_u64().unwrap() as usize;
        let x = Array2::from_shape_vec((n, p), numbers(&r["x"])).unwrap();
        for scale in [1., 1e-8, 1e8] {
            let mut y = numbers(&r["y"]);
            let mut v = numbers(&r["v"]);
            y.iter_mut().for_each(|z| *z *= scale);
            v.iter_mut().for_each(|z| *z *= scale * scale);
            let fit = run(x.clone(), y, v);
            assert_eq!(fit.status, MetaStatus::Estimated, "{fit:?}");
            let tau = fit.diagnostics.unwrap().tau_squared / (scale * scale);
            check(tau, r["tau"].as_f64().unwrap());
            check(tau, r["metafor_tau"].as_f64().unwrap());
            let e = fit.estimates.unwrap();
            for (a, b) in e.effects.iter().zip(numbers(&r["b"])) {
                check(a / scale, b);
            }
            for (a, b) in e
                .joint_covariance
                .unwrap()
                .iter()
                .zip(numbers(&r["covariance"]))
            {
                check(a / (scale * scale), b);
            }
        }
    }
}

#[test]
fn better_interior_minimum_despite_boundary_score_and_multiple_extrema() {
    // The two orthogonal error variances are .01+t and 1+t. The squared
    // residual contrasts are 0 and 18. The derivative of the objective at
    // the origin is +83. Its two zeros solve 2t²-14.99t+.83=0.
    let x = array![[1., 0.], [1., 0.], [0., 1.], [0., 1.]];
    let fit = run(x, vec![0., 0., -3., 3.], vec![0.01, 0.01, 1., 1.]);
    let expected = (14.99 + (14.99_f64.powi(2) - 8. * 0.83).sqrt()) / 4.;
    let h = fit.diagnostics.unwrap();
    check(h.tau_squared, expected);
    assert_eq!(h.convergence, TauConvergence::Converged);
    check(
        fit.estimates.unwrap().standard_errors.unwrap()[0],
        ((expected + 0.01) / 2.).sqrt(),
    );
}

#[test]
fn equal_variance_closed_form_zero_and_missing_rows() {
    let fit = run(
        Array2::ones((5, 1)),
        vec![1., 2., f64::NAN, 4., 5.],
        vec![0.5; 5],
    );
    assert_eq!(fit.n, 4);
    check(fit.diagnostics.unwrap().tau_squared, 10. / 3. - 0.5);
    check(
        fit.estimates.unwrap().standard_errors.unwrap()[0],
        (10_f64 / 12.).sqrt(),
    );
    let f = run(Array2::ones((4, 1)), vec![3.; 4], vec![0.1, 0.5, 1., 2.]);
    assert_eq!(f.diagnostics.unwrap().convergence, TauConvergence::Boundary);
    let f = run(
        array![[1., 0.], [1., 0.], [1., 0.], [1., 1.]],
        vec![0., 1., 2., f64::NAN],
        vec![0.1, 0.5, 1., 2.],
    );
    assert_eq!(f.status, MetaStatus::RankDeficient);
    assert!(f.estimates.is_none());
}

#[test]
fn leverage_and_uneven_precision_preserve_slope_under_offset_and_row_permutation() {
    let x = array![[1., 1.], [1., 2.], [1., 3.], [1., 4.], [1., 1000.]];
    let y = vec![0., 3., 2., 5., 501.];
    let v = vec![1e-5, 0.1, 0.2, 0.02, 10.];
    let a = run(x.clone(), y.clone(), v.clone());
    let b = run(
        x.select(ndarray::Axis(0), &[4, 3, 2, 1, 0]),
        y.into_iter().rev().map(|z| z + 1048576.).collect(),
        v.into_iter().rev().collect(),
    );
    assert_eq!(a.status, MetaStatus::Estimated, "{a:?}");
    assert_eq!(b.status, MetaStatus::Estimated, "{b:?}");
    check(
        a.diagnostics.unwrap().tau_squared,
        b.diagnostics.unwrap().tau_squared,
    );
    check(
        a.estimates.unwrap().effects[1],
        b.estimates.unwrap().effects[1],
    );
}

#[test]
fn exhausted_search_does_not_publish_a_partial_fit() {
    let fit = run(
        Array2::ones((4, 1)),
        vec![-1e60, 1e60, 0., 0.],
        vec![0.5, 1., 1., 1.],
    );
    assert_eq!(fit.status, MetaStatus::NonConvergence);
    assert!(fit.estimates.is_none());
    let diag = fit.diagnostics.unwrap();
    assert_eq!(diag.convergence, TauConvergence::EvaluationLimit);
    assert_eq!(diag.evaluations, 256);
}
