use fmri_noise::{ObservationSelection, WhiteningPlan};
use fmri_reg::{
    local_spectrum::{LocalSpectrum, Neighborhoods, SpectrumOptions},
    temporal::TemporalDesign,
};
use ndarray::{array, s, Array2, Axis};
use serde_json::Value;

fn matrix(a: &Value) -> Array2<f64> {
    Array2::from_shape_fn(
        (a.as_array().unwrap().len(), a[0].as_array().unwrap().len()),
        |(i, j)| a[i][j].as_f64().unwrap(),
    )
}
fn model(x: &Array2<f64>, tr: f64) -> LocalSpectrum {
    let n = x.nrows();
    let d = TemporalDesign::new(
        x.view(),
        ObservationSelection::new(vec![n], (0..n).collect()).unwrap(),
        1e-12,
    )
    .unwrap();
    LocalSpectrum::new(d, tr).unwrap()
}
fn data() -> (LocalSpectrum, Neighborhoods, Array2<f64>, Value) {
    let f: Value = serde_json::from_str(include_str!("fixtures/local_spectrum.json")).unwrap();
    let x = matrix(&f["X"]);
    let y = matrix(&f["Y"]);
    let graph = Neighborhoods::new(
        (0..y.ncols())
            .map(|i| {
                (0..y.ncols())
                    .map(|j| (j, 1. / (1. + (i.abs_diff(j) as f64).powi(2))))
                    .collect()
            })
            .collect(),
    )
    .unwrap();
    (model(&x, f["tr"].as_f64().unwrap()), graph, y, f)
}

#[test]
fn dense_r_oracle_checks_weights_full_shape_ar_predictions_and_gls() {
    let (d, graph, y, f) = data();
    let fit = d
        .estimate(
            y.view(),
            &graph,
            SpectrumOptions {
                components: 4,
                iterations: 4,
                ..Default::default()
            },
        )
        .unwrap();
    let weights = matrix(&f["weights"]);
    let ac = matrix(&f["acf"]);
    let tests = matrix(&f["tests"]);
    let error = (fit.weights() - &weights)
        .iter()
        .map(|x| x.abs())
        .fold(0., f64::max);
    assert!(error < 2e-8, "weight error {error}");
    for j in 0..y.ncols() {
        let a = fit.autocorrelation(j).unwrap();
        let e = (&a - &ac.row(j)).iter().map(|x| x.abs()).fold(0., f64::max);
        assert!(e < 2e-8, "correlation error {e}");
        let phi = fit.predictor(j, 6).unwrap();
        for k in 0..6 {
            assert!((phi[k] - tests[(j, k + 2)]).abs() < 2e-8);
        }
        let t = fit
            .t_contrast(j, y.slice(s![.., j..=j]), array![0., 0., 0., 1.].view())
            .unwrap();
        assert!((t.effect[0] - tests[(j, 0)]).abs() < 2e-8);
        assert!((t.standard_error[0] - tests[(j, 1)]).abs() < 2e-8);
        assert_eq!(t.df, 49);
    }
    let plan = fit.plan(8).unwrap();
    let w = plan.apply(Array2::eye(y.nrows()).view()).unwrap();
    let white = w.dot(plan.correlation()).dot(&w.t());
    assert!(white
        .indexed_iter()
        .all(|((i, j), x)| (x - f64::from(i == j)).abs() < 1e-10));
}

#[test]
fn rank_reparameterization_rescaling_and_permutation_preserve_fitted_shapes() {
    let (d, graph, y, f) = data();
    let x = matrix(&f["X"]);
    let xr = ndarray::concatenate![Axis(1), x, x.slice(s![.., 1..2])];
    let d2 = model(&xr, 1.35);
    assert_eq!(d2.design().rank(), 4);
    let mut z = y.clone();
    z.invert_axis(Axis(1));
    for (i, mut v) in z.columns_mut().into_iter().enumerate() {
        v *= if i % 2 == 0 { 1e-100 } else { -1e100 };
    }
    let a = d.estimate(y.view(), &graph, Default::default()).unwrap();
    let b = d2.estimate(z.view(), &graph, Default::default()).unwrap();
    for j in 0..y.ncols() {
        let delta = &a.autocorrelation(j).unwrap() - &b.autocorrelation(y.ncols() - 1 - j).unwrap();
        assert!(delta.iter().all(|x| x.abs() < 1e-7));
    }
    assert!(b
        .t_contrast(0, z.slice(s![.., 0..1]), array![0., 1., 0., 0., 0.].view())
        .is_err());
}

#[test]
fn unobserved_task_line_is_absent_from_projected_residuals() {
    let n = 120;
    let x = Array2::from_shape_fn((n, 3), |(i, j)| {
        let phase = std::f64::consts::TAU * i as f64 / 30.;
        [1., phase.sin(), phase.cos()][j]
    });
    let c = x.slice(s![.., 1..]);
    let covariance = c.dot(&c.t());
    let inverse = Array2::from_diag(&array![1. / n as f64, 2. / n as f64, 2. / n as f64]);
    let b = inverse.dot(&x.t());
    let m = Array2::<f64>::eye(n) - x.dot(&b);
    assert!(m.dot(&covariance).dot(&m).iter().all(|x| x.abs() < 1e-12));
    assert!((b.dot(&covariance).dot(&b.t())[(1, 1)] - 1.).abs() < 1e-12);
}

#[test]
fn no_silent_gaps_or_invalid_fits() {
    let (d, g, mut y, f) = data();
    let x = matrix(&f["X"]);
    let times = (0..54).filter(|&h| h != 10).collect();
    for sel in [
        ObservationSelection::new(vec![54], times).unwrap(),
        ObservationSelection::new(vec![26, 27], (0..53).collect()).unwrap(),
    ] {
        assert!(
            LocalSpectrum::new(TemporalDesign::new(x.view(), sel, 1e-10).unwrap(), 1.).is_err()
        );
    }
    for bad in [
        vec![],
        vec![vec![(0, 0.)]],
        vec![vec![(1, 1.)]],
        vec![vec![(0, 1.), (0, 1.)]],
        vec![vec![(1, 1.), (1, 2.)], vec![]],
    ] {
        assert!(Neighborhoods::new(bad).is_err());
    }
    let own = Neighborhoods::new(vec![vec![]]).unwrap();
    let single = d
        .estimate(y.slice(s![.., 0..1]), &own, Default::default())
        .unwrap();
    assert_eq!(single.weights()[(0, 0)], 1.);
    assert!(single.predictor(1, 1).is_err());
    assert!(single.predictor(0, 0).is_err());
    assert!(single.predictor(0, 53).is_err());
    assert!(d.estimate(y.view(), &own, Default::default()).is_err());
    assert!(d
        .estimate(
            y.view(),
            &g,
            SpectrumOptions {
                iterations: 0,
                ..Default::default()
            }
        )
        .is_err());
    y.column_mut(1).fill(1.);
    assert!(d.estimate(y.view(), &g, Default::default()).is_err());
    y[(3, 1)] = f64::NAN;
    assert!(d.estimate(y.view(), &g, Default::default()).is_err());
}
