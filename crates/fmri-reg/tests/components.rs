use fmri_noise::{ObservationSelection, WhiteningPlan};
use fmri_reg::{
    components::{FastDesign, FastOptions},
    temporal::TemporalDesign,
};
use ndarray::{array, Array2, Axis};
use serde_json::Value;

fn matrix(a: &Value) -> Array2<f64> {
    Array2::from_shape_fn(
        (a.as_array().unwrap().len(), a[0].as_array().unwrap().len()),
        |(i, j)| a[i][j].as_f64().unwrap(),
    )
}

fn sample() -> (FastDesign, Array2<f64>, Value) {
    let f: Value = serde_json::from_str(include_str!("fixtures/components.json")).unwrap();
    let x = matrix(&f["X"]);
    let y = matrix(&f["Y"]);
    let rows = f["kept"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let d = TemporalDesign::new(
        x.view(),
        ObservationSelection::new(vec![36, 40], rows).unwrap(),
        1e-12,
    )
    .unwrap();
    (FastDesign::new(d, 1.2).unwrap(), y, f)
}

#[test]
fn fast_matches_dense_r_qr_residual_likelihood_and_gls() {
    let (design, y, f) = sample();
    assert_eq!(design.timescales_seconds(), &[0.25, 0.5, 1., 2., 4., 8.]);
    assert_eq!(design.rank(), f["rank"].as_u64().unwrap() as usize);
    let fit = design
        .estimate(
            y.view(),
            FastOptions {
                tolerance: 1e-14,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(fit.objective.windows(2).all(|w| w[1] <= w[0]));
    assert!((fit.objective.last().unwrap() - f["objective"].as_f64().unwrap()).abs() < 1e-9);
    assert!((fit.scale - f["scale"].as_f64().unwrap()).abs() < 1e-6);
    // BFGS and Fisher scoring have different stopping rules. The R solution
    // has a maximum absolute gradient < 4e-7. Compare fitted matrices and GLS.
    let expected = matrix(&f["correlation"]);
    let c = fit.plan().correlation();
    let diff = (c - &expected).iter().map(|v| v.abs()).fold(0., f64::max);
    assert!(diff < 2e-6, "{diff}");
    assert_eq!(c[(31, 32)], 0.);
    let t = design
        .design()
        .t_contrast(fit.plan(), y.view(), array![0., 0., 0., 1.].view())
        .unwrap();
    for (i, (&b, &s)) in t.effect.iter().zip(&t.standard_error).enumerate() {
        assert!((b - f["beta"][i].as_f64().unwrap()).abs() < 3e-6);
        assert!((s - f["se"][i].as_f64().unwrap()).abs() < 2e-6);
    }
    let w = fit.plan().apply(Array2::eye(y.nrows()).view()).unwrap();
    let white = w.dot(c).dot(&w.t());
    assert!(white
        .indexed_iter()
        .all(|((i, j), &x)| (x - f64::from(i == j)).abs() < 2e-11));
}

#[test]
fn isotropic_residual_ensemble_is_exact_white_fixed_point() {
    let n = 58;
    let d = TemporalDesign::new(
        Array2::ones((n, 1)).view(),
        ObservationSelection::new(vec![n], (0..n).collect()).unwrap(),
        1e-10,
    )
    .unwrap();
    let f = FastDesign::new(d, 0.8).unwrap();
    let fit = f
        .estimate(Array2::eye(n).view(), FastOptions::default())
        .unwrap();
    assert_eq!(fit.objective.len(), 1);
    assert!(fit.decrement < 1e-20);
    assert_eq!(fit.plan().correlation(), &Array2::<f64>::eye(n));
}

#[test]
fn pooled_fit_is_scale_and_order_invariant_and_fails_closed() {
    let (f, y, _) = sample();
    let mut z = y.clone();
    z.invert_axis(Axis(1));
    for (i, mut col) in z.columns_mut().into_iter().enumerate() {
        col *= if i % 2 == 0 { -1e-100 } else { 1e120 };
    }
    let a = f.estimate(y.view(), FastOptions::default()).unwrap();
    let b = f.estimate(z.view(), FastOptions::default()).unwrap();
    assert!((a.plan().correlation() - b.plan().correlation())
        .iter()
        .all(|x| x.abs() < 1e-10));
    assert!(f
        .estimate(
            y.view(),
            FastOptions {
                max_iterations: 1,
                ..Default::default()
            }
        )
        .is_err());
    assert!(f
        .estimate(
            y.view(),
            FastOptions {
                ridge: 0.,
                ..Default::default()
            }
        )
        .is_err());
    assert!(FastDesign::new(f.design().clone(), f64::NAN).is_err());
    z.column_mut(1).fill(0.);
    assert!(f.estimate(z.view(), FastOptions::default()).is_err());
    z[(5, 1)] = f64::INFINITY;
    assert!(a.plan().apply(z.view()).is_err());
}
