use fmri_noise::{GapPolicy, ObservationSelection, WhiteningPlan};
use fmri_reg::{
    spatial::{SpatialAr, VoxelGrid},
    temporal::TemporalDesign,
    FitError,
};
use ndarray::{array, Array2, Axis};
use serde_json::Value;

fn matrix(v: &Value) -> Array2<f64> {
    Array2::from_shape_fn(
        (v.as_array().unwrap().len(), v[0].as_array().unwrap().len()),
        |(i, j)| v[i][j].as_f64().unwrap(),
    )
}

fn reference(a: &[f64], expected: &Value) {
    let v: Vec<f64> = if let Some(values) = expected.as_array() {
        values.iter().map(|v| v.as_f64().unwrap()).collect()
    } else {
        vec![expected.as_f64().unwrap()]
    };
    assert_eq!(a.len(), v.len());
    for (&x, y) in a.iter().zip(v) {
        // Accumulation and different QR, SVD and inverse implementations.
        assert!((x - y).abs() < 2e-10 * (1. + y.abs()), "{x} vs {y}");
    }
}

#[test]
fn preserved_and_restarted_ar_match_independent_dense_r_projection_and_gls() {
    let f: Value = serde_json::from_str(include_str!("fixtures/spatial.json")).unwrap();
    let x = matrix(&f["X"]);
    let y = matrix(&f["Y"]);
    let sel = ObservationSelection::new(
        vec![62, 70],
        f["kept"]
            .as_array()
            .unwrap()
            .iter()
            .map(|i| i.as_u64().unwrap() as usize)
            .collect(),
    )
    .unwrap();
    let d = TemporalDesign::new(x.view(), sel, 1e-12).unwrap();
    let w: Vec<_> = f["weights"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(j, v)| (j, v.as_f64().unwrap()))
        .collect();
    for row in f["cases"].as_array().unwrap() {
        let gaps = if row["restart"] == true {
            GapPolicy::Restart
        } else {
            GapPolicy::Preserve
        };
        let ar =
            SpatialAr::new(d.clone(), gaps, row["order"].as_u64().unwrap() as usize, 16).unwrap();
        let field = ar.prepare(y.view()).unwrap();
        let local = field.estimate(&w).unwrap();
        assert_eq!(local.retained_fraction(), 1.);
        // Adding signal from the retained space must not change the noise fit.
        let shifted = &y + &x.dot(&Array2::from_elem((4, y.ncols()), 3.));
        let repeated = ar.prepare(shifted.view()).unwrap().estimate(&w).unwrap();
        reference(repeated.coefficients(), &row["phi"]);
        reference(local.coefficients(), &row["phi"]);
        reference(&local.autocorrelation(131), &row["rho"]);
        let t = local
            .t_contrast(y.view(), array![0., 0., 0., 1.].view())
            .unwrap();
        reference(t.effect.as_slice().unwrap(), &row["beta"]);
        reference(t.standard_error.as_slice().unwrap(), &row["se"]);
        assert_eq!(t.df, x.nrows() - 4);
    }
}

fn simple(n: usize) -> (TemporalDesign, Array2<f64>) {
    let x = Array2::from_shape_fn((n, 3), |(i, j)| match j {
        0 => 1.,
        1 => i as f64,
        _ => 1. + 1e-10 * (0.1 * i as f64).sin(),
    });
    let sel = ObservationSelection::new(vec![n], (0..n).collect()).unwrap();
    let y = Array2::from_shape_fn((n, 4), |(i, j)| {
        ((i * i + 7 * i * j + 2 * j) as f64 * 0.627).cos()
    });
    (TemporalDesign::new(x.view(), sel, 1e-6).unwrap(), y)
}

#[test]
fn sharing_respects_column_identity_scale_and_retained_space() {
    let (d, y) = simple(120);
    assert_eq!(d.rank(), 2);
    let ar = SpatialAr::new(d, GapPolicy::Preserve, 6, 14).unwrap();
    let local = ar
        .prepare(y.view())
        .unwrap()
        .estimate(&[(2, 2.), (0, 1.)])
        .unwrap();
    let mut z = y.select(Axis(1), &[2, 0, 3]);
    z.column_mut(0).mapv_inplace(|x| -1e150 * x);
    z.column_mut(1).mapv_inplace(|x| 0.01 * x);
    z.column_mut(2).mapv_inplace(|x| x.sin());
    let permuted = ar
        .prepare(z.view())
        .unwrap()
        .estimate(&[(1, 5.), (0, 10.)])
        .unwrap();
    for (&x, &z) in local.coefficients().iter().zip(permuted.coefficients()) {
        assert!((x - z).abs() < 1e-10);
    }
    assert!((local.weight_count() - 1.8).abs() < 1e-12);
    assert!(matches!(
        local.t_contrast(y.view(), array![1., 0., 0.].view()),
        Err(FitError::NotEstimable)
    ));
    let c = array![0., 1., 0.];
    let direct = local.t_contrast(y.view(), c.view()).unwrap();
    let plan = local.plan().unwrap();
    let selected = ar.design().t_contrast(&plan, y.view(), c.view()).unwrap();
    assert_eq!(selected.df, 118);
    for (x, z) in direct.statistic.iter().zip(selected.statistic) {
        assert!((x - z).abs() < 1e-10);
    }
}

#[test]
fn grid_checks_mask_physical_spacing_and_duplicate_sites() {
    let sites = vec![[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]];
    let grid = VoxelGrid::new(sites, [2., 2., 3.]).unwrap();
    let w = grid.gaussian(0, 4., 2.5).unwrap();
    assert_eq!(w, vec![(0, 1.), (1, 0.5), (2, 0.5)]);
    assert_eq!(grid.gaussian(3, 3., 0.).unwrap(), vec![(3, 1.)]);
    assert!(grid.gaussian(5, 2., 3.).is_err());
    assert!(grid.gaussian(1, 0., 3.).is_err());
    assert!(VoxelGrid::new(vec![[1, 1, 1]; 2], [1.; 3]).is_err());
    assert!(VoxelGrid::new(vec![[1, 1, 1]], [f64::NAN; 3]).is_err());
}

#[test]
fn invalid_support_and_invalid_series_are_explicit_failures() {
    let (d, mut y) = simple(80);
    assert!(SpatialAr::new(d.clone(), GapPolicy::Preserve, 6, 5).is_err());
    let ar = SpatialAr::new(d, GapPolicy::Preserve, 6, 8).unwrap();
    let field = ar.prepare(y.view()).unwrap();
    for bad in [
        vec![],
        vec![(4, 1.)],
        vec![(0, 0.)],
        vec![(0, -1.)],
        vec![(1, f64::NAN)],
        vec![(1, 2.), (1, 1.)],
    ] {
        assert!(field.estimate(&bad).is_err());
    }
    y.column_mut(2).fill(0.);
    assert!(ar.prepare(y.view()).is_err());
    y[(2, 2)] = f64::NAN;
    assert!(ar.prepare(y.view()).is_err());
}

#[test]
fn variance_is_checked_at_the_scope_of_each_fit() {
    use fmri_noise::{
        selected_estimation::{SelectedAr1Estimator, SelectedArEstimator},
        Pooling,
    };
    let n = 72;
    let cosine =
        |i: usize, j: usize| ((i as f64 + 0.5) * std::f64::consts::PI * j as f64 / n as f64).cos();
    let x = Array2::from_shape_fn((n, 4), |(i, j)| cosine(i, j));
    let y = Array2::from_shape_fn((n, 2), |(i, j)| cosine(i, [7, 4][j]));
    let sel = ObservationSelection::new(vec![n], (0..n).collect()).unwrap();
    let strict = SelectedAr1Estimator::new(
        x.view(),
        sel.clone(),
        GapPolicy::Preserve,
        Pooling::Global,
        15,
        1e-12,
    )
    .unwrap();
    let odd = y.slice(ndarray::s![.., 0..1]);
    let m = strict.moments(odd).unwrap();
    // Direct QR projection of the lag indicators gives -0.4891889268.
    assert!((m.corrected_acvf[0][0] * m.residual_scale.powi(2) + 0.489188926787467).abs() < 1e-10);
    assert!(strict.fit(odd).is_err());
    assert!(SelectedArEstimator::new(strict, 6)
        .unwrap()
        .fit(odd)
        .is_err());
    let d = TemporalDesign::new(x.view(), sel, 1e-12).unwrap();
    let ar = SpatialAr::new(d, GapPolicy::Preserve, 6, 15).unwrap();
    let field = ar.prepare(y.view()).unwrap();
    assert!(field.estimate(&[(0, 1.)]).is_err());
    assert!(field.estimate(&[(1, 1.)]).is_ok());
    assert!(field.estimate(&[(0, 0.05), (1, 1.)]).is_ok());
}

#[test]
fn pure_sine_exposes_regularization_instead_of_silent_order_reduction() {
    let n = 128;
    let (d, _) = simple(n);
    let ar = SpatialAr::new(d, GapPolicy::Preserve, 6, 12).unwrap();
    let y = Array2::from_shape_fn((n, 1), |(i, _)| (0.55 * i as f64).sin());
    let local = ar.prepare(y.view()).unwrap().estimate(&[(0, 1.)]).unwrap();
    assert!(local.retained_fraction() > 0. && local.retained_fraction() < 1.);
    assert_eq!(local.coefficients().len(), 6);
    assert!(local
        .plan()
        .unwrap()
        .apply(y.view())
        .unwrap()
        .iter()
        .all(|x| x.is_finite()));
}
