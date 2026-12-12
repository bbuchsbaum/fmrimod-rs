use fmri_noise::{Arma11, ObservationSelection, StationaryArma11, WhiteningPlan};
use fmri_reg::{
    output::calibration::{matched_gls, matched_reml, BootstrapDesign, CalibratedT},
    reml::{RemlDesign, RemlSearch},
    GlsModel,
};
use ndarray::{array, s, Array2};

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-11 * b.abs().max(1.), "{a} vs {b}");
}

#[test]
fn coloring_matches_stationary_correlation_with_gaps_and_run_boundaries() {
    let rows = vec![1, 2, 5, 7, 12, 14, 15];
    let sel = ObservationSelection::new(vec![8, 3, 6], rows.clone()).unwrap();
    for (a, b) in [(0.95, 0.), (-0.8, 0.3), (0., -0.7), (0.8, 0.6), (0.3, -0.3)] {
        let model = StationaryArma11::new(&sel, Arma11::new(a, b).unwrap()).unwrap();
        let eye = Array2::eye(rows.len());
        let factor = model.color(eye.view()).unwrap();
        let corr = factor.dot(&factor.t());
        let whitened = model.apply(factor.view()).unwrap();
        let lag1 = (a + b) * (1. + a * b) / (1. + 2. * a * b + b * b);
        for (i, &left) in rows.iter().enumerate() {
            for (j, &right) in rows.iter().enumerate() {
                let lag = left.abs_diff(right);
                let expected = if lag == 0 {
                    1.
                } else if (left < 8) != (right < 8) {
                    0.
                } else {
                    lag1 * a.powi(lag as i32 - 1)
                };
                close(corr[(i, j)], expected);
                close(whitened[(i, j)], eye[(i, j)]);
            }
        }
        assert!(model.color(eye.slice(s![..6, ..])).is_err());
        assert!(model
            .color(Array2::from_elem((7, 1), f64::NAN).view())
            .is_err());
    }
}

fn fixture() -> (Array2<f64>, Array2<f64>, ObservationSelection) {
    let x = Array2::from_shape_fn((8, 2), |(i, j)| if i & j == 0 { 1. } else { -1. });
    let block = Array2::from_shape_fn((8, 40), |(i, j)| {
        let coefficient = if j == 0 { -40. } else { j as f64 };
        coefficient * x[(i, 1)] + if i & 2 == 0 { 1. } else { -1. }
    });
    (
        x,
        block,
        ObservationSelection::new(vec![8], (0..8).collect()).unwrap(),
    )
}

fn check(t: CalibratedT) {
    // Orthogonal columns and unit Walsh residual give RSS=8 and df=6.
    // 38th of 39 control slopes has magnitude 38. Target exceeds all.
    close(t.effect, -40.);
    close(t.model_se, 1. / 6_f64.sqrt());
    close(t.critical_95, 38. * 6_f64.sqrt());
    close(t.lower_95, -78.);
    close(t.upper_95, -2.);
    close(t.p_value, 1. / 40.);
    assert_eq!(t.references, 39);
}

#[test]
fn exact_rank_and_ties_for_frozen_gls_and_refitted_reml() {
    let (x, mut block, sel) = fixture();
    let c = array![[0., 1.]];
    let white = Arma11::new(0., 0.).unwrap();
    let model =
        GlsModel::new(x.view(), StationaryArma11::new(&sel, white).unwrap(), 1e-12).unwrap();
    let design = RemlDesign::new(
        x.view(),
        sel,
        &[c.view(), Array2::eye(2).view()],
        None,
        1e-12,
    )
    .unwrap();
    let search = RemlSearch::exhaustive([white]).unwrap();
    let fit = design.prepare_search(&search, 0).unwrap();
    check(matched_gls(&model, c.row(0), block.view()).unwrap());
    check(matched_reml(&fit, 0, block.view()).unwrap());
    assert!(matched_reml(&fit, 1, block.view()).is_err());
    assert!(matched_reml(&fit, 2, block.view()).is_err());
    for count in [19, 20, 21, 39] {
        let slice = block.slice(s![.., ..count]);
        let result = matched_gls(&model, c.row(0), slice);
        if count == 19 {
            assert!(result.is_err());
            continue;
        }
        close(result.unwrap().upper_95, -40. + (count - 1) as f64);
    }
    let tied = block.column(38).to_owned();
    block.column_mut(0).assign(&tied);
    close(
        matched_gls(&model, c.row(0), block.view()).unwrap().p_value,
        3. / 40.,
    );
    close(
        matched_reml(&fit, 0, block.view()).unwrap().p_value,
        3. / 40.,
    );
    block.column_mut(9).fill(0.);
    assert!(matched_gls(&model, c.row(0), block.view()).is_err());
    assert!(matched_reml(&fit, 0, block.view()).is_err());
}

#[test]
fn bootstrap_cache_is_local_and_invalid_features_are_isolated() {
    let (x, block, sel) = fixture();
    let c = array![0., 1.];
    let design = BootstrapDesign::new(x.view(), sel, c.view(), 1e-12).unwrap();
    let search = RemlSearch::exhaustive([Arma11::new(0., 0.).unwrap()]).unwrap();
    let draws = block.slice(s![.., 1..]);
    assert!(design
        .prepare(&search, 0, draws.slice(s![.., ..18]))
        .is_err());
    assert!(design
        .prepare(&search, 0, draws.slice(s![..6, ..]))
        .is_err());
    let mut bank = design.prepare(&search, 0, draws).unwrap();
    let mut targets = block.slice(s![.., ..3]).to_owned();
    targets.column_mut(1).fill(f64::NAN);
    targets.column_mut(2).fill(0.);
    for _ in 0..2 {
        let fit = bank.fit_block(targets.view()).unwrap();
        check(fit[0].as_ref().unwrap().1);
        assert!(fit[1].is_err() && fit[2].is_err());
        assert_eq!(bank.cached_pairs(), 1);
    }
    let mut bad = draws.to_owned();
    bad.column_mut(3).fill(0.);
    let mut fresh = design.prepare(&search, 0, bad.view()).unwrap();
    assert!(fresh.fit_block(targets.view()).unwrap()[0].is_err());
    assert_eq!(fresh.cached_pairs(), 0);
}

#[test]
fn bootstrap_reselects_noise_like_dense_cholesky_qr() {
    // evidence/afni-reml/calibrated/check.py::regression. 67 of 79
    // synthetic reference columns select a different covariance.
    use fmri_reg::output::calibration::persistent_search;
    let rows: Vec<_> = (0..40)
        .filter(|i| ![2, 10, 21, 25, 26].contains(i))
        .collect();
    let x = Array2::from_shape_fn((rows.len(), 3), |(i, j)| match j {
        0 => f64::from(rows[i] < 20),
        1 => f64::from(rows[i] >= 20),
        _ => (rows[i] as f64 * 0.31).sin(),
    });
    let y = Array2::from_shape_fn((rows.len(), 1), |(i, _)| {
        let t = rows[i] as f64;
        (t * 0.83).sin() + (t * 0.41).cos() + 0.3 * x[(i, 2)]
    });
    let draws = Array2::from_shape_fn((rows.len(), 79), |(i, j)| {
        let (a, b) = ((i + 1) as f64, (j + 1) as f64);
        (0.233 * a * b).sin() + (0.717 * a + 0.113 * b * b).cos()
    });
    let selection = ObservationSelection::new(vec![20, 20], rows).unwrap();
    let model =
        BootstrapDesign::new(x.view(), selection, array![0., 0., 1.].view(), 1e-12).unwrap();
    let search = persistent_search().unwrap();
    let mut bank = model.prepare(&search, 1 << 20, draws.view()).unwrap();
    let (pair, t) = bank.fit_block(y.view()).unwrap().pop().unwrap().unwrap();
    close(pair.ar(), 0.8);
    close(pair.ma(), 0.8);
    close(t.effect, -0.03955611057034581);
    close(t.model_se, 0.4791265324361937);
    close(t.critical_95, 1.2994402616108105);
    close(t.p_value, 0.9375);
}
