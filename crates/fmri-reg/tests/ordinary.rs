use fmri_noise::{Arma11, ObservationSelection};
use fmri_reg::{
    output::ordinary::{arma_grid, DirectionalDesign, DirectionalT},
    FitError, MatrixBackend,
};
use ndarray::{array, s, Array2, Axis};

fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-8 * (1. + b.abs()), "{a} vs {b}");
}
fn fixture() -> (Array2<f64>, ObservationSelection, Array2<f64>, Array2<f64>) {
    let rows: Vec<_> = (0..42)
        .filter(|&i| ![0, 7, 8, 13, 20, 21, 22, 31, 39].contains(&i))
        .collect();
    let n = rows.len();
    let x = Array2::from_shape_fn((n, 3), |(i, j)| match j {
        0 => f64::from(rows[i] < 20),
        1 => f64::from(rows[i] >= 20),
        _ => (rows[i] as f64 * 0.35).sin(),
    });
    let sel = ObservationSelection::new(vec![20, 2, 20], rows).unwrap();
    let mut state = 0x86ef76f802978123u64;
    let mut unit = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let mut normal = || (-2. * unit().ln()).sqrt() * (std::f64::consts::TAU * unit()).cos();
    let y = Array2::from_shape_fn((n, 7), |_| normal());
    let z = Array2::from_shape_fn((n, 275), |_| normal());
    (x, sel, y, z)
}

fn grid() -> Vec<Arma11> {
    [(0., 0.), (0.5, -0.2), (0.75, 0.2), (0.95, 0.), (0.99, -0.6)]
        .map(|(a, b)| Arma11::new(a, b).unwrap())
        .to_vec()
}

fn base(x: &Array2<f64>, sel: ObservationSelection) -> DirectionalDesign {
    DirectionalDesign::new(x.view(), sel, array![0., 0., 1.].view(), 1e-12, grid()).unwrap()
}

fn compare(x: &DirectionalT, y: &DirectionalT, scale: f64, shift: f64) {
    assert_eq!(x.noise, y.noise);
    close(scale * x.effect + shift, y.effect);
    close(scale.abs() * x.model_se, y.model_se);
    close(scale.abs() * x.adjusted_se, y.adjusted_se);
    for j in 0..3 {
        close(scale.abs() * x.half_widths[j], y.half_widths[j]);
    }
}

#[test]
fn analytic_white_fit_and_known_shape_limit() {
    // Eight observations. Pairwise orthogonal intercept, predictor and
    // omitted error at amplitude 0.25. Two-sided t quantiles from R qt.
    let x = Array2::from_shape_fn((8, 2), |(i, j)| if i & j == 0 { 1. } else { -1. });
    let y = Array2::from_shape_fn((8, 1), |(i, _)| {
        0.5 + 2. * x[(i, 1)] + if i & 2 == 0 { 0.25 } else { -0.25 }
    });
    let sel = ObservationSelection::new(vec![8], (0..8).collect()).unwrap();
    let z = fixture().3;
    let white = Arma11::new(0., 0.).unwrap();
    let design = DirectionalDesign::new(
        x.view(),
        sel,
        array![0., 1.].view(),
        1e-12,
        [white, Arma11::new(0.3, -0.3).unwrap()],
    )
    .unwrap();
    let prepared = design.prepare(z.slice(s![..8, ..]), 0, 2).unwrap();
    let out = prepared
        .fit_block(y.view())
        .unwrap()
        .pop()
        .unwrap()
        .unwrap();
    assert_eq!(prepared.calibrations().len(), 1);
    assert_eq!(design.residual_df(), 6);
    close(out.effect, 2.);
    close(out.model_se, 0.25 / 6f64.sqrt());
    close(out.adjusted_se, out.model_se);
    for (i, q) in [2.44691185114497, 3.70742802132478, 5.958816178818885]
        .iter()
        .enumerate()
    {
        close(out.half_widths[i], q * out.model_se);
    }
    close(out.interval_95().0, 2. - out.half_widths[0]);
    close(out.interval_95().1, 2. + out.half_widths[0]);
    for (p, level) in prepared.calibrations()[0]
        .simulated_rejection
        .iter()
        .zip([0.05, 0.01, 0.001])
    {
        close(*p, level);
    }
}

#[test]
fn scales_shifts_blocks_workers_banks_and_backends() {
    let (x, sel, y, z) = fixture();
    let original = base(&x, sel.clone()).with_backend(MatrixBackend::Portable);
    let reference = original.prepare(z.view(), 0, 1).unwrap();
    assert_eq!(reference.cached_numeric_bytes(), 0);
    let first = reference.fit_block(y.view()).unwrap();
    // Equivalent rank-deficient design with a negative contrast rescaling.
    let mut copy = Array2::zeros((x.nrows(), 4));
    copy.slice_mut(s![.., ..3]).assign(&x);
    copy.column_mut(3).assign(&(&x.column(2) * 3.));
    let other = DirectionalDesign::new(
        copy.view(),
        sel,
        array![0., 0., -2., -6.].view(),
        1e-12,
        grid(),
    )
    .unwrap();
    assert_eq!(original.residual_df(), other.residual_df());
    let flipped = z.slice(s![..,..;-1]).mapv(|v| -0.01 * v);
    let prepared = other.prepare(flipped.view(), 1 << 20, 3).unwrap();
    assert!(prepared.cached_numeric_bytes() > 0);
    assert_eq!(prepared.diagnostics().draws_per_shape, z.ncols());
    for v in prepared.calibrations() {
        assert!(v.se_factor >= 0.5 && v.se_factor <= 2.);
        assert!(v.simulated_rejection.iter().all(|p| (0. ..=1.).contains(p)));
        assert!(
            v.critical[0] > 0. && v.critical[0] <= v.critical[1] && v.critical[1] <= v.critical[2]
        );
    }
    let mut shifted = &y * (-3.);
    for mut col in shifted.columns_mut() {
        col += &x.dot(&array![1., 2., -4.]);
    }
    for (offset, block) in shifted.axis_chunks_iter(Axis(1), 2).enumerate() {
        for (j, v) in prepared.fit_block(block).unwrap().into_iter().enumerate() {
            compare(first[offset * 2 + j].as_ref().unwrap(), &v.unwrap(), 6., 8.);
        }
    }
}

#[test]
fn reject_unusable_data_and_require_estimability() {
    let (x, sel, mut y, z) = fixture();
    let c = array![0., 0., 1.];
    assert!(DirectionalDesign::new(x.view(), sel.clone(), c.view(), 1e-12, []).is_err());
    let mut alias = x.clone();
    alias.column_mut(2).assign(&x.column(1));
    assert!(matches!(
        DirectionalDesign::new(alias.view(), sel.clone(), c.view(), 1e-12, grid()),
        Err(FitError::NotEstimable)
    ));
    let design = base(&x, sel);
    assert!(design.prepare(z.view(), 0, 0).is_err());
    assert!(design.prepare(z.slice(s![1.., ..]), 0, 1).is_err());
    assert!(design.prepare(z.slice(s![.., ..0]), 0, 1).is_err());
    assert!(design
        .prepare(Array2::zeros((x.nrows(), 10)).view(), 0, 2)
        .is_err());
    assert!(design.prepare(z.mapv(|_| f64::NAN).view(), 0, 1).is_err());
    let fit = design.prepare(z.view(), 0, 2).unwrap();
    assert!(fit.fit_block(y.slice(s![1.., ..])).is_err());
    let before = fit.fit_block(y.view()).unwrap();
    y.column_mut(0).fill(0.);
    y[(3, 1)] = f64::NAN;
    y.column_mut(2).assign(&x.column(2));
    let out = fit.fit_block(y.view()).unwrap();
    assert_eq!(out.len(), 7);
    assert!(out[..3].iter().all(Result::is_err));
    for j in 3..7 {
        compare(
            before[j].as_ref().unwrap(),
            out[j].as_ref().unwrap(),
            1.,
            0.,
        );
    }
}

#[test]
fn frozen_study_grid_unique_and_invertible() {
    let g = arma_grid().unwrap();
    assert_eq!(g.len(), 106);
    for (i, &p) in g.iter().enumerate() {
        assert!(!g[..i].contains(&p));
        assert!(p.ar().abs() < 1. && p.ma().abs() < 1.);
    }
}
