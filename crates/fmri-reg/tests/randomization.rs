use fmri_reg::{output::randomization::RandomizedContrast, MatrixBackend};
use ndarray::{s, Array2};

fn signed(i: usize, j: usize) -> f64 {
    if (j >> (i / 2)) & 1 == i % 2 {
        1.
    } else {
        -1.
    }
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-9 * (1. + b.abs()), "{a} != {b}");
}

#[test]
fn enumeration_matches_direct_label_tests() {
    // Six independent order coins. Every predictor is mean-zero, each
    // absolute score has a complementary assignment with the same value.
    let n = 12;
    let intercept = Array2::ones((n, 1));
    let baseline = Array2::from_shape_fn((n, 3), |(i, j)| {
        let t = (i + 1) as f64;
        match j {
            0 => (t * 1.523).cos(),
            1 => (t * 0.27).exp(),
            _ => t.sqrt() + 0.2 * (t * 1.171).sin(),
        }
    });
    let mut covered = [0; 3];
    for actual in 0..64 {
        let cases = Array2::from_shape_fn((n, 64), |(i, j)| signed(i, (j + actual) % 64));
        let test = RandomizedContrast::new(intercept.view(), cases.view(), 1e-12).unwrap();
        assert_eq!(test.assignments(), 64);
        assert_eq!(test.certain_ties(), 1);
        let y = Array2::from_shape_fn((n, 3), |(i, j)| baseline[(i, j)] + 1.25 * cases[(i, 0)]);
        let result = test.fit_block(y.view()).unwrap();
        for (j, out) in result.into_iter().enumerate() {
            let fit = out.unwrap();
            let (lo, hi) = fit.interval_95.unwrap();
            assert!(lo <= fit.effect && hi >= fit.effect);
            close(fit.effect, y.column(j).dot(&cases.column(0)) / n as f64);
            covered[j] += usize::from(lo <= 1.25 && hi >= 1.25);
            for b in -4..=12 {
                let null = b as f64 / 4.;
                let adjusted = &y.column(j) - &(&cases.column(0) * null);
                let scores = cases.t().dot(&adjusted).mapv(f64::abs);
                let p = scores.iter().filter(|s| **s >= scores[0] - 1e-10).count() as f64 / 64.;
                assert_eq!(lo <= null && null <= hi, p > 0.05);
                if b == 0 {
                    close(fit.p_value, p);
                }
            }
        }
    }
    assert_eq!(covered, [62; 3]);
}

#[test]
fn rank_deficient_nuisance_block_shapes_and_scaling() {
    let n = 14;
    let schedules = Array2::from_shape_fn((n, 128), |(i, j)| signed(i, j));
    let x = Array2::from_shape_fn((n, 3), |(i, j)| match j {
        0 => 1.,
        1 => i as f64,
        _ => 2. * i as f64,
    });
    let y = Array2::from_shape_fn((n, 4), |(i, j)| ((i * j + i * 3) as f64).sin() + i as f64);
    let a = RandomizedContrast::new(x.slice(s![.., ..2]), schedules.view(), 1e-12)
        .unwrap()
        .with_backend(MatrixBackend::Portable)
        .fit_block(y.view())
        .unwrap();
    let b = RandomizedContrast::new(x.view(), (-2. * &schedules).view(), 1e-12).unwrap();
    for (j, column) in y.columns().into_iter().enumerate() {
        let adjusted = &column + &(&schedules.column(0) * 2.) + 1.0;
        let got = b
            .fit_block(adjusted.insert_axis(ndarray::Axis(1)).view())
            .unwrap()
            .pop()
            .unwrap()
            .unwrap();
        let expected = a[j].as_ref().unwrap();
        let (l, r) = expected.interval_95.unwrap();
        let (left, right) = got.interval_95.unwrap();
        close(got.effect, -(expected.effect + 2.) / 2.);
        close(left, -(r + 2.) / 2.);
        close(right, -(l + 2.) / 2.);
    }
}

#[test]
fn ties_unbounded_few_assignments_and_invalid_positions() {
    let n = 12;
    let empty = Array2::zeros((n, 0));
    let x = Array2::from_shape_fn((n, 64), |(i, j)| signed(i, j));
    let mut y = Array2::ones((n, 3));
    y[(1, 1)] = f64::NAN;
    let test = RandomizedContrast::new(empty.view(), x.slice(s![.., ..19]), 1e-12).unwrap();
    let fit = test.fit_block(y.view()).unwrap();
    assert!(fit[0].as_ref().unwrap().interval_95.is_none());
    assert!(fit[1].is_err());
    close(fit[2].as_ref().unwrap().p_value, 1.);
    let mut alias =
        Array2::from_shape_fn((n, 24), |(i, j)| signed(i, if j % 2 == 0 { 0 } else { 63 }));
    alias[(0, 1)] += 1e-9;
    let tied = RandomizedContrast::new(empty.view(), alias.view(), 1e-12).unwrap();
    assert_eq!(tied.certain_ties(), 23);
    let result = tied.fit_block(x.view()).unwrap().pop().unwrap().unwrap();
    assert!(result.interval_95.is_none());
    close(result.p_value, 1.);
    assert!(tied.fit_block(x.slice(s![..4, ..])).is_err());
    let intercept = Array2::ones((n, 1));
    alias.column_mut(7).fill(1.);
    assert!(RandomizedContrast::new(intercept.view(), alias.view(), 1e-12).is_err());
    alias[(3, 5)] = f64::INFINITY;
    assert!(RandomizedContrast::new(empty.view(), alias.view(), 1e-12).is_err());
    assert!(RandomizedContrast::new(empty.view(), x.slice(s![.., ..1]), 1e-12).is_err());
    assert!(RandomizedContrast::new(empty.view(), x.view(), 0.).is_err());
    // Equal scores from distinct (noncomplementary) schedules all count.
    let mut pulse = Array2::zeros((n, 1));
    pulse[(2, 0)] = 1.;
    let exact = RandomizedContrast::new(empty.view(), x.view(), 1e-12).unwrap();
    close(
        exact.fit_block(pulse.view()).unwrap()[0]
            .as_ref()
            .unwrap()
            .p_value,
        1.,
    );
}
