use fmri_noise::ObservationSelection;
use fmrimod::pooling::{Pooling, PoolingPlan};
use ndarray::{array, s, Array2};

fn sample() -> (Array2<f64>, Array2<f64>, Vec<[i32; 3]>) {
    let x = Array2::from_shape_fn((100, 3), |(i, j)| {
        let t = i as f64;
        [1., (t - 50.) / 50., (0.3 * t).sin()][j]
    });
    let sites = (0..8)
        .flat_map(|i| (0..8).map(move |j| [i, j, 0]))
        .collect();
    let mut seed = 2391415u64;
    let mut y = Array2::zeros((100, 64));
    for j in 0..64 {
        let mut z = 0.;
        let a = if j < 32 { 0.8 } else { -0.3 };
        for t in 0..100 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            z = a * z + (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
            y[(t, j)] = 8. + x[(t, 2)] + z;
        }
    }
    (x, y, sites)
}

fn selection(n: usize) -> ObservationSelection {
    ObservationSelection::new(vec![n], (0..n).collect()).unwrap()
}

#[test]
fn separated_segments_then_refit_on_all_rows() {
    let (x, y, sites) = sample();
    let plan = PoolingPlan::new(x.view(), selection(100), 2., sites, [3.; 3]).unwrap();
    let ids: Vec<usize> = (0..64).step_by(2).collect();
    let fit = plan.fit(y.view(), &ids).unwrap();
    let d = fit.decision();
    let test = fit.t_contrast(3, array![0., 0., 1.].view()).unwrap();
    assert_eq!(test.df, 97);
    assert!(test.standard_error[0] > 0.);
    assert!(d.common.iter().all(|&n| n >= 31));
    let mut changed = y.clone();
    changed.slice_mut(s![48..52, 3]).fill(20.);
    let other = plan.fit(changed.view(), &ids).unwrap();
    assert_eq!(other.decision().loss, d.loss);
    let diff = other
        .t_contrast(3, array![0., 0., 1.].view())
        .unwrap()
        .effect[0]
        - test.effect[0];
    assert!(diff.abs() > 1e-6);
    let mut reordered = ids.clone();
    reordered.reverse();
    let d2 = plan.choose((&y * 9.5 + 117.).view(), &reordered).unwrap();
    assert_eq!(d.selected, d2.selected);
    for i in 0..2 {
        for j in 0..3 {
            assert!((d.loss[i][j] - d2.loss[i][j]).abs() < 1e-7);
        }
    }
    let j = Pooling::METHODS
        .iter()
        .position(|&p| p == d.selected)
        .unwrap();
    for k in 0..3 {
        assert!(d.loss[0][j] + d.loss[1][j] <= d.loss[0][k] + d.loss[1][k]);
    }
    let rho = fit.autocorrelation(14).unwrap();
    let phi = fit.predictor6(14).unwrap();
    assert_eq!(rho.len(), 100);
    for i in 0usize..6 {
        let moment: f64 = (0usize..6).map(|k| rho[i.abs_diff(k)] * phi[k]).sum();
        assert!((moment - rho[i + 1]).abs() < 1e-10);
    }
    assert!(fit.autocorrelation(64).is_err());
    assert!(fit.predictor6(64).is_err());
    assert!(fit.t_contrast(64, array![0., 0., 1.].view()).is_err());
}

#[test]
fn refuse_invalid_fields_gaps_silent_omissions_and_multiple_runs() {
    let (x, mut y, sites) = sample();
    let build = |sel| PoolingPlan::new(x.view(), sel, 2., sites.clone(), [3.; 3]);
    let gap =
        ObservationSelection::new(vec![101], (0..101).filter(|&i| i != 40).collect()).unwrap();
    assert!(build(gap).is_err());
    assert!(build(ObservationSelection::new(vec![50, 50], (0..100).collect()).unwrap()).is_err());
    assert!(PoolingPlan::new(
        x.slice(s![..67, ..]),
        selection(67),
        2.,
        sites.clone(),
        [3.; 3]
    )
    .is_err());
    let plan = build(selection(100)).unwrap();
    assert!(plan.choose(y.view(), &[]).is_err());
    assert!(plan.choose(y.view(), &[1, 1]).is_err());
    assert!(plan.choose(y.view(), &[64]).is_err());
    assert!(plan.choose(y.slice(s![.., ..63]), &[2]).is_err());
    y[(49, 12)] = f64::NAN;
    assert!(plan.choose(y.view(), &[3]).is_err());
    y.column_mut(12).fill(1.);
    assert!(plan.fit(y.view(), &[3]).is_err());
}
