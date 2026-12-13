use fmri_hrf::{
    hrf::{empirical_hrf_with_method, InterpolationMethod},
    regressor::neural_input_core,
};
use ndarray::array;

#[test]
fn bins_keep_the_requested_step_and_exclude_outside_impulses() {
    let (t, y) =
        neural_input_core(&[-0.1, 0.9, 1.01], &[0.; 3], &[2., 1., 3.], 0., 1., 0.3).unwrap();
    assert_eq!(t.len(), 4);
    for (a, b) in t.iter().zip([0., 0.3, 0.6, 0.9]) {
        assert!((a - b).abs() < 1e-15);
    }
    assert_eq!(y, array![0., 0., 0., 1.]);
    let (_, z) = neural_input_core(&[0.3], &[0.], &[1.], 0., 0.3, 0.1).unwrap();
    assert_eq!(z, array![0., 0., 0., 1.]);
    let (_, z) = neural_input_core(
        &[-2., -1., -1., 2.5],
        &[0., 0.5, 2., 0.],
        &[3., 4., 1., 5.],
        0.,
        2.,
        1.,
    )
    .unwrap();
    assert_eq!(z, array![1., 1., 0.]);
}
#[test]
fn invalid_inputs_are_rejected() {
    for (o, d, a, start, end, dt) in [
        (0., -1., 1., 0., 3., 1.),
        (f64::NAN, 0., 1., 0., 3., 1.),
        (0., 0., f64::INFINITY, 0., 3., 1.),
        (0., 0., 1., 3., 0., 1.),
        (0., 0., 1., 0., 3., f64::NAN),
        (0., 0., 1., 0., 3., 1e-300),
    ] {
        assert!(neural_input_core(&[o], &[d], &[a], start, end, dt).is_err());
    }
    assert!(neural_input_core(&[1., 2.], &[0.], &[1., 1.], 0., 3., 1.).is_err());
    assert!(neural_input_core(&[1.], &[0.], &[], 0., 3., 1.).is_err());
}
#[test]
fn cubic_and_linear_hrfs_reproduce_an_affine_signal() {
    let t = array![0., 1., 2., 3., 4., 5.];
    let x = array![0., 0.5, 1.5, 2.5, 3.5, 4.5, 4.999999, 5.];
    for mode in [InterpolationMethod::Cubic, InterpolationMethod::Linear] {
        let h = empirical_hrf_with_method(&t, &t, None, None, mode).unwrap();
        let mixed = h.evaluate(&array![6., 5., -1., 2.5, 5.]).unwrap();
        for (a, b) in mixed.column(0).iter().zip([0., 5., 0., 2.5, 5.]) {
            assert!((a - b).abs() < 1e-12);
        }
        assert!(h
            .evaluate(&array![-1., 6.])
            .unwrap()
            .iter()
            .all(|v| *v == 0.));
        for (a, b) in h.evaluate(&x).unwrap().column(0).iter().zip(&x) {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }
    }
}
