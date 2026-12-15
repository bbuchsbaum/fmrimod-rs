use fmri_design::{basis::PolynomialBasis, types::BasisFunction, validation::validate_contrasts};
use ndarray::{array, Array2};

#[test]
fn prediction_uses_training_polynomials_for_subsets_and_new_points() {
    let basis = PolynomialBasis::new(3);
    assert!(basis.design_matrix(&array![2.]).is_err());
    basis
        .design_matrix(&array![-1., 0., 1., 2., 4., 7.])
        .unwrap();
    // R 4.5.1 stats::predict(poly(c(-1,0,1,2,4,7),3),c(-.5,1,6)).
    let expected = array![
        [-0.4074532589586897, 0.30032369887935195, 0.0098283625042566],
        [
            -0.1782608007944267,
            -0.23890947046279229,
            0.4350007716169705
        ],
        [0.5857140597531164, 0.05098068198159988, -0.6473955145661018]
    ];
    let x = array![-0.5, 1., 6.];
    let values = basis.design_matrix(&x).unwrap();
    for (a, b) in values.iter().zip(expected.iter()) {
        assert!((a - b).abs() < 1e-12);
    }
    let coef = array![1., -2., 3.];
    let y = basis.predict(&x.view(), Some(&coef.view())).unwrap();
    for i in 0..3 {
        let one = basis
            .clone()
            .predict(&array![x[i]].view(), Some(&coef.view()))
            .unwrap();
        assert!((y[i] - one[0]).abs() < 1e-12);
    }
}

#[test]
fn shared_design_space_distinguishes_estimable_aliases_and_zero() {
    let names = ["a", "b", "c"].map(String::from);
    let x = array![[1., 1., 0.], [2., 2., 3.]];
    let w = array![[1., 1., 0., 0.], [1., -1., 0., 0.], [0., 0., 1., 0.]];
    for scale in [1e-180, 1., 1e180] {
        let checks = validate_contrasts(&(&x * scale), &w, &names, 1e-9);
        assert_eq!(
            checks.iter().map(|r| r.estimable).collect::<Vec<_>>(),
            vec![true, false, true, true]
        );
        assert!(checks.iter().all(|r| r.full_rank == Some(false)));
    }
    let empty = validate_contrasts(&Array2::zeros((2, 3)), &w, &names, 1e-9);
    assert_eq!(
        empty.iter().map(|r| r.estimable).collect::<Vec<_>>(),
        vec![false, false, false, true]
    );
    for tol in [f64::NAN, -1.] {
        assert!(validate_contrasts(&x, &w, &names, tol)
            .iter()
            .all(|r| !r.estimable));
    }
}
