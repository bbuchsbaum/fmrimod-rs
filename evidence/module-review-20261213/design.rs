use fmri_design::{
    core::EventModel, crossval::*, events::EventVariable, sampling::uniform_sampling_frame,
    types::EventSpec,
};
use ndarray::array;
fn ev(name: &str, t: Vec<f64>) -> Box<dyn EventSpec> {
    let n = t.len();
    Box::new(EventVariable::new(name, t, vec![1.; n], vec![0.; n]).unwrap())
}
#[test]
fn design() {
    let custom = CVSplitter::new(CVStrategy::Custom {
        train_indices: vec![vec![0, 1]],
        test_indices: vec![vec![1, 2, 99]],
    });
    println!("custom split {:?}", custom.split(3));
    let model = EventModel::new(
        vec![ev("A", vec![1., 3.]), ev("B", vec![2., 4., 6., 8.])],
        uniform_sampling_frame(12, 1., Some(0.)).unwrap(),
    )
    .unwrap();
    let mut folds = CVIterator::new(model, CVSplitter::kfold(2)).unwrap();
    while let Some(Ok((a, b))) = folds.next_fold() {
        println!(
            "B train={:?} test={:?}",
            a.events[1].onsets().to_vec(),
            b.events[1].onsets().to_vec()
        );
    }
    let g = vec![
        "A".to_string(),
        "A".to_string(),
        "B".to_string(),
        "B".to_string(),
    ];
    let s = CVSplitter::new(CVStrategy::StratifiedKFold {
        n_folds: 3,
        shuffle: false,
        random_state: None,
    });
    println!("stratified {:?}", s.split_stratified(g.len(), &g));
    for values in [vec![1., 3.], vec![3., 1.]] {
        let v = EventVariable::new("trial", vec![1., 1.], values.clone(), vec![0., 0.]).unwrap();
        println!(
            "simultaneous {values:?} output={:?}",
            v.design_matrix(&array![0., 1., 2.])
                .unwrap()
                .column(0)
                .to_vec()
        );
    }
}
#[test]
fn polynomial() {
    use fmri_design::{basis::PolynomialBasis, types::BasisFunction};
    let b = PolynomialBasis::new(1);
    let coef = array![1.];
    for rows in [
        array![0., 1., 2., 3., 4.],
        array![1., 2., 3., 4.],
        array![2.],
    ] {
        println!(
            "x=2, rows={rows:?}, result={:?}",
            b.predict(&rows.view(), Some(&coef.view()))
                .map(|y| y[rows.iter().position(|&a| a == 2.).unwrap()])
        );
    }
}
