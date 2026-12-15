use fmri_design::{
    core::EventModel,
    crossval::*,
    events::{EventFactor, EventMatrix, EventVariable},
    sampling::uniform_sampling_frame,
    types::EventSpec,
};
use ndarray::array;
fn event(n: usize) -> Box<dyn EventSpec> {
    Box::new(
        EventVariable::new(
            "a",
            (0..n).map(|i| i as f64).collect(),
            vec![1.; n],
            vec![0.; n],
        )
        .unwrap(),
    )
}
#[test]
fn explicit_folds_are_checked_at_both_boundaries() {
    for (train, test) in [
        (vec![0, 1], vec![1, 2]),
        (vec![0], vec![3]),
        (vec![0, 0], vec![1]),
        (vec![0], vec![1, 1]),
        (vec![], vec![1]),
        (vec![2], vec![]),
    ] {
        let split = CVSplitter::new(CVStrategy::Custom {
            train_indices: vec![train.clone()],
            test_indices: vec![test.clone()],
        });
        assert!(split.split(3).is_err());
        assert!(split_events(
            &[event(3)],
            &CVFold {
                fold: 0,
                train_indices: train,
                test_indices: test
            }
        )
        .is_err());
    }
    let model = EventModel::new(
        vec![event(2), event(4)],
        uniform_sampling_frame(12, 1., Some(0.)).unwrap(),
    )
    .unwrap();
    assert!(split_events(&model.events, &CVSplitter::kfold(2).split(2).unwrap()[0]).is_err());
    assert!(CVIterator::new(model, CVSplitter::kfold(2)).is_err());
}
#[test]
fn fold_remainders_retain_all_trials() {
    let g = ["A", "A", "B", "B"].map(String::from);
    let split = |n_folds| {
        CVSplitter::new(CVStrategy::StratifiedKFold {
            n_folds,
            shuffle: false,
            random_state: None,
        })
        .split_stratified(g.len(), &g)
    };
    for k in [0, 1, 5] {
        assert!(split(k).is_err());
    }
    let folds = split(3).unwrap();
    let mut ids = Vec::new();
    for fold in folds {
        assert!(!fold.test_indices.is_empty());
        assert!(fold
            .train_indices
            .iter()
            .all(|i| !fold.test_indices.contains(i)));
        ids.extend(fold.test_indices);
    }
    ids.sort();
    assert_eq!(ids, vec![0, 1, 2, 3]);
    let temporal = CVSplitter::time_series(2).split(11).unwrap();
    assert_eq!(temporal[1].test_indices, vec![8, 9, 10]);
    assert!(CVSplitter::leave_one_out().split(1).is_err());
    assert!(CVSplitter::new(CVStrategy::LeavePOut { p: 0 })
        .split(3)
        .is_err());
}
#[test]
fn overlapping_amplitudes_add_in_each_column() {
    let grid = array![0., 1., 2.];
    for duration in [0., 0.25] {
        for weights in [vec![1., 3.], vec![3., 1.]] {
            let x = EventVariable::new("v", vec![1., 1.], weights, vec![duration; 2]).unwrap();
            assert_eq!(x.design_matrix(&grid).unwrap(), array![[0.], [4.], [0.]]);
        }
        let x = EventMatrix::new(
            "m",
            vec![1., 1.],
            array![[1., 2.], [3., -2.]],
            vec![duration; 2],
        )
        .unwrap();
        assert_eq!(
            x.design_matrix(&grid).unwrap(),
            array![[0., 0.], [4., 0.], [0., 0.]]
        );
        let x = EventFactor::new("f", vec![1., 1.], vec!["a", "a"], vec![duration; 2]).unwrap();
        assert_eq!(x.design_matrix(&grid).unwrap(), array![[0.], [2.], [0.]]);
    }
}

#[test]
fn adjacent_and_overlapping_blocks_have_distinct_semantics() {
    let grid = array![0., 1., 2.];
    for (starts, amps) in [(vec![0., 1.], vec![2., 3.]), (vec![1., 0.], vec![3., 2.])] {
        let adjacent = EventVariable::new("v", starts, amps, vec![1., 1.]).unwrap();
        assert_eq!(
            adjacent.design_matrix(&grid).unwrap(),
            array![[2.], [3.], [3.]]
        );
    }
    let overlap = EventVariable::new("v", vec![0., 1.], vec![2., 3.], vec![2., 1.]).unwrap();
    assert_eq!(overlap.design_matrix(&grid).unwrap()[[1, 0]], 5.);
    let factor = EventFactor::new("v", vec![0., 1.], vec!["a", "b"], vec![1., 1.]).unwrap();
    assert_eq!(
        factor.design_matrix(&grid).unwrap(),
        array![[1., 0.], [0., 1.], [0., 1.]]
    );
    let basis = fmri_design::events::EventBasis::new(
        "v",
        vec![1., 1.],
        vec![1., 3.],
        Box::new(fmri_design::basis::PolynomialBasis::new(1).with_raw(true)),
        vec![0., 0.],
    )
    .unwrap();
    assert_eq!(basis.design_matrix(&grid).unwrap()[[1, 0]], 4.);
}
