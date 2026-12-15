mod common;
use fmri_group::*;
use ndarray::Array2;

// With an intercept as the entire null model and x = 0..5, |t| increases
// with |sum (2*x - 5)*y|. Permutations preserve centered sums of squares.
fn score(y: &[i64; 6]) -> i64 {
    y.iter()
        .enumerate()
        .map(|(i, v)| (2 * i as i64 - 5) * v)
        .sum::<i64>()
        .abs()
}

fn count(y: &mut [i64; 6], k: usize, obs: i64) -> (usize, usize) {
    if k == 6 {
        return (usize::from(score(y) > obs), usize::from(score(y) == obs));
    }
    let mut totals = (0, 0);
    for i in k..6 {
        y.swap(k, i);
        let (gt, eq) = count(y, k + 1, obs);
        y.swap(k, i);
        totals.0 += gt;
        totals.1 += eq;
    }
    totals
}

fn evaluate(y: [i64; 6]) -> (f64, usize) {
    let c = common::cohort(Array2::from_shape_fn((6, 1), |(i, _)| y[i] as f64), None);
    let d = GroupDesign::new(
        c.frame().observations().ids().to_vec(),
        vec!["intercept".into(), "slope".into()],
        Array2::from_shape_fn((6, 2), |(i, j)| if j == 0 { 1. } else { i as f64 }),
    )
    .unwrap();
    let contrast = GroupContrast::named("test", &d, &[("slope", 1.)]).unwrap();
    let options = PermutationOptions {
        method: PermutationMethod::FreedmanLane {
            blocks: vec!["one".to_string(); 6],
        },
        schedule: PermutationSchedule::Exhaustive {
            max_transformations: 720,
        },
        justification: "synthetic exchangeable rows".into(),
        block_features: 1,
        max_working_bytes: 1 << 20,
        rank_tolerance: 1e-12,
    };
    let r = permutation_max_t(&c, &d, &contrast, options).unwrap();
    let f = &r.features[0];
    assert_eq!(f.p_uncorrected, f.p_max_t);
    assert_eq!(r.transformations, 720);
    (f.statistic, (f.p_uncorrected * 720.).round() as usize)
}

#[test]
fn exhaustive_slope_counts_ties_under_nuisance_offsets() {
    for y in [
        [1, 2, 4, 8, 7, 6],
        [0, 1, 2, 4, 5, 3],
        [1, 2, 4, 6, 3, 8],
        [1, 1, 3, 5, 3, 5],
    ] {
        let (above, tied) = count(&mut y.clone(), 0, score(&y));
        let (reference, _) = evaluate(y);
        for level in [0, -100, 1000, 10000, 1000000] {
            let (statistic, raw) = evaluate(y.map(|v| v + level));
            assert_eq!(raw, above + tied, "origin {level}, y={y:?}");
            assert!((statistic - reference).abs() < 1e-12);
        }
    }
}

#[test]
fn intercept_test_keeps_the_response_origin() {
    let c = common::cohort(
        Array2::from_shape_fn((6, 1), |(i, _)| 1000. + i as f64),
        None,
    );
    let d = GroupDesign::intercept(&c);
    let contrast = GroupContrast::named("mean", &d, &[("intercept", 1.)]).unwrap();
    let options = PermutationOptions {
        method: PermutationMethod::SignFlip,
        schedule: PermutationSchedule::Exhaustive {
            max_transformations: 64,
        },
        justification: "synthetic independent errors".into(),
        block_features: 1,
        max_working_bytes: 1 << 20,
        rank_tolerance: 1e-12,
    };
    let r = permutation_max_t(&c, &d, &contrast, options).unwrap();
    let expected = 1002.5 / (3.5f64 / 6.).sqrt();
    assert!((r.features[0].statistic - expected).abs() < 1e-8);
    assert_eq!(r.features[0].p_max_t, 2. / 64.);
}

#[test]
fn blocked_multifeature_null_keeps_common_maxima() {
    let run = |offset: f64, block_features| {
        let c = common::cohort(
            Array2::from_shape_fn((8, 3), |(i, j)| {
                ((i * i + 3 * i * j + j) % 13) as f64 + (j + 1) as f64 * offset
            }),
            None,
        );
        let d = GroupDesign::new(
            c.frame().observations().ids().to_vec(),
            vec!["x".into(), "constant".into(), "block".into()],
            Array2::from_shape_fn((8, 3), |(i, j)| match j {
                0 => i as f64,
                1 => -2.,
                _ => (i / 4) as f64,
            }),
        )
        .unwrap();
        let contrast = GroupContrast::named("slope", &d, &[("x", 1.)]).unwrap();
        permutation_max_t(
            &c,
            &d,
            &contrast,
            PermutationOptions {
                method: PermutationMethod::FreedmanLane {
                    blocks: (0..8).map(|i| (i / 4).to_string()).collect(),
                },
                schedule: PermutationSchedule::Exhaustive {
                    max_transformations: 576,
                },
                justification: "synthetic within-block exchangeability".into(),
                block_features,
                max_working_bytes: 1 << 20,
                rank_tolerance: 1e-12,
            },
        )
        .unwrap()
    };
    let a = run(0., 1);
    let b = run(1e9, 3);
    assert_eq!(a.max_abs_t, b.max_abs_t);
    for (x, y) in a.features.iter().zip(&b.features) {
        assert_eq!(x.p_max_t, y.p_max_t);
        assert_eq!(x.p_uncorrected, y.p_uncorrected);
    }
}
