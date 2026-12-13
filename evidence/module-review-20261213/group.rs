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
fn shift() {
    for y in [
        [1, 2, 4, 8, 7, 6],
        [0, 1, 2, 4, 5, 3],
        [1, 2, 4, 6, 3, 8],
        [1, 1, 3, 5, 3, 5],
    ] {
        let (above, tied) = count(&mut y.clone(), 0, score(&y));
        println!("y={y:?} strict={above} ties={tied} exact={}", above + tied);
        for level in [0, 100, 1000, 10000, 1000000] {
            let z = y.map(|v| v + level);
            let (statistic, raw) = evaluate(z);
            let (_, shifted) = evaluate(z.map(|v| v - z[0]));
            println!("level={level} t={statistic:.14} count={raw} after_subtract_first={shifted}");
            assert_eq!(shifted, above + tied);
        }
    }
}
