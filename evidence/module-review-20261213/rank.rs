#[test]
fn fraction_endpoint() {
    let f = fixture();
    let data = array(&f["rank_selection"]["source"]);
    let n = data.nrows();
    let selection =
        ObservationSelection::new(numbers(&f["selected"]["lengths"]), (0..n).collect()).unwrap();
    let baseline = Array2::from_shape_fn((n, 1), |(i, _)| (i + 1) as f64);
    let reference = space(20..26);
    let source = loaded(data.slice(s![.., 20..26]).to_owned(), reference.clone());
    let candidates = estimate_compcor(
        &source,
        &selection,
        baseline.view(),
        CompCorPool::Anatomical(&reference),
        options(2, 2),
    )
    .unwrap();
    let analysis_space = space(0..2);
    let base = spec(array(&f["selected"]["design"]), NoisePolicy::Ols);
    let opts = |gain_fraction| CompCorRankOptions {
        task_columns: &[2],
        scoring_drift_columns: &[0, 1, 3, 4],
        scoring_space: &analysis_space,
        gain_fraction,
        block_features: count(2),
        budget: MemoryBudget::new(BUDGET),
    };

    // A known nuisance component and a shared task effect, with a small
    // contribution from the existing two-run synthetic fixture.
    let y = Array2::from_shape_fn((n, 2), |(i, j)| {
        let (run, row, scale) = if i < 19 {
            (0, i, -49.)
        } else {
            (1, i - 19, -44.)
        };
        scale * candidates.scores()[run][[row, 0]] + base.design[(i, 2)] + 0.03 * data[[i, j]]
    });
    let subject = loaded(y, analysis_space.clone());
    let m = select_compcor_rank(&subject, &candidates, &base, opts(0.95)).unwrap();
    let scores = &m
        .receipt()
        .rank_selection
        .as_ref()
        .unwrap()
        .median_r_squared;
    let best = scores
        .iter()
        .flatten()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let zero = scores[0].unwrap();
    println!(
        "scores={scores:?} best={best:?} threshold={:?}",
        zero + (best - zero)
    );
    assert_eq!(Some(best), scores[1]);
    let trial = select_compcor_rank(&subject, &candidates, &base, opts(1.0));
    println!(
        "rank at full gain {:?}",
        trial.map(|m| m.receipt().rank_selection.as_ref().unwrap().chosen_rank)
    );
}
