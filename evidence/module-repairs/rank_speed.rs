#[test]
fn rank_timing() {
    let runs = 3;
    let length = 80;
    let n = runs * length;
    let width = 2048;
    let volume = |ids| {
        FeatureSpace::Volume(
            VolumeSpace::new([width + 8, 1, 1], AFFINE, Some(ids), Some("test".into())).unwrap(),
        )
    };
    let analysis = volume((0..width).collect());
    let reference = volume((width..width + 8).collect());
    let selection = ObservationSelection::new(vec![length; runs], (0..n).collect()).unwrap();
    let reg = |i: usize| (i as f64 * 0.28).sin();
    let refdata = Array2::from_shape_fn((n, 8), |(i, j)| {
        (i as f64 * (0.13 + j as f64 * 0.072)).cos()
    });
    let data = Array2::from_shape_fn((n, width), |(i, j)| {
        0.5 * reg(i) + refdata[[i, j % 8]] + (0.51 * (i * j + 1) as f64).cos()
    });
    let subject = loaded(data, analysis.clone());
    let candidates = estimate_compcor(
        &loaded(refdata, reference.clone()),
        &selection,
        Array2::zeros((n, 0)).view(),
        CompCorPool::Anatomical(&reference),
        options(6, 8),
    )
    .unwrap();
    let base = spec(
        Array2::from_shape_fn((n, 4), |(i, j)| {
            if j == 0 {
                reg(i)
            } else {
                f64::from(i / length == j - 1)
            }
        }),
        NoisePolicy::Ols,
    );
    for mb in [4, 32] {
        let mut micros = Vec::new();
        for i in 0..6 {
            let now = std::time::Instant::now();
            let model = select_compcor_rank(
                &subject,
                &candidates,
                &base,
                CompCorRankOptions {
                    task_columns: &[0],
                    scoring_drift_columns: &[1, 2, 3],
                    scoring_space: &analysis,
                    gain_fraction: 0.95,
                    block_features: count(64),
                    budget: MemoryBudget::new(mb << 20),
                },
            )
            .unwrap();
            if i > 0 {
                micros.push(now.elapsed().as_micros());
            }
            if i == 5 {
                let r = model.receipt().rank_selection.as_ref().unwrap();
                println!(
                    "rank {mb} MiB us {micros:?} chosen={} scores={:?} invalid={:?} included={}",
                    r.chosen_rank, r.median_r_squared, r.invalid_runs, r.scoring_voxels
                );
            }
        }
    }
}
