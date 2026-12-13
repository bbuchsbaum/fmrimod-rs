use std::num::NonZeroUsize;

use fmrimod::{
    cohort::ScalarCohortBuilder,
    confounds::{
        estimate_compcor, estimate_compcor_reader, select_compcor_rank, CompCorError,
        CompCorOptions, CompCorPool, CompCorRankOptions, CompCorSource, PoolSize,
    },
    dataset::{
        ExecutionContext, FeatureAxis, FeatureSpace, MemoryBudget, NumericBlock, ObservationId,
        SourceSpec, Values, VolumeSpace,
    },
    group,
    noise::{ArStart, GapPolicy, ObservationSelection},
    outputs::{DesignColumn, DesignColumns},
    regression::output::{EstimandSet, OutputSpec, Summary, Uncertainty},
    session::{
        LoadedSubject, ModelSpec, NoisePolicy, PrepareStatus, SelectedNoise, SubjectOutput,
        SubjectSession,
    },
};
use ndarray::{s, Array2};
use serde_json::Value;

const BUDGET: usize = 2 << 20;
const AFFINE: [[f64; 4]; 4] = [
    [2.0, 0.0, 0.0, 0.0],
    [0.0, 2.0, 0.0, 0.0],
    [0.0, 0.0, 2.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn count(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}
fn options(k: usize, block: usize) -> CompCorOptions {
    CompCorOptions {
        components: count(k),
        block_features: count(block),
        budget: MemoryBudget::new(BUDGET),
    }
}
fn space(support: impl IntoIterator<Item = usize>) -> FeatureSpace {
    FeatureSpace::Volume(
        VolumeSpace::new(
            [26, 1, 1],
            AFFINE,
            Some(support.into_iter().collect()),
            Some("test".into()),
        )
        .unwrap(),
    )
}
fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/compcor.json")).unwrap()
}
fn array(value: &Value) -> Array2<f64> {
    let rows = value.as_array().unwrap();
    let p = rows[0].as_array().unwrap().len();
    Array2::from_shape_fn((rows.len(), p), |(i, j)| rows[i][j].as_f64().unwrap())
}
fn numbers(value: &Value) -> Vec<usize> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect()
}
fn observations(n: usize) -> Vec<ObservationId> {
    (0..n)
        .map(|i| ObservationId::new(format!("scan-{i}")).unwrap())
        .collect()
}
fn loaded(data: Array2<f64>, features: FeatureSpace) -> LoadedSubject {
    let ids = observations(data.nrows());
    LoadedSubject::from_f64(
        data,
        ids,
        FeatureAxis::from_space(features).unwrap(),
        "synthetic",
        "fixture-v1",
    )
    .unwrap()
}
fn spec(design: Array2<f64>, noise: NoisePolicy) -> ModelSpec {
    ModelSpec {
        columns: DesignColumns::new(
            (0..design.ncols())
                .map(|j| DesignColumn::new(format!("base-{j}"), "raw", "test").unwrap())
                .collect(),
        )
        .unwrap(),
        observation_ids: observations(design.nrows()),
        design,
        noise,
        tolerance: 1e-12,
        backend: Default::default(),
    }
}
fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance * (1.0 + expected.abs()),
        "{actual} vs {expected}"
    );
}
fn assert_span(left: &Array2<f64>, right: &Array2<f64>) {
    assert_eq!(left.dim(), right.dim());
    let scale = (left.nrows() - 1) as f64;
    for (&a, &b) in left.dot(&left.t()).iter().zip(right.dot(&right.t()).iter()) {
        // Projector entries are unitless. Sign and rotation are immaterial.
        close(a / scale, b / scale, 3e-11);
    }
}
fn assert_fit(
    session: &SubjectSession,
    weight_index: usize,
    columns: usize,
    expected: &Value,
) -> SubjectOutput {
    let estimands =
        EstimandSet::coefficients(vec!["task".into()], vec![weight_index], columns).unwrap();
    let request = OutputSpec::new(estimands).with_uncertainty(Uncertainty::Marginal);
    let output = session.run_owned(&request, 7, BUDGET).unwrap();
    assert!(output.receipt().compcor.is_some());
    assert_eq!(
        output.receipt().rank,
        expected["rank"].as_u64().unwrap() as usize
    );
    assert_eq!(
        output.receipt().residual_df,
        expected["df"].as_u64().unwrap() as usize
    );
    for (range, result) in output.blocks() {
        let Summary::Marginal(summary) = result else {
            panic!("expected marginal uncertainty")
        };
        for (local, feature) in range.clone().enumerate() {
            close(
                summary.estimates()[(0, local)],
                expected["task_beta"][feature].as_f64().unwrap(),
                4e-10,
            );
            close(
                summary.variance(0, local).unwrap(),
                expected["task_var"][feature].as_f64().unwrap(),
                4e-10,
            );
        }
    }
    output
}

#[test]
fn anatomical_and_temporal_match_pinned_phynd_and_independent_r_ols() {
    let f = fixture();
    let data = array(&f["source"]);
    let baseline = array(&f["baseline"]);
    let all = ObservationSelection::new(vec![data.nrows()], (0..data.nrows()).collect()).unwrap();
    let reference = space(20..26);
    let analysis = space(0..20);
    let full = loaded(data.clone(), space(0..26));
    let base = spec(array(&f["design"]), NoisePolicy::Ols);
    let mut session = SubjectSession::new(loaded(
        data.slice(s![.., 0..20]).to_owned(),
        analysis.clone(),
    ));
    let source = SourceSpec::memory(
        NumericBlock::new(
            [data.nrows(), data.ncols()],
            Values::F64(data.iter().copied().collect()),
        )
        .unwrap(),
    );
    let context = ExecutionContext::new(MemoryBudget::new(BUDGET));
    let mut reader = context.open(&source);
    for (pool, key) in [
        (CompCorPool::Anatomical(&reference), "anatomical"),
        (
            CompCorPool::HighVariance {
                candidates: &analysis,
                size: PoolSize::Count(count(5)),
            },
            "temporal",
        ),
    ] {
        let confounds =
            estimate_compcor(&full, &all, baseline.view(), pool, options(2, 3)).unwrap();
        assert_span(&confounds.scores()[0], &array(&f[key]["scores"]));
        let streamed = estimate_compcor_reader(
            &mut reader,
            (&full).into(),
            &all,
            baseline.view(),
            pool,
            options(2, 2),
        )
        .unwrap();
        assert_span(&streamed.scores()[0], &array(&f[key]["scores"]));
        let run = &confounds.receipt().runs[0];
        let expected_ids = space(numbers(&f[key]["reference"]));
        assert_eq!(run.reference_voxels, expected_ids.ids());
        for (actual, expected) in run
            .singular_values
            .iter()
            .zip(f[key]["singular_values"].as_array().unwrap())
        {
            close(*actual, expected.as_f64().unwrap(), 3e-11);
        }
        let augmented = confounds.augment(&base, MemoryBudget::new(BUDGET)).unwrap();
        assert_eq!(
            augmented.columns().columns()[4].id(),
            "nuisance.run1.compcor.1"
        );
        assert!(matches!(
            session.prepare_compcor(&augmented, BUDGET).unwrap(),
            PrepareStatus::Prepared(_)
        ));
        assert!(matches!(
            session.prepare_compcor(&augmented, BUDGET).unwrap(),
            PrepareStatus::Reused(_)
        ));
        assert_fit(&session, 1, 6, &f[key]);
    }
}

#[test]
fn selective_reader_and_censored_fixed_gls_match_r_dense_covariance() {
    let f = fixture();
    let data = array(&f["source"]);
    let expected = &f["selected"];
    let selected =
        ObservationSelection::new(numbers(&expected["lengths"]), numbers(&expected["rows"]))
            .unwrap();
    let mut baseline = Array2::from_shape_fn((data.nrows(), 1), |(i, _)| (i + 1) as f64);
    let mut source_values = data.slice(s![.., 20..26]).to_owned();
    let mut analysis_values = data.slice(s![.., 0..20]).to_owned();
    for row in 0..data.nrows() {
        if selected.retained_indices().binary_search(&row).is_err() {
            baseline[(row, 0)] = f64::NAN;
            source_values.row_mut(row).fill(f64::NAN);
            analysis_values.row_mut(row).fill(f64::NAN);
        }
    }
    let reference = space(20..26);
    let ids = observations(data.nrows());
    let features = FeatureAxis::from_space(reference.clone()).unwrap();
    let shape = [source_values.nrows(), source_values.ncols()];
    let source = SourceSpec::memory(
        NumericBlock::new(shape, Values::F64(source_values.iter().copied().collect())).unwrap(),
    );
    let context = ExecutionContext::new(MemoryBudget::new(BUDGET));
    let mut reader = context.open(&source);
    let metadata = CompCorSource {
        subject_id: "synthetic",
        source_version: "fixture-v1",
        verified_source_sha256: None,
        observation_ids: &ids,
        features: &features,
    };
    let confounds = estimate_compcor_reader(
        &mut reader,
        metadata,
        &selected,
        baseline.view(),
        CompCorPool::Anatomical(&reference),
        options(2, 2),
    )
    .unwrap();
    let resident = loaded(source_values, reference.clone());
    let dense = estimate_compcor(
        &resident,
        &selected,
        baseline.view(),
        CompCorPool::Anatomical(&reference),
        options(2, 6),
    )
    .unwrap();
    for (a, b) in confounds.scores().iter().zip(dense.scores()) {
        assert_span(a, b);
    }
    let full_grid = spec(array(&expected["design"]), NoisePolicy::Ols);
    assert!(confounds
        .augment(&full_grid, MemoryBudget::new(BUDGET))
        .is_err());
    let noise = NoisePolicy::Selected {
        selection: selected.clone(),
        noise: SelectedNoise::FixedAr {
            coefficients: expected["phi"]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| vec![p.as_f64().unwrap()])
                .collect(),
            startup: ArStart::Stationary,
            gaps: GapPolicy::Preserve,
        },
    };
    let augmented = confounds
        .augment(
            &spec(array(&expected["design"]), noise),
            MemoryBudget::new(BUDGET),
        )
        .unwrap();
    let mut session = SubjectSession::new(loaded(analysis_values, space(0..20)));
    session.prepare_compcor(&augmented, BUDGET).unwrap();
    assert_fit(&session, 2, 9, expected);

    let mut wrong_affine = AFFINE;
    wrong_affine[1][3] = 2.0;
    let wrong_grid = FeatureSpace::Volume(
        VolumeSpace::new(
            [26, 1, 1],
            wrong_affine,
            Some((0..20).collect()),
            Some("test".into()),
        )
        .unwrap(),
    );
    let mut wrong_geometry =
        SubjectSession::new(loaded(data.slice(s![.., 0..20]).to_owned(), wrong_grid));
    assert!(wrong_geometry.prepare_compcor(&augmented, BUDGET).is_err());

    let mut wrong_source = SubjectSession::new(
        LoadedSubject::from_f64(
            data.slice(s![.., 0..20]).to_owned(),
            ids,
            FeatureAxis::from_space(space(0..20)).unwrap(),
            "another-subject",
            "fixture-v1",
        )
        .unwrap(),
    );
    assert!(wrong_source.prepare_compcor(&augmented, BUDGET).is_err());
}

#[test]
fn empty_or_misaligned_pools_are_errors_and_ties_are_explicit() {
    let initial = array(&fixture()["source"]);
    let n = initial.nrows();
    let selected = ObservationSelection::new(vec![n], (0..n).collect()).unwrap();
    let baseline = Array2::from_shape_fn((n, 1), |(i, _)| i as f64);
    let q: Vec<_> = (0..n).map(|i| [1.0, -1.0, -1.0, 1.0][i % 4]).collect();
    let data = Array2::from_shape_fn((n, 4), |(i, j)| match j {
        0 | 1 => q[i],
        2 => 10.0 + i as f64,
        _ => f64::NAN,
    });
    let subject = loaded(data, space(0..4));
    let high = estimate_compcor(
        &subject,
        &selected,
        baseline.view(),
        CompCorPool::HighVariance {
            candidates: &space(0..4),
            size: PoolSize::Fraction(0.5),
        },
        options(3, 1),
    )
    .unwrap();
    let d = &high.receipt().runs[0];
    assert_eq!(d.reference_voxels, space([0]).ids());
    assert_eq!(
        (d.eligible_voxels, d.skipped_voxels, d.effective_rank),
        (2, 2, 1)
    );
    let degenerate = estimate_compcor(
        &subject,
        &selected,
        baseline.view(),
        CompCorPool::Anatomical(&space(2..4)),
        options(2, 2),
    );
    assert!(matches!(
        degenerate,
        Err(CompCorError::EmptyPool { run: 1 })
    ));
    let mut affine = AFFINE;
    affine[0][3] = 1.0;
    let wrong_grid = FeatureSpace::Volume(
        VolumeSpace::new([26, 1, 1], affine, Some(vec![0]), Some("test".into())).unwrap(),
    );
    assert!(estimate_compcor(
        &subject,
        &selected,
        baseline.view(),
        CompCorPool::Anatomical(&wrong_grid),
        options(1, 2)
    )
    .is_err());
    let mut tight = options(1, 2);
    tight.budget = MemoryBudget::new(8);
    assert!(matches!(
        estimate_compcor(
            &subject,
            &selected,
            baseline.view(),
            CompCorPool::Anatomical(&space(0..2)),
            tight
        ),
        Err(CompCorError::Data(
            fmrimod::dataset::FmriDatasetError::BudgetExceeded { .. }
        ))
    ));
}

#[test]
fn glmdenoise_style_rank_matches_independent_r_predictions_and_refit() {
    let f = fixture();
    let r = &f["rank_selection"];
    let data = array(&r["source"]);
    let n = data.nrows();
    let selection =
        ObservationSelection::new(numbers(&f["selected"]["lengths"]), (0..n).collect()).unwrap();
    let baseline = Array2::from_shape_fn((n, 1), |(i, _)| (i + 1) as f64);
    let reference = space(20..26);
    let reference_source = loaded(data.slice(s![.., 20..26]).to_owned(), reference.clone());
    let candidates = estimate_compcor(
        &reference_source,
        &selection,
        baseline.view(),
        CompCorPool::Anatomical(&reference),
        options(2, 2),
    )
    .unwrap();
    let analysis_space = space(0..20);
    let analysis_data = data.slice(s![.., 0..20]).to_owned();
    let subject = loaded(analysis_data, analysis_space.clone());
    let base = spec(array(&f["selected"]["design"]), NoisePolicy::Ols);
    let rank_options = || CompCorRankOptions {
        task_columns: &[2],
        scoring_drift_columns: &[0, 1, 3, 4],
        scoring_space: &analysis_space,
        gain_fraction: 0.95,
        block_features: count(7),
        budget: MemoryBudget::new(BUDGET),
    };
    let model = select_compcor_rank(&subject, &candidates, &base, rank_options()).unwrap();
    let ranks = model.receipt().rank_selection.as_ref().unwrap();
    assert_eq!(ranks.chosen_rank, r["chosen"].as_u64().unwrap() as usize);
    assert_eq!(ranks.scoring_voxels, 20);
    assert_eq!(ranks.invalid_runs, vec![None; 3]);
    for (computed, expected) in ranks
        .median_r_squared
        .iter()
        .zip(r["medians"].as_array().unwrap())
    {
        close(computed.unwrap(), expected.as_f64().unwrap(), 3e-11);
    }
    assert!(model
        .receipt()
        .runs
        .iter()
        .all(|run| run.effective_rank == ranks.chosen_rank));
    let mut bad_design = base.clone();
    bad_design.design.slice_mut(s![19.., 2]).fill(0.0);
    assert!(matches!(
        select_compcor_rank(&subject, &candidates, &bad_design, rank_options()),
        Err(CompCorError::NonestimableBaselineFold { run: 1 })
    ));

    let noise_free = Array2::from_shape_fn((n, 20), |(i, j)| {
        100.0 + (i as f64) / 8.0 + (j + 1) as f64 * base.design[(i, 2)]
    });
    let no_gain = loaded(noise_free, analysis_space.clone());
    let zero = select_compcor_rank(&no_gain, &candidates, &base, rank_options()).unwrap();
    assert_eq!(
        zero.receipt().rank_selection.as_ref().unwrap().chosen_rank,
        0
    );
    assert_eq!(zero.design().ncols(), base.design.ncols());

    let mut session = SubjectSession::new(subject);
    session.prepare_compcor(&model, BUDGET).unwrap();
    let output = assert_fit(&session, 2, model.columns().len(), r);
    let mut collector = ScalarCohortBuilder::new(
        vec![group::Subject {
            observation: ObservationId::new("synthetic").unwrap(),
            dataset: "fixture".into(),
            participant: "synthetic".into(),
            measurement: "two runs".into(),
        }],
        group::Estimand {
            id: "task".into(),
            definition: "shared task coefficient".into(),
            units: "BOLD".into(),
        },
        session.features().clone(),
        group::Admission {
            target: "fixture grid".into(),
            evidence: "identical synthetic support".into(),
        },
        true,
        BUDGET,
    )
    .unwrap();
    collector.push(0, &output).unwrap();
    let cohort = collector.finish().unwrap();
    let path = std::env::temp_dir().join(format!(
        "fmrimod-compcor-bundle-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
    ));
    group::write_cohort_bundle(&path, &cohort, 7, Default::default()).unwrap();
    let reloaded = group::read_cohort_bundle(&path, Default::default()).unwrap();
    std::fs::remove_dir_all(&path).unwrap();
    assert!(matches!(
        reloaded.variance_origins(),
        [group::VarianceOrigin::Estimated {
            approximate: true,
            ..
        }]
    ));
    assert!(reloaded.fit_receipts()[0].noise.contains("selected rank=1"));
    assert!(reloaded.fit_receipts()[0]
        .noise
        .contains(&ranks.scoring_sha256));
}

#[test]
fn full_gain_selects_a_valid_maximum_with_or_without_cached_targets() {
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

    assert_eq!(Some(best), scores[1]);
    // At full gain the maximum is always attainable, even if all gains
    // were measured relative to a large negative baseline.
    let full = select_compcor_rank(&subject, &candidates, &base, opts(1.)).unwrap();
    let selected = full.receipt().rank_selection.as_ref().unwrap();
    assert_eq!(selected.chosen_rank, 1);
    assert_eq!(&selected.median_r_squared, scores);
    // The numeric working set is 44,864 bytes here. 45,000 leaves
    // insufficient space for the additional 36 x 2 held-out values.
    let mut tight = opts(1.);
    tight.budget = MemoryBudget::new(45_000);
    let fallback = select_compcor_rank(&subject, &candidates, &base, tight).unwrap();
    assert_eq!(
        fallback.receipt().rank_selection,
        full.receipt().rank_selection
    );
}
