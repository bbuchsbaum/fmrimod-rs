use fmrimod::{
    cohort::{run_cohort, CohortOptions, ScalarCohortBuilder},
    dataset::{FeatureAxis, FeatureId, FeatureSpace, IndexSpace, ObservationId},
    group,
    outputs::{DesignColumn, DesignColumns},
    regression::{
        output::{EstimandSet, OutputSpec, Uncertainty},
        MatrixBackend,
    },
    session::{LoadedSubject, ModelSpec, NoisePolicy, SessionError, SubjectSession},
};
use ndarray::{array, Array2};
fn sessions() -> Vec<SubjectSession> {
    sessions_with_reordered_columns(false)
}

fn sessions_with_reordered_columns(reorder_last: bool) -> Vec<SubjectSession> {
    (0..4)
        .map(|s| {
            let rows = (0..8)
                .map(|i| ObservationId::new(format!("scan-{i}")).unwrap())
                .collect::<Vec<_>>();
            let features = FeatureAxis::from_space(FeatureSpace::Index(
                IndexSpace::new(
                    "same-space",
                    (0..17)
                        .map(|i| FeatureId::new(format!("v{i}")).unwrap())
                        .collect(),
                )
                .unwrap(),
            ))
            .unwrap();
            let x =
                Array2::from_shape_fn((8, 2), |(i, j)| if j == 0 || i % 2 == 0 { 1. } else { -1. });
            let y = Array2::from_shape_fn((8, 17), |(i, j)| {
                2. + x[(i, 1)] * ((s + 1) as f64 + j as f64 / 10.)
                    + if (i / 2) % 2 == 0 { 0.25 } else { -0.25 }
            });
            let mut spec = ModelSpec {
                design: x,
                observation_ids: rows.clone(),
                columns: DesignColumns::new(vec![
                    DesignColumn::new("intercept", "signal", "constant").unwrap(),
                    DesignColumn::new("task", "signal", "task").unwrap(),
                ])
                .unwrap(),
                noise: NoisePolicy::Ols,
                tolerance: 1e-12,
                backend: MatrixBackend::Portable,
            };
            if reorder_last && s == 3 {
                spec.design = spec.design.select(ndarray::Axis(1), &[1, 0]);
                let columns = spec.columns.columns();
                spec.columns =
                    DesignColumns::new(vec![columns[1].clone(), columns[0].clone()]).unwrap();
            }
            let mut session = SubjectSession::new(
                LoadedSubject::from_f64(y, rows, features, format!("s{s}"), "synthetic-v1")
                    .unwrap(),
            );
            session.prepare(&spec, 1_000_000).unwrap();
            session
        })
        .collect()
}
fn requests(level: Uncertainty) -> Vec<OutputSpec> {
    (0..4)
        .map(|_| {
            OutputSpec::new(EstimandSet::contrasts(vec!["task".into()], array![[0., 1.]]).unwrap())
                .with_uncertainty(level)
        })
        .collect()
}
fn builder(sessions: &[SubjectSession], variance: bool) -> ScalarCohortBuilder {
    ScalarCohortBuilder::new(
        (0..4)
            .map(|s| group::Subject {
                observation: ObservationId::new(format!("s{s}")).unwrap(),
                dataset: "synthetic".into(),
                participant: format!("p{s}"),
                measurement: "run".into(),
            })
            .collect(),
        group::Estimand {
            id: "task".into(),
            definition: "task slope".into(),
            units: "signal".into(),
        },
        sessions[0].features().clone(),
        group::Admission {
            target: "same-space".into(),
            evidence: "analytic identical fixture".into(),
        },
        variance,
        1_000_000,
    )
    .unwrap()
}
#[test]
fn ordered_workers_and_exact_budget_match_analytic_group() {
    let sessions = sessions();
    let requests = requests(Uncertainty::Marginal);
    for workers in [1, 3, 100] {
        let mut collector = builder(&sessions, true);
        let mut seen = Vec::new();
        let options = CohortOptions {
            workers,
            block_features: 4,
            max_numeric_bytes: 10_000_000,
        };
        let receipt = run_cohort(&sessions, &requests, options, |i, s| {
            seen.push(i);
            collector.push(i, s).unwrap();
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, vec![0, 1, 2, 3]);
        assert_eq!(receipt.active_workers, workers.min(4));
        let mut callbacks = 0;
        assert!(run_cohort(
            &sessions,
            &requests,
            CohortOptions {
                max_numeric_bytes: receipt.reserved_numeric_bytes - 1,
                ..options
            },
            |_, _| {
                callbacks += 1;
                Ok(())
            }
        )
        .is_err());
        assert_eq!(callbacks, 0);
        run_cohort(
            &sessions,
            &requests,
            CohortOptions {
                max_numeric_bytes: receipt.reserved_numeric_bytes,
                ..options
            },
            |_, _| Ok(()),
        )
        .unwrap();
        let cohort = collector.finish().unwrap();
        assert!(cohort.variance_origins().iter().all(|x| matches!(
            x,
            group::VarianceOrigin::Estimated {
                df: group::DegreesOfFreedom::Scalar(6.),
                approximate: false,
                ..
            }
        )));
        let design = group::GroupDesign::intercept(&cohort);
        let contrast = group::GroupContrast::named("mean", &design, &[("intercept", 1.)]).unwrap();
        let mut count = 0;
        group::fit_ols(
            &cohort,
            &design,
            &[contrast],
            group::FitOptions::default(),
            |block| {
                for (j, feature) in block.features.iter().enumerate() {
                    let result = feature.estimates[0].as_ref().unwrap();
                    assert!((result.effect - (2.5 + (block.start + j) as f64 / 10.)).abs() < 1e-11);
                    assert!((result.standard_error - (5f64 / 12.).sqrt()).abs() < 1e-11);
                    count += 1;
                }
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(count, 17);
    }
}
#[test]
fn estimates_only_bridge_and_errors_keep_sessions_usable() {
    let sessions = sessions();
    let req = requests(Uncertainty::None);
    let options = CohortOptions {
        workers: 3,
        block_features: 4,
        max_numeric_bytes: 10_000_000,
    };
    let mut collector = builder(&sessions, false);
    run_cohort(&sessions, &req, options, |i, s| {
        collector.push(i, s).unwrap();
        Ok(())
    })
    .unwrap();
    assert!(collector.finish().unwrap().variance_assay().is_none());
    let mut invalid = builder(&sessions, true);
    assert!(invalid
        .push(0, &sessions[0].run_owned(&req[0], 4, 1_000_000).unwrap())
        .is_err());
    assert!(invalid.finish().is_err());
    let mut calls = 0;
    assert!(run_cohort(&sessions, &req, options, |_, _| {
        calls += 1;
        Err(SessionError::Invalid("sink failure"))
    })
    .is_err());
    assert_eq!(calls, 1);
    let mut recovered = 0;
    run_cohort(&sessions, &req, options, |_, _| {
        recovered += 1;
        Ok(())
    })
    .unwrap();
    assert_eq!(recovered, 4);
    let mut mismatch = builder(&sessions, false);
    assert!(mismatch
        .push(0, &sessions[1].run_owned(&req[1], 4, 1_000_000).unwrap())
        .is_err());
}

#[test]
fn scalar_admission_rejects_reversed_weights_and_preserves_provenance() {
    let sessions = sessions_with_reordered_columns(true);
    let mut requests = requests(Uncertainty::Marginal);
    requests[3] =
        OutputSpec::new(EstimandSet::contrasts(vec!["task".into()], array![[1., 0.]]).unwrap())
            .with_uncertainty(Uncertainty::Marginal);
    let mut collector = builder(&sessions, true);
    let first = sessions[0].run_owned(&requests[0], 4, 1_000_000).unwrap();
    collector.push(0, &first).unwrap();
    let reversed =
        OutputSpec::new(EstimandSet::contrasts(vec!["task".into()], array![[0., -1.]]).unwrap())
            .with_uncertainty(Uncertainty::Marginal);
    assert!(matches!(
        collector.push(1, &sessions[1].run_owned(&reversed, 4, 1_000_000).unwrap()),
        Err(group::Error::Invalid(
            "incompatible first-level estimand binding"
        ))
    ));
    for i in 1..sessions.len() {
        collector
            .push(
                i,
                &sessions[i].run_owned(&requests[i], 4, 1_000_000).unwrap(),
            )
            .unwrap();
    }
    let cohort = collector.finish().unwrap();
    let directory =
        std::env::temp_dir().join(format!("fmrimod-cohort-binding-{}", std::process::id()));
    group::write_cohort_bundle(&directory, &cohort, 4, Default::default()).unwrap();
    let loaded = group::read_cohort_bundle(&directory, Default::default()).unwrap();
    assert_eq!(cohort.fit_receipts(), loaded.fit_receipts());
    let binding = loaded.fit_receipts()[0].provenance.as_ref().unwrap();
    assert_eq!(binding.contrast_columns[0].weight, 1.);
    assert_eq!(binding.observation_ids.len(), 8);
    assert_eq!(binding.residual_df, 6);
    let manifest = directory.join("manifest.json");
    let mut contents: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&manifest).unwrap()).unwrap();
    let mut wrong_df = contents.clone();
    wrong_df["metadata"]["variance_origins"][1]["df"]["value"] = serde_json::json!(7.);
    std::fs::write(&manifest, serde_json::to_vec(&wrong_df).unwrap()).unwrap();
    assert!(matches!(
        group::read_cohort_bundle(&directory, Default::default()),
        Err(group::Error::Invalid(
            "first-level residual df differs from variance origin"
        ))
    ));
    contents["metadata"]["fit_receipts"][1]["provenance"]["contrast_columns"][0]["weight"] =
        serde_json::json!(-1.);
    std::fs::write(&manifest, serde_json::to_vec(&contents).unwrap()).unwrap();
    assert!(matches!(
        group::read_cohort_bundle(&directory, Default::default()),
        Err(group::Error::Invalid(
            "incompatible first-level fit provenance"
        ))
    ));
    std::fs::remove_dir_all(&directory).unwrap();
}
