//! Standalone first-level map replay and cancellation measurement.
use fmrimod::{
    analysis::{
        AnalysisError, AnalysisSubject, CohortAnalysis, ExecutionPolicy, RetentionPolicy,
        StoragePolicy, SubjectRequest,
    },
    dataset::{MemoryBudget, NiftiSource, ObservationId},
    hrf::{
        hrf::SpmG1Hrf,
        regressor::{ConvolutionMethod, EventTable},
        SamplingFrame,
    },
    ingress::NiftiSubject,
    noise::{ArStart, GapPolicy, ObservationSelection},
    outputs::{
        ConsumerRequirement, DesignColumn, DesignColumns, NamedLinearEstimand, NamedWeight,
        ScientificSemantics,
    },
    regression::{
        output::{EstimandSet, Uncertainty},
        MatrixBackend,
    },
    session::{ModelSpec, NoisePolicy, SelectedNoise, SessionError, TMapLayer},
};
use ndarray::Array2;
use serde_json::{json, Value};
use std::{
    error::Error,
    fs,
    path::{Path, PathBuf},
    sync::{Arc, OnceLock},
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const COLUMNS: [&str; 10] = [
    "intercept",
    "go",
    "stop",
    "drift",
    "x",
    "y",
    "z",
    "rot_x",
    "rot_y",
    "rot_z",
];
const FIRST: [f64; 10] = [0., -1., 1., 0., 0., 0., 0., 0., 0., 0.];
const SECOND: [f64; 10] = [0., 1., 0., 0., 0., 0., 0., 0., 0., 0.];

fn number(value: &Value) -> Result<f64> {
    value
        .as_f64()
        .ok_or_else(|| "expected fixture number".into())
}

fn subject(root: &Path, fixture: &Value) -> Result<(AnalysisSubject, PathBuf)> {
    let name = fixture["image"].as_str().ok_or("expected image name")?;
    if !matches!(name, "bold.nii" | "bold.nii.gz") {
        return Err("expected generated BOLD fixture filename".into());
    }
    let path = root.join(name);
    let digest = fixture["sha256"]
        .as_str()
        .ok_or("expected source checksum")?;
    let support = serde_json::from_value(fixture["support"].clone())?;
    let source = NiftiSource::new(&path, Some(support), None)?.with_sha256(digest)?;
    let [n, _] = source.shape();
    let observations = (0..n)
        .map(|row| ObservationId::new(format!("run-1/scan-{row:03}")))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let frame = SamplingFrame::new(vec![n], vec![number(&fixture["tr"])?], Some(vec![0.]), 0.05)?;
    let mut onsets = Vec::new();
    let mut amplitudes = Vec::new();
    for event in fixture["events"].as_array().ok_or("expected event list")? {
        onsets.push(number(&event[0])?);
        amplitudes.extend(match event[1].as_str() {
            Some("GO") => [1., 0.],
            Some("STOP") => [0., 1.],
            _ => return Err("expected GO or STOP event".into()),
        });
    }
    let amplitudes = Array2::from_shape_vec((onsets.len(), 2), amplitudes)?;
    let task = EventTable {
        onsets: &onsets,
        durations: &[0.],
        amplitudes: amplitudes.view(),
        run_ids: &vec![0; onsets.len()],
    }
    .evaluate(
        &frame,
        &SpmG1Hrf::new(5., 15., 1. / 120.),
        ConvolutionMethod::Loop,
    )?;
    let mut design = Array2::ones((n, COLUMNS.len()));
    for row in 0..n {
        design[(row, 1)] = task[(row, 0)];
        design[(row, 2)] = task[(row, 1)];
        design[(row, 3)] = 2. * row as f64 / (n - 1) as f64 - 1.;
        for column in 0..6 {
            design[(row, 4 + column)] = number(&fixture["motion"][row][column])?;
        }
    }
    let model = ModelSpec {
        design,
        observation_ids: observations.clone(),
        columns: DesignColumns::new(
            COLUMNS
                .iter()
                .map(|name| DesignColumn::new(*name, "1", *name))
                .collect::<std::result::Result<_, _>>()?,
        )?,
        noise: NoisePolicy::Selected {
            selection: ObservationSelection::new(
                vec![n],
                serde_json::from_value(fixture["retained"].clone())?,
            )?,
            noise: SelectedNoise::FixedAr {
                coefficients: vec![vec![0.3]],
                startup: ArStart::Stationary,
                gaps: GapPolicy::Preserve,
            },
        },
        tolerance: 1e-12,
        backend: MatrixBackend::Portable,
    };
    Ok((
        AnalysisSubject {
            source: NiftiSubject::new(source, observations, "fixture", digest)?,
            request: SubjectRequest {
                model_id: "single-run".into(),
                model,
                consumers: vec![contrast("stop-minus-go", FIRST)?],
            },
        },
        path,
    ))
}

fn contrast(id: &str, weights: [f64; 10]) -> Result<ConsumerRequirement> {
    let names = COLUMNS
        .iter()
        .zip(weights)
        .filter(|(_, weight)| *weight != 0.)
        .map(|(name, weight)| NamedWeight::new(*name, weight))
        .collect::<std::result::Result<_, _>>()?;
    let contrast = NamedLinearEstimand::new(
        ScientificSemantics::new(id, id, "BOLD intensity", id, "raw SPMG1", "single run", "1")?,
        names,
    )?;
    Ok(ConsumerRequirement::new(
        "map",
        "fixture",
        "single-run",
        vec![contrast],
        Uncertainty::Marginal,
    )?)
}

fn save(out: &Path, input: AnalysisSubject, path: &Path) -> Result<()> {
    fs::create_dir(out)?;
    let mut changed = input.request.clone();
    changed.consumers = vec![contrast("go", SECOND)?];
    let estimands = EstimandSet::contrasts(
        vec!["stop-minus-go".into(), "go".into()],
        Array2::from_shape_vec((2, 10), [FIRST, SECOND].concat())?,
    )?;
    let budget = MemoryBudget::new(16 * 1024 * 1024);
    let design = input
        .request
        .model
        .design
        .rows()
        .into_iter()
        .map(|row| row.to_vec())
        .collect::<Vec<_>>();
    let mut policy = ExecutionPolicy::new(64 * 1024 * 1024);
    policy.workers = 1;
    policy.block_features = 2;
    policy.external_reserved_bytes = 2 * budget.bytes();
    policy.storage = StoragePolicy::RetainedFits;
    policy.retention = RetentionPolicy::CoefficientsAndScale;
    let mut analysis = CohortAnalysis::new(vec![input], policy)?;
    let mut maps = Vec::new();
    let mut receipts = Vec::new();
    for id in ["stop-minus-go", "go"] {
        let result = analysis.run(|_, fitted, _| {
            let map = fitted.t_contrast_map(id, budget)?;
            for (suffix, layer) in [
                ("effect", TMapLayer::Effect), ("variance", TMapLayer::Variance),
                ("t", TMapLayer::Statistic), ("support", TMapLayer::AnalysisSupport),
                ("valid", TMapLayer::StatisticValidity),
            ] {
                map.write_nifti(out.join(format!("{id}-{suffix}.nii.gz")), layer, budget)?;
            }
            let fit = map.receipt();
            let NoisePolicy::Selected { selection, noise: SelectedNoise::FixedAr { gaps, startup, .. } } = fit.noise_policy.as_ref() else {
                return Err(SessionError::Invalid("expected selected fixed noise"));
            };
            maps.push(json!({
                "subject": map.subject_id(), "contrast": map.contrast_id(),
                "weights": map.weights().to_vec(),
                "columns": map.design_columns().columns().iter().map(|c| c.id()).collect::<Vec<_>>(),
                "source_version": fit.source_version, "verified_source_sha256": fit.verified_source_sha256,
                "model_generation": fit.model_generation, "rank": fit.rank,
                "df": map.residual_df(), "tolerance": fit.rank_tolerance, "statistic": "t",
                "retained": selection.retained_indices(), "run_lengths": selection.original_run_lengths(),
                "startup": format!("{startup:?}"), "gaps": format!("{gaps:?}"),
                "noise_coefficients": fit.noise_coefficients, "estimated_noise": fit.estimated_noise,
            }));
            Ok(())
        })?;
        receipts.push(json!([
            result.source_reads,
            result.model_preparations,
            result.retained_fit_builds,
            result.model_reuses
        ]));
        if id == "stop-minus-go" {
            // Preserve an existing destination. Only the generated fixture
            // should disappear from the original path during the reuse check.
            let moved = path.with_extension("removed");
            fs::hard_link(path, &moved)?;
            fs::remove_file(path)?;
            analysis.update(vec![changed.clone()])?;
        }
    }
    // The design check runs with no file at the admitted source path.
    let diagnostics = changed.model.inspect_design(&estimands, budget)?;
    let report = json!({
        "schema_version": 1, "design": design, "maps": maps, "execution_receipts": receipts,
        "design_diagnostics": {
            "rank": diagnostics.rank, "df": diagnostics.residual_df, "provisional": diagnostics.provisional,
            "variance_factors": diagnostics.contrasts.iter().map(|c| (&c.id, c.variance_factor)).collect::<Vec<_>>(),
        },
    });
    fs::write(out.join("result.json"), serde_json::to_vec_pretty(&report)?)?;
    Ok(())
}

fn cancel(input: AnalysisSubject, phase: &str) -> Result<()> {
    if phase != "loading" && phase != "fitting" {
        return Err("expected loading or fitting".into());
    }
    let [frames, features] = input.source.shape();
    let mut policy = ExecutionPolicy::new(1024 * 1024 * 1024);
    policy.workers = 1;
    policy.block_features = 2048;
    policy.storage = StoragePolicy::Resident;
    let mut analysis = CohortAnalysis::new(vec![input], policy)?;
    let numerical_reservation = analysis.inspect()?.reserved_numeric_bytes;
    let requested = Arc::new(OnceLock::new());
    let mut timer = None;
    let mut started = None;
    let mut observed = None;
    let delay = Duration::from_millis(10);
    let result = analysis.run_with_progress(
        |progress| {
            if requested.get().is_some() {
                observed = Some((Instant::now(), progress.phase, progress.completed_subjects));
                return Err(SessionError::Invalid("benchmark cancellation"));
            }
            if started.is_none() && progress.phase == phase && progress.completed_subjects == 0 {
                started = Some(Instant::now());
                let deliver = Arc::clone(&requested);
                timer = Some(std::thread::spawn(move || {
                    std::thread::sleep(delay);
                    deliver.set(Instant::now()).expect("one request");
                }));
            }
            Ok(())
        },
        |_, _, _| Ok(()),
    );
    let returned = Instant::now();
    if let Some(timer) = timer {
        timer.join().map_err(|_| "cancellation timer panicked")?;
    }
    if !matches!(
        result,
        Err(AnalysisError::Session(SessionError::Invalid(
            "benchmark cancellation"
        )))
    ) {
        return Err(format!("request did not cancel the active run: {result:?}").into());
    }
    let (observed, checkpoint, completed) = observed.ok_or("cancellation observation missing")?;
    let request = *requested.get().ok_or("cancellation request missing")?;
    let started = started.ok_or("phase was never entered")?;
    if (phase == "loading" && (checkpoint != "preparing" || completed != 0))
        || (phase == "fitting" && (checkpoint != "fitting" || completed != 1))
    {
        return Err("request missed the intended batch".into());
    }
    println!(
        "{}",
        json!({
            "phase": phase, "observed_at": checkpoint, "completed_subjects": completed,
            "frames": frames, "features": features, "columns": COLUMNS.len(),
            "workers": policy.workers, "block_features": policy.block_features,
            "reserved_numeric_bytes": numerical_reservation,
            "phase_start_to_request_ms": (request - started).as_secs_f64() * 1000.,
            "request_to_observation_ms": (observed - request).as_secs_f64() * 1000.,
            "request_to_return_ms": (returned - request).as_secs_f64() * 1000.,
        })
    );
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let stage = PathBuf::from(args.next().ok_or("expected fixture directory")?);
    let mode = args.next().ok_or("expected mode: maps or cancel")?;
    let target = args
        .next()
        .ok_or("expected output directory or cancellation phase")?;
    let fixture: Value = serde_json::from_slice(&fs::read(stage.join("fixture.json"))?)?;
    let (input, path) = subject(&stage, &fixture)?;
    match mode.as_str() {
        "maps" => save(Path::new(&target), input, &path),
        "cancel" => cancel(input, &target),
        _ => Err("expected mode: maps or cancel".into()),
    }
}
