//! Run the separately downloaded ds000030 stop-signal qualification fixture.
//! Preparation, independent numerical checks and data provenance are in
//! evidence/real-workflow in the source repository.
use fmrimod::{
    analysis::{AnalysisSubject, CohortAnalysis, ExecutionPolicy, StoragePolicy, SubjectRequest},
    cohort::ScalarCohortBuilder,
    dataset::{write_nifti_map, FeatureSpace, MemoryBudget, NiftiSource, ObservationId},
    group::{
        self, Admission, Estimand, FitOptions, GroupContrast, GroupDesign, IndependentCohort,
        Subject,
    },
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
    regression::{output::Uncertainty, MatrixBackend},
    session::{ModelSpec, NoisePolicy, SelectedNoise, SessionError},
};
use ndarray::Array2;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{error::Error, fs, path::Path};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn float(x: &Value) -> Result<f64> {
    Ok(x.as_f64().ok_or("expected fixture number")?)
}

fn indices(x: &Value) -> Result<Vec<usize>> {
    x.as_array()
        .ok_or("expected indices")?
        .iter()
        .map(|v| Ok(usize::try_from(v.as_u64().ok_or("invalid index")?)?))
        .collect()
}

fn build_subject(root: &Path, spec: &Value, support: &[usize]) -> Result<AnalysisSubject> {
    let id = spec["id"].as_str().ok_or("expected subject id")?;
    let fingerprint = spec["staged_sha256"]
        .as_str()
        .ok_or("expected staged checksum")?;
    let source = NiftiSource::new(
        root.join(format!("{id}.nii")),
        Some(support.to_vec()),
        Some("MNI152NLin2009cAsym".into()),
    )?
    .with_sha256(fingerprint)?;
    let n = source.shape()[0];
    let rows: Vec<_> = (0..n)
        .map(|i| ObservationId::new(format!("run-1/scan-{i:03}")))
        .collect::<std::result::Result<_, _>>()?;
    let tr = float(&spec["tr"])?;
    let frame = SamplingFrame::new(vec![n], vec![tr], Some(vec![0.]), 0.05)?;
    let mut onsets = Vec::new();
    let mut amplitudes = Vec::new();
    for event in spec["events"].as_array().ok_or("expected events")? {
        onsets.push(float(&event[0])?);
        amplitudes.extend(match event[1].as_str() {
            Some("GO") => [1., 0.],
            Some("STOP") => [0., 1.],
            _ => return Err("unexpected event condition".into()),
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
    let motion = spec["motion"].as_array().ok_or("expected motion")?;
    if motion.len() != n {
        return Err("motion and frame count do not match".into());
    }
    let mut design = Array2::ones((n, 10));
    for i in 0..n {
        design[(i, 1)] = task[(i, 0)];
        design[(i, 2)] = task[(i, 1)];
        design[(i, 3)] = 2. * i as f64 / (n - 1) as f64 - 1.;
        for j in 0..6 {
            design[(i, 4 + j)] = float(&motion[i][j])?;
        }
    }
    let columns = DesignColumns::new(
        [
            ("intercept", "constant", "1"),
            ("go", "HRF amplitude", "GO impulse, SPMG1"),
            ("stop", "HRF amplitude", "STOP impulse, SPMG1"),
            ("drift", "scaled scan", "linear trend from -1 to 1"),
            ("x", "mm", "motion X"),
            ("y", "mm", "motion Y"),
            ("z", "mm", "motion Z"),
            ("rot_x", "rad", "motion rotation X"),
            ("rot_y", "rad", "motion rotation Y"),
            ("rot_z", "rad", "motion rotation Z"),
        ]
        .into_iter()
        .map(|(id, unit, coding)| DesignColumn::new(id, unit, coding))
        .collect::<std::result::Result<_, _>>()?,
    )?;
    let selection = ObservationSelection::new(vec![n], indices(&spec["retained"])?)?;
    let model = ModelSpec {
        design,
        observation_ids: rows.clone(),
        columns,
        noise: NoisePolicy::Selected {
            selection,
            noise: SelectedNoise::FixedAr {
                coefficients: vec![vec![0.3]],
                startup: ArStart::Stationary,
                gaps: GapPolicy::Preserve,
            },
        },
        tolerance: 1e-12,
        backend: MatrixBackend::Portable,
    };
    let model_id = "stop-signal-impulse-v1";
    let contrast = NamedLinearEstimand::new(
        ScientificSemantics::new(
            "stop-minus-go",
            "STOP minus GO",
            "BOLD intensity",
            "STOP (+1) minus GO (-1)",
            "raw SPMG1",
            "single run",
            "1",
        )?,
        vec![NamedWeight::new("stop", 1.)?, NamedWeight::new("go", -1.)?],
    )?;
    Ok(AnalysisSubject {
        source: NiftiSubject::new(source, rows, id, "ds000030 R1.0.5, staged mm header")?,
        request: SubjectRequest {
            model_id: model_id.into(),
            model,
            consumers: vec![ConsumerRequirement::new(
                "group",
                id,
                model_id,
                vec![contrast],
                Uncertainty::Marginal,
            )?],
        },
    })
}

fn collect_group(cohort: &IndependentCohort) -> Result<(Vec<f64>, Vec<f64>)> {
    let design = GroupDesign::intercept(cohort);
    let contrast = GroupContrast::named("mean", &design, &[("intercept", 1.)])?;
    let mut effects = Vec::new();
    let mut statistics = Vec::new();
    group::fit_ols(
        cohort,
        &design,
        &[contrast],
        FitOptions::default(),
        |block| {
            for feature in block.features {
                let estimate = feature.estimates.first().and_then(Option::as_ref).ok_or(
                    group::Error::Invalid("group feature did not yield a finite estimate"),
                )?;
                effects.push(estimate.effect);
                statistics.push(estimate.statistic);
            }
            Ok(())
        },
    )?;
    Ok((effects, statistics))
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let root = args.next().ok_or("supply prepared fixture directory")?;
    let out = args.next().ok_or("supply new result directory")?;
    let (root, out) = (Path::new(&root), Path::new(&out));
    let fixture_bytes = fs::read(root.join("fixture.json"))?;
    let fixture: Value = serde_json::from_slice(&fixture_bytes)?;
    let support = indices(&fixture["support"])?;
    let start = std::time::Instant::now();
    let inputs = fixture["subjects"]
        .as_array()
        .ok_or("expected subjects")?
        .iter()
        .map(|x| build_subject(root, x, &support))
        .collect::<Result<Vec<_>>>()?;
    fs::create_dir(out)?;
    for input in &inputs {
        let design = &input.request.model.design;
        let values = design.outer_iter().map(|r| r.to_vec()).collect::<Vec<_>>();
        serde_json::to_writer(
            fs::File::create(out.join(format!("{}-design.json", input.source.subject_id())))?,
            &values,
        )?;
    }
    let subjects = inputs
        .iter()
        .map(|input| {
            let id = input.source.subject_id();
            Ok(Subject {
                observation: ObservationId::new(id)?,
                dataset: "ds000030 R1.0.5".into(),
                participant: id.into(),
                measurement: "stopsignal".into(),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let reserved = 2 * subjects.len() * support.len() * size_of::<f64>();
    let mut collector = ScalarCohortBuilder::new(
        subjects,
        Estimand {
            id: "stop-minus-go".into(),
            definition: "STOP minus GO, raw SPMG1 impulses".into(),
            units: "BOLD intensity".into(),
        },
        inputs[0].source.features().clone(),
        Admission {
            target: "MNI152NLin2009cAsym".into(),
            evidence: "released common grid, exact affine and intersection mask".into(),
        },
        true,
        reserved,
    )?;
    let mut policy = ExecutionPolicy::new(512 << 20);
    policy.storage = StoragePolicy::FileBatches;
    policy.external_reserved_bytes = reserved;
    policy.block_features = 256;
    let mut analysis = CohortAnalysis::new(inputs, policy)?;
    let execution = analysis.run(|i, output, compiled| {
        collector
            .push_compiled(i, output, compiled)
            .map_err(|_| SessionError::Invalid("group admission failed"))
    })?;
    group::write_cohort_bundle(
        out.join("estimates"),
        &collector.finish()?,
        256,
        Default::default(),
    )?;
    let cohort = group::read_cohort_bundle(out.join("estimates"), Default::default())?;
    let (effects, statistics) = collect_group(&cohort)?;
    let FeatureSpace::Volume(space) = cohort.frame().features().space() else {
        return Err("expected volume support".into());
    };
    for (name, values) in [("effect.nii", &effects), ("statistic.nii.gz", &statistics)] {
        write_nifti_map(
            out.join(name),
            space,
            values,
            f64::NAN,
            MemoryBudget::new(16 << 20),
        )?;
    }
    let mut files = vec![
        "estimates/manifest.json".to_owned(),
        "effect.nii".into(),
        "statistic.nii.gz".into(),
    ];
    files.extend(
        cohort
            .subjects()
            .iter()
            .map(|s| format!("{}-design.json", s.observation.as_str())),
    );
    let file_sha256 = files
        .into_iter()
        .map(|file| {
            let mut hash = Sha256::new();
            std::io::copy(&mut fs::File::open(out.join(&file))?, &mut hash)?;
            Ok((file, format!("{:x}", hash.finalize())))
        })
        .collect::<Result<std::collections::BTreeMap<_, _>>>()?;
    let receipt = json!({
        "schema_version": 2,
        "fixture_sha256": format!("{:x}", Sha256::digest(fixture_bytes)),
        "file_sha256": file_sha256,
        "estimand": "stop-minus-go",
        "method": "independent-subject intercept-only OLS on selected-row AR(1) first-level effects",
        "ar_coefficient": 0.3,
        "first_scan_seconds": 0,
        "ar_startup": "stationary",
        "gap_policy": "preserve",
        "effect_units": "BOLD intensity",
        "statistic": "two-sided t, df = subjects - 1",
        "excluded_voxel_fill": "NaN",
        "subjects": execution.subjects,
        "features": effects.len(),
        "numeric_budget": policy.max_numeric_bytes,
        "source_reads": execution.source_reads,
        "reserved_numeric_bytes": execution.plan.reserved_numeric_bytes,
        "elapsed_seconds": start.elapsed().as_secs_f64()
    });
    serde_json::to_writer_pretty(fs::File::create(out.join("result.json"))?, &receipt)?;
    Ok(())
}
