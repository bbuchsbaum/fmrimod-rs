//! Qualification driver for the pinned public BART fixture.
use fmrimod::{
    analysis::{AnalysisSubject, CohortAnalysis, ExecutionPolicy, StoragePolicy, SubjectRequest},
    cohort::ScalarCohortBuilder,
    dataset::{NiftiSource, ObservationId},
    group::{
        self, Admission, Estimand, GroupContrast, GroupDesign, HeterogeneityEstimator,
        MetaInference, MetaOutputSpec, MetaRegressionOptions, MetaUncertainty, Subject,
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
use ndarray::{s, Array2};
use serde_json::{json, Value};
use std::{error::Error, fs, path::Path, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const SPACE: &str = "MNI152NLin2009cAsym, every third res-2 voxel";
const ESTIMAND: &str = "pump-minus-control";

fn array(data: &Value) -> Result<&[Value]> {
    Ok(data.as_array().ok_or("expected fixture array")?)
}

fn index(data: &Value) -> Result<usize> {
    Ok(data
        .as_u64()
        .ok_or("expected nonnegative integer")?
        .try_into()?)
}

fn number(data: &Value) -> Result<f64> {
    Ok(data.as_f64().ok_or("expected number")?)
}

fn string(data: &Value) -> Result<&str> {
    Ok(data.as_str().ok_or("expected string")?)
}

fn build(
    root: &Path,
    support: &[usize],
    subject: &Value,
    gap: GapPolicy,
) -> Result<AnalysisSubject> {
    let id = string(&subject["id"])?;
    let source = NiftiSource::new(
        root.join(format!("{id}.nii.gz")),
        Some(support.to_vec()),
        Some(SPACE.into()),
    )?
    .with_sha256(string(&subject["sha256"])?)?;
    let runs = array(&subject["runs"])?;
    let lengths = runs
        .iter()
        .map(|r| index(&r["scans"]))
        .collect::<Result<Vec<_>>>()?;
    let tr = runs
        .iter()
        .map(|r| number(&r["tr"]))
        .collect::<Result<Vec<_>>>()?;
    let frame = SamplingFrame::new(lengths.clone(), tr, Some(vec![0.; runs.len()]), 0.05)?;
    let n = frame.n_scans();
    let task_columns = ["pump", "control", "cash", "explode"];
    let mut columns = task_columns
        .iter()
        .map(|name| DesignColumn::new(*name, "SPMG1 amplitude", *name))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let mut design = Array2::zeros((n, 4 + 8 * runs.len()));
    let mut rows = Vec::with_capacity(n);
    let mut kept = Vec::new();
    let mut onsets = Vec::new();
    let mut predictor = Vec::new();
    let mut run_ids = Vec::new();
    let mut offset = 0;
    for (i, run) in runs.iter().enumerate() {
        let n_run = lengths[i];
        let motion = array(&run["motion"])?;
        if n_run <= 1 || motion.len() != n_run {
            return Err("invalid run motion or scan count".into());
        }
        for event in array(&run["events"])? {
            onsets.push(number(&event[0])?);
            let k = index(&event[1])?;
            if k >= task_columns.len() {
                return Err("invalid event condition".into());
            }
            predictor.push(k);
            run_ids.push(i);
        }
        for retained in array(&run["retained"])? {
            let j = index(retained)?;
            if j >= n_run {
                return Err("retained row outside run".into());
            }
            kept.push(offset + j);
        }
        for (j, motion_row) in motion.iter().enumerate() {
            let c = 4 + 8 * i;
            rows.push(ObservationId::new(format!("run-{}/scan-{j:03}", i + 1))?);
            design[(offset + j, c)] = 1.;
            design[(offset + j, c + 1)] = 2. * j as f64 / (n_run - 1) as f64 - 1.;
            for k in 0..6 {
                design[(offset + j, c + 2 + k)] = number(&motion_row[k])?;
            }
        }
        for (name, unit) in [
            ("intercept", "constant"),
            ("drift", "scaled scan"),
            ("x", "mm"),
            ("y", "mm"),
            ("z", "mm"),
            ("rot_x", "rad"),
            ("rot_y", "rad"),
            ("rot_z", "rad"),
        ] {
            columns.push(DesignColumn::new(
                format!("run-{}/{name}", i + 1),
                unit,
                name,
            )?);
        }
        offset += n_run;
    }
    let amplitudes =
        Array2::from_shape_fn((onsets.len(), 4), |(i, j)| f64::from(predictor[i] == j));
    let task = EventTable {
        onsets: &onsets,
        durations: &[0.],
        amplitudes: amplitudes.view(),
        run_ids: &run_ids,
    }
    .evaluate(
        &frame,
        &SpmG1Hrf::new(5., 15., 1. / 120.),
        ConvolutionMethod::Loop,
    )?;
    design.slice_mut(s![.., ..4]).assign(&task);
    let selection = ObservationSelection::new(lengths, kept)?;
    let model = ModelSpec {
        design,
        observation_ids: rows.clone(),
        columns: DesignColumns::new(columns)?,
        noise: NoisePolicy::Selected {
            selection,
            noise: SelectedNoise::FixedAr {
                coefficients: vec![vec![0.3]; runs.len()],
                startup: ArStart::Stationary,
                gaps: gap,
            },
        },
        tolerance: 1e-12,
        backend: MatrixBackend::Portable,
    };
    let model_id = match gap {
        GapPolicy::Preserve => "bart-preserved-gaps",
        GapPolicy::Restart => "bart-restarted-gaps",
    };
    let estimand = NamedLinearEstimand::new(
        ScientificSemantics::new(
            ESTIMAND,
            "Pump minus control",
            "BOLD intensity",
            "pump (+1), control (-1)",
            "raw SPMG1",
            "one coefficient shared by both runs",
            "1",
        )?,
        vec![
            NamedWeight::new("pump", 1.)?,
            NamedWeight::new("control", -1.)?,
        ],
    )?;
    Ok(AnalysisSubject {
        source: NiftiSubject::new(source, rows, id, "ds000001 fMRIPrep 21.0.1, staged lattice")?,
        request: SubjectRequest {
            model_id: model_id.into(),
            model,
            consumers: vec![ConsumerRequirement::new(
                "group",
                id,
                model_id,
                vec![estimand],
                Uncertainty::Marginal,
            )?],
        },
    })
}

fn run(stage: &Path, out: &Path, fixture: &Value, gap: GapPolicy) -> Result<Value> {
    let started = Instant::now();
    let support = array(&fixture["support"])?
        .iter()
        .map(index)
        .collect::<Result<Vec<_>>>()?;
    let inputs = array(&fixture["subjects"])?
        .iter()
        .map(|value| build(stage, &support, value, gap))
        .collect::<Result<Vec<_>>>()?;
    let (name, save_design) = match gap {
        GapPolicy::Preserve => ("preserve", true),
        GapPolicy::Restart => ("restart", false),
    };
    let dest = out.join(name);
    fs::create_dir(&dest)?;
    let axis = inputs
        .first()
        .ok_or("empty fixture")?
        .source
        .features()
        .clone();
    if save_design {
        for item in &inputs {
            let rows = item
                .request
                .model
                .design
                .outer_iter()
                .map(|r| r.to_vec())
                .collect::<Vec<_>>();
            serde_json::to_writer(
                fs::File::create(out.join(format!("{}-design.json", item.source.subject_id())))?,
                &rows,
            )?;
        }
    }
    let subjects = inputs
        .iter()
        .map(|item| {
            let id = item.source.subject_id();
            Ok(Subject {
                observation: ObservationId::new(id)?,
                dataset: "ds000001".into(),
                participant: id.into(),
                measurement: "BART runs 1+2".into(),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let reserved = 2 * subjects.len() * support.len() * size_of::<f64>();
    let mut builder = ScalarCohortBuilder::new(
        subjects,
        Estimand { id: ESTIMAND.into(), definition: "pump minus control impulses with shared run coefficients".into(), units: "BOLD intensity".into() },
        axis,
        Admission { target: SPACE.into(), evidence: "all six runs share the derivative grid; fit a common intersection of the supplied masks".into() },
        true, reserved,
    )?;
    let mut policy = ExecutionPolicy::new(256 << 20);
    policy.storage = StoragePolicy::FileBatches;
    policy.external_reserved_bytes = reserved;
    let mut analysis = CohortAnalysis::new(inputs, policy)?;
    let receipt = analysis.run(|i, output, compiled| {
        builder
            .push_compiled(i, output, compiled)
            .map_err(|_| SessionError::Invalid("weighted cohort admission failed"))
    })?;
    let bundle = dest.join("estimates");
    group::write_cohort_bundle(&bundle, &builder.finish()?, 256, Default::default())?;
    let cohort = group::read_cohort_bundle(&bundle, Default::default())?;
    let design = GroupDesign::intercept(&cohort);
    let contrast = GroupContrast::named("mean", &design, &[("intercept", 1.)])?;
    let outputs = MetaOutputSpec {
        contrasts: vec![contrast],
        uncertainty: MetaUncertainty::Marginal,
        confidence_level: None,
        p_values: false,
    };
    let options = MetaRegressionOptions {
        heterogeneity: HeterogeneityEstimator::PauleMandel,
        inference: MetaInference::ModifiedKnappHartung,
        ..Default::default()
    };
    let mut result = Vec::with_capacity(support.len());
    group::fit_meta_regression(&cohort, &design, outputs, options, |block| {
        for feature in block.features {
            let estimates = feature.estimates.ok_or(group::Error::Invalid(
                "group fit did not deliver an estimate",
            ))?;
            let se = estimates.standard_errors.ok_or(group::Error::Invalid(
                "group fit did not deliver standard errors",
            ))?;
            let diagnostics = feature.diagnostics.ok_or(group::Error::Invalid(
                "group fit did not deliver diagnostics",
            ))?;
            result.push([estimates.effects[0], se[0], diagnostics.tau_squared]);
        }
        Ok(())
    })?;
    serde_json::to_writer(fs::File::create(dest.join("group.json"))?, &result)?;
    Ok(
        json!({"source_reads":receipt.source_reads,"workers":receipt.plan.workers,
        "reserved_numeric_bytes":receipt.plan.reserved_numeric_bytes,"seconds":started.elapsed().as_secs_f64()}),
    )
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let stage = args.next().ok_or("supply the prepared fixture directory")?;
    let out = args.next().ok_or("supply the new output directory")?;
    let (stage, out) = (Path::new(&stage), Path::new(&out));
    let fixture: Value = serde_json::from_reader(fs::File::open(stage.join("fixture.json"))?)?;
    fs::create_dir(out)?;
    let preserve = run(stage, out, &fixture, GapPolicy::Preserve)?;
    let restart = run(stage, out, &fixture, GapPolicy::Restart)?;
    serde_json::to_writer_pretty(
        fs::File::create(out.join("result.json"))?,
        &json!({ "preserve": preserve, "restart": restart }),
    )?;
    Ok(())
}
