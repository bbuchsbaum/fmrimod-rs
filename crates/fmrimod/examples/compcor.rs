//! Estimate fixed-rank aCompCor outside the analysis support, then fit jointly.
use std::num::NonZeroUsize;

use fmrimod::{
    confounds::{estimate_compcor, CompCorOptions, CompCorPool},
    dataset::{FeatureAxis, FeatureId, FeatureSpace, IndexSpace, MemoryBudget, ObservationId},
    noise::ObservationSelection,
    outputs::{DesignColumn, DesignColumns},
    regression::output::{EstimandSet, OutputSpec, Summary, Uncertainty},
    session::{LoadedSubject, ModelSpec, NoisePolicy, SubjectSession},
};
use ndarray::Array2;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let scans = 72;
    let budget = 4 << 20;
    let rows = (0..scans)
        .map(|i| ObservationId::new(format!("scan-{i}")))
        .collect::<Result<Vec<_>, _>>()?;
    let analysis = FeatureSpace::Index(IndexSpace::new(
        "example-BOLD-grid",
        vec![FeatureId::new("gray-matter")?],
    )?);
    let reference = FeatureSpace::Index(IndexSpace::new(
        "example-BOLD-grid",
        vec![FeatureId::new("white-matter")?, FeatureId::new("csf")?],
    )?);
    let drift = Array2::from_shape_fn((scans, 1), |(i, _)| i as f64);
    let nuisance = |i: usize| (i as f64 / 2.3).sin();
    let task = |i: usize| (i as f64 / 8.0).cos() + 0.4 * nuisance(i);
    let reference_data = Array2::from_shape_fn((scans, 2), |(i, j)| {
        90.0 + i as f64 / 10.0 + (j + 1) as f64 * nuisance(i)
    });
    let analysis_data = Array2::from_shape_fn((scans, 1), |(i, _)| {
        100.0 + i as f64 / 10.0 + 2.0 * task(i) + 3.0 * nuisance(i) + 0.01 * (i as f64 * 1.3).cos()
    });
    let reference_source = LoadedSubject::from_f64(
        reference_data,
        rows.clone(),
        FeatureAxis::from_space(reference.clone())?,
        "synthetic-subject",
        "synthetic-v1",
    )?;
    let mut session = SubjectSession::new(LoadedSubject::from_f64(
        analysis_data,
        rows.clone(),
        FeatureAxis::from_space(analysis)?,
        "synthetic-subject",
        "synthetic-v1",
    )?);
    let selection = ObservationSelection::new(vec![scans], (0..scans).collect())?;
    let confounds = estimate_compcor(
        &reference_source,
        &selection,
        drift.view(),
        CompCorPool::Anatomical(&reference),
        CompCorOptions::new(NonZeroUsize::MIN, MemoryBudget::new(budget)),
    )?;
    let base = ModelSpec {
        design: Array2::from_shape_fn((scans, 3), |(i, j)| [1.0, task(i), drift[(i, 0)]][j]),
        observation_ids: rows,
        columns: DesignColumns::new(vec![
            DesignColumn::new("intercept", "constant", "baseline")?,
            DesignColumn::new("task", "arbitrary", "example")?,
            DesignColumn::new("drift", "scans", "linear")?,
        ])?,
        noise: NoisePolicy::Ols,
        tolerance: 1e-12,
        backend: Default::default(),
    };
    let model = confounds.augment(&base, MemoryBudget::new(budget))?;
    let status = session.prepare_compcor(&model, budget)?;
    let task_column = model
        .columns()
        .columns()
        .iter()
        .position(|col| col.id() == "task")
        .unwrap();
    let output = OutputSpec::new(EstimandSet::coefficients(
        vec!["task".into()],
        vec![task_column],
        model.columns().len(),
    )?)
    .with_uncertainty(Uncertainty::Marginal);
    let result = session.run_owned(&output, 1, budget)?;
    let Summary::Marginal(summary) = &result.blocks()[0].1 else {
        unreachable!("requested marginal output")
    };
    println!(
        "reference voxels={}, PCs={}, residual df={}, task beta={:.4}, conditional SE={:.4}",
        confounds.receipt().runs[0].reference_voxels.len(),
        confounds.receipt().runs[0].effective_rank,
        status.receipt().residual_df,
        summary.estimates()[(0, 0)],
        summary.standard_error(0, 0)?,
    );
    Ok(())
}
