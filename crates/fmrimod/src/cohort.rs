//! Ordered cohort execution under a single explicit numeric-memory budget.
//! Each active subject uses one regression worker. Backend threads remain a
//! process-level caller setting (for Accelerate set VECLIB_MAXIMUM_THREADS=1).
use crate::session::{SessionError, SubjectOutput, SubjectSession};
use fmri_reg::output::OutputSpec;
use std::collections::HashSet;

#[derive(Clone, Copy, Debug)]
pub struct CohortOptions {
    pub workers: usize,
    pub block_features: usize,
    /// Resident data/model estimates plus bounded active numerical work. Does
    /// not include allocator/backend scratch or output copies retained by sinks.
    pub max_numeric_bytes: usize,
}
#[derive(Debug)]
pub struct CohortReceipt {
    pub subjects: usize,
    pub active_workers: usize,
    pub resident_numeric_bytes: usize,
    pub reserved_numeric_bytes: usize,
}

/// Run one resolved request per subject. Results arrive in input order. A fixed
/// batch holds at most `workers` owned results, including completed-but-not-yet
/// delivered ones; no unbounded reorder queue is used. On error active jobs are
/// joined and no further batch is dispatched. Delivered results are not rolled
/// back. The sink runs on the caller thread and can borrow results without copies.
pub fn run_cohort(
    subjects: &[SubjectSession],
    requests: &[OutputSpec],
    options: CohortOptions,
    mut sink: impl FnMut(usize, &SubjectOutput) -> Result<(), SessionError>,
) -> Result<CohortReceipt, SessionError> {
    if subjects.is_empty()
        || subjects.len() != requests.len()
        || options.workers == 0
        || options.block_features == 0
    {
        return Err(SessionError::Invalid(
            "cohort dimensions or execution options",
        ));
    }
    let mut ids = HashSet::new();
    let mut resident = 0usize;
    let mut per_job = Vec::with_capacity(subjects.len());
    for (subject, request) in subjects.iter().zip(requests) {
        if !ids.insert(subject.subject_id()) {
            return Err(SessionError::Invalid("duplicate cohort subject ID"));
        }
        resident = resident
            .checked_add(subject.resident_numeric_bytes()?)
            .ok_or(SessionError::Overflow)?;
        per_job.push(subject.run_required_bytes(request, options.block_features, true)?);
    }
    let workers = options.workers.min(subjects.len());
    let peak_jobs = per_job
        .chunks(workers)
        .map(|chunk| {
            chunk.iter().try_fold(0usize, |sum, v| {
                sum.checked_add(*v).ok_or(SessionError::Overflow)
            })
        })
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .max()
        .unwrap();
    let total = resident
        .checked_add(peak_jobs)
        .ok_or(SessionError::Overflow)?;
    if total > options.max_numeric_bytes {
        return Err(SessionError::Budget {
            required: total,
            budget: options.max_numeric_bytes,
        });
    }
    for start in (0..subjects.len()).step_by(workers) {
        let end = (start + workers).min(subjects.len());
        std::thread::scope(|scope| -> Result<(), SessionError> {
            let mut jobs = Vec::new();
            for index in start..end {
                let subject = &subjects[index];
                let request = &requests[index];
                let budget = per_job[index];
                jobs.push(
                    scope.spawn(move || subject.run_owned(request, options.block_features, budget)),
                );
            }
            // Scoped joins also finish all remaining jobs when a result/sink
            // fails. Each handle retains its result inside the fixed batch.
            for (offset, job) in jobs.into_iter().enumerate() {
                let output = job
                    .join()
                    .map_err(|_| SessionError::Invalid("subject worker panicked"))??;
                sink(start + offset, &output)?;
            }
            Ok(())
        })?;
    }
    Ok(CohortReceipt {
        subjects: subjects.len(),
        active_workers: workers,
        resident_numeric_bytes: resident,
        reserved_numeric_bytes: total,
    })
}

/// Build one independent-subject cohort for a scalar contrast. Every result
/// must have compatible fitted weights, design-column identity, and (for
/// named outputs) scientific semantics.
pub struct ScalarCohortBuilder {
    subjects: Vec<crate::group::Subject>,
    estimand: crate::group::Estimand,
    features: crate::dataset::FeatureAxis,
    admission: crate::group::Admission,
    effects: Vec<f64>,
    variance: Option<Vec<f64>>,
    origins: Vec<crate::group::VarianceOrigin>,
    fits: Vec<crate::group::FitReceipt>,
    equivalents: std::collections::BTreeMap<usize, (Vec<crate::group::ContrastColumn>, String)>,
    next: usize,
}
impl ScalarCohortBuilder {
    pub fn new(
        subjects: Vec<crate::group::Subject>,
        estimand: crate::group::Estimand,
        features: crate::dataset::FeatureAxis,
        admission: crate::group::Admission,
        with_variance: bool,
        budget: usize,
    ) -> crate::group::Result<Self> {
        let count = subjects
            .len()
            .checked_mul(features.axis().len())
            .ok_or(crate::group::Error::Budget)?;
        let bytes = count
            .checked_mul(if with_variance { 16 } else { 8 })
            .ok_or(crate::group::Error::Budget)?;
        if count == 0 || estimand.id.trim().is_empty() {
            return Err(crate::group::Error::Invalid("empty scalar cohort"));
        }
        if bytes > budget {
            return Err(crate::group::Error::Budget);
        }
        Ok(Self {
            subjects,
            estimand,
            features,
            admission,
            effects: vec![0.; count],
            variance: with_variance.then(|| vec![0.; count]),
            origins: Vec::new(),
            fits: Vec::new(),
            equivalents: Default::default(),
            next: 0,
        })
    }
    /// Excludes semantic metadata and provider-private scratch. Reserve this in
    /// addition to the cohort executor's own budget while the collector lives.
    pub fn numeric_bytes(&self) -> usize {
        8 * (self.effects.len() + self.variance.as_ref().map_or(0, Vec::len))
    }
    /// Explicitly admit an alternative implementation of the same scientific
    /// contrast. The fitted weights must match the supplied column contract.
    /// The caller supplies the evidence for equivalence, for example a change
    /// in design scaling with a compensating contrast coefficient.
    pub fn admit_equivalent_contrast(
        &mut self,
        index: usize,
        mut columns: Vec<crate::group::ContrastColumn>,
        evidence: impl Into<String>,
    ) -> crate::group::Result<()> {
        let evidence = evidence.into();
        if index == 0
            || index < self.next
            || index >= self.subjects.len()
            || columns.is_empty()
            || evidence.trim().is_empty()
            || self.equivalents.contains_key(&index)
        {
            return Err(crate::group::Error::Invalid(
                "invalid equivalent contrast admission",
            ));
        }
        columns.sort_by(|a, b| a.id.cmp(&b.id));
        self.equivalents.insert(index, (columns, evidence));
        Ok(())
    }

    pub fn push(&mut self, index: usize, output: &SubjectOutput) -> crate::group::Result<()> {
        self.push_inner(index, output, None, None)
    }

    /// Use the same named request that produced this result. The exact fitted
    /// numerical weights are checked before accepting its semantic metadata.
    pub fn push_compiled(
        &mut self,
        index: usize,
        output: &SubjectOutput,
        compiled: &crate::outputs::CompiledOutput,
    ) -> crate::group::Result<()> {
        if compiled.subject_id() != output.subject_id()
            || compiled.design_columns().columns() != output.design_columns().columns()
            || output.estimands().ids() != compiled.output().estimands().ids()
            || output.estimands().weights() != compiled.output().estimands().weights()
        {
            return Err(crate::group::Error::Invalid(
                "compiled contrast differs from fitted output",
            ));
        }
        let resolved = compiled
            .resolved_estimands()
            .iter()
            .find(|e| e.semantics().id() == self.estimand.id)
            .ok_or(crate::group::Error::Invalid("named scalar estimand absent"))?;
        let s = resolved.semantics();
        self.push_inner(
            index,
            output,
            Some(crate::group::ContrastSemantics {
                label: s.label().into(),
                unit: s.unit().into(),
                coding: s.coding().into(),
                normalization: s.normalization().into(),
                run_aggregation: s.run_aggregation().into(),
                semantic_version: s.semantic_version().into(),
            }),
            Some(compiled.model_id()),
        )
    }

    fn push_inner(
        &mut self,
        index: usize,
        output: &SubjectOutput,
        semantics: Option<crate::group::ContrastSemantics>,
        model_id: Option<&str>,
    ) -> crate::group::Result<()> {
        use crate::group::{
            ContrastColumn, DegreesOfFreedom, FirstLevelProvenance, FitReceipt, VarianceOrigin,
        };
        use fmri_reg::output::SummaryView;
        if index != self.next
            || index >= self.subjects.len()
            || self.subjects[index].observation.as_str() != output.subject_id()
        {
            return Err(crate::group::Error::Invalid(
                "scalar subject order/identity",
            ));
        }
        self.features
            .space()
            .assert_compatible(output.features().space())?;
        let row = output
            .estimands()
            .ids()
            .iter()
            .position(|id| id == &self.estimand.id)
            .ok_or(crate::group::Error::Invalid(
                "requested scalar estimand absent",
            ))?;
        let mut columns = output
            .design_columns()
            .columns()
            .iter()
            .zip(output.estimands().weights().row(row))
            .filter(|(_, weight)| **weight != 0.)
            .map(|(column, &weight)| ContrastColumn {
                id: column.id().into(),
                unit: column.unit().into(),
                coding: column.coding().into(),
                weight,
            })
            .collect::<Vec<_>>();
        columns.sort_by(|a, b| a.id.cmp(&b.id));
        if semantics
            .as_ref()
            .is_some_and(|s| s.unit != self.estimand.units)
        {
            return Err(crate::group::Error::Invalid(
                "first-level and cohort estimand units differ",
            ));
        }
        let alternative = self.equivalents.get(&index);
        if let Some(reference) = self.fits.first().and_then(|f| f.provenance.as_ref()) {
            let expected = alternative.map_or(&reference.contrast_columns, |(columns, _)| columns);
            if &columns != expected || semantics != reference.semantics {
                return Err(crate::group::Error::Invalid(
                    "incompatible first-level estimand binding",
                ));
            }
        }
        let nf = self.features.axis().len();
        let mut next_feature = 0;
        for (range, summary) in output.blocks() {
            if range.start != next_feature
                || range.end > nf
                || summary.estimates().ncols() != range.len()
            {
                return Err(crate::group::Error::Invalid("scalar summary feature order"));
            }
            if summary.estimand_ids() != output.estimands().ids() {
                return Err(crate::group::Error::Invalid(
                    "summary estimand binding mismatch",
                ));
            }
            if summary.residual_df() != output.receipt().residual_df {
                return Err(crate::group::Error::Invalid("summary df receipt mismatch"));
            }
            for (j, feature) in range.clone().enumerate() {
                let effect = summary.estimates()[(row, j)];
                if !effect.is_finite() {
                    return Err(crate::group::Error::Invalid("nonfinite first-level effect"));
                }
                self.effects[index * nf + feature] = effect;
                if let Some(variance) = self.variance.as_mut() {
                    let v = match summary.as_view() {
                        SummaryView::Marginal(v) => v.variance(row, j)?,
                        SummaryView::Joint(v) => v.variance(row, j)?,
                        SummaryView::Estimates(_) => {
                            return Err(crate::group::Error::Invalid("variance was not requested"))
                        }
                    };
                    variance[index * nf + feature] = v;
                }
            }
            next_feature = range.end;
        }
        if next_feature != nf {
            return Err(crate::group::Error::Invalid("incomplete subject summary"));
        }
        if self.variance.is_some() {
            self.origins.push(VarianceOrigin::Estimated {
                df: DegreesOfFreedom::Scalar(output.receipt().residual_df as f64),
                method: if output.receipt().compcor.is_some() {
                    "first-level residual scale conditional on data-derived CompCor"
                } else {
                    "first-level explicit residual scale"
                }
                .into(),
                approximate: output.receipt().estimated_noise || output.receipt().compcor.is_some(),
            });
        }
        let receipt = output.receipt();
        let (runs, fit_rows, noise_rows, gaps) = selection_provenance(&receipt.noise_policy);
        let provenance = FirstLevelProvenance {
            source_version: receipt.source_version.clone(),
            verified_source_sha256: receipt.verified_source_sha256.clone(),
            estimand_id: self.estimand.id.clone(),
            contrast_columns: columns,
            contrast_equivalence: alternative.map(|(_, evidence)| evidence.clone()),
            semantics,
            model_id: model_id.map(str::to_owned),
            rank_tolerance: receipt.rank_tolerance,
            matrix_backend: format!("{:?}", receipt.backend),
            observation_ids: receipt
                .original_observations
                .iter()
                .map(|id| id.as_str().to_owned())
                .collect(),
            run_lengths: runs,
            fit_rows,
            noise_rows,
            gaps,
            rank: receipt.rank,
            residual_df: receipt.residual_df,
        };
        let mut noise = format!(
            "{:?}; coefficients={:?}; selected noise diagnostics={:?}",
            receipt.noise_policy, receipt.noise_coefficients, receipt.selected_noise_diagnostics
        );
        if let Some(compcor) = &receipt.compcor {
            let ranks: Vec<_> = compcor.runs.iter().map(|run| run.effective_rank).collect();
            use std::fmt::Write;
            write!(
                noise,
                "; CompCor={:?}; requested rank={}; run ranks={ranks:?}; inputs={}",
                compcor.method, compcor.requested_rank, compcor.input_sha256,
            )
            .expect("writing to a String is infallible");
            if let Some(selection) = &compcor.rank_selection {
                write!(
                    noise,
                    "; selected rank={}; rank scoring inputs={}",
                    selection.chosen_rank, selection.scoring_sha256,
                )
                .expect("writing to a String is infallible");
            }
        }
        self.fits.push(FitReceipt {
            model: format!(
                "session:{}:generation:{}",
                output.receipt().source_version,
                output.receipt().model_generation
            ),
            noise,
            selection: if provenance.fit_rows.is_some() {
                "explicit retained original observations".into()
            } else {
                "all declared loaded observations, in exact order".into()
            },
            provenance: Some(provenance),
        });
        self.next += 1;
        Ok(())
    }
    pub fn finish(self) -> crate::group::Result<crate::group::IndependentCohort> {
        use crate::dataset::{
            Assay, AssayAnnotations, Axis, FmriFrame, Metadata, NumericBlock, SourceSpec, Values,
        };
        if self.next != self.subjects.len() {
            return Err(crate::group::Error::Invalid("incomplete cohort"));
        }
        let ids = self
            .subjects
            .iter()
            .map(|s| s.observation.clone())
            .collect::<Vec<_>>();
        let shape = [self.subjects.len(), self.features.axis().len()];
        let assay = |name: &str, values: Vec<f64>| {
            Assay::new(
                name,
                SourceSpec::memory(NumericBlock::new(shape, Values::F64(values))?),
                ids.clone(),
                self.features.axis().ids().to_vec(),
                AssayAnnotations::default(),
            )
        };
        let mut assays = vec![assay("effect", self.effects)?];
        let uncertainty = if let Some(v) = self.variance {
            assays.push(assay("variance", v)?);
            Some(("variance".into(), self.origins))
        } else {
            None
        };
        let frame = FmriFrame::new(
            Axis::new(ids, Vec::new())?,
            self.features,
            assays,
            "effect",
            Metadata::new(),
        )?;
        crate::group::IndependentCohort::new(
            frame,
            self.subjects,
            self.estimand,
            "effect".into(),
            uncertainty,
            self.fits,
            self.admission,
        )
    }
}

type SelectionProvenance = (
    Option<Vec<usize>>,
    Option<Vec<usize>>,
    Option<Vec<usize>>,
    Option<String>,
);

fn selection_provenance(policy: &crate::session::NoisePolicy) -> SelectionProvenance {
    use crate::session::{NoisePolicy, SelectedNoise};
    use fmri_noise::GapPolicy;
    let gap_name = |gap| match gap {
        GapPolicy::Preserve => "preserve".to_owned(),
        GapPolicy::Restart => "restart".to_owned(),
    };
    match policy {
        NoisePolicy::Ols => (None, None, None, None),
        NoisePolicy::FixedAr { run_lengths, .. } => (Some(run_lengths.clone()), None, None, None),
        NoisePolicy::EstimateAr {
            run_lengths,
            noise_valid,
            ..
        } => (
            Some(run_lengths.clone()),
            None,
            noise_valid.as_ref().map(|mask| {
                mask.iter()
                    .enumerate()
                    .filter_map(|(i, &b)| b.then_some(i))
                    .collect()
            }),
            None,
        ),
        NoisePolicy::Selected { selection, noise } => {
            let (estimation, gaps) = match noise {
                SelectedNoise::Ols => (None, None),
                SelectedNoise::FixedAr { gaps, .. } => (None, Some(gap_name(*gaps))),
                SelectedNoise::EstimateAr {
                    noise_rows, gaps, ..
                } => (
                    Some(
                        noise_rows
                            .as_ref()
                            .unwrap_or(selection)
                            .retained_indices()
                            .to_vec(),
                    ),
                    Some(gap_name(*gaps)),
                ),
            };
            (
                Some(selection.original_run_lengths().to_vec()),
                Some(selection.retained_indices().to_vec()),
                estimation,
                gaps,
            )
        }
    }
}
