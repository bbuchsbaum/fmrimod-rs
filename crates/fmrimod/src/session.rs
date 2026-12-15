//! Resident single-subject first-level sessions.
//!
//! Budgets in this module bound documented numeric allocations only.  They do
//! not account for allocator overhead or scratch allocated inside a matrix
//! backend / decomposition implementation.

use std::{error::Error, fmt, ops::Range, sync::Arc};

use ndarray::{Array2, Axis, CowArray, Ix2};

use crate::{
    confounds::{CompCorModel, CompCorReceipt},
    dataset::{
        ArrayReader, ExecutionContext, FeatureAxis, MemoryBudget, ObservationId, ReadSelection,
        Values,
    },
    outputs::DesignColumns,
};
use fmri_noise::{
    selected_estimation::{SelectedAr1Estimator, SelectedArDiagnostics},
    ArDiagnostics, ArPlan, ArStart, GapPolicy, ObservationSelection, Pooling, SelectedArPlan,
};
use fmri_reg::selected_estimation::{estimate_selected_ar_parameters, SelectedArOptions};
use fmri_reg::{
    output::{EstimandSet, OutputSpec, RetainedFit, Summary, SummaryView, TMapSample, Uncertainty},
    ArOptions, FitError, GlsModel, LinearModel, MatrixBackend,
};

pub type Result<T> = std::result::Result<T, SessionError>;

#[derive(Debug)]
pub enum SessionError {
    Invalid(&'static str),
    Budget { required: usize, budget: usize },
    Overflow,
    Dataset(fmri_data::FmriDatasetError),
    Noise(fmri_noise::NoiseError),
    Fit(FitError),
}
impl fmt::Display for SessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => write!(f, "invalid session input: {message}"),
            Self::Budget { required, budget } => write!(
                f,
                "numeric allocation budget exceeded: required {required}, budget {budget}"
            ),
            Self::Overflow => write!(f, "numeric allocation size overflow"),
            Self::Dataset(error) => error.fmt(f),
            Self::Noise(error) => error.fmt(f),
            Self::Fit(error) => error.fmt(f),
        }
    }
}
impl Error for SessionError {}
impl From<fmri_data::FmriDatasetError> for SessionError {
    fn from(x: fmri_data::FmriDatasetError) -> Self {
        Self::Dataset(x)
    }
}
impl From<fmri_noise::NoiseError> for SessionError {
    fn from(x: fmri_noise::NoiseError) -> Self {
        Self::Noise(x)
    }
}
impl From<FitError> for SessionError {
    fn from(x: FitError) -> Self {
        Self::Fit(x)
    }
}

fn bytes(values: usize) -> Result<usize> {
    values
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or(SessionError::Overflow)
}
fn add(left: usize, right: usize) -> Result<usize> {
    left.checked_add(right).ok_or(SessionError::Overflow)
}
fn mul(left: usize, right: usize) -> Result<usize> {
    left.checked_mul(right).ok_or(SessionError::Overflow)
}

/// Immutable, f64 resident data and alignment metadata for one subject.
#[derive(Debug)]
pub struct LoadedSubject {
    data: Array2<f64>,
    observation_ids: Vec<ObservationId>,
    features: Arc<FeatureAxis>,
    subject_id: String,
    source_version: String,
    pub(crate) verified_source_sha256: Option<String>,
    reads: usize,
}
impl LoadedSubject {
    pub fn from_reader(
        reader: &mut dyn ArrayReader,
        observation_ids: Vec<ObservationId>,
        features: FeatureAxis,
        subject_id: impl Into<String>,
        source_version: impl Into<String>,
        working_budget: usize,
    ) -> Result<Self> {
        let subject_id = subject_id.into();
        let source_version = source_version.into();
        if subject_id.is_empty() || source_version.is_empty() {
            return Err(SessionError::Invalid(
                "subject ID and source version must not be empty",
            ));
        }
        if reader.dtype() != fmri_data::DType::F64 {
            return Err(SessionError::Invalid(
                "f32 input requires explicit external conversion to f64",
            ));
        }
        let shape = reader.shape();
        if shape[0] == 0
            || shape[1] == 0
            || observation_ids.len() != shape[0]
            || features.axis().ids().len() != shape[1]
        {
            return Err(SessionError::Invalid(
                "resident data and axes have incompatible dimensions",
            ));
        }
        let mut seen = std::collections::HashSet::with_capacity(observation_ids.len());
        if observation_ids.iter().any(|id| !seen.insert(id.as_str())) {
            return Err(SessionError::Invalid("duplicate observation ID"));
        }
        let context = ExecutionContext::new(MemoryBudget::new(working_budget));
        let block = context.read(reader, &ReadSelection::all(shape)?)?;
        let shape = block.shape();
        let values = match block.into_values() {
            Values::F64(values) => values,
            Values::F32(_) => {
                return Err(SessionError::Invalid("reader changed dtype during read"))
            }
        };
        let data = Array2::from_shape_vec((shape[0], shape[1]), values)
            .map_err(|_| SessionError::Invalid("resident data shape"))?;
        Self::from_parts(
            data,
            observation_ids,
            features,
            subject_id,
            source_version,
            1,
        )
    }
    pub fn from_f64(
        data: Array2<f64>,
        observation_ids: Vec<ObservationId>,
        features: FeatureAxis,
        subject_id: impl Into<String>,
        source_version: impl Into<String>,
    ) -> Result<Self> {
        // Caller-owned arrays may retain an oversized backing allocation after
        // slicing. Canonicalize only this constructor; the reader path already
        // moves a compact row-major Vec and must not double its load budget.
        let data = data.as_standard_layout().into_owned();
        Self::from_parts(
            data,
            observation_ids,
            features,
            subject_id.into(),
            source_version.into(),
            0,
        )
    }
    fn from_parts(
        data: Array2<f64>,
        observation_ids: Vec<ObservationId>,
        features: FeatureAxis,
        subject_id: String,
        source_version: String,
        reads: usize,
    ) -> Result<Self> {
        if subject_id.is_empty()
            || source_version.is_empty()
            || data.nrows() == 0
            || data.ncols() == 0
            || observation_ids.len() != data.nrows()
            || features.axis().ids().len() != data.ncols()
        {
            return Err(SessionError::Invalid(
                "resident data and axes have incompatible dimensions",
            ));
        }
        let mut seen = std::collections::HashSet::with_capacity(observation_ids.len());
        if observation_ids.iter().any(|id| !seen.insert(id.as_str())) {
            return Err(SessionError::Invalid("duplicate observation ID"));
        }
        Ok(Self {
            data,
            observation_ids,
            features: Arc::new(features),
            subject_id,
            source_version,
            verified_source_sha256: None,
            reads,
        })
    }
    pub fn data(&self) -> ndarray::ArrayView2<'_, f64> {
        self.data.view()
    }
    pub fn observation_ids(&self) -> &[ObservationId] {
        &self.observation_ids
    }
    pub fn features(&self) -> &FeatureAxis {
        &self.features
    }
    pub fn subject_id(&self) -> &str {
        &self.subject_id
    }
    pub fn source_version(&self) -> &str {
        &self.source_version
    }
    pub(crate) fn verified_source_sha256(&self) -> Option<&str> {
        self.verified_source_sha256.as_deref()
    }
    pub fn data_bytes(&self) -> usize {
        self.data.len() * 8
    }
    pub fn read_count(&self) -> usize {
        self.reads
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum NoisePolicy {
    Ols,
    FixedAr {
        run_lengths: Vec<usize>,
        coefficients: Vec<Vec<f64>>,
        startup: ArStart,
        resets: Vec<usize>,
    },
    EstimateAr {
        run_lengths: Vec<usize>,
        noise_valid: Option<Vec<bool>>,
        order: usize,
        correction_max_lag: usize,
        pooling: Pooling,
        startup: ArStart,
        feature_indices: Vec<usize>,
    },
    /// Fit only retained original rows. Fit and noise-estimation row sets are
    /// explicit, and neither changes the original acquisition order.
    Selected {
        selection: ObservationSelection,
        noise: SelectedNoise,
    },
}

/// Correlation model for an explicitly selected regression objective.
#[derive(Clone, Debug, PartialEq)]
pub enum SelectedNoise {
    Ols,
    FixedAr {
        coefficients: Vec<Vec<f64>>,
        startup: ArStart,
        gaps: GapPolicy,
    },
    /// Stationary feasible GLS. `noise_rows = None` estimates noise on the
    /// fit rows. A separate selection must be a subset of those rows.
    EstimateAr {
        noise_rows: Option<ObservationSelection>,
        order: usize,
        correction_max_lag: usize,
        pooling: Pooling,
        gaps: GapPolicy,
        feature_indices: Vec<usize>,
    },
}

impl NoisePolicy {
    fn selection(&self) -> Option<&ObservationSelection> {
        match self {
            Self::Selected { selection, .. } => Some(selection),
            _ => None,
        }
    }

    pub(crate) fn estimates_noise(&self) -> bool {
        matches!(
            self,
            Self::EstimateAr { .. }
                | Self::Selected {
                    noise: SelectedNoise::EstimateAr { .. },
                    ..
                }
        )
    }

    fn whitening(&self) -> bool {
        !matches!(
            self,
            Self::Ols
                | Self::Selected {
                    noise: SelectedNoise::Ols,
                    ..
                }
        )
    }

    pub(crate) fn data_copies(&self) -> usize {
        1 + usize::from(self.whitening()) + usize::from(self.selection().is_some())
    }

    pub(crate) fn validate_shape(&self, shape: [usize; 2]) -> Result<()> {
        let runs = match self {
            NoisePolicy::Ols => return Ok(()),
            NoisePolicy::Selected { .. } => return self.validate_selection(shape[0], shape[1]),
            NoisePolicy::FixedAr { run_lengths, .. }
            | NoisePolicy::EstimateAr { run_lengths, .. } => run_lengths,
        };
        if runs.contains(&0) || runs.iter().try_fold(0usize, |a, b| add(a, *b))? != shape[0] {
            return Err(SessionError::Invalid(
                "noise runs must partition observations",
            ));
        }
        match self {
            NoisePolicy::FixedAr {
                coefficients,
                resets,
                ..
            } => {
                if coefficients.len() != runs.len()
                    || coefficients
                        .iter()
                        .any(|c| c.iter().any(|v| !v.is_finite()))
                    || resets.iter().any(|r| *r >= shape[0])
                {
                    return Err(SessionError::Invalid("fixed AR coefficients or resets"));
                }
            }
            NoisePolicy::EstimateAr {
                noise_valid,
                feature_indices,
                order,
                correction_max_lag,
                ..
            } => {
                let mut ids = std::collections::HashSet::new();
                if *order == 0
                    || *correction_max_lag < *order
                    || noise_valid.as_ref().is_some_and(|v| v.len() != shape[0])
                    || feature_indices.is_empty()
                    || feature_indices
                        .iter()
                        .any(|i| *i >= shape[1] || !ids.insert(i))
                {
                    return Err(SessionError::Invalid(
                        "estimated AR policy or feature sample",
                    ));
                }
            }
            NoisePolicy::Ols | NoisePolicy::Selected { .. } => {}
        }
        Ok(())
    }

    fn validate_selection(&self, n: usize, nf: usize) -> Result<()> {
        let Self::Selected { selection, noise } = self else {
            return Ok(());
        };
        if selection.original_observations() != n {
            return Err(SessionError::Invalid(
                "selection does not bind the original observation axis",
            ));
        }
        match noise {
            SelectedNoise::Ols => Ok(()),
            SelectedNoise::FixedAr { coefficients, .. } => {
                if coefficients.len() != selection.original_run_lengths().len()
                    || coefficients.iter().flatten().any(|v| !v.is_finite())
                {
                    return Err(SessionError::Invalid("selected AR coefficients or runs"));
                }
                Ok(())
            }
            SelectedNoise::EstimateAr {
                noise_rows,
                order,
                correction_max_lag,
                feature_indices,
                ..
            } => {
                if noise_rows.as_ref().is_some_and(|rows| {
                    rows.original_run_lengths() != selection.original_run_lengths()
                        || rows
                            .retained_indices()
                            .iter()
                            .any(|i| selection.retained_indices().binary_search(i).is_err())
                }) {
                    return Err(SessionError::Invalid(
                        "noise rows must be a subset of fit rows on the same runs",
                    ));
                }
                let mut seen = std::collections::HashSet::new();
                if *order == 0
                    || *correction_max_lag < *order
                    || *correction_max_lag >= n
                    || feature_indices.is_empty()
                    || feature_indices.iter().any(|&i| i >= nf || !seen.insert(i))
                {
                    return Err(SessionError::Invalid(
                        "selected AR lag budget or representative features",
                    ));
                }
                Ok(())
            }
        }
    }
}

#[derive(Debug)]
pub struct ModelSpec {
    pub design: Array2<f64>,
    pub observation_ids: Vec<ObservationId>,
    pub columns: DesignColumns,
    pub noise: NoisePolicy,
    pub tolerance: f64,
    pub backend: MatrixBackend,
}
impl Clone for ModelSpec {
    fn clone(&self) -> Self {
        Self {
            design: self.design.to_owned(),
            observation_ids: self.observation_ids.clone(),
            columns: self.columns.clone(),
            noise: self.noise.clone(),
            tolerance: self.tolerance,
            backend: self.backend,
        }
    }
}
impl ModelSpec {
    /// Inspect a selected design and its contrast geometry without accessing voxels.
    /// For estimated AR the factors are provisional and use the unwhitened design.
    pub fn inspect_design(
        &self,
        estimands: &EstimandSet,
        budget: MemoryBudget,
    ) -> Result<DesignDiagnostics> {
        self.validate_metadata(&self.observation_ids)?;
        let mut seen = std::collections::HashSet::new();
        if self
            .observation_ids
            .iter()
            .any(|id| !seen.insert(id.as_str()))
        {
            return Err(SessionError::Invalid("duplicate observation ID"));
        }
        // Voxel bounds are unknown at design inspection. Check the other
        // selection constraints, including the original time axis.
        self.noise
            .validate_shape([self.design.nrows(), usize::MAX])?;
        if estimands.weights().ncols() != self.design.ncols() {
            return Err(SessionError::Invalid("output weights do not match design"));
        }
        let provisional = self.noise.estimates_noise();
        let required = if provisional {
            let rows = self
                .noise
                .selection()
                .map_or(self.design.nrows(), |selection| {
                    selection.retained_indices().len()
                });
            let columns = self.design.ncols();
            let resident = linear_resident_values(rows, columns)?;
            let prepare = linear_preparation_values(rows, columns)?;
            let selected = if self.noise.selection().is_some() {
                mul(rows, columns)?
            } else {
                0
            };
            bytes(add(add(resident, prepare)?, selected)?)?
        } else {
            preparation_bytes(self)?
        };
        budget.check(required)?;
        let model = build_model(None, self)?;
        let (rank, residual_df) = match &model {
            PreparedModel::Ols(m) => (m.rank(), m.residual_df()),
            PreparedModel::Ar(m) => (m.rank(), m.residual_df()),
            PreparedModel::SelectedAr(m, ..) => (m.rank(), m.residual_df()),
        };
        let contrasts = estimands
            .ids()
            .iter()
            .zip(estimands.weights().rows())
            .map(|(id, row)| {
                let factor = match &model {
                    PreparedModel::Ols(m) => m.estimand_variance_factor(row),
                    PreparedModel::Ar(m) => m.estimand_variance_factor(row),
                    PreparedModel::SelectedAr(m, ..) => m.estimand_variance_factor(row),
                };
                let variance_factor = match factor {
                    Ok(factor) => Some(factor),
                    Err(FitError::NotEstimable) => None,
                    Err(error) => return Err(error),
                };
                Ok(ContrastDiagnostic {
                    id: id.clone(),
                    variance_factor,
                })
            })
            .collect::<std::result::Result<Vec<_>, FitError>>()?;
        Ok(DesignDiagnostics {
            rank,
            residual_df,
            provisional,
            contrasts,
        })
    }

    pub(crate) fn validate_metadata(&self, rows: &[ObservationId]) -> Result<()> {
        if self.design.nrows() != rows.len()
            || self.observation_ids != rows
            || self.columns.len() != self.design.ncols()
        {
            return Err(SessionError::Invalid(
                "design, columns, or observation IDs do not match subject",
            ));
        }
        let finite = match self.noise.selection() {
            Some(selection) => {
                selection.original_observations() == rows.len()
                    && selection
                        .retained_indices()
                        .iter()
                        .all(|&i| self.design.row(i).iter().all(|x| x.is_finite()))
            }
            None => self.design.iter().all(|x| x.is_finite()),
        };
        if self.design.ncols() == 0 || !finite {
            return Err(SessionError::Invalid("empty or nonfinite design"));
        }
        if !self.tolerance.is_finite() || self.tolerance <= 0. || self.tolerance >= 1. {
            return Err(SessionError::Invalid("invalid rank tolerance"));
        }
        Ok(())
    }

    #[cfg(feature = "nifti")]
    pub(crate) fn preparation_bytes(&self) -> Result<usize> {
        preparation_bytes(self)
    }
    #[cfg(feature = "nifti")]
    pub(crate) fn resident_bytes(&self) -> Result<usize> {
        resident_model_bytes(self)
    }
    #[cfg(feature = "nifti")]
    pub(crate) fn execution_bytes(
        &self,
        features: usize,
        output: &OutputSpec,
        block: usize,
    ) -> Result<usize> {
        if output.estimands().weights().ncols() != self.design.ncols() {
            return Err(SessionError::Invalid("output weights do not match design"));
        }
        let n = self.design.nrows();
        let p = self.design.ncols();
        let q = output.estimands().weights().nrows();
        let plan = output_preparation_bytes(n, p, q, output.uncertainty())?;
        let workspace =
            output_workspace_bytes(n, p, q, block, output.uncertainty(), self.noise.whitening())?;
        let workspace = add(workspace, selection_workspace_bytes(&self.noise, n, block)?)?;
        add(
            add(plan, workspace)?,
            add(
                output_retained_bytes(q, features, output.uncertainty())?,
                policy_receipt_bytes(&self.noise)?,
            )?,
        )
    }
    fn same_as(&self, other: &Self) -> bool {
        self.design.shape() == other.design.shape()
            && self
                .design
                .iter()
                .zip(&other.design)
                .all(|(a, b)| a.to_bits() == b.to_bits())
            && self.observation_ids == other.observation_ids
            && self.columns.columns() == other.columns.columns()
            && self.noise == other.noise
            && self.tolerance.to_bits() == other.tolerance.to_bits()
            && self.backend == other.backend
    }
}

#[derive(Debug)]
pub struct DesignDiagnostics {
    pub rank: usize,
    pub residual_df: usize,
    pub provisional: bool,
    pub contrasts: Vec<ContrastDiagnostic>,
}

#[derive(Debug)]
pub struct ContrastDiagnostic {
    pub id: String,
    /// `None` when the contrast is outside the numerical row space.
    pub variance_factor: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreparationCounts {
    pub prepared: usize,
    pub reused: usize,
}
#[derive(Debug, Clone)]
pub struct PreparationReceipt {
    pub source_version: String,
    pub verified_source_sha256: Option<String>,
    pub model_generation: usize,
    pub estimated_noise: bool,
    pub conditional_noise: bool,
    /// Data-derived nuisance regressors. Inference is conditional on these columns.
    pub compcor: Option<Arc<CompCorReceipt>>,
    pub rank: usize,
    pub residual_df: usize,
    pub rank_tolerance: f64,
    pub backend: MatrixBackend,
    pub noise_coefficients: Option<Vec<Vec<f64>>>,
    pub noise_diagnostics: Option<Vec<ArDiagnostics>>,
    pub original_observations: Arc<[ObservationId]>,
    pub noise_policy: Arc<NoisePolicy>,
    pub selected_noise_diagnostics: Option<Arc<SelectedArDiagnostics>>,
}
#[derive(Debug, Clone)]
pub enum PrepareStatus {
    Prepared(PreparationReceipt),
    Reused(PreparationReceipt),
}
impl PrepareStatus {
    pub fn receipt(&self) -> &PreparationReceipt {
        match self {
            Self::Prepared(x) | Self::Reused(x) => x,
        }
    }
}

enum PreparedModel {
    Ols(LinearModel),
    Ar(GlsModel<ArPlan>),
    SelectedAr(
        GlsModel<SelectedArPlan>,
        Vec<Vec<f64>>,
        Option<Arc<SelectedArDiagnostics>>,
    ),
}

/// One resident subject plus at most one prepared model.  A failed preparation
/// leaves the previous model intact.
pub struct SubjectSession {
    subject: LoadedSubject,
    cached: Option<(ModelSpec, PreparedModel, PreparationReceipt)>,
    counts: PreparationCounts,
    generation: usize,
    retained: Vec<(Range<usize>, RetainedFit)>,
}
/// Prepared state without resident time series. Reattachment requires exact
/// source version, subject/observation identity, feature geometry and shape.
/// A version is the caller's immutable-content assertion, not an automatic hash.
pub struct DetachedSession {
    shape: [usize; 2],
    observation_ids: Vec<ObservationId>,
    features: Arc<FeatureAxis>,
    subject_id: String,
    source_version: String,
    verified_source_sha256: Option<String>,
    cached: Option<(ModelSpec, PreparedModel, PreparationReceipt)>,
    counts: PreparationCounts,
    generation: usize,
    retained: Vec<(Range<usize>, RetainedFit)>,
}
impl DetachedSession {
    #[cfg(feature = "nifti")]
    pub(crate) fn matches_model(&self, spec: &ModelSpec) -> bool {
        self.cached
            .as_ref()
            .is_some_and(|(old, _, receipt)| old.same_as(spec) && receipt.compcor.is_none())
    }

    pub fn resident_numeric_bytes(&self) -> Result<usize> {
        add(
            self.cached
                .as_ref()
                .map_or(Ok(0), |(s, _, _)| resident_model_bytes(s))?,
            self.retained.iter().map(|(_, f)| f.numeric_bytes()).sum(),
        )
    }
    pub fn preparation_counts(&self) -> PreparationCounts {
        self.counts
    }
    /// Bytes for outputs from retained coefficients/scales; no time series needed.
    pub fn run_required_bytes(
        &self,
        output: &OutputSpec,
        block: usize,
        owned: bool,
    ) -> Result<usize> {
        let (spec, _, receipt) = self
            .cached
            .as_ref()
            .ok_or(SessionError::Invalid("model has not been prepared"))?;
        if self.retained.is_empty() || block == 0 {
            return Err(SessionError::Invalid(
                "detached execution requires retained fit and nonzero block",
            ));
        }
        let p = spec.design.ncols();
        if output.estimands().weights().ncols() != p {
            return Err(SessionError::Invalid(
                "output weights do not match prepared design",
            ));
        }
        let q = output.estimands().weights().nrows();
        let work = add(
            output_preparation_bytes(self.shape[0], p, q, output.uncertainty())?,
            output_retained_bytes(q, block.min(self.shape[1]), output.uncertainty())?,
        )?;
        if owned {
            add(
                work,
                add(
                    output_retained_bytes(q, self.shape[1], output.uncertainty())?,
                    receipt_numeric_bytes(receipt)?,
                )?,
            )
        } else {
            Ok(work)
        }
    }
    pub fn run_blocks(
        &self,
        output: &OutputSpec,
        block: usize,
        budget: usize,
        mut sink: impl for<'a, 'b> FnMut(Range<usize>, &SummaryView<'a, 'b>) -> Result<()>,
    ) -> Result<()> {
        let required = self.run_required_bytes(output, block, false)?;
        if required > budget {
            return Err(SessionError::Budget { required, budget });
        }
        summarize_retained(
            &self.cached.as_ref().unwrap().1,
            &self.retained,
            output,
            block,
            &mut sink,
        )
    }
    pub fn run_owned(
        &self,
        output: &OutputSpec,
        block: usize,
        budget: usize,
    ) -> Result<SubjectOutput> {
        let required = self.run_required_bytes(output, block, true)?;
        if required > budget {
            return Err(SessionError::Budget { required, budget });
        }
        let mut blocks = Vec::new();
        self.run_blocks(output, block, budget, |r, v| {
            blocks.push((r, v.to_owned()));
            Ok(())
        })?;
        Ok(SubjectOutput {
            subject_id: self.subject_id.clone(),
            features: Arc::clone(&self.features),
            blocks,
            receipt: self.cached.as_ref().unwrap().2.clone(),
            columns: self.cached.as_ref().unwrap().0.columns.clone(),
        })
    }
    #[cfg(feature = "nifti")]
    pub(crate) fn record_reuse(&mut self) {
        self.counts.reused += 1;
    }
    /// Prepare a replacement without consuming the last valid cache on failure.
    #[cfg(feature = "nifti")]
    pub(crate) fn replacement(&self, subject: LoadedSubject) -> Result<SubjectSession> {
        self.validate_attachment(&subject)?;
        let mut replacement = SubjectSession::new(subject);
        replacement.counts = self.counts;
        replacement.generation = self.generation;
        Ok(replacement)
    }
    fn validate_attachment(&self, subject: &LoadedSubject) -> Result<()> {
        if self.shape != [subject.data.nrows(), subject.data.ncols()]
            || self.observation_ids != subject.observation_ids
            || self.features.space() != subject.features.space()
            || self.subject_id != subject.subject_id
            || self.source_version != subject.source_version
            || self.verified_source_sha256 != subject.verified_source_sha256
        {
            return Err(SessionError::Invalid(
                "detached session source or axes changed",
            ));
        }
        Ok(())
    }
    pub fn attach(self, subject: LoadedSubject) -> Result<SubjectSession> {
        self.validate_attachment(&subject)?;
        Ok(SubjectSession {
            subject,
            cached: self.cached,
            counts: self.counts,
            generation: self.generation,
            retained: self.retained,
        })
    }
}
impl SubjectSession {
    #[cfg(feature = "nifti")]
    pub(crate) fn matches_model(&self, spec: &ModelSpec) -> bool {
        self.cached
            .as_ref()
            .is_some_and(|(old, _, receipt)| old.same_as(spec) && receipt.compcor.is_none())
    }

    pub fn new(subject: LoadedSubject) -> Self {
        Self {
            subject,
            cached: None,
            counts: PreparationCounts {
                prepared: 0,
                reused: 0,
            },
            generation: 0,
            retained: Vec::new(),
        }
    }
    /// Drop the time-series allocation while preserving prepared state. An
    /// optional retained coefficient cache survives, and remains model-bound.
    pub fn detach(self) -> DetachedSession {
        let LoadedSubject {
            data,
            observation_ids,
            features,
            subject_id,
            source_version,
            verified_source_sha256,
            ..
        } = self.subject;
        let shape = [data.nrows(), data.ncols()];
        drop(data);
        DetachedSession {
            shape,
            observation_ids,
            features,
            subject_id,
            source_version,
            verified_source_sha256,
            cached: self.cached,
            counts: self.counts,
            generation: self.generation,
            retained: self.retained,
        }
    }
    pub fn subject(&self) -> &LoadedSubject {
        &self.subject
    }
    pub fn data_bytes(&self) -> usize {
        self.subject.data_bytes()
    }
    pub fn preparation_counts(&self) -> PreparationCounts {
        self.counts
    }
    pub fn subject_id(&self) -> &str {
        self.subject.subject_id()
    }
    pub fn features(&self) -> &FeatureAxis {
        self.subject.features()
    }
    pub fn read_count(&self) -> usize {
        self.subject.read_count()
    }
    pub fn resident_numeric_bytes(&self) -> Result<usize> {
        add(
            add(self.data_bytes(), self.retained_numeric_bytes())?,
            self.cached
                .as_ref()
                .map_or(Ok(0), |(s, _, _)| resident_model_bytes(s))?,
        )
    }
    pub fn prepare(&mut self, spec: &ModelSpec, working_budget: usize) -> Result<PrepareStatus> {
        self.prepare_bound(spec, None, working_budget)
    }

    /// Prepare a design augmented with image-derived nuisance regressors.
    pub fn prepare_compcor(
        &mut self,
        model: &CompCorModel,
        working_budget: usize,
    ) -> Result<PrepareStatus> {
        let receipt = &model.receipt;
        if !receipt.matches_source(&self.subject) {
            return Err(SessionError::Invalid(
                "CompCor reference and analysis source identity differs",
            ));
        }
        self.prepare_bound(&model.spec, Some(receipt), working_budget)
    }

    fn prepare_bound(
        &mut self,
        spec: &ModelSpec,
        compcor: Option<&Arc<CompCorReceipt>>,
        working_budget: usize,
    ) -> Result<PrepareStatus> {
        validate_spec(&self.subject, spec)?;
        if let Some((old, _, receipt)) = &self.cached {
            if old.same_as(spec) && receipt.compcor.as_ref() == compcor {
                let required = receipt_numeric_bytes(receipt)?;
                if required > working_budget {
                    return Err(SessionError::Budget {
                        required,
                        budget: working_budget,
                    });
                }
                self.counts.reused += 1;
                return Ok(PrepareStatus::Reused(receipt.clone()));
            }
        }
        let old = self
            .cached
            .as_ref()
            .map_or(0, |(s, _, _)| resident_model_bytes(s).unwrap_or(usize::MAX));
        let required = add(
            add(old, self.retained_numeric_bytes())?,
            preparation_bytes(spec)?,
        )?;
        if required > working_budget {
            return Err(SessionError::Budget {
                required,
                budget: working_budget,
            });
        }
        let model = build_model(Some(&self.subject), spec)?;
        self.generation += 1;
        let mut receipt = model_receipt(&model, spec, &self.subject, self.generation);
        receipt.compcor = compcor.cloned();
        self.retained.clear();
        self.cached = Some((spec.clone(), model, receipt.clone()));
        self.counts.prepared += 1;
        Ok(PrepareStatus::Prepared(receipt))
    }
    /// Storage retained solely for future contrast edits, independent of OutputSpec.
    pub fn retained_numeric_bytes(&self) -> usize {
        self.retained.iter().map(|(_, f)| f.numeric_bytes()).sum()
    }
    pub fn clear_retained(&mut self) {
        self.retained.clear();
    }
    pub fn retention_required_bytes(&self, block_features: usize) -> Result<usize> {
        if block_features == 0 {
            return Err(SessionError::Invalid("zero block feature count"));
        }
        if !self.retained.is_empty() {
            return Ok(0);
        }
        let (spec, _, _) = self
            .cached
            .as_ref()
            .ok_or(SessionError::Invalid("model has not been prepared"))?;
        let p = spec.design.ncols();
        let v = self.subject.data.ncols();
        let rows = add(
            add(mul(spec.design.nrows(), spec.noise.data_copies())?, p)?,
            1,
        )?;
        add(
            bytes(mul(add(p, 1)?, v)?)?,
            bytes(mul(rows, block_features.min(v))?)?,
        )
    }
    /// Explicitly cache all coefficients plus scales. Default sessions retain
    /// neither. A successful model change invalidates this cache; failed model
    /// preparation leaves it intact. Repeating this call is a no-op.
    pub fn retain_for_edits(&mut self, block_features: usize, working_budget: usize) -> Result<()> {
        let required = self.retention_required_bytes(block_features)?;
        if required > working_budget {
            return Err(SessionError::Budget {
                required,
                budget: working_budget,
            });
        }
        if !self.retained.is_empty() {
            return Ok(());
        }
        let (spec, model, _) = self
            .cached
            .as_ref()
            .ok_or(SessionError::Invalid("model has not been prepared"))?;
        let v = self.subject.data.ncols();
        let capacity = block_features.min(v);
        let mut retained = Vec::new();
        macro_rules! fit_blocks {
            ($m:expr) => {{
                let mut workspace = $m.workspace(capacity)?;
                for start in (0..v).step_by(capacity) {
                    let range = start..(start + capacity).min(v);
                    let data = select_rows(
                        spec.noise.selection(),
                        self.subject.data.slice(ndarray::s![.., range.clone()]),
                    )?;
                    let fit = $m.fit_into(data.view(), &mut workspace)?;
                    retained.push((range, fit.retain_for_outputs()?));
                }
            }};
        }
        match model {
            PreparedModel::Ols(m) => fit_blocks!(m),
            PreparedModel::Ar(m) => fit_blocks!(m),
            PreparedModel::SelectedAr(m, ..) => fit_blocks!(m),
        }
        self.retained = retained;
        Ok(())
    }
    pub fn run_required_bytes(
        &self,
        output: &OutputSpec,
        block_features: usize,
        retain: bool,
    ) -> Result<usize> {
        if block_features == 0 {
            return Err(SessionError::Invalid("zero block feature count"));
        }
        let (spec, _, receipt) = self
            .cached
            .as_ref()
            .ok_or(SessionError::Invalid("model has not been prepared"))?;
        let n = self.subject.data.nrows();
        let p = spec.design.ncols();
        if output.estimands().weights().ncols() != p {
            return Err(SessionError::Invalid(
                "output weights do not match prepared design",
            ));
        }
        let q = output.estimands().weights().nrows();
        let plan = output_preparation_bytes(n, p, q, output.uncertainty())?;
        let workspace = if !self.retained.is_empty() {
            output_retained_bytes(
                q,
                block_features.min(self.subject.data.ncols()),
                output.uncertainty(),
            )?
        } else {
            add(
                output_workspace_bytes(
                    n,
                    p,
                    q,
                    block_features,
                    output.uncertainty(),
                    spec.noise.whitening(),
                )?,
                selection_workspace_bytes(&spec.noise, n, block_features)?,
            )?
        };
        let retained = if retain {
            add(
                output_retained_bytes(q, self.subject.data.ncols(), output.uncertainty())?,
                receipt_numeric_bytes(receipt)?,
            )?
        } else {
            0
        };
        add(add(plan, workspace)?, retained)
    }
    pub fn run_blocks(
        &self,
        output: &OutputSpec,
        block_features: usize,
        working_budget: usize,
        mut sink: impl for<'a, 'b> FnMut(Range<usize>, &SummaryView<'a, 'b>) -> Result<()>,
    ) -> Result<()> {
        let required = self.run_required_bytes(output, block_features, false)?;
        if required > working_budget {
            return Err(SessionError::Budget {
                required,
                budget: working_budget,
            });
        }
        let (spec, model, _) = self
            .cached
            .as_ref()
            .ok_or(SessionError::Invalid("model has not been prepared"))?;
        if !self.retained.is_empty() {
            return summarize_retained(model, &self.retained, output, block_features, &mut sink);
        }
        let data = self.subject.data.view();
        macro_rules! run {
            ($m:expr) => {{
                let plan = $m.prepare_outputs(output)?;
                let mut workspace = plan.workspace(block_features)?;
                for start in (0..data.ncols()).step_by(block_features) {
                    let end = (start + block_features).min(data.ncols());
                    let selected = select_rows(
                        spec.noise.selection(),
                        data.slice(ndarray::s![.., start..end]),
                    )?;
                    let view = plan.run_into(selected.view(), &mut workspace)?;
                    sink(start..end, &view)?;
                }
            }};
        }
        match model {
            PreparedModel::Ols(m) => run!(m),
            PreparedModel::Ar(m) => run!(m),
            PreparedModel::SelectedAr(m, ..) => run!(m),
        }
        Ok(())
    }
    pub fn run_owned(
        &self,
        output: &OutputSpec,
        block_features: usize,
        working_budget: usize,
    ) -> Result<SubjectOutput> {
        let required = self.run_required_bytes(output, block_features, true)?;
        if required > working_budget {
            return Err(SessionError::Budget {
                required,
                budget: working_budget,
            });
        }
        let (spec, _, receipt) = self
            .cached
            .as_ref()
            .ok_or(SessionError::Invalid("model has not been prepared"))?;
        let mut blocks = Vec::new();
        self.run_blocks(output, block_features, working_budget, |range, view| {
            blocks.push((range, view.to_owned()));
            Ok(())
        })?;
        Ok(SubjectOutput {
            subject_id: self.subject.subject_id.clone(),
            features: Arc::clone(&self.subject.features),
            blocks,
            receipt: receipt.clone(),
            columns: spec.columns.clone(),
        })
    }
}

fn summarize_retained(
    model: &PreparedModel,
    retained: &[(Range<usize>, RetainedFit)],
    output: &OutputSpec,
    block: usize,
    sink: &mut impl for<'a, 'b> FnMut(Range<usize>, &SummaryView<'a, 'b>) -> Result<()>,
) -> Result<()> {
    macro_rules! summarize {
        ($m:expr) => {{
            let plan = $m.prepare_outputs(output)?;
            for (global, fit) in retained {
                for start in (0..fit.features()).step_by(block) {
                    let end = (start + block).min(fit.features());
                    let summary = plan.summarize_retained(fit, start..end)?;
                    sink(global.start + start..global.start + end, &summary.as_view())?;
                }
            }
        }};
    }
    match model {
        PreparedModel::Ols(m) => summarize!(m),
        PreparedModel::Ar(m) => summarize!(m),
        PreparedModel::SelectedAr(m, ..) => summarize!(m),
    }
    Ok(())
}

fn model_receipt(
    model: &PreparedModel,
    spec: &ModelSpec,
    subject: &LoadedSubject,
    model_generation: usize,
) -> PreparationReceipt {
    let (rank, residual_df, coefficients, diagnostics, selected_diagnostics) = match model {
        PreparedModel::Ols(x) => (x.rank(), x.residual_df(), None, None, None),
        PreparedModel::Ar(x) => (
            x.rank(),
            x.residual_df(),
            Some(x.noise_plan().coefficients().to_vec()),
            x.noise_plan().diagnostics().map(<[_]>::to_vec),
            None,
        ),
        PreparedModel::SelectedAr(x, coefficients, diagnostics) => (
            x.rank(),
            x.residual_df(),
            Some(coefficients.clone()),
            None,
            diagnostics.clone(),
        ),
    };
    PreparationReceipt {
        source_version: subject.source_version.clone(),
        verified_source_sha256: subject.verified_source_sha256.clone(),
        model_generation,
        estimated_noise: spec.noise.estimates_noise(),
        conditional_noise: spec.noise.whitening(),
        compcor: None,
        rank,
        residual_df,
        rank_tolerance: spec.tolerance,
        backend: spec.backend,
        noise_coefficients: coefficients,
        noise_diagnostics: diagnostics,
        original_observations: spec.observation_ids.clone().into(),
        noise_policy: Arc::new(spec.noise.clone()),
        selected_noise_diagnostics: selected_diagnostics,
    }
}

fn validate_spec(subject: &LoadedSubject, spec: &ModelSpec) -> Result<()> {
    spec.validate_metadata(&subject.observation_ids)?;
    spec.noise
        .validate_shape([subject.data.nrows(), subject.data.ncols()])
}

fn select_rows<'a>(
    selection: Option<&ObservationSelection>,
    values: ndarray::ArrayView2<'a, f64>,
) -> Result<CowArray<'a, f64, Ix2>> {
    match selection {
        Some(rows) => Ok(CowArray::from(rows.select(values)?)),
        None => Ok(CowArray::from(values)),
    }
}

fn selection_workspace_bytes(noise: &NoisePolicy, n: usize, block: usize) -> Result<usize> {
    if noise.selection().is_some() {
        bytes(mul(n, block)?)
    } else {
        Ok(0)
    }
}

fn linear_preparation_values(n: usize, p: usize) -> Result<usize> {
    add(add(mul(2, mul(n, p)?)?, mul(p, p)?)?, p)
}

fn preparation_bytes(spec: &ModelSpec) -> Result<usize> {
    let (n, p) = spec.design.dim();
    let np = mul(n, p)?;
    let p2 = mul(p, p)?;
    // Conservative sum of explicitly visible arrays across preparation phases.
    // Exposed SVD outputs are included; decomposition-private work arrays,
    // allocator excess capacity, and semantic/index metadata are excluded.
    let mut values = linear_preparation_values(n, p)?;
    match &spec.noise {
        NoisePolicy::Ols => {}
        NoisePolicy::FixedAr { coefficients, .. } => {
            let ar = coefficients
                .iter()
                .try_fold(0, |sum, phi| add(sum, ar_temporary_values(phi.len())?))?;
            values = add(values, add(np, ar)?)?;
        }
        NoisePolicy::EstimateAr {
            run_lengths,
            order,
            correction_max_lag,
            feature_indices,
            ..
        } => {
            let k = feature_indices.len();
            let r = run_lengths.len();
            let l = add(*correction_max_lag, 1)?;
            let pp = add(p, 1)?;
            let parts = [
                np, // whitened design
                mul(r, ar_temporary_values(*order)?)?,
                add(mul(2, np)?, mul(2, p2)?)?, // live initial OLS model
                add(add(mul(3, mul(n, k)?)?, mul(p, k)?)?, k)?, // noise/fitted/residual
                add(mul(2, np)?, p)?,           // correction SVD input and exposed outputs
                np,                             // correction basis
                add(mul(4, mul(n, pp)?)?, mul(pp, pp)?)?, // bias_matrix temporaries
                add(mul(add(mul(2, r)?, 5)?, mul(l, l)?)?, mul(2, l)?)?,
                add(add(mul(p, k)?, k)?, mul(add(r, 4)?, l)?)?,
            ];
            for part in parts {
                values = add(values, part)?;
            }
        }
        NoisePolicy::Selected { selection, noise } => {
            values = add(values, np)?;
            match noise {
                SelectedNoise::Ols => {}
                SelectedNoise::FixedAr { coefficients, .. } => {
                    let scratch = coefficients
                        .iter()
                        .try_fold(0, |sum, phi| add(sum, ar_temporary_values(phi.len())?))?;
                    values = add(values, add(np, scratch)?)?;
                }
                SelectedNoise::EstimateAr {
                    noise_rows,
                    order,
                    correction_max_lag,
                    pooling,
                    feature_indices,
                    ..
                } => {
                    let nr = selection.original_run_lengths().len();
                    let ne = noise_rows
                        .as_ref()
                        .unwrap_or(selection)
                        .retained_indices()
                        .len();
                    let k = feature_indices.len();
                    let lag = add(*correction_max_lag, 1)?;
                    let dim = mul(lag, if *pooling == Pooling::Global { 1 } else { nr })?;
                    let rank = add(nr, p)?;
                    let parts = [
                        mul(8, np)?,
                        mul(3, p2)?,
                        // Selected representatives become residuals in place.
                        mul(ne, k)?,
                        SelectedAr1Estimator::residual_workspace_values(ne, p, k)
                            .ok_or(SessionError::Overflow)?,
                        ne, // centered residual scratch
                        mul(6, mul(ne, rank)?)?,
                        mul(4, mul(rank, rank)?)?,
                        mul(8, mul(dim, dim)?)?,
                        mul(8, dim)?,
                        mul(4, mul(ne, lag)?)?,
                        // Only the final fit-row plan is retained, already
                        // counted by resident_model_bytes.
                        mul(nr, ar_temporary_values(*order)?)?,
                    ];
                    for part in parts {
                        values = add(values, part)?;
                    }
                }
            }
        }
    }
    add(
        add(resident_model_bytes(spec)?, bytes(values)?)?,
        policy_receipt_bytes(&spec.noise)?,
    )
}
fn ar_temporary_values(order: usize) -> Result<usize> {
    let a = add(order, 1)?;
    add(mul(8, mul(a, a)?)?, mul(16, a)?)
}
fn policy_receipt_bytes(noise: &NoisePolicy) -> Result<usize> {
    match noise {
        NoisePolicy::Ols => Ok(0),
        NoisePolicy::FixedAr { coefficients, .. } => bytes(
            coefficients
                .iter()
                .try_fold(0, |sum, p| add(sum, p.len()))?,
        ),
        NoisePolicy::EstimateAr {
            run_lengths, order, ..
        } => add(
            bytes(mul(run_lengths.len(), *order)?)?,
            mul(run_lengths.len(), std::mem::size_of::<ArDiagnostics>())?,
        ),
        NoisePolicy::Selected { selection, noise } => match noise {
            SelectedNoise::Ols => Ok(0),
            SelectedNoise::FixedAr { coefficients, .. } => bytes(
                coefficients
                    .iter()
                    .try_fold(0, |n, phi| add(n, phi.len()))?,
            ),
            SelectedNoise::EstimateAr { order, .. } => {
                bytes(mul(selection.original_run_lengths().len(), *order)?)
            }
        },
    }
}
fn ar_state_values(run_lengths: &[usize], coefficients: &[Vec<f64>]) -> Result<usize> {
    if run_lengths.len() != coefficients.len() {
        return Err(SessionError::Invalid("AR runs and coefficients"));
    }
    coefficients.iter().try_fold(0usize, |total, phi| {
        add(total, add(mul(phi.len(), phi.len())?, mul(3, phi.len())?)?)
    })
}
fn selected_step_values(order: usize) -> Result<usize> {
    let p = order.max(1);
    add(add(mul(p, p)?, p)?, 1)
}

fn linear_resident_values(n: usize, p: usize) -> Result<usize> {
    // Cached ModelSpec design plus LinearModel design/inverse/covariance/row-space.
    add(mul(3, mul(n, p)?)?, mul(2, mul(p, p)?)?)
}

fn resident_model_values(spec: &ModelSpec) -> Result<usize> {
    let (n, p) = spec.design.dim();
    let base = linear_resident_values(n, p)?;
    let ar = match &spec.noise {
        NoisePolicy::FixedAr {
            run_lengths,
            coefficients,
            ..
        } => ar_state_values(run_lengths, coefficients)?,
        // The estimated plan has this requested order for every run; retained
        // coefficients/startup matrices are bounded identically.
        NoisePolicy::EstimateAr {
            run_lengths, order, ..
        } => {
            let per_run = add(mul(*order, *order)?, mul(3, *order)?)?;
            mul(run_lengths.len(), per_run)?
        }
        NoisePolicy::Selected { selection, noise } => {
            let runs = selection.original_run_lengths().len();
            let nr = selection.retained_indices().len();
            match noise {
                SelectedNoise::Ols => 0,
                SelectedNoise::FixedAr { coefficients, .. } => {
                    let order = coefficients.iter().map(Vec::len).max().unwrap_or(0);
                    add(
                        mul(nr, selected_step_values(order)?)?,
                        mul(4, mul(runs, order)?)?,
                    )?
                }
                SelectedNoise::EstimateAr {
                    order,
                    correction_max_lag,
                    ..
                } => {
                    let diagnostics = mul(
                        runs,
                        add(
                            // The retained whitening kernel now also owns its lag coefficients.
                            add(mul(2, add(*correction_max_lag, 1)?)?, mul(4, *order)?)?,
                            4,
                        )?,
                    )?;
                    add(mul(nr, selected_step_values(*order)?)?, diagnostics)?
                }
            }
        }
        NoisePolicy::Ols => 0,
    };
    add(base, ar)
}
fn resident_model_bytes(spec: &ModelSpec) -> Result<usize> {
    let diagnostic_bytes = match &spec.noise {
        NoisePolicy::EstimateAr { run_lengths, .. } => mul(
            mul(2, run_lengths.len())?,
            std::mem::size_of::<ArDiagnostics>(),
        )?,
        _ => 0,
    };
    add(bytes(resident_model_values(spec)?)?, diagnostic_bytes)
}
// Only design inspection may omit the subject. Its unwhitened factors
// for estimated noise are explicitly provisional. Fitting always passes data.
fn build_model(subject: Option<&LoadedSubject>, spec: &ModelSpec) -> Result<PreparedModel> {
    match &spec.noise {
        NoisePolicy::Ols => Ok(PreparedModel::Ols(
            LinearModel::new(spec.design.view(), spec.tolerance)?.with_backend(spec.backend),
        )),
        NoisePolicy::FixedAr {
            run_lengths,
            coefficients,
            startup,
            resets,
        } => {
            let plan = ArPlan::new(run_lengths.clone(), coefficients.clone(), *startup)?
                .with_resets(resets)?;
            Ok(PreparedModel::Ar(
                GlsModel::new(spec.design.view(), plan, spec.tolerance)?.with_backend(spec.backend),
            ))
        }
        NoisePolicy::EstimateAr {
            run_lengths,
            noise_valid,
            order,
            correction_max_lag,
            pooling,
            startup,
            feature_indices,
        } => {
            let Some(subject) = subject else {
                return Ok(PreparedModel::Ols(
                    LinearModel::new(spec.design.view(), spec.tolerance)?
                        .with_backend(spec.backend),
                ));
            };
            let noise_data = subject.data.select(Axis(1), feature_indices);
            let options = ArOptions {
                run_lengths: run_lengths.clone(),
                noise_valid: noise_valid.clone(),
                order: *order,
                correction_max_lag: *correction_max_lag,
                pooling: *pooling,
                startup: *startup,
            };
            Ok(PreparedModel::Ar(
                GlsModel::estimate_ar(
                    spec.design.view(),
                    noise_data.view(),
                    options,
                    spec.tolerance,
                )?
                .with_backend(spec.backend),
            ))
        }
        NoisePolicy::Selected { selection, noise } => {
            let x = selection.select(spec.design.view())?;
            let (coefficients, startup, gaps, diagnostics) = match noise {
                SelectedNoise::Ols => {
                    return Ok(PreparedModel::Ols(
                        LinearModel::new(x.view(), spec.tolerance)?.with_backend(spec.backend),
                    ))
                }
                SelectedNoise::FixedAr {
                    coefficients,
                    startup,
                    gaps,
                } => (coefficients.clone(), *startup, *gaps, None),
                SelectedNoise::EstimateAr {
                    noise_rows,
                    order,
                    correction_max_lag,
                    pooling,
                    gaps,
                    feature_indices,
                } => {
                    let Some(subject) = subject else {
                        return Ok(PreparedModel::Ols(
                            LinearModel::new(x.view(), spec.tolerance)?.with_backend(spec.backend),
                        ));
                    };
                    let rows = noise_rows.as_ref().unwrap_or(selection);
                    let separate_design;
                    let noise_design = if rows == selection {
                        x.view()
                    } else {
                        separate_design = rows.select(spec.design.view())?;
                        separate_design.view()
                    };
                    // validate_spec checked every original row and column. Gather
                    // only that rectangle and project it in place.
                    let indices = rows.retained_indices();
                    let sample =
                        Array2::from_shape_fn((indices.len(), feature_indices.len()), |(i, j)| {
                            subject.data[(indices[i], feature_indices[j])]
                        });
                    let estimated = estimate_selected_ar_parameters(
                        noise_design,
                        sample,
                        &SelectedArOptions {
                            selection: rows.clone(),
                            gaps: *gaps,
                            pooling: *pooling,
                            order: *order,
                            max_lag: *correction_max_lag,
                            relative_tolerance: spec.tolerance,
                        },
                    )?;
                    (
                        estimated.coefficients.clone(),
                        ArStart::Stationary,
                        *gaps,
                        Some(Arc::new(estimated)),
                    )
                }
            };
            let plan = SelectedArPlan::new(selection.clone(), coefficients.clone(), startup, gaps)?;
            Ok(PreparedModel::SelectedAr(
                GlsModel::new(x.view(), plan, spec.tolerance)?.with_backend(spec.backend),
                coefficients,
                diagnostics,
            ))
        }
    }
}
fn output_preparation_bytes(
    n: usize,
    p: usize,
    q: usize,
    uncertainty: Uncertainty,
) -> Result<usize> {
    let weights = mul(q, p)?;
    let geometry = match uncertainty {
        Uncertainty::None => 0,
        Uncertainty::Marginal => q,
        Uncertainty::Joint => add(mul(q, n)?, mul(q, q)?)?,
    };
    bytes(add(add(weights, geometry)?, mul(4, p)?)?)
}
fn output_workspace_bytes(
    n: usize,
    p: usize,
    q: usize,
    capacity: usize,
    uncertainty: Uncertainty,
    transformed: bool,
) -> Result<usize> {
    if n == 0 || p == 0 || q == 0 || capacity == 0 {
        return Err(SessionError::Invalid("zero output workspace dimension"));
    }
    let mut rows = add(p, q)?;
    if uncertainty != Uncertainty::None {
        rows = add(rows, add(n, 1)?)?;
    }
    if transformed {
        rows = add(rows, n)?;
    }
    bytes(mul(rows, capacity)?)
}
fn output_retained_bytes(q: usize, features: usize, uncertainty: Uncertainty) -> Result<usize> {
    bytes(mul(
        q + usize::from(uncertainty != Uncertainty::None),
        features,
    )?)
}
fn receipt_numeric_bytes(receipt: &PreparationReceipt) -> Result<usize> {
    let coefficient_values = receipt
        .noise_coefficients
        .as_ref()
        .map_or(0usize, |runs| runs.iter().map(Vec::len).sum());
    let diagnostic_bytes = receipt
        .noise_diagnostics
        .as_ref()
        .map_or(0usize, |x| x.len() * std::mem::size_of::<ArDiagnostics>());
    add(bytes(coefficient_values)?, diagnostic_bytes)
}
#[derive(Debug)]
pub struct SubjectOutput {
    subject_id: String,
    features: Arc<FeatureAxis>,
    blocks: Vec<(Range<usize>, Summary)>,
    receipt: PreparationReceipt,
    columns: DesignColumns,
}
impl SubjectOutput {
    pub fn subject_id(&self) -> &str {
        &self.subject_id
    }
    pub fn features(&self) -> &FeatureAxis {
        &self.features
    }
    pub fn design_columns(&self) -> &DesignColumns {
        &self.columns
    }
    pub fn estimands(&self) -> &EstimandSet {
        self.blocks[0].1.context().spec().estimands()
    }
    pub fn blocks(&self) -> &[(Range<usize>, Summary)] {
        &self.blocks
    }
    pub fn receipt(&self) -> &PreparationReceipt {
        &self.receipt
    }

    /// Assemble a scalar t contrast in feature order from a variance-bearing output.
    /// The budget covers the newly owned samples. Model-level failures remain errors.
    pub fn t_contrast_map(&self, id: &str, budget: MemoryBudget) -> Result<TContrastMap<'_>> {
        let index = self
            .estimands()
            .ids()
            .iter()
            .position(|name| name == id)
            .ok_or(SessionError::Invalid("unknown contrast ID"))?;
        let count = self.features.space().ids().len();
        budget.check(mul(count, std::mem::size_of::<TMapSample>())?)?;
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(count)
            .map_err(|_| SessionError::Overflow)?;
        for (range, block) in &self.blocks {
            for voxel in 0..range.len() {
                samples.push(block.t_map_sample(index, voxel)?);
            }
        }
        Ok(TContrastMap {
            output: self,
            index,
            samples,
        })
    }
}

/// A typed first-level Student's t map with aligned effect and variance samples.
#[derive(Debug)]
pub struct TContrastMap<'a> {
    output: &'a SubjectOutput,
    index: usize,
    samples: Vec<TMapSample>,
}

impl TContrastMap<'_> {
    pub fn subject_id(&self) -> &str {
        self.output.subject_id()
    }
    pub fn contrast_id(&self) -> &str {
        &self.output.estimands().ids()[self.index]
    }
    pub fn weights(&self) -> ndarray::ArrayView1<'_, f64> {
        self.output.estimands().weights().row(self.index)
    }
    pub fn design_columns(&self) -> &DesignColumns {
        self.output.design_columns()
    }
    pub fn features(&self) -> &FeatureAxis {
        self.output.features()
    }
    pub fn receipt(&self) -> &PreparationReceipt {
        self.output.receipt()
    }
    pub fn residual_df(&self) -> usize {
        self.receipt().residual_df
    }
    pub fn samples(&self) -> &[TMapSample] {
        &self.samples
    }

    /// Write one layer in the fitted volume geometry. The budget includes both
    /// the temporary feature vector and the dense output volume.
    #[cfg(feature = "nifti")]
    pub fn write_nifti(
        &self,
        path: impl AsRef<std::path::Path>,
        layer: TMapLayer,
        budget: MemoryBudget,
    ) -> Result<()> {
        use crate::dataset::{write_nifti_map, write_nifti_t_map, FeatureSpace};
        let FeatureSpace::Volume(space) = self.features().space() else {
            return Err(SessionError::Invalid(
                "NIfTI export requires a volume feature space",
            ));
        };
        let [x, y, z] = space.dimensions();
        let dense_bytes = bytes(mul(mul(x, y)?, z)?)?;
        let feature_bytes = bytes(self.samples.len())?;
        budget.check(add(dense_bytes, feature_bytes)?)?;
        let values: Vec<_> = self
            .samples
            .iter()
            .map(|sample| match layer {
                TMapLayer::Effect => sample.effect,
                TMapLayer::Variance => sample.variance,
                TMapLayer::Statistic => sample.statistic.unwrap_or(f64::NAN),
                TMapLayer::AnalysisSupport => 1.0,
                TMapLayer::StatisticValidity => f64::from(sample.statistic.is_some()),
            })
            .collect();
        let dense_budget = MemoryBudget::new(budget.bytes() - feature_bytes);
        if layer == TMapLayer::Statistic {
            write_nifti_t_map(path, space, &values, self.residual_df(), dense_budget)?;
        } else {
            let fill = match layer {
                TMapLayer::AnalysisSupport | TMapLayer::StatisticValidity => 0.0,
                _ => f64::NAN,
            };
            write_nifti_map(path, space, &values, fill, dense_budget)?;
        }
        Ok(())
    }
}

#[cfg(feature = "nifti")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TMapLayer {
    Effect,
    Variance,
    Statistic,
    AnalysisSupport,
    StatisticValidity,
}
