//! Run-local, image-derived nuisance regressors for first-level models.

use std::{
    collections::{HashMap, HashSet},
    num::NonZeroUsize,
    sync::Arc,
};

use nalgebra::{linalg::SVD, DMatrix, DVector};
use ndarray::{Array2, ArrayView2};
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::{
    dataset::{
        ArrayReader, DType, ExecutionContext, FeatureAxis, FeatureId, FeatureSpace, MemoryBudget,
        ObservationId, ReadSelection, Selection, Values,
    },
    noise::ObservationSelection,
    outputs::{DesignColumn, DesignColumns, OutputRequirementError},
    session::{LoadedSubject, ModelSpec, NoisePolicy, SelectedNoise},
};

mod rank;
pub use rank::{select_compcor_rank, CompCorRankOptions, CompCorRankSelection};

const MIN_SCALE_RATIO: f64 = 1e-8;
const MIN_SINGULAR_RATIO: f64 = 1e-6;
const BASELINE_RANK_TOLERANCE: f64 = 1e-12;

#[derive(Debug, Error)]
pub enum CompCorError {
    #[error("{0}")]
    Invalid(&'static str),
    #[error("run {run} has no usable reference series after detrending")]
    EmptyPool { run: usize },
    #[error("run {run} {operation} did not converge")]
    Decomposition { run: usize, operation: &'static str },
    #[error("zero-PC task model is not estimable with run {run} held out")]
    NonestimableBaselineFold { run: usize },
    #[error("CompCor working size overflow")]
    Overflow,
    #[error(transparent)]
    Data(#[from] crate::dataset::FmriDatasetError),
    #[error(transparent)]
    Design(#[from] OutputRequirementError),
    #[error(transparent)]
    Fit(#[from] crate::regression::FitError),
}

type Result<T> = std::result::Result<T, CompCorError>;

/// Reference support in the source grid. Anatomical support may be disjoint
/// from the analysis support. The temporal selector ranks eligible voxels by
/// detrended variance and uses the number of eligible voxels for the fraction.
#[derive(Clone, Copy)]
pub enum CompCorPool<'a> {
    Anatomical(&'a FeatureSpace),
    HighVariance {
        candidates: &'a FeatureSpace,
        size: PoolSize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PoolSize {
    Count(NonZeroUsize),
    Fraction(f64),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CompCorMethod {
    Anatomical,
    HighVariance(PoolSize),
}

#[derive(Clone, Copy, Debug)]
pub struct CompCorOptions {
    pub components: NonZeroUsize,
    pub block_features: NonZeroUsize,
    /// Numeric work and live results during estimation, excluding the caller's
    /// resident data and index/identity metadata. Reader scratch is included.
    pub budget: MemoryBudget,
}

impl CompCorOptions {
    pub fn new(components: NonZeroUsize, budget: MemoryBudget) -> Self {
        Self {
            components,
            block_features: NonZeroUsize::new(256).unwrap(),
            budget,
        }
    }
}

/// Identity of a reader's full observation axis and available feature support.
/// Reader callers must supply metadata from the source they opened. A source
/// version is a caller assertion and a supplied digest must be reader-verified.
#[derive(Clone, Copy)]
pub struct CompCorSource<'a> {
    pub subject_id: &'a str,
    pub source_version: &'a str,
    pub verified_source_sha256: Option<&'a str>,
    pub observation_ids: &'a [ObservationId],
    pub features: &'a FeatureAxis,
}

impl<'a> From<&'a LoadedSubject> for CompCorSource<'a> {
    fn from(subject: &'a LoadedSubject) -> Self {
        Self {
            subject_id: subject.subject_id(),
            source_version: subject.source_version(),
            verified_source_sha256: subject.verified_source_sha256(),
            observation_ids: subject.observation_ids(),
            features: subject.features(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CompCorRunDiagnostics {
    pub eligible_voxels: usize,
    pub skipped_voxels: usize,
    /// Selected usable voxels in source feature order.
    pub reference_voxels: Vec<FeatureId>,
    pub singular_values: Vec<f64>,
    pub effective_rank: usize,
    /// The last retained and first omitted singular values are nearly equal.
    pub tied_cutoff: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CompCorReceipt {
    pub subject_id: String,
    pub source_version: String,
    pub verified_source_sha256: Option<String>,
    pub selection: ObservationSelection,
    pub method: CompCorMethod,
    pub requested_rank: usize,
    pub candidate_voxels: usize,
    pub source_grid_sha256: String,
    /// Hash of candidate identities and the baseline on retained rows.
    pub input_sha256: String,
    pub runs: Vec<CompCorRunDiagnostics>,
    pub rank_selection: Option<CompCorRankSelection>,
}

impl CompCorReceipt {
    pub(crate) fn matches_source(&self, subject: &LoadedSubject) -> bool {
        self.subject_id == subject.subject_id()
            && self.source_version == subject.source_version()
            && self.verified_source_sha256.as_deref() == subject.verified_source_sha256()
            && self.source_grid_sha256 == grid_hash(subject.features().space())
    }
}

#[derive(Debug)]
pub struct CompCor {
    observation_ids: Vec<ObservationId>,
    scores: Vec<Array2<f64>>,
    receipt: Arc<CompCorReceipt>,
}

impl CompCor {
    pub fn receipt(&self) -> &CompCorReceipt {
        &self.receipt
    }

    /// One retained-observation by component matrix per original run. Fully
    /// excluded runs have empty matrices. Use the receipt to recover row IDs.
    pub fn scores(&self) -> &[Array2<f64>] {
        &self.scores
    }

    /// Append block-diagonal nuisance columns. Excluded rows are storage
    /// sentinels guarded by the exact selection on the attached model.
    pub fn augment(&self, base: &ModelSpec, budget: MemoryBudget) -> Result<CompCorModel> {
        self.augment_prefix(base, self.receipt.requested_rank, budget)
    }

    fn augment_prefix(
        &self,
        base: &ModelSpec,
        prefix: usize,
        budget: MemoryBudget,
    ) -> Result<CompCorModel> {
        let spec = self.augmented_spec(base, prefix, budget)?;
        let mut receipt = self.receipt.clone();
        if prefix < receipt.requested_rank {
            for run in &mut Arc::make_mut(&mut receipt).runs {
                run.effective_rank = run.effective_rank.min(prefix);
                run.tied_cutoff = tied_cutoff(&run.singular_values, run.effective_rank);
            }
        }
        Ok(CompCorModel { spec, receipt })
    }

    fn augmented_spec(
        &self,
        base: &ModelSpec,
        prefix: usize,
        budget: MemoryBudget,
    ) -> Result<ModelSpec> {
        if base.observation_ids != self.observation_ids
            || base.design.nrows() != self.observation_ids.len()
            || base.design.ncols() != base.columns.len()
        {
            return Err(CompCorError::Invalid(
                "base design observation or column identity differs",
            ));
        }
        let selection = &self.receipt.selection;
        let full = selection.retained_indices().len() == selection.original_observations();
        let compatible = match &base.noise {
            NoisePolicy::Ols => full,
            NoisePolicy::FixedAr { run_lengths, .. } => {
                full && run_lengths.as_slice() == selection.original_run_lengths()
            }
            NoisePolicy::Selected {
                selection: fit_rows,
                noise: SelectedNoise::Ols | SelectedNoise::FixedAr { .. },
            } => fit_rows == selection,
            _ => false,
        };
        if !compatible {
            return Err(CompCorError::Invalid(
                "CompCor requires matching fit rows and runs with OLS or fixed AR",
            ));
        }

        let original_columns = base.design.ncols();
        let extra = self.scores.iter().try_fold(0_usize, |sum, scores| {
            sum.checked_add(scores.ncols().min(prefix))
                .ok_or(CompCorError::Overflow)
        })?;
        let total_columns = original_columns
            .checked_add(extra)
            .ok_or(CompCorError::Overflow)?;
        budget.check(numeric_bytes(&[product(
            base.design.nrows(),
            total_columns,
        )?])?)?;
        let mut design = Array2::zeros((base.design.nrows(), total_columns));
        design
            .slice_mut(ndarray::s![.., ..original_columns])
            .assign(&base.design);
        let mut columns = base.columns.columns().to_vec();
        let (mut row_offset, mut column_offset) = (0, original_columns);
        for (run, scores) in self.scores.iter().enumerate() {
            let scores = scores.slice(ndarray::s![.., ..scores.ncols().min(prefix)]);
            let rows = &selection.retained_indices()[row_offset..row_offset + scores.nrows()];
            for (i, &row) in rows.iter().enumerate() {
                design
                    .slice_mut(ndarray::s![
                        row,
                        column_offset..column_offset + scores.ncols()
                    ])
                    .assign(&scores.row(i));
            }
            for component in 0..scores.ncols() {
                columns.push(DesignColumn::new(
                    format!("nuisance.run{}.compcor.{}", run + 1, component + 1),
                    "unit SD",
                    "CompCor",
                )?);
            }
            row_offset += scores.nrows();
            column_offset += scores.ncols();
        }
        Ok(ModelSpec {
            design,
            observation_ids: base.observation_ids.clone(),
            columns: DesignColumns::new(columns)?,
            noise: base.noise.clone(),
            tolerance: base.tolerance,
            backend: base.backend,
        })
    }
}

/// A first-level model with explicit data-derived confound provenance.
pub struct CompCorModel {
    pub(crate) spec: ModelSpec,
    pub(crate) receipt: Arc<CompCorReceipt>,
}

impl CompCorModel {
    /// Column identities for resolving named contrasts against the augmented design.
    pub fn columns(&self) -> &DesignColumns {
        &self.spec.columns
    }

    pub fn design(&self) -> ArrayView2<'_, f64> {
        self.spec.design.view()
    }

    pub fn receipt(&self) -> &CompCorReceipt {
        &self.receipt
    }
}

/// Estimate from a resident source without copying its full BOLD matrix.
/// Baseline columns have original grid rows and are projected separately within
/// each run, with an intercept always included. Supply linear trend or DCT
/// columns explicitly when desired. Excluded rows are never inspected.
pub fn estimate_compcor(
    subject: &LoadedSubject,
    selection: &ObservationSelection,
    baseline: ArrayView2<'_, f64>,
    pool: CompCorPool<'_>,
    options: CompCorOptions,
) -> Result<CompCor> {
    let data = subject.data();
    estimate(
        subject.into(),
        selection,
        baseline,
        pool,
        options,
        |rows, columns, _| {
            Ok(DMatrix::from_fn(rows.len(), columns.len(), |i, j| {
                data[(rows[i], columns[j])]
            }))
        },
    )
}

/// Estimate from selective reader blocks. Use the source's full support or a
/// reference support view, which can differ from the analysis matrix's support.
/// The source must remain immutable throughout a multi-block or two-pass read.
pub fn estimate_compcor_reader(
    reader: &mut dyn ArrayReader,
    source: CompCorSource<'_>,
    selection: &ObservationSelection,
    baseline: ArrayView2<'_, f64>,
    pool: CompCorPool<'_>,
    options: CompCorOptions,
) -> Result<CompCor> {
    let shape = reader.shape();
    if shape != [source.observation_ids.len(), source.features.axis().len()]
        || reader.dtype() != DType::F64
    {
        return Err(CompCorError::Invalid(
            "CompCor reader requires f64 and matching axes",
        ));
    }
    estimate(
        source,
        selection,
        baseline,
        pool,
        options,
        |rows, columns, budget| {
            let read = ReadSelection::new(
                shape,
                Selection::Indices(rows.to_vec()),
                Selection::Indices(columns.to_vec()),
            )?;
            let block = ExecutionContext::new(budget).read(reader, &read)?;
            let Values::F64(values) = block.into_values() else {
                return Err(CompCorError::Invalid("unexpected CompCor reader dtype"));
            };
            Ok(DMatrix::from_row_slice(rows.len(), columns.len(), &values))
        },
    )
}

fn estimate(
    source: CompCorSource<'_>,
    selection: &ObservationSelection,
    baseline: ArrayView2<'_, f64>,
    pool: CompCorPool<'_>,
    options: CompCorOptions,
    mut read_block: impl FnMut(&[usize], &[usize], MemoryBudget) -> Result<DMatrix<f64>>,
) -> Result<CompCor> {
    let ids = source.observation_ids;
    let mut seen = HashSet::with_capacity(ids.len());
    if source.subject_id.trim().is_empty()
        || source.source_version.trim().is_empty()
        || ids.len() != selection.original_observations()
        || baseline.nrows() != ids.len()
        || ids.iter().any(|id| !seen.insert(id))
    {
        return Err(CompCorError::Invalid(
            "CompCor source and baseline must bind the original observation axis",
        ));
    }
    let (support, method) = match pool {
        CompCorPool::Anatomical(support) => (support, CompCorMethod::Anatomical),
        CompCorPool::HighVariance { candidates, size } => {
            if matches!(size, PoolSize::Fraction(f) if !f.is_finite() || f <= 0.0 || f > 1.0) {
                return Err(CompCorError::Invalid(
                    "temporal pool fraction must be in (0, 1]",
                ));
            }
            (candidates, CompCorMethod::HighVariance(size))
        }
    };
    let candidates = support_positions(source.features, support)?;
    let rows = selection.retained_indices();
    let number_of_runs = selection.original_run_lengths().len();
    let mut scores = Vec::with_capacity(number_of_runs);
    let mut diagnostics = Vec::with_capacity(number_of_runs);
    let mut original_end = 0;
    let mut retained_start = 0;
    let mut resident = 0;
    for (run, &length) in selection.original_run_lengths().iter().enumerate() {
        original_end += length;
        let end = rows.partition_point(|&row| row < original_end);
        let run_rows = &rows[retained_start..end];
        retained_start = end;
        let (run_scores, run_diagnostics) = if run_rows.is_empty() {
            (
                Array2::zeros((0, 0)),
                CompCorRunDiagnostics {
                    eligible_voxels: 0,
                    skipped_voxels: 0,
                    reference_voxels: vec![],
                    singular_values: vec![],
                    effective_rank: 0,
                    tied_cutoff: false,
                },
            )
        } else {
            let input = RunInput {
                run: run + 1,
                rows: run_rows,
                baseline: baseline.view(),
                candidates: &candidates,
                feature_ids: source.features.axis().ids(),
                method,
                options,
                resident,
            };
            input.estimate(&mut read_block)?
        };
        resident = resident
            .checked_add(numeric_bytes(&[
                run_scores.len(),
                run_diagnostics.singular_values.len(),
            ])?)
            .ok_or(CompCorError::Overflow)?;
        scores.push(run_scores);
        diagnostics.push(run_diagnostics);
    }
    Ok(CompCor {
        observation_ids: ids.to_vec(),
        scores,
        receipt: Arc::new(CompCorReceipt {
            subject_id: source.subject_id.into(),
            source_version: source.source_version.into(),
            verified_source_sha256: source.verified_source_sha256.map(str::to_owned),
            selection: selection.clone(),
            method,
            requested_rank: options.components.get(),
            candidate_voxels: candidates.len(),
            source_grid_sha256: grid_hash(source.features.space()),
            input_sha256: input_hash(source.features, &candidates, rows, baseline),
            runs: diagnostics,
            rank_selection: None,
        }),
    })
}

fn grid_hash(space: &FeatureSpace) -> String {
    let mut digest = Sha256::new();
    digest.update(b"fmrimod/feature-grid/v1");
    match space {
        FeatureSpace::Index(space) => {
            digest.update(b"index");
            digest.update(space.namespace().as_bytes());
        }
        FeatureSpace::Volume(space) => {
            digest.update(b"volume");
            for dimension in space.dimensions() {
                digest.update((dimension as u64).to_le_bytes());
            }
            for &value in space.affine().iter().flatten() {
                let bits = if value == 0.0 { 0 } else { value.to_bits() };
                digest.update(bits.to_le_bytes());
            }
            if let Some(template) = space.template() {
                digest.update(template.as_bytes());
            }
        }
    }
    format!("{:x}", digest.finalize())
}

fn input_hash(
    features: &FeatureAxis,
    candidates: &[usize],
    rows: &[usize],
    baseline: ArrayView2<'_, f64>,
) -> String {
    let mut digest = Sha256::new();
    digest.update(b"fmrimod/compcor-input/v1");
    digest.update((candidates.len() as u64).to_le_bytes());
    for &candidate in candidates {
        let id = features.axis().ids()[candidate].as_str().as_bytes();
        digest.update((id.len() as u64).to_le_bytes());
        digest.update(id);
    }
    digest.update((rows.len() as u64).to_le_bytes());
    digest.update((baseline.ncols() as u64).to_le_bytes());
    for &row in rows {
        digest.update((row as u64).to_le_bytes());
        for value in baseline.row(row) {
            digest.update(value.to_bits().to_le_bytes());
        }
    }
    format!("{:x}", digest.finalize())
}

fn support_positions(features: &FeatureAxis, support: &FeatureSpace) -> Result<Vec<usize>> {
    let same_grid = match (features.space(), support) {
        (FeatureSpace::Volume(source), FeatureSpace::Volume(mask)) => {
            source.dimensions() == mask.dimensions()
                && source.affine() == mask.affine()
                && source.template() == mask.template()
        }
        (FeatureSpace::Index(source), FeatureSpace::Index(mask)) => {
            source.namespace() == mask.namespace()
        }
        _ => false,
    };
    if !same_grid || support.ids().is_empty() {
        return Err(CompCorError::Invalid(
            "reference support is empty or uses another source grid",
        ));
    }
    let positions: HashMap<_, _> = features
        .axis()
        .ids()
        .iter()
        .enumerate()
        .map(|(position, id)| (id, position))
        .collect();
    let mut indices: Vec<_> = support
        .ids()
        .iter()
        .map(|id| {
            positions.get(id).copied().ok_or(CompCorError::Invalid(
                "source does not contain a reference voxel",
            ))
        })
        .collect::<Result<_>>()?;
    indices.sort_unstable();
    if indices.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(CompCorError::Invalid("duplicate reference voxels"));
    }
    Ok(indices)
}

struct RunInput<'a> {
    run: usize,
    rows: &'a [usize],
    baseline: ArrayView2<'a, f64>,
    candidates: &'a [usize],
    feature_ids: &'a [FeatureId],
    method: CompCorMethod,
    options: CompCorOptions,
    resident: usize,
}

impl RunInput<'_> {
    fn estimate(
        &self,
        read_block: &mut impl FnMut(&[usize], &[usize], MemoryBudget) -> Result<DMatrix<f64>>,
    ) -> Result<(Array2<f64>, CompCorRunDiagnostics)> {
        let n = self.rows.len();
        let block_size = self.options.block_features.get();
        let width = block_size.min(self.candidates.len());
        let p = self
            .baseline
            .ncols()
            .checked_add(1)
            .ok_or(CompCorError::Overflow)?;
        let rank_bound = n.min(self.candidates.len());
        // Includes input/output copies of blocks, the rolling QR factor and
        // its stack, SVD work, baseline, and prepared components.
        let work = numeric_bytes(&[
            product(6, product(n, p)?)?,
            product(10, product(n, rank_bound)?)?,
            product(5, product(n, width)?)?,
            product(8, n)?,
            if matches!(self.method, CompCorMethod::HighVariance(_)) {
                product(2, self.candidates.len())?
            } else {
                0
            },
        ])?;
        let reserve = self
            .resident
            .checked_add(work)
            .ok_or(CompCorError::Overflow)?;
        self.options.budget.check(reserve)?;
        let read_budget = MemoryBudget::new(
            self.options.budget.bytes() - reserve + numeric_bytes(&[product(n, width)?])?,
        );

        let baseline = DMatrix::from_fn(n, p, |i, j| {
            if j == 0 {
                1.0
            } else {
                self.baseline[(self.rows[i], j - 1)]
            }
        });
        if baseline.iter().any(|x| !x.is_finite()) {
            return Err(CompCorError::Invalid(
                "nonfinite CompCor baseline on a retained row",
            ));
        }
        let basis = orthonormal_span(baseline, BASELINE_RANK_TOLERANCE, self.run, "baseline SVD")?;
        if basis.ncols() >= n {
            return Err(CompCorError::EmptyPool { run: self.run });
        }
        let mut scratch = DVector::zeros(basis.ncols());

        let (ranked, known_eligible) = if let CompCorMethod::HighVariance(size) = self.method {
            let mut variances = Vec::with_capacity(self.candidates.len());
            for ids in self.candidates.chunks(block_size) {
                let mut block = read_block(self.rows, ids, read_budget)?;
                for (j, &feature) in ids.iter().enumerate() {
                    if let Some(score) = standardize(&mut block, j, &basis, &mut scratch) {
                        variances.push((feature, score));
                    }
                }
            }
            let eligible = variances.len();
            let count = match size {
                PoolSize::Count(count) => count.get().min(eligible),
                PoolSize::Fraction(fraction) => {
                    ((eligible as f64 * fraction).ceil() as usize).min(eligible)
                }
            };
            if count < eligible {
                variances.select_nth_unstable_by(count, |a, b| {
                    b.1.total_cmp(&a.1).then_with(|| {
                        self.feature_ids[a.0]
                            .as_str()
                            .cmp(self.feature_ids[b.0].as_str())
                    })
                });
                variances.truncate(count);
            }
            let mut ranked: Vec<_> = variances.into_iter().map(|(feature, _)| feature).collect();
            ranked.sort_unstable();
            (ranked, Some(eligible))
        } else {
            (Vec::new(), None)
        };
        let pool = if known_eligible.is_some() {
            &ranked
        } else {
            self.candidates
        };

        let mut factor: Option<DMatrix<f64>> = None;
        let mut usable = Vec::with_capacity(pool.len());
        for ids in pool.chunks(block_size) {
            let mut block = read_block(self.rows, ids, read_budget)?;
            let valid: Vec<_> = ids
                .iter()
                .enumerate()
                .filter_map(|(j, feature)| {
                    standardize(&mut block, j, &basis, &mut scratch).map(|_| {
                        usable.push(self.feature_ids[*feature].clone());
                        j
                    })
                })
                .collect();
            if valid.is_empty() {
                continue;
            }
            let previous = factor.take().unwrap_or_else(|| DMatrix::zeros(0, n));
            let prior_rows = previous.nrows();
            let stack = DMatrix::from_fn(prior_rows + valid.len(), n, |i, j| {
                if i < prior_rows {
                    previous[(i, j)]
                } else {
                    block[(j, valid[i - prior_rows])]
                }
            });
            // QR of feature-by-time blocks preserves the temporal right
            // singular vectors without forming a condition-squaring Gram matrix.
            factor = Some(stack.qr().unpack_r());
        }
        if known_eligible.is_some() && usable.len() != pool.len() {
            return Err(CompCorError::Invalid(
                "temporal reference data changed between passes",
            ));
        }
        let factor = factor.ok_or(CompCorError::EmptyPool { run: self.run })?;
        let svd = left_svd(factor.transpose(), self.run, "component SVD")?;
        let spectrum = svd.singular_values;
        let top = spectrum[0];
        let rank = spectrum
            .iter()
            .take_while(|&&d| d > top * MIN_SINGULAR_RATIO)
            .count();
        let effective_rank = rank.min(self.options.components.get());
        if effective_rank == 0 {
            return Err(CompCorError::EmptyPool { run: self.run });
        }
        let tied_cutoff = effective_rank < rank
            && (spectrum[effective_rank - 1] - spectrum[effective_rank])
                <= top * MIN_SINGULAR_RATIO;
        let u = svd.u.unwrap();
        let sd_scale = ((n - 1) as f64).sqrt();
        let mut scores = Array2::zeros((n, effective_rank));
        for j in 0..effective_rank {
            let col = u.column(j);
            let sign = col[col.iamax()].signum();
            for i in 0..n {
                scores[(i, j)] = col[i] * sign * sd_scale;
            }
        }
        let eligible_voxels = known_eligible.unwrap_or(usable.len());
        Ok((
            scores,
            CompCorRunDiagnostics {
                eligible_voxels,
                skipped_voxels: self.candidates.len() - eligible_voxels,
                reference_voxels: usable,
                singular_values: spectrum.iter().map(|d| d * sd_scale).collect(),
                effective_rank,
                tied_cutoff,
            },
        ))
    }
}

fn left_svd(
    matrix: DMatrix<f64>,
    run: usize,
    operation: &'static str,
) -> Result<SVD<f64, nalgebra::Dyn, nalgebra::Dyn>> {
    SVD::try_new(matrix, true, false, f64::EPSILON * 5.0, 10_000)
        .ok_or(CompCorError::Decomposition { run, operation })
}

fn orthonormal_span(
    mut columns: DMatrix<f64>,
    tolerance: f64,
    run: usize,
    operation: &'static str,
) -> Result<DMatrix<f64>> {
    for mut column in columns.column_iter_mut() {
        let scale = column.amax();
        if scale > 0.0 {
            column /= scale;
        }
    }
    let svd = left_svd(columns, run, operation)?;
    let cutoff = svd.singular_values[0] * tolerance;
    let rank = svd
        .singular_values
        .iter()
        .take_while(|&&d| d > cutoff)
        .count();
    Ok(svd.u.unwrap().columns(0, rank).into_owned())
}

/// Detrend one voxel, unit-normalize it for PCA, and return log residual scale
/// for variance ranking. Working at bounded scale prevents overflow.
fn standardize(
    block: &mut DMatrix<f64>,
    j: usize,
    basis: &DMatrix<f64>,
    scratch: &mut DVector<f64>,
) -> Option<f64> {
    let mut voxel = block.column_mut(j);
    if voxel.iter().any(|x| !x.is_finite()) {
        return None;
    }
    let scale = voxel.amax();
    if scale == 0.0 {
        return None;
    }
    let anchor = voxel[0];
    voxel.apply(|value| {
        let shifted = *value - anchor;
        *value = if shifted.is_finite() {
            shifted / scale
        } else {
            *value / scale - anchor / scale
        };
    });
    let mean = voxel.sum() / voxel.len() as f64;
    voxel.add_scalar_mut(-mean);
    let centered = voxel.norm();
    if centered == 0.0 {
        return None;
    }
    for (coefficient, column) in scratch.iter_mut().zip(basis.column_iter()) {
        *coefficient = column.dot(&voxel);
    }
    voxel.gemv(-1.0, basis, scratch, 1.0);
    let residual = voxel.norm();
    if residual <= MIN_SCALE_RATIO * centered {
        return None;
    }
    voxel /= residual;
    Some(scale.ln() + residual.ln())
}

fn tied_cutoff(spectrum: &[f64], rank: usize) -> bool {
    rank > 0
        && rank < spectrum.len()
        && spectrum[rank] > spectrum[0] * MIN_SINGULAR_RATIO
        && spectrum[rank - 1] - spectrum[rank] <= spectrum[0] * MIN_SINGULAR_RATIO
}

fn product(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(CompCorError::Overflow)
}

fn numeric_bytes(counts: &[usize]) -> Result<usize> {
    let values = counts.iter().try_fold(0_usize, |sum, &size| {
        sum.checked_add(size).ok_or(CompCorError::Overflow)
    })?;
    let bytes = product(values, std::mem::size_of::<f64>())?;
    if bytes > isize::MAX as usize {
        return Err(CompCorError::Overflow);
    }
    Ok(bytes)
}
