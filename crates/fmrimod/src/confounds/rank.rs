use std::{collections::HashSet, num::NonZeroUsize, ops::Range, sync::Arc};

use nalgebra::DMatrix;
use ndarray::{s, Array2, ArrayView2, Axis};

use crate::{
    dataset::{FeatureSpace, MemoryBudget},
    regression::{
        output::{EstimandSet, OutputSpec, SummaryView},
        FitError, LinearModel,
    },
    session::{LoadedSubject, ModelSpec, NoisePolicy},
};

use super::{
    numeric_bytes, orthonormal_span, product, support_positions, CompCor, CompCorError,
    CompCorMethod, CompCorModel, Result,
};

#[derive(Clone, Debug, PartialEq)]
pub struct CompCorRankSelection {
    pub chosen_rank: usize,
    /// Candidate ranks start at zero. Invalid folds make a candidate unavailable.
    pub median_r_squared: Vec<Option<f64>>,
    /// First invalid fold for each rank, using one-based run labels.
    pub invalid_runs: Vec<Option<usize>>,
    pub scoring_voxels: usize,
    pub excluded_scoring_voxels: usize,
    pub gain_fraction: f64,
    pub task_columns: Vec<String>,
    pub scoring_drift_columns: Vec<String>,
    /// Identity of the base design and usable scoring voxel IDs.
    pub scoring_sha256: String,
}

/// Leave-one-run-out selection with a fixed task design and scoring support.
pub struct CompCorRankOptions<'a> {
    /// Shared task column positions in the base design.
    pub task_columns: &'a [usize],
    /// Fixed baseline column positions used to residualize held-out responses
    /// and predictions. The selected span must contain an intercept per run.
    pub scoring_drift_columns: &'a [usize],
    /// Analysis-space voxels, disjoint from the CompCor reference.
    pub scoring_space: &'a FeatureSpace,
    /// Choose the smallest rank reaching this fraction of peak gain over zero.
    pub gain_fraction: f64,
    pub block_features: NonZeroUsize,
    pub budget: MemoryBudget,
}

/// GLMdenoise-style rank selection for a supplied anatomical reference pool.
/// Requires repeated full-grid OLS runs. Only shared task coefficients are
/// used to predict held-out data. Refit the returned design with
/// [`crate::session::SubjectSession::prepare_compcor`].
pub fn select_compcor_rank(
    analysis: &LoadedSubject,
    candidates: &CompCor,
    base: &ModelSpec,
    options: CompCorRankOptions<'_>,
) -> Result<CompCorModel> {
    let receipt = candidates.receipt();
    let selection = &receipt.selection;
    let lengths = selection.original_run_lengths();
    let n = analysis.data().nrows();
    let p = base.design.ncols();
    if receipt.method != CompCorMethod::Anatomical
        || !receipt.matches_source(analysis)
        || analysis.observation_ids() != candidates.observation_ids
        || selection.retained_indices().len() != n
        || lengths.len() < 2
        || !matches!(base.noise, NoisePolicy::Ols)
        || base.observation_ids != candidates.observation_ids
        || base.design.nrows() != n
        || base.columns.len() != p
    {
        return Err(CompCorError::Invalid(
            "rank selection requires an aligned fixed anatomical pool and at least two full-grid OLS runs",
        ));
    }
    if options.gain_fraction <= 0.0
        || options.gain_fraction > 1.0
        || !options.gain_fraction.is_finite()
    {
        return Err(CompCorError::Invalid(
            "rank selection gain fraction must be in (0, 1]",
        ));
    }
    if !base.tolerance.is_finite()
        || base.tolerance <= 0.0
        || base.tolerance >= 1.0
        || base.design.iter().any(|value| !value.is_finite())
    {
        return Err(CompCorError::Invalid(
            "rank selection needs a finite design and valid rank tolerance",
        ));
    }
    let task = column_set(options.task_columns, p)?;
    let scoring_drift = column_set(options.scoring_drift_columns, p)?;
    if !task.is_disjoint(&scoring_drift) {
        return Err(CompCorError::Invalid(
            "task and scoring drift columns must be disjoint",
        ));
    }
    let mut start = 0;
    let ranges: Vec<_> = lengths
        .iter()
        .map(|&length| {
            let range = start..start + length;
            start = range.end;
            range
        })
        .collect();
    for column in (0..p).filter(|j| !task.contains(j)) {
        let values = base.design.column(column);
        let runs = ranges
            .iter()
            .map(|range| values.slice(s![range.clone()]).iter().any(|&v| v != 0.0))
            .filter(|&present| present)
            .count();
        if runs > 1 {
            return Err(CompCorError::Invalid(
                "each non-task base column must be confined to one run",
            ));
        }
    }

    let support = support_positions(analysis.features(), options.scoring_space)?;
    let reference: HashSet<_> = receipt
        .runs
        .iter()
        .flat_map(|run| &run.reference_voxels)
        .collect();
    if support
        .iter()
        .any(|&i| reference.contains(&analysis.features().axis().ids()[i]))
    {
        return Err(CompCorError::Invalid(
            "rank scoring voxels must be disjoint from reference voxels",
        ));
    }
    let k_max = candidates
        .scores()
        .iter()
        .map(Array2::ncols)
        .min()
        .unwrap_or(0);
    let columns = p
        .checked_add(product(k_max, lengths.len())?)
        .ok_or(CompCorError::Overflow)?;
    let block = support.len().min(options.block_features.get());
    let workspace = numeric_bytes(&[
        product(12, product(n, columns)?)?,
        product(10, product(columns, columns)?)?,
        product(
            10,
            product(n.checked_add(columns).ok_or(CompCorError::Overflow)?, block)?,
        )?,
        product(5, support.len())?,
    ])?;
    options.budget.check(workspace)?;

    let mut runs: Vec<_> = ranges
        .into_iter()
        .enumerate()
        .map(|(fold, range)| ScoreRun::new(base, &options, fold + 1, range))
        .collect::<Result<_>>()?;
    let (scoring_features, denominators) =
        scoring_support(analysis.data(), &support, &runs, block)?;
    // Score all ranks on exactly the same ordered, finite support. Cache
    // each held-out block on its first use only when all n * features
    // values fit alongside the existing working set. Otherwise retain
    // the original bounded block path without increasing its minimum.
    let spare_values = (options.budget.bytes() - workspace) / size_of::<f64>();
    if k_max > 0 && n <= spare_values / scoring_features.len() {
        for run in &mut runs {
            run.targets = Some(Vec::new());
        }
    }
    let mut medians = Vec::with_capacity(k_max + 1);
    let mut invalid_runs = Vec::with_capacity(k_max + 1);
    for k in 0..=k_max {
        let model = candidates.augmented_spec(base, k, options.budget)?;
        let outputs = OutputSpec::new(EstimandSet::coefficients(
            options
                .task_columns
                .iter()
                .map(|&j| base.columns.columns()[j].id().to_owned())
                .collect(),
            options.task_columns.to_vec(),
            model.columns.len(),
        )?);
        let mut squared_errors = vec![0.0; scoring_features.len()];
        let mut invalid_run = None;
        for (fold, run) in runs.iter_mut().enumerate() {
            match run.add_prediction_errors(
                &model,
                &outputs,
                analysis.data(),
                &scoring_features,
                options.block_features.get(),
                &mut squared_errors,
            ) {
                Err(CompCorError::Fit(FitError::NotEstimable))
                | Err(CompCorError::Fit(FitError::Invalid(
                    "no residual degrees of freedom or zero rank",
                ))) => {
                    invalid_run = Some(fold + 1);
                    break;
                }
                other => other?,
            }
        }
        if invalid_run.is_some() {
            medians.push(None);
        } else {
            for (error, &denominator) in squared_errors.iter_mut().zip(&denominators) {
                *error = 1.0 - *error / denominator;
            }
            if squared_errors.iter().any(|score| !score.is_finite()) {
                return Err(CompCorError::Invalid("nonfinite leave-one-run-out scores"));
            }
            medians.push(Some(median(&mut squared_errors)));
        }
        invalid_runs.push(invalid_run);
    }

    drop(runs);
    if let Some(run) = invalid_runs[0] {
        return Err(CompCorError::NonestimableBaselineFold { run });
    }
    let baseline = medians[0].expect("every valid candidate records a median");
    let best = medians.iter().flatten().copied().fold(baseline, f64::max);
    let gain = best - baseline;
    // Reconstructing the maximum via subtraction and addition can round
    // either side of it, even when the fraction is exactly one.
    let threshold = if options.gain_fraction == 1.0 {
        best
    } else {
        (baseline + options.gain_fraction * gain).min(best)
    };
    let chosen_rank = if gain <= 64.0 * f64::EPSILON * baseline.abs().max(best.abs()).max(1.0) {
        0
    } else {
        medians
            .iter()
            .position(|score| score.is_some_and(|score| score >= threshold))
            .ok_or(CompCorError::Invalid(
                "no valid CompCor rank reached the selection threshold",
            ))?
    };

    let mut final_model = candidates.augment_prefix(base, chosen_rank, options.budget)?;
    let column_ids = |positions: &[usize]| {
        positions
            .iter()
            .map(|&j| base.columns.columns()[j].id().to_owned())
            .collect()
    };
    Arc::make_mut(&mut final_model.receipt).rank_selection = Some(CompCorRankSelection {
        chosen_rank,
        median_r_squared: medians,
        invalid_runs,
        scoring_voxels: scoring_features.len(),
        excluded_scoring_voxels: support.len() - scoring_features.len(),
        gain_fraction: options.gain_fraction,
        task_columns: column_ids(options.task_columns),
        scoring_drift_columns: column_ids(options.scoring_drift_columns),
        scoring_sha256: super::input_hash(
            analysis.features(),
            &scoring_features,
            selection.retained_indices(),
            base.design.view(),
        ),
    });
    Ok(final_model)
}

fn column_set(columns: &[usize], width: usize) -> Result<HashSet<usize>> {
    let set: HashSet<_> = columns.iter().copied().collect();
    if set.is_empty() || set.len() != columns.len() || set.iter().any(|&j| j >= width) {
        return Err(CompCorError::Invalid(
            "column roles require nonempty unique in-bounds positions",
        ));
    }
    Ok(set)
}

struct ScoreRun {
    rows: Range<usize>,
    drift: Array2<f64>,
    task: Array2<f64>,
    targets: Option<Vec<Array2<f64>>>,
}

impl ScoreRun {
    fn new(
        base: &ModelSpec,
        options: &CompCorRankOptions<'_>,
        fold: usize,
        rows: Range<usize>,
    ) -> Result<Self> {
        let n = rows.len();
        let nuisance = DMatrix::from_fn(n, options.scoring_drift_columns.len(), |i, j| {
            base.design[(rows.start + i, options.scoring_drift_columns[j])]
        });
        let basis = orthonormal_span(nuisance, base.tolerance, fold, "scoring drift SVD")?;
        if basis.ncols() == 0 || basis.ncols() >= n {
            return Err(CompCorError::Invalid(
                "each scoring run needs nonsaturated drift with an intercept",
            ));
        }
        let drift = Array2::from_shape_fn((n, basis.ncols()), |(i, j)| basis[(i, j)]);
        let constant = Array2::ones((n, 1));
        let remaining = residualize(&drift, constant);
        if remaining.iter().map(|v| v * v).sum::<f64>() > n as f64 * 1e-16 {
            return Err(CompCorError::Invalid(
                "scoring drift must span a run intercept",
            ));
        }
        let task = Array2::from_shape_fn((n, options.task_columns.len()), |(i, j)| {
            base.design[(rows.start + i, options.task_columns[j])]
        });
        Ok(Self {
            rows,
            task: residualize(&drift, task),
            targets: None,
            drift,
        })
    }

    fn add_prediction_errors(
        &mut self,
        base: &ModelSpec,
        outputs: &OutputSpec,
        data: ArrayView2<'_, f64>,
        features: &[usize],
        block_size: usize,
        errors: &mut [f64],
    ) -> Result<()> {
        let design = base.design.view();
        let training: Vec<_> = (0..self.rows.start)
            .chain(self.rows.end..design.nrows())
            .collect();
        let training_design = design.select(Axis(0), &training);
        let model =
            LinearModel::new(training_design.view(), base.tolerance)?.with_backend(base.backend);
        let plan = model.prepare_outputs(outputs)?;
        let mut workspace = plan.workspace(block_size.min(features.len()))?;
        for (index, (block, error)) in features
            .chunks(block_size)
            .zip(errors.chunks_mut(block_size))
            .enumerate()
        {
            let train = read_columns(data, &training, block);
            let summary = plan.run_into(train.view(), &mut workspace)?;
            let SummaryView::Estimates(estimate) = summary else {
                unreachable!("requested estimates without uncertainty")
            };
            let predicted = self.task.dot(&estimate.estimates());
            let temporary;
            let target = if let Some(cache) = &mut self.targets {
                if index == cache.len() {
                    cache.push(Self::target(&self.rows, &self.drift, data, block));
                }
                &cache[index]
            } else {
                temporary = Self::target(&self.rows, &self.drift, data, block);
                &temporary
            };
            for (j, total) in error.iter_mut().enumerate() {
                *total += predicted
                    .column(j)
                    .iter()
                    .zip(target.column(j))
                    .map(|(fit, observed)| (observed - fit).powi(2))
                    .sum::<f64>();
            }
        }
        Ok(())
    }

    fn target(
        rows: &Range<usize>,
        drift: &Array2<f64>,
        data: ArrayView2<'_, f64>,
        features: &[usize],
    ) -> Array2<f64> {
        let y = Array2::from_shape_fn((rows.len(), features.len()), |(i, j)| {
            data[(rows.start + i, features[j])]
        });
        residualize(drift, y)
    }
}

fn residualize(basis: &Array2<f64>, targets: Array2<f64>) -> Array2<f64> {
    let projected = basis.dot(&basis.t().dot(&targets));
    targets - projected
}

fn read_columns(data: ArrayView2<'_, f64>, rows: &[usize], features: &[usize]) -> Array2<f64> {
    Array2::from_shape_fn((rows.len(), features.len()), |(i, j)| {
        data[(rows[i], features[j])]
    })
}

fn scoring_support(
    data: ArrayView2<'_, f64>,
    support: &[usize],
    runs: &[ScoreRun],
    block_size: usize,
) -> Result<(Vec<usize>, Vec<f64>)> {
    let mut features = Vec::with_capacity(support.len());
    let mut denominators = Vec::with_capacity(support.len());
    for block in support.chunks(block_size) {
        let finite: Vec<_> = block
            .iter()
            .copied()
            .filter(|&feature| data.column(feature).iter().all(|v| v.is_finite()))
            .collect();
        if finite.is_empty() {
            continue;
        }
        let mut squared = vec![0.0; finite.len()];
        for run in runs {
            let targets = ScoreRun::target(&run.rows, &run.drift, data, &finite);
            for (total, target) in squared.iter_mut().zip(targets.columns()) {
                *total += target.iter().map(|v| v * v).sum::<f64>();
            }
        }
        for (feature, residual_signal) in finite.into_iter().zip(squared) {
            let total_signal = data.column(feature).iter().map(|v| v * v).sum::<f64>();
            if !total_signal.is_finite() || !residual_signal.is_finite() {
                return Err(CompCorError::Invalid(
                    "scoring response overflows; rescale the BOLD source",
                ));
            }
            if residual_signal > (64.0 * f64::EPSILON).powi(2) * total_signal {
                features.push(feature);
                denominators.push(residual_signal);
            }
        }
    }
    if features.is_empty() {
        return Err(CompCorError::Invalid(
            "no usable scoring voxels after fixed drift removal",
        ));
    }
    Ok((features, denominators))
}

fn median(values: &mut [f64]) -> f64 {
    let middle = values.len() / 2;
    let even = values.len().is_multiple_of(2);
    let (lower, median, _) = values.select_nth_unstable_by(middle, f64::total_cmp);
    if even {
        0.5 * *median + 0.5 * lower.iter().copied().fold(f64::NEG_INFINITY, f64::max)
    } else {
        *median
    }
}
