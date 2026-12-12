//! Exact known-parameter AR whitening on a subset of the original observations.
use crate::{ArPlan, ArStart, NoiseError, Result, WhiteningPlan};
use nalgebra::{DMatrix, DVector};
use ndarray::{Array2, ArrayView2, ArrayViewMut2, Axis, Zip};

/// Validated original run lengths and strictly increasing retained row indices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObservationSelection {
    lengths: Vec<usize>,
    rows: Vec<usize>,
    total: usize,
}
impl ObservationSelection {
    pub fn new(lengths: Vec<usize>, rows: Vec<usize>) -> Result<Self> {
        let total = lengths
            .iter()
            .try_fold(0usize, |n, &r| n.checked_add(r))
            .ok_or(NoiseError::Invalid("run length overflow"))?;
        if lengths.is_empty()
            || lengths.contains(&0)
            || rows.is_empty()
            || rows.iter().any(|&r| r >= total)
            || rows.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(NoiseError::Invalid(
                "positive original runs and nonempty increasing unique retained rows required",
            ));
        }
        Ok(Self {
            lengths,
            rows,
            total,
        })
    }
    pub fn original_run_lengths(&self) -> &[usize] {
        &self.lengths
    }
    pub fn retained_indices(&self) -> &[usize] {
        &self.rows
    }
    pub fn original_observations(&self) -> usize {
        self.total
    }
    /// Select original rows before whitening. Excluded values are never inspected.
    pub fn select(&self, values: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        if values.nrows() != self.total || values.ncols() == 0 {
            return Err(NoiseError::Invalid("original matrix dimensions"));
        }
        let result = values.select(Axis(0), &self.rows);
        if result.iter().any(|v| !v.is_finite()) {
            return Err(NoiseError::Invalid("nonfinite retained values"));
        }
        Ok(result)
    }
}
/// Covariance model for gaps between retained observations within a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GapPolicy {
    /// Marginalize missing observations; retain the original run's covariance.
    Preserve,
    /// Start an independent segment at the first retained row and after each gap.
    Restart,
}
#[derive(Debug, Clone)]
struct Step {
    transition: DMatrix<f64>,
    gain: DVector<f64>,
    scale: f64,
}

/// A sequence of innovations with incomplete observed history. Once the
/// last p observations are known, no earlier state needs to be propagated.
#[derive(Debug, Clone)]
struct Transient {
    start: usize,
    steps: Vec<Step>,
}

#[derive(Debug, Clone)]
struct Run {
    first: usize,
    end: usize,
    phi: Vec<f64>,
    transients: Vec<Transient>,
}

#[derive(Debug, Clone)]
enum Kernel {
    Regular(ArPlan),
    Preserved(Vec<Run>),
}

/// Prepared innovations transform with fixed coefficients and unit innovation
/// variance. Only retained rows enter the fit. Applies the identical transform to
/// X and Y via GlsModel. No AR coefficient estimation or implicit order reduction.
/// Complete and restarted segments use the contiguous lag kernel. Across
/// preserved gaps, store O(p²) values per transient row and use O(p) scratch.
#[derive(Debug, Clone)]
pub struct SelectedArPlan {
    selection: ObservationSelection,
    kernel: Kernel,
}
impl SelectedArPlan {
    pub fn new(
        selection: ObservationSelection,
        coefficients: Vec<Vec<f64>>,
        startup: ArStart,
        gaps: GapPolicy,
    ) -> Result<Self> {
        if coefficients.len() != selection.lengths.len() {
            return Err(NoiseError::Invalid(
                "one AR coefficient vector per original run required",
            ));
        }
        let kernel = if gaps == GapPolicy::Restart || selection.rows.len() == selection.total {
            Kernel::Regular(regular_plan(&selection, coefficients, startup)?)
        } else {
            let mut runs = Vec::new();
            let (mut base, mut first) = (0, 0);
            for (&len, phi) in selection.lengths.iter().zip(coefficients) {
                crate::ar::stationary(&phi)?;
                let end = selection.rows.partition_point(|&row| row < base + len);
                if end > first {
                    let rows = &selection.rows[first..end];
                    let transients = prepare_transients(rows, base, first, &phi, startup)?;
                    runs.push(Run {
                        first,
                        end,
                        phi,
                        transients,
                    });
                }
                first = end;
                base += len;
            }
            Kernel::Preserved(runs)
        };
        Ok(Self { selection, kernel })
    }
    pub fn selection(&self) -> &ObservationSelection {
        &self.selection
    }
}

fn regular_plan(
    selection: &ObservationSelection,
    coefficients: Vec<Vec<f64>>,
    startup: ArStart,
) -> Result<ArPlan> {
    if selection.rows.len() == selection.total {
        return ArPlan::new(selection.lengths.clone(), coefficients, startup);
    }
    let mut lengths = Vec::new();
    let mut retained = Vec::new();
    let mut end = 0;
    let mut first = 0;
    for (&len, phi) in selection.lengths.iter().zip(coefficients) {
        end += len;
        let next = selection.rows.partition_point(|&row| row < end);
        if next == first {
            // Coefficients for excluded runs must still be valid.
            crate::ar::stationary(&phi)?;
            continue;
        }
        lengths.push(next - first);
        retained.push(phi);
        first = next;
    }
    let starts: Vec<_> = selection
        .rows
        .windows(2)
        .enumerate()
        .filter_map(|(i, w)| (w[1] != w[0] + 1).then_some(i + 1))
        .collect();
    ArPlan::new(lengths, retained, startup)?.with_resets(&starts)
}

fn prepare_transients(
    rows: &[usize],
    base: usize,
    first: usize,
    phi: &[f64],
    startup: ArStart,
) -> Result<Vec<Transient>> {
    let mut transients: Vec<Transient> = Vec::new();
    let p = phi.len();
    if p == 0 {
        return Ok(transients);
    }
    let mut transition = DMatrix::zeros(p, p);
    for (j, &v) in phi.iter().enumerate() {
        transition[(0, j)] = v;
    }
    for i in 1..p {
        transition[(i, i - 1)] = 1.;
    }
    let mut covariance = match startup {
        ArStart::Stationary => {
            let gamma = crate::ar::unit_acvf(phi)?;
            DMatrix::from_fn(p, p, |i, j| gamma[i.abs_diff(j)])
        }
        ArStart::ZeroHistory => {
            let mut m = DMatrix::zeros(p, p);
            m[(0, 0)] = 1.;
            m
        }
    };
    let mut known = 0;
    for (i, &row) in rows.iter().enumerate() {
        let selected = first + i;
        let missed = if i == 0 {
            row - base
        } else {
            row - rows[i - 1] - 1
        };
        if missed > 0 {
            known = 0;
        }
        if known == p {
            // The whole state is observed. Its conditional covariance
            // is exactly zero until the next missing observation.
            continue;
        }
        // The initial covariance describes the first original time point.
        // A leading gap matters for zero history even before the first sample.
        let mut elapsed = DMatrix::identity(p, p);
        for _ in 0..missed + usize::from(i != 0) {
            covariance = &transition * &covariance * transition.transpose();
            covariance[(0, 0)] += 1.;
            elapsed = &transition * elapsed;
        }
        let variance = covariance[(0, 0)];
        if !variance.is_finite() || variance <= 0. {
            return Err(NoiseError::Invalid("invalid selected innovation variance"));
        }
        let gain = covariance.column(0).into_owned() / variance;
        let scale = 1. / variance.sqrt();
        if covariance
            .iter()
            .chain(elapsed.iter())
            .chain(gain.iter())
            .any(|v| !v.is_finite())
            || !scale.is_finite()
        {
            return Err(NoiseError::Invalid("selected AR preparation overflow"));
        }
        known += 1;
        if known == p {
            covariance.fill(0.);
        } else {
            covariance -= (&gain * gain.transpose()) * variance;
            covariance.row_mut(0).fill(0.);
            covariance.column_mut(0).fill(0.);
            covariance = (&covariance + covariance.transpose()) * 0.5;
        }
        if transients
            .last()
            .is_none_or(|t| t.start + t.steps.len() != selected)
        {
            transients.push(Transient {
                start: selected,
                steps: Vec::new(),
            });
        }
        transients.last_mut().unwrap().steps.push(Step {
            transition: elapsed,
            gain,
            scale,
        });
    }
    Ok(transients)
}

impl WhiteningPlan for SelectedArPlan {
    fn observations(&self) -> usize {
        self.selection.rows.len()
    }
    fn apply(&self, values: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        if values.nrows() != self.observations() || values.ncols() == 0 {
            return Err(NoiseError::Invalid("selected matrix dimensions"));
        }
        let mut out = Array2::zeros(values.dim());
        self.apply_into(values, out.view_mut())?;
        Ok(out)
    }
    fn apply_into(
        &self,
        values: ArrayView2<'_, f64>,
        mut out: ArrayViewMut2<'_, f64>,
    ) -> Result<()> {
        let runs = match &self.kernel {
            Kernel::Regular(plan) => return plan.apply_into(values, out),
            Kernel::Preserved(runs) => runs,
        };
        if values.nrows() != self.observations()
            || values.ncols() == 0
            || out.dim() != values.dim()
            || !crate::finite::all_finite(values)
        {
            return Err(NoiseError::Invalid(
                "selected matrix dimensions or nonfinite values",
            ));
        }
        let max_p = runs.iter().map(|r| r.phi.len()).max().unwrap_or(0);
        let mut state = vec![0.; max_p];
        let mut prediction = vec![0.; max_p];
        for run in runs {
            let p = run.phi.len();
            let mut next = run.first;
            for transient in &run.transients {
                for t in next..transient.start {
                    crate::ar::apply_lags(values, &mut out, t, &run.phi, p);
                }
                transient.apply(
                    values,
                    &mut out,
                    run.first,
                    &mut state[..p],
                    &mut prediction[..p],
                );
                next = transient.start + transient.steps.len();
            }
            for t in next..run.end {
                crate::ar::apply_lags(values, &mut out, t, &run.phi, p);
            }
        }
        if !crate::finite::all_finite(out.view()) {
            return Err(NoiseError::Invalid("selected AR whitening overflow"));
        }
        Ok(())
    }
}

impl Transient {
    fn apply(
        &self,
        values: ArrayView2<'_, f64>,
        out: &mut ArrayViewMut2<'_, f64>,
        first: usize,
        state: &mut [f64],
        prediction: &mut [f64],
    ) {
        // With order one the previous retained observation is the whole state.
        if state.len() == 1 {
            for (i, step) in self.steps.iter().enumerate() {
                let t = self.start + i;
                if t == first {
                    Zip::from(out.row_mut(t))
                        .and(values.row(t))
                        .for_each(|y, &x| *y = x * step.scale);
                } else {
                    Zip::from(out.row_mut(t))
                        .and(values.row(t))
                        .and(values.row(t - 1))
                        .for_each(|y, &x, &prev| {
                            *y = (x - step.transition[(0, 0)] * prev) * step.scale
                        });
                }
            }
            return;
        }
        for feature in 0..values.ncols() {
            if self.start == first {
                state.fill(0.);
            } else {
                // An intervening direct lag row proves the preceding p
                // observations are consecutive in this original run.
                for (lag, value) in state.iter_mut().enumerate() {
                    *value = values[(self.start - lag - 1, feature)];
                }
            }
            for (i, step) in self.steps.iter().enumerate() {
                let row = self.start + i;
                for (k, predicted) in prediction.iter_mut().enumerate() {
                    *predicted = state
                        .iter()
                        .enumerate()
                        .map(|(j, &v)| step.transition[(k, j)] * v)
                        .sum();
                }
                let innovation = values[(row, feature)] - prediction[0];
                out[(row, feature)] = innovation * step.scale;
                for (k, v) in state.iter_mut().enumerate() {
                    *v = prediction[k] + step.gain[k] * innovation;
                }
            }
        }
    }
}
