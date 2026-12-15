//! Finite-lag design-bias correction for stationary AR(1) on selected rows.
use crate::{
    ArStart, GapPolicy, NoiseError, ObservationSelection, Pooling, Result, SelectedArPlan,
};
use nalgebra::{DMatrix, DVector};
use ndarray::{linalg::general_mat_mul, Array2, ArrayView2, ArrayViewMut2, Axis, ShapeBuilder};

type Pairs = Vec<(usize, usize)>;
/// Estimation diagnostics. Covariances use residuals divided by residual_scale;
/// ratios and fitted AR coefficients are invariant to this normalization.
#[derive(Debug, Clone)]
pub struct SelectedAr1Diagnostics {
    pub coefficients: Vec<f64>,
    pub corrected_acvf: Vec<Vec<f64>>,
    pub pair_counts: Vec<Vec<usize>>,
    pub residual_scale: f64,
    pub correction_lags: usize,
    pub correction_condition: f64,
    pub design_rank: usize,
}
/// Reusable correction E[raw moments] = A * covariance_lags. For Run pooling,
/// A couples all run covariance vectors through the selected design projector.
/// Covariance beyond max_lag is truncated, an explicit approximation for AR(1).
pub struct SelectedAr1Estimator {
    selection: ObservationSelection,
    gaps: GapPolicy,
    pooling: Pooling,
    lag: usize,
    q: DMatrix<f64>,
    runs: Vec<Vec<usize>>,
    pairs: Vec<Pairs>,
    correction: Array2<f64>,
    inverse: DMatrix<f64>,
    condition: f64,
}
impl SelectedAr1Estimator {
    /// selected_design must have one row per retained original observation.
    /// Every requested moment must have support; the lag budget is never reduced.
    pub fn new(
        selected_design: ArrayView2<'_, f64>,
        selection: ObservationSelection,
        gaps: GapPolicy,
        pooling: Pooling,
        max_lag: usize,
        relative_tolerance: f64,
    ) -> Result<Self> {
        let n = selected_design.nrows();
        let p = selected_design.ncols();
        if n != selection.retained_indices().len()
            || p == 0
            || max_lag == 0
            || max_lag >= selection.original_observations()
            || !relative_tolerance.is_finite()
            || relative_tolerance <= 0.
            || relative_tolerance >= 1.
            || selected_design.iter().any(|v| !v.is_finite())
        {
            return Err(NoiseError::Invalid(
                "selected correction design, tolerance or lag budget",
            ));
        }
        let svd = crate::factor::checked_svd(selected_design).map_err(NoiseError::Invalid)?;
        let rank = svd
            .singular_values
            .iter()
            .filter(|&&s| s > svd.singular_values[0] * relative_tolerance)
            .count();
        if rank == 0 || n.saturating_sub(rank) < 3 {
            return Err(NoiseError::Invalid(
                "insufficient selected design rank or residual degrees of freedom",
            ));
        }
        let q = svd
            .u
            .ok_or(NoiseError::Invalid("selected design SVD failed"))?
            .columns(0, rank)
            .into_owned();
        let mut runs = vec![Vec::new(); selection.original_run_lengths().len()];
        let mut run_of = vec![0; n];
        let mut segment = vec![0; n];
        let mut run = 0;
        let mut end = selection.original_run_lengths()[0];
        let mut seg = 0;
        for (i, &row) in selection.retained_indices().iter().enumerate() {
            while row >= end {
                run += 1;
                end += selection.original_run_lengths()[run];
            }
            if i == 0 || run_of[i - 1] != run || row != selection.retained_indices()[i - 1] + 1 {
                seg += 1;
            }
            run_of[i] = run;
            segment[i] = seg;
            runs[run].push(i);
        }
        if matches!(pooling, Pooling::Run) && runs.iter().any(|r| r.len() < 3) {
            return Err(NoiseError::Invalid("runwise selected estimation needs at least three observations in every original run"));
        }
        let groups = if matches!(pooling, Pooling::Global) {
            1
        } else {
            runs.len()
        };
        let dim = groups
            .checked_mul(max_lag + 1)
            .ok_or(NoiseError::Invalid("correction size overflow"))?;
        if dim >= n {
            return Err(NoiseError::Invalid(
                "too many selected covariance moments for retained observations",
            ));
        }
        let mut pairs = vec![Vec::new(); dim];
        let rows = selection.retained_indices();
        for a in 0..n {
            let group = if matches!(pooling, Pooling::Global) {
                0
            } else {
                run_of[a]
            };
            for b in (0..=a).rev() {
                let lag = rows[a] - rows[b];
                if lag > max_lag || run_of[a] != run_of[b] {
                    break;
                }
                if matches!(gaps, GapPolicy::Restart) && segment[a] != segment[b] {
                    continue;
                }
                pairs[group * (max_lag + 1) + lag].push((a, b));
            }
        }
        if pairs.iter().any(Vec::is_empty) {
            return Err(NoiseError::Invalid(
                "unsupported selected lag: reduce explicit lag budget or change selection",
            ));
        }
        // R=C(I-QQ')=I-UV', where C removes each retained run mean.
        // B contains orthonormal run indicators; U=[B,CQ], V=[B,Q].
        let active: Vec<_> = runs.iter().filter(|r| !r.is_empty()).collect();
        let d = active.len() + rank;
        let mut u = DMatrix::zeros(n, d);
        let mut v = DMatrix::zeros(n, d);
        for (r, idx) in active.iter().enumerate() {
            let scale = 1. / (idx.len() as f64).sqrt();
            for &i in idx.iter() {
                u[(i, r)] = scale;
                v[(i, r)] = scale;
            }
            for j in 0..rank {
                let mean = idx.iter().map(|&i| q[(i, j)]).sum::<f64>() / idx.len() as f64;
                for &i in idx.iter() {
                    u[(i, active.len() + j)] = q[(i, j)] - mean;
                    v[(i, active.len() + j)] = q[(i, j)];
                }
            }
        }
        let mut correction = Array2::zeros((dim, dim));
        for k in 0..dim {
            let mut skv = DMatrix::zeros(n, d);
            for &(a, b) in &pairs[k] {
                for j in 0..d {
                    skv[(a, j)] += v[(b, j)];
                    if a != b {
                        skv[(b, j)] += v[(a, j)];
                    }
                }
            }
            let small = v.transpose() * &skv;
            let us = &u * small;
            for h in 0..dim {
                let mut total = 0.;
                for &(a, b) in &pairs[h] {
                    let mut value = if h == k { 1. } else { 0. };
                    for j in 0..d {
                        value -= skv[(a, j)] * u[(b, j)] + u[(a, j)] * skv[(b, j)];
                        value += us[(a, j)] * u[(b, j)];
                    }
                    total += value;
                }
                correction[(h, k)] = total / pairs[h].len() as f64;
            }
        }
        let a = DMatrix::from_fn(dim, dim, |i, j| correction[(i, j)]);
        let s = crate::factor::checked_svd(correction.view())
            .map_err(NoiseError::Invalid)?
            .singular_values;
        let condition = s[0] / s[dim - 1];
        if !condition.is_finite() || condition > 1e6 {
            return Err(NoiseError::Invalid(
                "ill-conditioned selected AR correction; reduce lag budget",
            ));
        }
        let inverse = a
            .lu()
            .try_inverse()
            .ok_or(NoiseError::Invalid("selected AR correction solve failed"))?;
        if inverse.iter().any(|v| !v.is_finite()) {
            return Err(NoiseError::Invalid("selected AR correction overflow"));
        }
        Ok(Self {
            selection,
            gaps,
            pooling,
            lag: max_lag,
            q,
            runs,
            pairs,
            correction,
            inverse,
            condition,
        })
    }
    pub fn bias_matrix(&self) -> &Array2<f64> {
        &self.correction
    }
    const PREDICTION_ROWS: usize = 64;

    /// Upper bound in f64 elements for the coordinates and prediction buffer
    /// used by [`Self::residualize_into`]. Excludes backend-private scratch.
    /// Pass the number of design columns if the retained rank is unknown.
    pub fn residual_workspace_values(rows: usize, rank: usize, features: usize) -> Option<usize> {
        rank.min(rows)
            .checked_add(rows.min(Self::PREDICTION_ROWS))?
            .checked_mul(features)
    }

    /// Replace representative data on the retained rows by its OLS residuals.
    /// Reuse exactly the basis used by the correction, including rank truncation.
    /// Form predictions separately in bounded tiles before subtracting.
    pub fn residualize_into(&self, mut data: ArrayViewMut2<'_, f64>) -> Result<()> {
        if data.nrows() != self.q.nrows()
            || data.ncols() == 0
            || !crate::finite::all_finite(data.view())
        {
            return Err(NoiseError::Invalid(
                "selected representative data dimensions or values",
            ));
        }
        let q = ArrayView2::from_shape(self.q.shape().f(), self.q.as_slice())
            .expect("dense column-major correction basis");
        let coordinates = q.t().dot(&data);
        // C -= Q * coordinates can lose C when large partial products
        // cancel across inner blocks. Keep C intact until the sum is final.
        let rows = data.nrows().min(Self::PREDICTION_ROWS);
        let mut buffer = Array2::zeros((rows, data.ncols()));
        for (basis, mut values) in q
            .axis_chunks_iter(Axis(0), rows)
            .zip(data.axis_chunks_iter_mut(Axis(0), rows))
        {
            let mut fitted = buffer.slice_mut(ndarray::s![..basis.nrows(), ..]);
            general_mat_mul(1., &basis, &coordinates, 0., &mut fitted);
            values -= &fitted;
        }
        if !crate::finite::all_finite(data.view()) {
            return Err(NoiseError::Invalid("selected residual projection overflow"));
        }
        Ok(())
    }

    /// Residuals must be from OLS on this retained design. Orthogonality is checked;
    /// callers remain responsible for the original row identities and provenance.
    pub fn fit(
        &self,
        residuals: ArrayView2<'_, f64>,
    ) -> Result<(SelectedArPlan, SelectedAr1Diagnostics)> {
        let mut diagnostics = self.positive_moments(residuals)?;
        let mut phi = Vec::new();
        for g in &diagnostics.corrected_acvf {
            let coefficient = g[1] / g[0];
            if !coefficient.is_finite() || coefficient.abs() >= 1. {
                return Err(NoiseError::Invalid(
                    "nonstationary corrected selected AR1 estimate; no clipping or fallback",
                ));
            }
            phi.push(coefficient);
        }
        diagnostics.coefficients = if matches!(self.pooling, Pooling::Global) {
            vec![phi[0]; self.runs.len()]
        } else {
            phi
        };
        let plan = SelectedArPlan::new(
            self.selection.clone(),
            diagnostics.coefficients.iter().map(|&p| vec![p]).collect(),
            ArStart::Stationary,
            self.gaps,
        )?;
        Ok((plan, diagnostics))
    }
    fn positive_moments(&self, residuals: ArrayView2<'_, f64>) -> Result<SelectedAr1Diagnostics> {
        let moments = self.moments(residuals)?;
        if moments.corrected_acvf.iter().any(|g| g[0] <= 0.) {
            return Err(NoiseError::Invalid(
                "nonpositive corrected selected variance",
            ));
        }
        Ok(moments)
    }

    /// Return corrected covariance moments before choosing an AR order. The
    /// coefficients vector is empty. These estimates can be indefinite, even
    /// at lag zero. Pool them first, then require positive variance and a
    /// valid covariance before constructing a stationary transform. Both
    /// strict selected AR fitters still reject nonpositive variance.
    /// Residual columns are scaled together by the reported maximum magnitude.
    pub fn moments(&self, residuals: ArrayView2<'_, f64>) -> Result<SelectedAr1Diagnostics> {
        let (n, features) = residuals.dim();
        if n != self.q.nrows() || features == 0 || residuals.iter().any(|v| !v.is_finite()) {
            return Err(NoiseError::Invalid(
                "selected correction residual dimensions or values",
            ));
        }
        let scale = residuals.iter().map(|v| v.abs()).fold(0., f64::max);
        if scale <= 0. {
            return Err(NoiseError::Invalid("zero selected residual variance"));
        }
        let mut raw = vec![0.; self.pairs.len()];
        let mut norm = 0.;
        let mut projected = 0.;
        let mut centered = vec![0.; n];
        for j in 0..features {
            for i in 0..n {
                centered[i] = residuals[(i, j)] / scale;
                norm += centered[i] * centered[i];
            }
            for k in 0..self.q.ncols() {
                let z = (0..n).map(|i| self.q[(i, k)] * centered[i]).sum::<f64>();
                projected += z * z;
            }
            for idx in &self.runs {
                if !idx.is_empty() {
                    let mean = idx.iter().map(|&i| centered[i]).sum::<f64>() / idx.len() as f64;
                    for &i in idx {
                        centered[i] -= mean;
                    }
                }
            }
            for (h, pairs) in self.pairs.iter().enumerate() {
                raw[h] += pairs
                    .iter()
                    .map(|&(a, b)| centered[a] * centered[b])
                    .sum::<f64>()
                    / pairs.len() as f64
                    / features as f64;
            }
        }
        if !norm.is_finite() || !projected.is_finite() || projected > norm * 1e-12 {
            return Err(NoiseError::Invalid(
                "residuals incompatible with selected OLS projection",
            ));
        }
        let corrected = &self.inverse * DVector::from_vec(raw);
        let mut gammas = Vec::new();
        for group in 0..corrected.len() / (self.lag + 1) {
            let g = corrected
                .rows(group * (self.lag + 1), self.lag + 1)
                .iter()
                .copied()
                .collect::<Vec<_>>();
            if g.iter().any(|v| !v.is_finite()) {
                return Err(NoiseError::Invalid("nonfinite corrected selected moment"));
            }
            gammas.push(g);
        }
        let diagnostics = SelectedAr1Diagnostics {
            coefficients: Vec::new(),
            corrected_acvf: gammas,
            pair_counts: self
                .pairs
                .chunks(self.lag + 1)
                .map(|chunk| chunk.iter().map(Vec::len).collect())
                .collect(),
            residual_scale: scale,
            correction_lags: self.lag,
            correction_condition: self.condition,
            design_rank: self.q.ncols(),
        };
        Ok(diagnostics)
    }
}

/// Strict fixed-order solve diagnostics, one set per original run.
#[derive(Debug, Clone)]
pub struct SelectedArDiagnostics {
    pub coefficients: Vec<Vec<f64>>,
    pub corrected_acvf: Vec<Vec<f64>>,
    pub pair_counts: Vec<Vec<usize>>,
    pub residual_scale: f64,
    pub correction_lags: usize,
    pub correction_condition: f64,
    pub design_rank: usize,
    /// Condition number of the normalized p-by-p Yule-Walker covariance.
    pub yule_walker_condition: Vec<f64>,
    /// Minimum 1-|reflection coefficient| in the stationarity recursion.
    pub stability_margin: Vec<f64>,
    /// Innovation variance divided by corrected lag-zero variance.
    pub innovation_variance_fraction: Vec<f64>,
}
/// Stationary fixed-order AR estimator using the same retained-design moments
/// as AR1. The full lag budget is corrected before the first p+1 lags are used.
pub struct SelectedArEstimator {
    correction: SelectedAr1Estimator,
    order: usize,
}
impl SelectedArEstimator {
    /// Reuse an already prepared correction; order must be 1..=correction_lags.
    pub fn new(correction: SelectedAr1Estimator, order: usize) -> Result<Self> {
        if order == 0 || order > correction.lag {
            return Err(NoiseError::Invalid(
                "positive selected AR order must not exceed correction lag budget",
            ));
        }
        Ok(Self { correction, order })
    }
    pub fn bias_matrix(&self) -> &Array2<f64> {
        self.correction.bias_matrix()
    }
    pub fn fit(
        &self,
        residuals: ArrayView2<'_, f64>,
    ) -> Result<(SelectedArPlan, SelectedArDiagnostics)> {
        let diagnostics = self.estimate(residuals)?;
        let plan = SelectedArPlan::new(
            self.correction.selection.clone(),
            diagnostics.coefficients.clone(),
            ArStart::Stationary,
            self.correction.gaps,
        )?;
        Ok((plan, diagnostics))
    }

    /// Estimate stationary parameters from the selected OLS residuals without
    /// constructing a whitening plan. The final fit may use other rows.
    pub fn estimate(&self, residuals: ArrayView2<'_, f64>) -> Result<SelectedArDiagnostics> {
        let moments = self.correction.positive_moments(residuals)?;
        let mut coefficients = Vec::new();
        let mut conditions = Vec::new();
        let mut margins = Vec::new();
        let mut fractions = Vec::new();
        for gamma in &moments.corrected_acvf {
            let (phi, condition, margin, fraction) = solve_selected_ar(gamma, self.order)?;
            coefficients.push(phi);
            conditions.push(condition);
            margins.push(margin);
            fractions.push(fraction);
        }
        if matches!(self.correction.pooling, Pooling::Global) {
            let runs = self.correction.runs.len();
            coefficients = vec![coefficients[0].clone(); runs];
            conditions = vec![conditions[0]; runs];
            margins = vec![margins[0]; runs];
            fractions = vec![fractions[0]; runs];
        }
        Ok(SelectedArDiagnostics {
            coefficients,
            corrected_acvf: moments.corrected_acvf,
            pair_counts: moments.pair_counts,
            residual_scale: moments.residual_scale,
            correction_lags: moments.correction_lags,
            correction_condition: moments.correction_condition,
            design_rank: moments.design_rank,
            yule_walker_condition: conditions,
            stability_margin: margins,
            innovation_variance_fraction: fractions,
        })
    }
}
fn solve_selected_ar(gamma: &[f64], order: usize) -> Result<(Vec<f64>, f64, f64, f64)> {
    let covariance = DMatrix::from_fn(order, order, |i, j| gamma[i.abs_diff(j)] / gamma[0]);
    let singular = crate::factor::checked_matrix_svd(&covariance)
        .map_err(NoiseError::Invalid)?
        .singular_values;
    let condition = singular[0] / singular[order - 1];
    if !condition.is_finite() || condition > 1e6 {
        return Err(NoiseError::Invalid(
            "ill-conditioned selected Yule-Walker covariance",
        ));
    }
    let cholesky = covariance.cholesky().ok_or(NoiseError::Invalid(
        "selected Yule-Walker covariance is not positive definite",
    ))?;
    let rhs = DVector::from_iterator(order, gamma[1..=order].iter().map(|g| g / gamma[0]));
    let solution = cholesky.solve(&rhs);
    let fraction = 1. - solution.dot(&rhs);
    if !fraction.is_finite() || fraction <= 0. {
        return Err(NoiseError::Invalid(
            "nonpositive selected AR innovation variance; no repair or fallback",
        ));
    }
    let phi = solution.as_slice().to_vec();
    crate::ar::stationary(&phi)?;
    let mut a = phi.clone();
    let mut margin = 1.0_f64;
    while let Some(&k) = a.last() {
        margin = margin.min(1. - k.abs());
        let m = a.len() - 1;
        a = (0..m)
            .map(|j| (a[j] + k * a[m - j - 1]) / (1. - k * k))
            .collect();
    }
    Ok((phi, condition, margin, fraction))
}
#[cfg(test)]
mod strict_selected_ar_tests {
    use super::*;
    #[test]
    fn rejects_invalid_yule_walker_systems_without_repair() {
        assert!(solve_selected_ar(&[1., 1., 1.], 2).is_err());
        assert!(solve_selected_ar(&[1., 1. - 1e-8, 0.], 2).is_err());
        assert!(solve_selected_ar(&[1., 2., 0.], 2).is_err());
        assert!(solve_selected_ar(&[1., 0., 2.], 2).is_err());
        let (phi, _, margin, fraction) = solve_selected_ar(&[1., 0., 0.], 2).unwrap();
        assert_eq!(phi, vec![0., 0.]);
        assert_eq!(margin, 1.);
        assert_eq!(fraction, 1.);
    }

    #[test]
    fn selected_projection_bounds_scratch_and_checks_overflow() {
        let cost = SelectedAr1Estimator::residual_workspace_values;
        assert_eq!(cost(17, 3, 4), Some(20 * 4));
        assert_eq!(cost(1024, 8, 64), Some(72 * 64));
        assert_eq!(cost(100, 8, usize::MAX), None);
        assert_eq!(cost(usize::MAX, usize::MAX, 1), None);
    }

    #[test]
    fn selected_projection_keeps_unit_residuals_when_large_terms_cancel() {
        // Use an exactly orthonormal Walsh basis so the test isolates the
        // residual kernel from SVD rounding. The span is all 512-periodic
        // series. Equal spikes lie in it, opposite unit impulses do not.
        let (n, rank) = (1024_usize, 512_usize);
        let mut estimator = SelectedAr1Estimator::new(
            Array2::ones((n, 1)).view(),
            ObservationSelection::new(vec![n], (0..n).collect()).unwrap(),
            GapPolicy::Preserve,
            Pooling::Global,
            1,
            1e-12,
        )
        .unwrap();
        estimator.q = DMatrix::from_fn(n, rank, |i, j| {
            if (i & j).count_ones().is_multiple_of(2) {
                1. / 32.
            } else {
                -1. / 32.
            }
        });
        let mut y = Array2::from_shape_fn((n, 3), |(i, j)| {
            let amplitude = (j + 1) as f64;
            match i {
                0 => amplitude,
                512 => -amplitude,
                256 | 768 => 2f64.powi(60),
                _ => 0.,
            }
        });
        estimator.residualize_into(y.view_mut()).unwrap();
        for ((i, j), &v) in y.indexed_iter() {
            let expected = match i {
                0 => (j + 1) as f64,
                512 => -((j + 1) as f64),
                _ => 0.,
            };
            assert_eq!(v, expected, "row {i}, feature {j}");
        }
    }
}
