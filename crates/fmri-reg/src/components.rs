//! Pooled, FAST-style covariance components for short fMRI time courses.
//!
//! The lag dictionary uses the exponential time scales and polynomial orders of
//! SPM FAST. This is a distinct estimator: an explicit white component, a
//! rank-revealing compression of sampled lags, residual energy normalization,
//! ridge and log-determinant regularization, and a Fisher scoring line search.
//! Signed coefficients are permitted. The exponential derivatives themselves
//! need not be positive definite. Only a positive definite sum is whitened.
//!
//! Pass the full retained design, including any high-pass or drift covariates.
//! One shape, shared across supplied features and runs, is estimated. No
//! activation threshold is applied. Split into parcels upstream if appropriate.
//!
//! ```
//! # use fmri_reg::{Result,temporal::TemporalDesign,components::{FastDesign,FastOptions}};
//! # use ndarray::{ArrayView1,ArrayView2};
//! # fn estimate(d:TemporalDesign, y:ArrayView2<'_,f64>, c:ArrayView1<'_,f64>)->Result<()> {
//! let fast = FastDesign::new(d, 1.2)?;
//! let fit = fast.estimate(y, FastOptions::default())?;
//! let test = fast.design().t_contrast(fit.plan(), y, c)?;
//! # Ok(()) }
//! ```
use crate::{temporal::TemporalDesign, FitError, Result};
use fmri_noise::{NoiseError, ObservationSelection, WhiteningPlan};
use nalgebra::{DMatrix, DVector};
use ndarray::{Array2, ArrayView2};
use std::collections::BTreeMap;

/// Dense correlation factor for selected observations. The lower triangular
/// factor and matrix are materialized. Use it for modest time dimensions.
#[derive(Debug)]
pub struct CorrelationPlan {
    correlation: Array2<f64>,
    lower: DMatrix<f64>,
}

impl CorrelationPlan {
    pub(crate) fn new(c: DMatrix<f64>) -> Result<Self> {
        let n = c.nrows();
        if n == 0
            || n != c.ncols()
            || c.iter().any(|v| !v.is_finite())
            || (0..n).any(|i| (c[(i, i)] - 1.).abs() > 1e-10)
            || (0..n).any(|i| (0..i).any(|j| c[(i, j)] != c[(j, i)]))
        {
            return Err(FitError::Invalid("invalid correlation matrix"));
        }
        let correlation = Array2::from_shape_fn((n, n), |ij| c[ij]);
        let lower = c
            .cholesky()
            .ok_or(FitError::Invalid("indefinite fitted correlation"))?
            .l();
        Ok(Self { correlation, lower })
    }

    pub fn correlation(&self) -> &Array2<f64> {
        &self.correlation
    }
}

impl WhiteningPlan for CorrelationPlan {
    fn observations(&self) -> usize {
        self.lower.nrows()
    }
    fn apply(&self, x: ArrayView2<'_, f64>) -> fmri_noise::Result<Array2<f64>> {
        if x.nrows() != self.observations() || x.ncols() == 0 || !crate::finite::all_finite(x) {
            return Err(NoiseError::Invalid(
                "correlation whitening dimensions or values",
            ));
        }
        let mut y = DMatrix::from_fn(x.nrows(), x.ncols(), |i, j| x[(i, j)]);
        if !self.lower.solve_lower_triangular_mut(&mut y) || y.iter().any(|v| !v.is_finite()) {
            return Err(NoiseError::Invalid("correlation whitening failed"));
        }
        Ok(Array2::from_shape_fn(x.dim(), |ij| y[ij]))
    }
}

/// Controls for the normalized, penalized restricted likelihood.
#[derive(Clone, Copy, Debug)]
pub struct FastOptions {
    /// Positive weight for both squared off-diagonal covariance (halved)
    /// and the sum of lambda - log(lambda) - 1 over covariance eigenvalues.
    /// The second term penalizes singularity even in projected-out directions.
    pub ridge: f64,
    /// Relative tolerance for the predicted decrease in the objective per df.
    pub tolerance: f64,
    pub max_iterations: usize,
}
impl Default for FastOptions {
    fn default() -> Self {
        Self {
            ridge: 0.01,
            tolerance: 1e-9,
            max_iterations: 48,
        }
    }
}

/// An estimated pooled shape and its optimization diagnostics.
pub struct FastFit {
    plan: CorrelationPlan,
    /// Fitted variance prior to normalizing the diagonal to one.
    pub scale: f64,
    /// Penalized objective, starting at white noise, then every accepted step.
    pub objective: Vec<f64>,
    pub backtracks: usize,
    /// Predicted objective improvement per residual degree of freedom.
    pub decrement: f64,
}
impl FastFit {
    pub fn plan(&self) -> &CorrelationPlan {
        &self.plan
    }
}

/// Reusable sampled exponential-polynomial dictionary. Storage O(K n²).
pub struct FastDesign {
    design: TemporalDesign,
    basis: Vec<DMatrix<f64>>,
    q: DMatrix<f64>,
    scales: Vec<f64>,
}

// Cross-run covariance is zero. A retained pair at times 1 and 5 is lag 4,
// even when all intermediate rows were removed.
pub(crate) fn lag_indices(selection: &ObservationSelection) -> DMatrix<usize> {
    let rows = selection.retained_indices();
    let mut end = 0;
    let mut times = selection.original_run_lengths().iter();
    let mut groups = Vec::with_capacity(rows.len());
    for &t in rows {
        while end <= t {
            end += times.next().expect("validated time");
        }
        groups.push(end);
    }
    DMatrix::from_fn(rows.len(), rows.len(), |i, j| {
        if groups[i] == groups[j] {
            rows[i].abs_diff(rows[j])
        } else {
            usize::MAX
        }
    })
}

fn dictionary(d: &TemporalDesign, scales: &[f64], tr: f64) -> Result<Vec<DMatrix<f64>>> {
    let lags = lag_indices(&d.selection);
    let n = lags.nrows();
    let mut counts = BTreeMap::new();
    for &h in lags.iter().filter(|&&h| h != usize::MAX && h != 0) {
        *counts.entry(h).or_insert(0usize) += 1;
    }
    let sampled: Vec<_> = counts.into_iter().collect();
    if sampled.is_empty() {
        return Err(FitError::Invalid("no within-run lag pairs"));
    }
    // Weighted left singular vectors give orthogonal matrices in the
    // Frobenius metric. Keep the diagonal separate to anchor the white model.
    let mut columns = Array2::from_shape_fn((sampled.len(), 3 * scales.len()), |(i, k)| {
        let (lag, freq) = sampled[i];
        let u = lag as f64 * (tr / scales[k / 3]);
        if u > 745. {
            0.
        } else {
            (freq as f64).sqrt() * u.powi((k % 3) as i32) * (-u).exp()
        }
    });
    for mut column in columns.columns_mut() {
        let len = column.dot(&column).sqrt();
        if len > 1e-14 {
            column /= len;
        }
    }
    let svd = crate::checked_svd(columns.view())?;
    let u = svd
        .u
        .ok_or(FitError::Invalid("component SVD unavailable"))?;
    let mut basis = vec![DMatrix::identity(n, n)];
    let map: BTreeMap<_, _> = sampled
        .iter()
        .enumerate()
        .map(|(i, &(h, _))| (h, i))
        .collect();
    let index = lags.map(|h| map.get(&h).copied().unwrap_or(usize::MAX));
    for (k, &s) in svd.singular_values.iter().enumerate() {
        if s <= svd.singular_values[0] * 1e-6 {
            break;
        }
        basis.push(index.map(|i| {
            if i == usize::MAX {
                0.
            } else {
                u[(i, k)] * (n as f64 / sampled[i].1 as f64).sqrt()
            }
        }));
    }
    if basis.len() < 2 {
        return Err(FitError::Invalid("unresolvable FAST components"));
    }
    Ok(basis)
}

struct State {
    covariance: DMatrix<f64>,
    projection: DMatrix<f64>,
    precision: DMatrix<f64>,
    objective: f64,
}

impl FastDesign {
    /// TR is in seconds. All runs must use the same TR. Censored gaps retain
    /// their original elapsed time. All columns of the supplied data are pooled.
    pub fn new(design: TemporalDesign, tr_seconds: f64) -> Result<Self> {
        if !tr_seconds.is_finite() || tr_seconds <= 0. || tr_seconds > 256. || tr_seconds / 4. == 0.
        {
            return Err(FitError::Invalid("invalid FAST repetition time"));
        }
        let first = (tr_seconds / 4.).log2().floor() as i32;
        let scales: Vec<_> = (first..=6).take(6).map(|i| 2f64.powi(i)).collect();
        if scales.is_empty() || scales[0] <= 0. || design.residual_df() < 3 {
            return Err(FitError::Invalid("insufficient FAST support"));
        }
        let basis = dictionary(&design, &scales, tr_seconds)?;
        let q = DMatrix::from_fn(design.q.nrows(), design.rank(), |i, j| design.q[(i, j)]);
        Ok(Self {
            design,
            basis,
            q,
            scales,
        })
    }

    pub fn design(&self) -> &TemporalDesign {
        &self.design
    }
    /// Includes the explicit white component.
    pub fn rank(&self) -> usize {
        self.basis.len()
    }
    pub fn timescales_seconds(&self) -> &[f64] {
        &self.scales
    }

    // Twice negative restricted log likelihood (up to constants), plus
    // ridge * (0.5 ||offdiag(C)||² + tr C - log|C| - n).
    // The orthonormal Q keeps this objective
    // independent of the original parameterization of the design.
    fn evaluate(&self, a: &DVector<f64>, sample: &DMatrix<f64>, penalty: f64) -> Option<State> {
        if a[0] <= 0. || a.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let n = sample.nrows();
        let mut covariance = DMatrix::zeros(n, n);
        for (&weight, k) in a.iter().zip(&self.basis) {
            for (out, &v) in covariance.iter_mut().zip(k.iter()) {
                *out += weight * v;
            }
        }
        let chol = covariance.clone().cholesky()?;
        let inv = chol.inverse();
        let iq = &inv * &self.q;
        let m = (self.q.transpose() * &iq).cholesky()?;
        let projection = &inv - &iq * m.solve(&iq.transpose());
        let objective = chol.ln_determinant()
            + m.ln_determinant()
            + projection.dot(sample)
            + 0.5 * penalty * a.rows(1, a.len() - 1).norm_squared()
            + (penalty / n as f64) * (covariance.trace() - chol.ln_determinant() - n as f64);
        objective.is_finite().then_some(State {
            covariance,
            projection,
            precision: inv,
            objective,
        })
    }

    // Pass contiguous column-major products to the same multiplication
    // backend as prepared GLM, using (P K)' = K' P'.
    fn square_product(p: &DMatrix<f64>, k: &DMatrix<f64>) -> DMatrix<f64> {
        let n = p.nrows();
        let mut out = DMatrix::zeros(n, n);
        crate::MatrixBackend::default().multiply(
            ArrayView2::from_shape((n, n), k.as_slice()).unwrap(),
            ArrayView2::from_shape((n, n), p.as_slice()).unwrap(),
            ndarray::ArrayViewMut2::from_shape((n, n), out.as_mut_slice()).unwrap(),
        );
        out
    }

    fn curvature(&self, p: &DMatrix<f64>) -> DMatrix<f64> {
        let products: Vec<_> = self
            .basis
            .iter()
            .map(|k| Self::square_product(p, k))
            .collect();
        let mut h = DMatrix::<f64>::zeros(self.rank(), self.rank());
        for (i, m) in products.iter().enumerate() {
            let t = m.transpose();
            for j in 0..=i {
                let value = t.dot(&products[j]);
                h[(i, j)] = value;
                h[(j, i)] = value;
            }
        }
        h
    }

    /// Fit a single covariance from retained time by feature data. Each
    /// series is projected off the design and normalized by its own residual
    /// energy. This is a working likelihood on a pooled second moment, not
    /// independent evidence from every spatial neighbor.
    pub fn estimate(
        &self,
        selected_y: ArrayView2<'_, f64>,
        options: FastOptions,
    ) -> Result<FastFit> {
        if !options.ridge.is_finite()
            || options.ridge <= 0.
            || !options.tolerance.is_finite()
            || options.tolerance <= 0.
            || options.tolerance >= 1.
            || options.max_iterations == 0
        {
            return Err(FitError::Invalid("invalid FAST optimization settings"));
        }
        let directions = self.design.residual_directions(selected_y)?;
        let df = self.design.residual_df() as f64;
        let b = directions.dot(&directions.t()) * (df / selected_y.ncols() as f64);
        let sample = DMatrix::from_fn(b.nrows(), b.ncols(), |i, j| b[(i, j)]);
        let r = self.rank();
        let penalty = options.ridge * b.nrows() as f64;
        let mut a = DVector::zeros(r);
        a[0] = 1.;
        let mut state = self
            .evaluate(&a, &sample, penalty)
            .ok_or(FitError::Invalid("FAST initialization"))?;
        let mut objective = vec![state.objective];
        let mut backtracks = 0;
        for _ in 0..options.max_iterations {
            let p = &state.projection;
            let n = p.nrows();
            let score =
                p - p * &sample * p + options.ridge * (DMatrix::identity(n, n) - &state.precision);
            let gradient = DVector::from_fn(r, |i, _| {
                score.dot(&self.basis[i]) + if i == 0 { 0. } else { penalty * a[i] }
            });
            // H_ij = tr(P K_i P K_j); P K_i is generally not symmetric.
            let mut fisher = self.curvature(p);
            // Exact log-determinant penalty curvature sees the full space.
            fisher += self.curvature(&state.precision) * options.ridge;
            for i in 1..r {
                fisher[(i, i)] += penalty;
            }
            let direction = fisher
                .cholesky()
                .ok_or(FitError::Invalid("singular FAST curvature"))?
                .solve(&gradient);
            let improvement = direction.dot(&gradient);
            if !improvement.is_finite() || improvement < 0. {
                return Err(FitError::Invalid("invalid FAST step"));
            }
            let decrement = improvement / df;
            if decrement <= options.tolerance {
                let plan = CorrelationPlan::new(state.covariance / a[0])?;
                return Ok(FastFit {
                    plan,
                    scale: a[0],
                    objective,
                    backtracks,
                    decrement,
                });
            }
            let mut accepted = None;
            for j in 0..32 {
                let scale = 0.5f64.powi(j);
                let trial = &a - scale * &direction;
                if let Some(next) = self.evaluate(&trial, &sample, penalty) {
                    if next.objective <= state.objective - 0.0001 * scale * improvement {
                        accepted = Some((trial, next));
                        break;
                    }
                }
                backtracks += 1;
            }
            (a, state) = accepted.ok_or(FitError::Invalid(
                "no descending positive definite FAST step",
            ))?;
            objective.push(state.objective);
        }
        Err(FitError::Invalid("FAST iteration limit"))
    }
}
