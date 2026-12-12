//! Assignment-based inference for one randomized predictor.
//!
//! Use only when the original assignment law is known. Supply the actual
//! time course and predictors generated from the same experiment, including
//! restrictions on ordering, counterbalancing and stimulus convolution.
//! Never infer that law from observed correlations or shuffle scan rows.
//!
//! At each feature the sharp model is Y(z) = baseline + beta * x(z) for
//! **every** allowed assignment z. The baseline may be serially correlated.
//! Nuisances, censoring and preprocessing must be assignment-invariant under
//! that model. The 95% confidence statement averages over actual assignments
//! and any Monte Carlo reference draws. It does not cover arbitrary average
//! effects, an incorrect response shape or multiplicity across a map.
//!
//! ```
//! # use fmri_reg::Result;
//! # use ndarray::ArrayView2;
//! # fn example(nuisance: ArrayView2<'_, f64>, schedules: ArrayView2<'_, f64>,
//! #     responses: ArrayView2<'_, f64>) -> Result<()> {
//! use fmri_reg::output::randomization::RandomizedContrast;
//! // Column zero is observed. Other columns are independent draws from
//! // the assignment law, including any chance repeats.
//! let test = RandomizedContrast::new(nuisance, schedules, 1e-12)?;
//! for fit in test.fit_block(responses)? {
//!     let t = fit?;
//!     println!("{} {:?} p={}",t.effect,t.interval_95,t.p_value);
//! }
//! # Ok(()) }
//! ```

use crate::{factor_design, FitError, MatrixBackend, Result};
use ndarray::{Array2, ArrayView2};

/// A pointwise test of beta = 0 and the inversion of the two-sided test.
/// None means the entire real line is accepted, including when too few
/// distinct assignment directions support a finite interval.
#[derive(Debug, Clone, Copy)]
pub struct RandomizationResult {
    pub effect: f64,
    pub interval_95: Option<(f64, f64)>,
    pub p_value: f64,
}

/// Project the assignment library once and reuse it for multiple voxel blocks.
pub struct RandomizedContrast {
    basis: Array2<f64>,
    directions: Array2<f64>,
    length: f64,
    denominators: Vec<Option<(f64, f64)>>,
    backend: MatrixBackend,
}

fn norm(v: impl Iterator<Item = f64>) -> f64 {
    v.fold(0., f64::hypot)
}

fn project(basis: &Array2<f64>, y: &mut Array2<f64>) {
    if basis.ncols() > 0 {
        // A second pass suppresses leakage from large nuisance terms.
        for _ in 0..2 {
            *y -= &basis.dot(&basis.t().dot(y));
        }
    }
}

impl RandomizedContrast {
    /// All rows must be in the same retained order. Include an intercept
    /// and any common task response in the fixed nuisance design as needed.
    /// A zero-column nuisance matrix requests no projection. The first
    /// predictor is observed. Remaining columns must be independent draws
    /// from the original assignment law or the rest of a complete uniform
    /// enumeration. Do not remove repeats or redraw failed assignments.
    pub fn new(
        nuisance: ArrayView2<'_, f64>,
        assignments: ArrayView2<'_, f64>,
        relative_tolerance: f64,
    ) -> Result<Self> {
        let (n, count) = assignments.dim();
        if n < 2
            || count < 2
            || nuisance.nrows() != n
            || assignments.iter().any(|x| !x.is_finite())
            || !(relative_tolerance > 0. && relative_tolerance < 1.)
        {
            return Err(FitError::Invalid(
                "invalid assignment library, time dimension or tolerance",
            ));
        }
        let basis = if nuisance.ncols() == 0 {
            Array2::zeros((n, 0))
        } else {
            let (svd, r) = factor_design(nuisance, relative_tolerance)?;
            let u = svd.u.ok_or(FitError::Invalid("missing nuisance basis"))?;
            Array2::from_shape_fn((n, r), |(i, j)| u[(i, j)])
        };
        let mut x = assignments.to_owned();
        project(&basis, &mut x);
        let mut length = 0.;
        for (j, mut col) in x.columns_mut().into_iter().enumerate() {
            let size = norm(col.iter().copied());
            let original = norm(assignments.column(j).iter().copied());
            if !size.is_finite() || size <= relative_tolerance.max(64. * f64::EPSILON) * original {
                return Err(FitError::NotEstimable);
            }
            if j == 0 {
                length = size;
            }
            col.mapv_inplace(|z| z / size);
        }
        let directions = x.t().as_standard_layout().to_owned();
        let mut denominators = Vec::with_capacity(count - 1);
        let u = directions.row(0);
        for v in directions.rows().into_iter().skip(1) {
            // 1 ± u'v = ||u ± v||² / 2. Keep duplicate, complementary
            // and numerically indistinguishable assignments as certain ties.
            let mut minus = 0.;
            let mut plus = 0.;
            for (&a, &b) in u.iter().zip(v) {
                minus += 0.5 * (a - b).powi(2);
                plus += 0.5 * (a + b).powi(2);
            }
            denominators.push((minus.min(plus) > 1e-12).then_some((plus, minus)));
        }
        Ok(Self {
            basis,
            directions,
            length,
            denominators,
            backend: MatrixBackend::default(),
        })
    }

    pub fn with_backend(mut self, backend: MatrixBackend) -> Self {
        self.backend = backend;
        self
    }

    /// Includes the observed schedule.
    pub fn assignments(&self) -> usize {
        self.directions.nrows()
    }

    /// Number of additional assignments counted as ties for every null.
    pub fn certain_ties(&self) -> usize {
        self.denominators.iter().filter(|d| d.is_none()).count()
    }

    /// Time by feature. Scratch scales with block width times the number
    /// of times and assignments. Failed features retain their positions.
    /// Round endpoints outward for numerical ties. This can widen intervals
    /// when nearly all variation is explained by nuisance regressors.
    pub fn fit_block(&self, y: ArrayView2<'_, f64>) -> Result<Vec<Result<RandomizationResult>>> {
        if y.nrows() != self.basis.nrows() || y.ncols() == 0 {
            return Err(FitError::Invalid("randomization response dimensions"));
        }
        let mut residual = y.to_owned();
        let mut good = vec![true; y.ncols()];
        for (ok, mut col) in good.iter_mut().zip(residual.columns_mut()) {
            if col.iter().any(|v| !v.is_finite()) {
                *ok = false;
                col.fill(0.);
            }
        }
        project(&self.basis, &mut residual);
        let observed = self.directions.row(0);
        let mut coefficients = vec![0.; y.ncols()];
        let mut guard = vec![0.; y.ncols()];
        for (j, mut col) in residual.columns_mut().into_iter().enumerate() {
            let size = norm(col.iter().copied());
            let original = norm(y.column(j).iter().copied());
            if !size.is_finite() || !original.is_finite() {
                good[j] = false;
                col.fill(0.);
            } else if size <= 64. * f64::EPSILON * original {
                col.fill(0.);
            }
            guard[j] = (32. * f64::EPSILON * y.nrows() as f64) * original / self.length;
            let score = observed.dot(&col);
            coefficients[j] = score / self.length;
            col.scaled_add(-score, &observed);
        }
        let mut errors = Array2::zeros((self.assignments(), y.ncols()));
        self.backend
            .multiply(self.directions.view(), residual.view(), errors.view_mut());
        let mut lower = Vec::with_capacity(self.assignments());
        let mut upper = Vec::with_capacity(self.assignments());
        let k = self.assignments() / 20;
        Ok(errors
            .columns()
            .into_iter()
            .enumerate()
            .map(|(j, scores)| {
                let h = coefficients[j];
                if !good[j] || !h.is_finite() || scores.iter().any(|s| !s.is_finite()) {
                    return Err(FitError::Invalid(
                        "nonfinite randomization response or estimate",
                    ));
                }
                lower.clear();
                upper.clear();
                let mut included = 1;
                let mut ties = 0;
                for (&e, pair) in scores.iter().skip(1).zip(&self.denominators) {
                    // Put t=h-beta. |e + (v'x0)t| >= ||x0|| |t| holds
                    // between these two roots. Every interval contains t=0.
                    if let Some((plus, minus)) = pair {
                        let a = -(e / self.length) / plus;
                        let b = (e / self.length) / minus;
                        // Round outward before counting ties. Dividing
                        // by a small directional separation magnifies
                        // the dot product error in the corresponding root.
                        let lo = h - (a + guard[j] / plus).max(b + guard[j] / minus);
                        let hi = h - (a - guard[j] / plus).min(b - guard[j] / minus);
                        if !lo.is_finite() || !hi.is_finite() {
                            return Err(FitError::Invalid("randomization interval overflow"));
                        }
                        lower.push(lo);
                        upper.push(hi);
                        included += usize::from(lo <= 0. && hi >= 0.);
                    } else {
                        ties += 1;
                        included += 1;
                    }
                }
                let interval_95 = if k <= ties {
                    None
                } else {
                    // The plus-one p-value exceeds .05 iff at least k other
                    // schedules tie or exceed the observed absolute score.
                    let rank = k - ties;
                    let index = upper.len() - rank;
                    let lo = *lower.select_nth_unstable_by(rank - 1, f64::total_cmp).1;
                    let hi = *upper.select_nth_unstable_by(index, f64::total_cmp).1;
                    Some((lo, hi))
                };
                Ok(RandomizationResult {
                    effect: h,
                    interval_95,
                    p_value: included as f64 / self.assignments() as f64,
                })
            })
            .collect())
    }
}
