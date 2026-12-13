//! Finite-run projection correction for short-lag deviations from the library.
use super::likelihood::innovations;
use crate::{FitError, Result};
use nalgebra::DMatrix;
use ndarray::{Array2, ArrayView2};

pub(super) const LAGS: usize = 14;
pub(super) struct Correction {
    response: DMatrix<f64>,
    inverse: DMatrix<f64>,
}

impl Correction {
    pub(super) fn new(q: ArrayView2<'_, f64>) -> Result<Self> {
        let n = q.nrows();
        // E g_h = sum_j tr(T_j M T_h M) r_j / tr(T_h^2) for the
        // unnormalized residual moment and M = I - QQ'. T_j is the
        // symmetric indicator of lag j. Only the first LAGS rows are needed.
        let mut a = DMatrix::<f64>::zeros(LAGS, n);
        for h in 0..LAGS {
            let tq = Array2::from_shape_fn(q.dim(), |(i, l)| {
                let mut val = if i >= h { q[(i - h, l)] } else { 0. };
                if h > 0 && i + h < n {
                    val += q[(i + h, l)];
                }
                val
            });
            let b = tq.dot(&q.t());
            let c = q.dot(&q.t().dot(&tq)).dot(&q.t());
            for i in 0..n {
                for j in 0..=i {
                    let lag = i - j;
                    let v = f64::from(lag == h) - b[(i, j)] - b[(j, i)] + c[(i, j)];
                    a[(h, lag)] += if lag == 0 { v } else { 2. * v };
                }
            }
            a.row_mut(h)
                .scale_mut(1. / ((n - h) * if h == 0 { 1 } else { 2 }) as f64);
        }
        let short = a.columns(0, LAGS).into_owned();
        let inverse = short
            .clone()
            .try_inverse()
            .ok_or(FitError::Invalid("singular short-lag correction"))?;
        if !inverse.amax().is_finite()
            || inverse.amax() > 1e6
            || (&short * &inverse - DMatrix::identity(LAGS, LAGS)).amax() > 1e-8
        {
            return Err(FitError::Invalid("unstable short-lag correction"));
        }
        Ok(Self {
            response: a,
            inverse,
        })
    }

    pub(super) fn update(&self, base: &mut [f64], avg: &[f64], count: f64) -> Result<f64> {
        let mut fitted = &self.response * nalgebra::DVectorView::from_slice(base, base.len());
        let scale = fitted[0];
        for i in 0..LAGS {
            fitted[i] = avg[i] * scale - fitted[i];
        }
        let mut delta = &self.inverse * fitted;
        for (j, x) in delta.iter_mut().enumerate() {
            *x *= (-1.5 * (j as f64 / LAGS as f64).powi(2)).exp() * count / (count + 20.);
        }
        // Retain at least five percent of the base matrix in the Loewner
        // ordering (before unit normalization). Backtrack when necessary.
        let mut strength = 1.;
        let mut test: Vec<_> = base.iter().map(|x| 0.95 * x).collect();
        for _ in 0..32 {
            for i in 0..LAGS {
                test[i] = 0.95 * base[i] + strength * delta[i];
            }
            if innovations(&test).is_some() {
                for i in 0..LAGS {
                    base[i] += strength * delta[i];
                }
                let scale = base[0];
                for x in base {
                    *x /= scale;
                }
                return Ok(strength);
            }
            strength *= 0.5;
        }
        Err(FitError::Invalid("short-lag correction has no stable step"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expected_moments_match_direct_projection() {
        let n = 53;
        let q = Array2::from_shape_fn((n, 2), |(i, j)| {
            if j == 0 {
                1. / (n as f64).sqrt()
            } else {
                ((i as f64 + 0.5) * std::f64::consts::PI / n as f64).cos() * (2. / n as f64).sqrt()
            }
        });
        let c = Correction::new(q.view()).unwrap();
        let m = Array2::<f64>::eye(n) - q.dot(&q.t());
        let v = Array2::from_shape_fn((n, n), |(i, j)| 0.91_f64.powi(i.abs_diff(j) as i32));
        let expected = m.dot(&v).dot(&m);
        for h in 0..LAGS {
            let actual = (0..n).map(|i| c.response[(h, i)] * v[(0, i)]).sum::<f64>();
            let check = (0..n - h).map(|i| expected[(i, i + h)]).sum::<f64>() / (n - h) as f64;
            assert!((actual - check).abs() < 1e-12);
        }
    }
}
