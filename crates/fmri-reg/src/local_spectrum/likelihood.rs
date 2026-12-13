//! Exact angular restricted likelihood for complete, evenly spaced runs.
use super::product;
use crate::{FitError, Result};
use nalgebra::DMatrix;
use ndarray::ArrayView2;

// Return the last row of the unscaled innovations filter (diagonal first),
// final prediction variance, and log determinant of the Toeplitz matrix.
// The log determinant is the sum of log successive innovation variances.
pub(super) fn innovations(g: &[f64]) -> Option<(Vec<f64>, f64, f64)> {
    let mut variance = *g.first()?;
    if variance <= 0. || !variance.is_finite() {
        return None;
    }
    let mut ld = variance.ln();
    let mut f = Vec::with_capacity(g.len());
    f.push(1.);
    for h in 1..g.len() {
        let reflection = -f
            .iter()
            .zip(g[1..=h].iter().rev())
            .map(|(x, y)| x * y)
            .sum::<f64>()
            / variance;
        if reflection.abs() >= 1. || !reflection.is_finite() {
            return None;
        }
        variance *= 1. - reflection * reflection;
        if variance <= 1e-10 * g[0] {
            return None;
        }
        ld += variance.ln();
        for j in 1..=h / 2 {
            (f[j], f[h - j]) = (f[j] + reflection * f[h - j], f[h - j] + reflection * f[j]);
        }
        f.push(reflection);
    }
    Some((f, variance, ld))
}

// Symmetric Toeplitz inverse via the Gohberg-Semencul displacement identity.
// The update along diagonals uses two rank-one products. No dense inverse or
// determinant of an n x n matrix is needed for an assignment step.
fn precision(g: &[f64]) -> Result<(DMatrix<f64>, f64)> {
    let (f, v, ld) = innovations(g).ok_or(FitError::Invalid("indefinite local spectrum"))?;
    let n = f.len();
    let mut a = DMatrix::<f64>::zeros(n, n);
    for i in 0..n {
        a[(i, 0)] = f[i] / v;
        a[(0, i)] = a[(i, 0)];
    }
    for j in 1..n {
        let x = f[j] / v;
        let y = f[n - j] / v;
        for i in j..n {
            a[(i, j)] = a[(i - 1, j - 1)] + x * f[i] - y * f[n - i];
            a[(j, i)] = a[(i, j)];
        }
    }
    Ok((a, ld))
}

// Each column of r has unit OLS residual energy. Its unknown scale is
// integrated out separately. Q has orthonormal columns so the determinant
// of U'C U in an orthogonal complement equals |C| |Q'C^-1 Q|.
pub(super) fn assign(
    g: &[f64],
    q: &DMatrix<f64>,
    r: ArrayView2<'_, f64>,
    mut score: ndarray::ArrayViewMut1<'_, f64>,
    mut weight: ndarray::ArrayViewMut1<'_, f64>,
) -> Result<()> {
    let (a, ld) = precision(g)?;
    let df = (q.nrows() - q.ncols()) as f64;
    let aq = &a * q;
    let chol = (q.transpose() * &aq)
        .cholesky()
        .ok_or(FitError::Invalid("local spectral design precision"))?;
    let proj = a - &aq * chol.solve(&aq.transpose());
    let logdet = ld + chol.ln_determinant();
    // nalgebra stores the matrix in column-major order. Use the transpose
    // directly since it defines the same quadratic form.
    let view = ArrayView2::from_shape((r.nrows(), r.nrows()), proj.as_slice()).unwrap();
    let z = product(view, r);
    for i in 0..r.ncols() {
        let rss = z.column(i).dot(&r.column(i));
        if !rss.is_finite() || rss <= 0. || !logdet.is_finite() {
            return Err(FitError::DegenerateVariance);
        }
        score[i] = -0.5 * (logdet + df * rss.ln());
        weight[i] = 1. / rss;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn innovations_agree_with_dense_cholesky() {
        for n in [2, 3, 24, 69, 193] {
            let g: Vec<_> = (0..n)
                .map(|k| {
                    0.3 * (-0.82_f64).powi(k as i32)
                        + 0.7 * 0.993_f64.powi(k as i32) * (0.28 * k as f64).cos()
                })
                .collect();
            let t = DMatrix::from_fn(n, n, |i, j| g[i.abs_diff(j)]);
            let (p, ld) = precision(&g).unwrap();
            assert!((&p * &t - DMatrix::identity(n, n)).amax() < 1e-10);
            assert!((ld - t.cholesky().unwrap().ln_determinant()).abs() < 1e-10);
        }
        for bad in [
            &[][..],
            &[1., 1.],
            &[1., f64::NAN],
            &[0., 0.],
            &[1., 0.6, -0.8],
        ] {
            assert!(precision(bad).is_err());
        }
    }
}
