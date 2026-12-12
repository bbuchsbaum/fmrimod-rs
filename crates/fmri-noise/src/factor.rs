//! Shared numerical implementation for noise correction and regression.
use nalgebra::{linalg::SVD, DMatrix, Dyn};
use ndarray::{ArrayView2, ShapeBuilder};

type Factors = SVD<f64, Dyn, Dyn>;

// The default SVD can converge with inaccurate vectors, even on a
// well-conditioned design. Check before discarding any singular values.
pub fn checked_svd(matrix: ArrayView2<'_, f64>) -> Result<Factors, &'static str> {
    decompose(matrix).map(|(svd, _)| svd)
}

/// Borrow a column-major matrix without making an additional input copy.
pub fn checked_matrix_svd(matrix: &DMatrix<f64>) -> Result<Factors, &'static str> {
    let view = ArrayView2::from_shape(matrix.shape().f(), matrix.as_slice())
        .map_err(|_| "invalid SVD input shape")?;
    checked_svd(view)
}

// Return the selected algorithm as well so a qualification run can count
// fallbacks without putting mutable instrumentation in the fitting path.
fn decompose(matrix: ArrayView2<'_, f64>) -> Result<(Factors, bool), &'static str> {
    if matrix.is_empty() || matrix.iter().any(|v| !v.is_finite()) {
        return Err("empty or nonfinite SVD input");
    }
    let (n, p) = matrix.dim();
    let scale = matrix.iter().fold(0_f64, |m, x| m.max(x.abs()));
    let limit = (64. * f64::EPSILON * n.max(p) as f64) * scale;
    let input = DMatrix::from_fn(n, p, |i, j| matrix[(i, j)]);
    if let Some(svd) = SVD::try_new(input, true, true, 5. * f64::EPSILON, 1000) {
        if reconstructs(matrix, &svd, limit) {
            return Ok((svd, false));
        }
    }
    if scale == 0. {
        return Err("zero matrix SVD failed");
    }
    let svd = jacobi_svd(matrix, scale, 64)?;
    if !reconstructs(matrix, &svd, limit) {
        return Err("SVD failed to reconstruct input");
    }
    Ok((svd, true))
}

fn reconstructs(matrix: ArrayView2<'_, f64>, svd: &Factors, limit: f64) -> bool {
    let (Some(u), Some(vt)) = (&svd.u, &svd.v_t) else {
        return false;
    };
    let (n, p) = matrix.dim();
    // Walk contiguous columns of U in small tiles. Each entry still
    // sums u[i,k] * s[k] * vt[k,j] in increasing k, even for a wide
    // design. Avoid a second n by p allocation or any reassociation.
    const TILE: usize = 64;
    for j in 0..p {
        for start in (0..n).step_by(TILE) {
            let count = TILE.min(n - start);
            let mut values = [0.; TILE];
            for (k, &s) in svd.singular_values.iter().enumerate() {
                let right = vt[(k, j)];
                let column = u.column(k);
                for (sum, &left) in values[..count]
                    .iter_mut()
                    .zip(&column.as_slice()[start..start + count])
                {
                    *sum += left * s * right;
                }
            }
            for (i, &reconstructed) in values[..count].iter().enumerate() {
                let error = (matrix[(start + i, j)] - reconstructed).abs();
                if !error.is_finite() || error > limit {
                    return false;
                }
            }
        }
    }
    true
}

// One-sided cyclic Jacobi fallback. Orthogonalize the columns by right
// rotations, accumulating V. Never form the full normal equations. Only
// nonzero singular vectors are used downstream.
fn jacobi_svd(
    matrix: ArrayView2<'_, f64>,
    scale: f64,
    max_sweeps: usize,
) -> Result<Factors, &'static str> {
    let wide = matrix.nrows() < matrix.ncols();
    let a = if wide { matrix.reversed_axes() } else { matrix };
    let (n, p) = a.dim();
    let mut u = DMatrix::from_fn(n, p, |i, j| a[(i, j)] / scale);
    let mut v = DMatrix::<f64>::identity(p, p);
    for _ in 0..max_sweeps {
        let mut converged = true;
        for j in 1..p {
            for i in 0..j {
                let left = u.column(i);
                let right = u.column(j);
                let (aa, bb, ab) = (left.norm_squared(), right.norm_squared(), left.dot(&right));
                if ab.abs() <= 8. * f64::EPSILON * aa.sqrt() * bb.sqrt() {
                    continue;
                }
                converged = false;
                let tau = (bb - aa) / (2. * ab);
                let tangent = tau.signum() / (tau.abs() + tau.hypot(1.));
                let cosine = 1. / tangent.hypot(1.);
                let sine = cosine * tangent;
                for m in [&mut u, &mut v] {
                    for k in 0..m.nrows() {
                        let (x, y) = (m[(k, i)], m[(k, j)]);
                        m[(k, i)] = cosine * x - sine * y;
                        m[(k, j)] = sine * x + cosine * y;
                    }
                }
            }
        }
        if converged {
            let singular_values = nalgebra::DVector::from_fn(p, |j, _| {
                let len = u.column(j).norm();
                if len > 0. {
                    u.column_mut(j).unscale_mut(len);
                }
                len * scale
            });
            if wide {
                std::mem::swap(&mut u, &mut v);
            }
            let mut result = SVD {
                u: Some(u),
                v_t: Some(v.transpose()),
                singular_values,
            };
            result.sort_by_singular_values();
            return Ok(result);
        }
    }
    Err("Jacobi SVD did not converge")
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, Array2};

    #[test]
    fn reconstruction_checks_the_last_partial_tile_and_wide_strided_input() {
        let data = Array2::from_shape_fn((129, 4), |(i, j)| ((i * 5 + j * j) as f64).sin());
        let reversed = data.slice(ndarray::s![..;-1, ..]);
        for input in [reversed, reversed.t()] {
            let svd = checked_svd(input).unwrap();
            assert!(reconstructs(input, &svd, 1e-12));
            let mut changed = input.to_owned();
            let last = (input.nrows() - 1, input.ncols() - 1);
            changed[last] += 1e-6;
            assert!(!reconstructs(changed.view(), &svd, 1e-12));
            changed[last] = f64::NAN;
            assert!(!reconstructs(changed.view(), &svd, 1e-12));
        }
    }

    #[test]
    fn fallback_handles_wide_inputs_and_reports_failure() {
        let x = array![[1., 0., 1., 0.], [0., 1., 0., 1.]];
        let factors = jacobi_svd(x.view(), 1., 64).unwrap();
        assert_eq!(factors.u.as_ref().unwrap().shape(), (2, 2));
        assert_eq!(factors.v_t.as_ref().unwrap().shape(), (2, 4));
        let restored = factors.recompose().unwrap();
        for ((i, j), &value) in x.indexed_iter() {
            assert!((restored[(i, j)] - value).abs() < 1e-13);
        }
        let a = array![[1., 1.], [0., 1.]];
        assert_eq!(
            jacobi_svd(a.view(), 1., 1).unwrap_err(),
            "Jacobi SVD did not converge"
        );
        assert!(checked_svd(array![[f64::NAN]].view()).is_err());
        assert!(checked_svd(Array2::zeros((2, 0)).view()).is_err());
    }

    #[test]
    #[cfg_attr(debug_assertions, ignore = "run full factor screen in release mode")]
    fn cosine_factor_screen() {
        use crate::{ArPlan, ArStart};
        let (mut cases, mut fallbacks) = (0, 0);
        let started = std::time::Instant::now();
        for n in [
            64, 100, 128, 160, 200, 240, 288, 300, 320, 400, 512, 600, 900, 1200,
        ] {
            for p in [4, 8, 12, 16, 24, 32, 40] {
                let x = Array2::from_shape_fn((n, p), |(i, j)| {
                    ((i as f64 + 0.5) * std::f64::consts::PI * j as f64 / n as f64).cos()
                });
                for rho in [0., 0.2, 0.4, 0.6, 0.8] {
                    let plan = ArPlan::new(vec![n / 2; 2], vec![vec![rho]; 2], ArStart::Stationary)
                        .unwrap();
                    let wx = plan.apply(x.view()).unwrap();
                    let (svd, fallback) = decompose(wx.view()).unwrap();
                    assert!(svd.singular_values[p - 1] > svd.singular_values[0] * 1e-12);
                    cases += 1;
                    fallbacks += usize::from(fallback);
                }
            }
        }
        assert_eq!(cases, 490);
        eprintln!(
            "checked {cases} designs, {fallbacks} Jacobi fallbacks in {:?}",
            started.elapsed()
        );
    }
}
