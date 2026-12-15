//! Design matrix generation for B-splines (splineDesign equivalent)

use crate::basis::evaluation::{local_basis_derivatives_validated, validate_spline_inputs};
use crate::errors::{SplineError, SplineResult};
use crate::utils::validation::{validate_derivative_order, validate_finite};
use ndarray::{Array1, Array2};
use num_traits::Float;

/// Generate B-spline design matrix (port of C spline_basis function)
///
/// This is equivalent to R's splineDesign() function and the C spline_basis function.
/// It computes the design matrix for B-splines at given x values.
pub fn spline_design_matrix<T: Float>(
    knots: &Array1<T>,
    x: &[T],
    order: usize,
    derivatives: Option<&[usize]>,
) -> SplineResult<Array2<T>> {
    validate_finite(x, "x")?;
    let owned_knots = knots
        .as_slice()
        .is_none()
        .then(|| knots.iter().copied().collect::<Vec<_>>());
    let knot_values = match (knots.as_slice(), owned_knots.as_deref()) {
        (Some(values), _) | (None, Some(values)) => values,
        (None, None) => unreachable!("a non-contiguous array supplies owned knots"),
    };
    validate_spline_inputs(knot_values, order)?;
    let n_x = x.len();
    let n_coeffs = knots.len() - order;

    if let Some(d) = derivatives {
        if d.len() != n_x {
            return Err(SplineError::dimension_mismatch(n_x, d.len()));
        }
        for &deriv in d {
            validate_derivative_order(deriv, order)?;
        }
    }
    let zero_derivatives = vec![0; n_x];
    let derivs = derivatives.unwrap_or(&zero_derivatives);
    let mut design = Array2::zeros((n_x, n_coeffs));
    for (row, &x_value) in x.iter().enumerate() {
        let (start, local) =
            local_basis_derivatives_validated(knot_values, order, x_value, derivs[row])?;
        for (column, &value) in local.iter().enumerate() {
            design[[row, start + column]] = value;
        }
    }

    Ok(design)
}

/// Generate B-spline design matrix with uniform derivatives
///
/// Convenience function when all x values use the same derivative order
pub fn spline_design_matrix_uniform_deriv<T: Float>(
    knots: &Array1<T>,
    x: &[T],
    order: usize,
    deriv: usize,
) -> SplineResult<Array2<T>> {
    validate_derivative_order(deriv, order)?;

    let derivatives = vec![deriv; x.len()];
    spline_design_matrix(knots, x, order, Some(&derivatives))
}

/// Get the offsets (starting positions) for each x value in the design matrix
///
/// This tells you which columns of the design matrix are non-zero for each x value
pub fn spline_design_offsets<T: Float>(
    knots: &Array1<T>,
    x: &[T],
    order: usize,
) -> SplineResult<Vec<usize>> {
    validate_finite(x, "x")?;
    let owned_knots = knots
        .as_slice()
        .is_none()
        .then(|| knots.iter().copied().collect::<Vec<_>>());
    let knot_values = match (knots.as_slice(), owned_knots.as_deref()) {
        (Some(values), _) | (None, Some(values)) => values,
        (None, None) => unreachable!("a non-contiguous array supplies owned knots"),
    };
    validate_spline_inputs(knot_values, order)?;
    let mut offsets = Vec::with_capacity(x.len());
    for &x_val in x {
        let (offset, _) = local_basis_derivatives_validated(knot_values, order, x_val, 0)?;
        offsets.push(offset);
    }

    Ok(offsets)
}

/// Create a simplified design matrix for specific spline configurations
///
/// This is useful for common cases like B-splines and natural splines
pub struct DesignMatrixBuilder<T: Float> {
    knots: Array1<T>,
    order: usize,
    include_intercept: bool,
}

impl<T: Float> DesignMatrixBuilder<T> {
    /// Create a new design matrix builder with intercept = TRUE (matching R's bs(intercept = TRUE))
    pub fn new(knots: Array1<T>, order: usize) -> Self {
        DesignMatrixBuilder {
            knots,
            order,
            include_intercept: true,
        }
    }

    /// Create a new design matrix builder with intercept = FALSE (matching R's bs(intercept = FALSE))
    pub fn new_no_intercept(knots: Array1<T>, order: usize) -> Self {
        DesignMatrixBuilder {
            knots,
            order,
            include_intercept: false,
        }
    }

    /// Set whether to include intercept column
    pub fn with_intercept(mut self, intercept: bool) -> Self {
        self.include_intercept = intercept;
        self
    }

    /// Build the design matrix for given x values
    pub fn build(&self, x: &[T]) -> SplineResult<Array2<T>> {
        let mut matrix = spline_design_matrix(&self.knots, x, self.order, None)?;

        if !self.include_intercept {
            // Remove the first column (intercept)
            let (n_rows, n_cols) = matrix.dim();
            if n_cols > 1 {
                let mut new_matrix = Array2::zeros((n_rows, n_cols - 1));
                for i in 0..n_rows {
                    for j in 1..n_cols {
                        new_matrix[[i, j - 1]] = matrix[[i, j]];
                    }
                }
                matrix = new_matrix;
            }
        }

        Ok(matrix)
    }

    /// Build the design matrix with derivatives
    pub fn build_with_derivatives(
        &self,
        x: &[T],
        derivatives: &[usize],
    ) -> SplineResult<Array2<T>> {
        let mut matrix = spline_design_matrix(&self.knots, x, self.order, Some(derivatives))?;

        if !self.include_intercept {
            // Remove the first column (intercept)
            let (n_rows, n_cols) = matrix.dim();
            if n_cols > 1 {
                let mut new_matrix = Array2::zeros((n_rows, n_cols - 1));
                for i in 0..n_rows {
                    for j in 1..n_cols {
                        new_matrix[[i, j - 1]] = matrix[[i, j]];
                    }
                }
                matrix = new_matrix;
            }
        }

        Ok(matrix)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_design_matrix_basic() {
        // Simple test with known values
        let knots = Array1::from(vec![0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0, 4.0, 4.0]);
        let x = vec![1.0, 2.0, 3.0];
        let order = 4;

        let matrix = spline_design_matrix(&knots, &x, order, None).unwrap();

        // Check dimensions
        assert_eq!(matrix.nrows(), 3);
        assert_eq!(matrix.ncols(), 7); // 11 knots - 4 order = 7 coefficients

        // Each row should sum to 1 (partition of unity property)
        for i in 0..matrix.nrows() {
            let row_sum: f64 = matrix.row(i).iter().sum();
            assert_relative_eq!(row_sum, 1.0, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_design_matrix_builder() {
        let knots = Array1::from(vec![0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 3.0, 3.0]);
        let builder = DesignMatrixBuilder::new(knots, 3);

        let x = vec![0.5, 1.5, 2.5];
        let matrix = builder.build(&x).unwrap();

        // Check partition of unity
        for i in 0..matrix.nrows() {
            let row_sum: f64 = matrix.row(i).iter().sum();
            assert_relative_eq!(row_sum, 1.0, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_design_matrix_no_intercept() {
        let knots = Array1::from(vec![0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 3.0, 3.0]);
        let builder = DesignMatrixBuilder::new(knots, 3).with_intercept(false);

        let x = vec![1.0, 2.0];
        let matrix_no_intercept = builder.build(&x).unwrap();

        let builder_with_intercept = DesignMatrixBuilder::new(
            Array1::from(vec![0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 3.0, 3.0]),
            3,
        );
        let matrix_with_intercept = builder_with_intercept.build(&x).unwrap();

        // No intercept should have one fewer column
        assert_eq!(
            matrix_no_intercept.ncols(),
            matrix_with_intercept.ncols() - 1
        );
    }

    #[test]
    fn cubic_second_derivatives_have_the_correct_scale_at_clamped_boundaries() {
        for h in [1.0, 2.0] {
            let knots = Array1::from(vec![0.0, 0.0, 0.0, 0.0, h, h, h, h]);
            let actual =
                spline_design_matrix_uniform_deriv(&knots, &[0.0, h / 2.0, h], 4, 2).unwrap();
            let scale = 1.0 / (h * h);
            let expected = [
                [6.0 * scale, -12.0 * scale, 6.0 * scale, 0.0],
                [3.0 * scale, -3.0 * scale, -3.0 * scale, 3.0 * scale],
                [0.0, 6.0 * scale, -12.0 * scale, 6.0 * scale],
            ];
            for row in 0..3 {
                for column in 0..4 {
                    assert_relative_eq!(
                        actual[[row, column]],
                        expected[row][column],
                        epsilon = 1e-12
                    );
                }
                assert_relative_eq!(actual.row(row).sum(), 0.0, epsilon = 1e-12);
            }
        }
    }

    #[test]
    fn endpoint_belongs_to_the_last_basis_function() {
        let knots = Array1::from(vec![0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0, 2.0]);
        let basis = spline_design_matrix(&knots, &[2.0], 4, None).unwrap();
        assert_relative_eq!(basis.row(0).sum(), 1.0, epsilon = 1e-12);
        assert_relative_eq!(basis[[0, 4]], 1.0, epsilon = 1e-12);
        for column in 0..4 {
            assert_relative_eq!(basis[[0, column]], 0.0, epsilon = 1e-12);
        }
    }

    #[test]
    fn uneven_knots_preserve_partition_derivatives() {
        let knots = Array1::from(vec![
            -1.0, -1.0, -1.0, -1.0, 0.2, 0.9, 2.7, 3.0, 3.0, 3.0, 3.0,
        ]);
        let points = [0.0, 0.45, 1.3, 2.95];
        for derivative in 0..4 {
            let design =
                spline_design_matrix_uniform_deriv(&knots, &points, 4, derivative).unwrap();
            for row in design.rows() {
                let expected = if derivative == 0 { 1.0 } else { 0.0 };
                assert_relative_eq!(row.sum(), expected, epsilon = 1e-11);
            }
        }
    }

    #[test]
    fn invalid_knot_inputs_return_errors() {
        assert!(spline_design_matrix(&Array1::from(vec![0.0, 1.0]), &[0.0], 0, None).is_err());
        assert!(
            spline_design_matrix(&Array1::from(vec![0.0, 1.0, 0.5, 1.0]), &[0.5], 2, None).is_err()
        );
        assert!(spline_design_matrix(
            &Array1::from(vec![0.0, 0.0, 1.0, 1.0]),
            &[f64::NAN],
            2,
            None
        )
        .is_err());
        assert!(spline_design_matrix(&Array1::from(vec![0.0; 7]), &[], 4, None).is_err());
        assert!(spline_design_offsets(&Array1::from(vec![0.0]), &[0.0], 2).is_err());
        assert!(validate_derivative_order(0, 0).is_err());
    }

    #[test]
    fn offsets_use_the_last_nonzero_span_at_a_repeated_right_endpoint() {
        let knots = Array1::from(vec![0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0]);
        assert_eq!(spline_design_offsets(&knots, &[1.0], 4).unwrap(), vec![1]);
        let design = spline_design_matrix(&knots, &[1.0], 4, None).unwrap();
        assert_relative_eq!(design.row(0).sum(), 1.0, epsilon = 1e-12);
    }
}
