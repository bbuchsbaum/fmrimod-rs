//! Core spline evaluation algorithms ported from C

use crate::errors::{SplineError, SplineResult};
use crate::utils::validation::{validate_derivative_order, validate_finite};
use ndarray::Array1;
use num_traits::Float;
use std::marker::PhantomData;

pub(crate) fn validate_spline_inputs<T: Float>(knots: &[T], order: usize) -> SplineResult<()> {
    if order == 0 {
        return Err(SplineError::InvalidDegree(-1));
    }
    let minimum = order
        .checked_mul(2)
        .ok_or_else(|| SplineError::ComputationError("Spline order overflow".to_string()))?;
    if knots.len() < minimum {
        return Err(SplineError::insufficient_data(minimum, knots.len()));
    }
    validate_finite(knots, "knots")?;
    if knots.windows(2).any(|pair| pair[1] < pair[0]) {
        return Err(SplineError::InvalidKnots(
            "Knots must be in non-decreasing order".to_string(),
        ));
    }
    let degree = order - 1;
    let n_coefficients = knots.len() - order;
    let lower = knots[degree];
    let upper = knots[n_coefficients];
    if lower >= upper {
        return Err(SplineError::InvalidKnots(
            "Spline domain must contain a non-empty interval".to_string(),
        ));
    }
    Ok(())
}

pub(crate) fn local_basis_derivatives<T: Float>(
    knots: &[T],
    order: usize,
    x: T,
    deriv: usize,
) -> SplineResult<(usize, Vec<T>)> {
    validate_spline_inputs(knots, order)?;
    validate_derivative_order(deriv, order)?;
    local_basis_derivatives_validated(knots, order, x, deriv)
}

/// Return the first coefficient covered by a spline span and the requested
/// derivatives of the non-zero basis functions in that span.
///
/// This is Algorithm A2.3 from *The NURBS Book*.  Keeping span selection and
/// derivative evaluation together is important at repeated end knots.  In
/// particular, the right boundary is evaluated in its final span instead of
/// advancing beyond the knot vector.
pub(crate) fn local_basis_derivatives_validated<T: Float>(
    knots: &[T],
    order: usize,
    x: T,
    deriv: usize,
) -> SplineResult<(usize, Vec<T>)> {
    let degree = order - 1;
    let n_coefficients = knots.len() - order;
    let lower = knots[degree];
    let upper = knots[n_coefficients];
    if !x.is_finite() {
        return Err(SplineError::ComputationError(
            "Non-finite value found in x".to_string(),
        ));
    }
    if x < lower || x > upper {
        return Err(SplineError::DataOutOfRange {
            min: lower.to_f64().unwrap_or(0.0),
            max: upper.to_f64().unwrap_or(0.0),
        });
    }

    // The final closed interval belongs to the final basis span.
    let span = if x == upper {
        let mut final_nonzero_span = n_coefficients - 1;
        while final_nonzero_span > degree && knots[final_nonzero_span] == upper {
            final_nonzero_span -= 1;
        }
        final_nonzero_span
    } else {
        let mut low = degree;
        let mut high = n_coefficients;
        let mut middle = (low + high) / 2;
        while x < knots[middle] || x >= knots[middle + 1] {
            if x < knots[middle] {
                high = middle;
            } else {
                low = middle;
            }
            middle = (low + high) / 2;
        }
        middle
    };

    let width = order;
    let mut ndu = vec![T::zero(); width * width];
    let mut left = vec![T::zero(); width];
    let mut right = vec![T::zero(); width];
    ndu[0] = T::one();
    for j in 1..=degree {
        left[j] = x - knots[span + 1 - j];
        right[j] = knots[span + j] - x;
        let mut saved = T::zero();
        for r in 0..j {
            let denominator = right[r + 1] + left[j - r];
            ndu[j * width + r] = denominator;
            let term = if denominator == T::zero() {
                T::zero()
            } else {
                ndu[r * width + j - 1] / denominator
            };
            ndu[r * width + j] = saved + right[r + 1] * term;
            saved = left[j - r] * term;
        }
        ndu[j * width + j] = saved;
    }

    let max_deriv = deriv;
    let mut ders = vec![T::zero(); (max_deriv + 1) * width];
    for j in 0..=degree {
        ders[j] = ndu[j * width + degree];
    }
    let mut a = vec![T::zero(); 2 * width];
    for r in 0..=degree {
        let mut s1 = 0usize;
        let mut s2 = 1usize;
        a[s1 * width] = T::one();
        for k in 1..=max_deriv {
            let mut d = T::zero();
            let pk = degree as isize - k as isize;
            let rk = r as isize - k as isize;
            if r >= k {
                let denominator = ndu[(pk + 1) as usize * width + rk as usize];
                a[s2 * width] = if denominator == T::zero() {
                    T::zero()
                } else {
                    a[s1 * width] / denominator
                };
                d = a[s2 * width] * ndu[rk as usize * width + pk as usize];
            }
            let j1 = if rk >= -1 { 1 } else { (-rk) as usize };
            let j2 = if r as isize - 1 <= pk {
                k - 1
            } else {
                degree - r
            };
            for j in j1..=j2 {
                let denominator = ndu[(pk + 1) as usize * width + (rk + j as isize) as usize];
                a[s2 * width + j] = if denominator == T::zero() {
                    T::zero()
                } else {
                    (a[s1 * width + j] - a[s1 * width + j - 1]) / denominator
                };
                d = d + a[s2 * width + j] * ndu[(rk + j as isize) as usize * width + pk as usize];
            }
            if r <= pk as usize {
                let denominator = ndu[(pk + 1) as usize * width + r];
                a[s2 * width + k] = if denominator == T::zero() {
                    T::zero()
                } else {
                    -a[s1 * width + k - 1] / denominator
                };
                d = d + a[s2 * width + k] * ndu[r * width + pk as usize];
            }
            ders[k * width + r] = d;
            std::mem::swap(&mut s1, &mut s2);
        }
    }

    let mut factor = T::one();
    for k in 1..=max_deriv {
        factor = factor * T::from(degree + 1 - k).unwrap();
        for j in 0..=degree {
            ders[k * width + j] = ders[k * width + j] * factor;
        }
    }
    Ok((
        span - degree,
        ders[deriv * width..(deriv + 1) * width].to_vec(),
    ))
}

/// Compatibility wrapper for evaluating the non-zero functions of one B-spline
/// span. The knot vector is the full spline knot vector. Coefficients must be
/// the `order` active coefficients for the supplied evaluation point.
pub struct BSplineBasisEvaluator<T: Float> {
    order: usize,
    marker: PhantomData<T>,
}

impl<T: Float> BSplineBasisEvaluator<T> {
    /// Create an evaluator for a B-spline order.
    pub fn new(order: usize) -> Self {
        Self {
            order,
            marker: PhantomData,
        }
    }

    /// Evaluate the non-zero basis functions at `x`.
    pub fn basis_functions(&mut self, knots: &[T], x: T, basis: &mut [T]) -> SplineResult<()> {
        if basis.len() != self.order {
            return Err(SplineError::dimension_mismatch(self.order, basis.len()));
        }
        let (_, values) = local_basis_derivatives(knots, self.order, x, 0)?;
        basis.copy_from_slice(&values);
        Ok(())
    }

    /// Evaluate active span coefficients and their requested derivative.
    pub fn evaluate_with_derivatives(
        &mut self,
        knots: &[T],
        x: T,
        coefficients: &[T],
        derivative: usize,
    ) -> SplineResult<T> {
        if coefficients.len() != self.order {
            return Err(SplineError::dimension_mismatch(
                self.order,
                coefficients.len(),
            ));
        }
        let (_, basis) = local_basis_derivatives(knots, self.order, x, derivative)?;
        Ok(basis
            .iter()
            .zip(coefficients)
            .fold(T::zero(), |sum, (&weight, &coefficient)| {
                sum + weight * coefficient
            }))
    }
}

/// High-level spline value evaluation (port of C spline_value)
pub fn evaluate_spline<T: Float>(
    knots: &Array1<T>,
    coefficients: &Array1<T>,
    order: usize,
    x: &[T],
    deriv: usize,
) -> SplineResult<Array1<T>> {
    validate_finite(x, "x")?;
    let expected_coefficients = knots
        .len()
        .checked_sub(order)
        .ok_or_else(|| SplineError::insufficient_data(order, knots.len()))?;
    if coefficients.len() != expected_coefficients {
        return Err(SplineError::dimension_mismatch(
            expected_coefficients,
            coefficients.len(),
        ));
    }
    validate_derivative_order(deriv, order)?;
    let owned_knots = knots
        .as_slice()
        .is_none()
        .then(|| knots.iter().copied().collect::<Vec<_>>());
    let knot_values = knots
        .as_slice()
        .unwrap_or_else(|| owned_knots.as_deref().expect("owned non-contiguous knots"));
    validate_spline_inputs(knot_values, order)?;
    let owned_coefficients = coefficients
        .as_slice()
        .is_none()
        .then(|| coefficients.iter().copied().collect::<Vec<_>>());
    let coefficient_values = coefficients.as_slice().unwrap_or_else(|| {
        owned_coefficients
            .as_deref()
            .expect("owned non-contiguous coefficients")
    });
    let mut results = Vec::with_capacity(x.len());
    for &x_val in x {
        let (start, basis) = local_basis_derivatives_validated(knot_values, order, x_val, deriv)?;
        let value = basis
            .iter()
            .zip(&coefficient_values[start..start + order])
            .fold(T::zero(), |sum, (&weight, &coefficient)| {
                sum + weight * coefficient
            });
        results.push(value);
    }

    Ok(Array1::from(results))
}

/// Linear interpolation (port of C lin_interp)
pub fn linear_interpolation<T: Float>(x: &[T], y: &[T], x0: &[T]) -> SplineResult<Array1<T>> {
    if x.len() != y.len() {
        return Err(SplineError::dimension_mismatch(x.len(), y.len()));
    }

    if x.is_empty() {
        return Err(SplineError::insufficient_data(1, 0));
    }

    validate_finite(x, "x")?;
    validate_finite(y, "y")?;
    validate_finite(x0, "x0")?;

    let mut results = Vec::with_capacity(x0.len());

    // Port of C code:
    // while(n--) {
    //     while (*x < *x0) {x++; y++;}
    //     if (x > firstx) {x--; y--;}
    //     if (*x > *x0) *y0++ = *y + (*(y+1) - *y)*(*x0 - *x)/(*(x+1) - *x);
    //     else *y0++ = *y;
    //     x0++;
    // }

    for &x0_val in x0 {
        let mut i = 0;

        // Find the interval containing x0_val
        while i < x.len() && x[i] < x0_val {
            i += 1;
        }

        i = i.saturating_sub(1);

        let result = if i + 1 < x.len() && x[i] < x0_val {
            // Interpolate between x[i] and x[i+1]
            let dx = x[i + 1] - x[i];
            let dy = y[i + 1] - y[i];
            let t = (x0_val - x[i]) / dx;
            y[i] + t * dy
        } else {
            // Use the nearest value
            y[i]
        };

        results.push(result);
    }

    Ok(Array1::from(results))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_basis_functions() {
        let mut evaluator = BSplineBasisEvaluator::new(4);

        // Create a proper B-spline knot vector: [t0, t1, t2, t3, t4, t5, t6, t7]
        // For cubic B-splines (order 4), we need repeated knots at boundaries
        // Standard example: [0, 0, 0, 0, 1, 2, 3, 4, 4, 4, 4]
        let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0, 4.0, 4.0];
        let mut basis = vec![0.0; 4];

        // Evaluate at x = 1.5 (which should be in the interval [1, 2])
        evaluator.basis_functions(&knots, 1.5, &mut basis).unwrap();

        // Check that no values are NaN or infinite
        for &val in &basis {
            assert!(
                val.is_finite(),
                "Basis function value is not finite: {}",
                val
            );
        }

        // The sum of basis functions should be 1
        let sum: f64 = basis.iter().sum();
        assert_relative_eq!(sum, 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_linear_interpolation() {
        let x = vec![0.0, 1.0, 2.0, 3.0];
        let y = vec![0.0, 1.0, 4.0, 9.0];
        let x0 = vec![0.5, 1.5, 2.5];

        let result = linear_interpolation(&x, &y, &x0).unwrap();

        assert_relative_eq!(result[0], 0.5, epsilon = 1e-10); // Linear between 0 and 1
        assert_relative_eq!(result[1], 2.5, epsilon = 1e-10); // Linear between 1 and 4
        assert_relative_eq!(result[2], 6.5, epsilon = 1e-10); // Linear between 4 and 9
    }

    #[test]
    fn legacy_span_wrapper_uses_the_shared_evaluator() {
        let knots = Array1::from(vec![0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0, 4.0, 4.0]);
        let coefficients = Array1::from_iter((0..7).map(|value| value as f64 - 2.0));
        let point = 1.5;
        let (start, _) = local_basis_derivatives(knots.as_slice().unwrap(), 4, point, 0).unwrap();
        let mut evaluator = BSplineBasisEvaluator::new(4);
        let actual = evaluator
            .evaluate_with_derivatives(
                knots.as_slice().unwrap(),
                point,
                &coefficients.as_slice().unwrap()[start..start + 4],
                0,
            )
            .unwrap();
        let expected = evaluate_spline(&knots, &coefficients, 4, &[point], 0).unwrap();
        assert_relative_eq!(actual, expected[0], epsilon = 1e-12);
    }

    #[test]
    fn short_evaluation_inputs_return_errors_without_indexing() {
        assert!(evaluate_spline(&Array1::from(vec![0.0]), &Array1::zeros(0), 2, &[], 0).is_err());
    }
}
