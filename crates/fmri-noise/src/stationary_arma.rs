//! Exact stationary ARMA(1,1) whitening on retained original observations.
use crate::{NoiseError, ObservationSelection, Result, WhiteningPlan};
use ndarray::{Array2, ArrayView2, ArrayViewMut2, Zip};

/// Coefficients in the convention y[t] - ar*y[t-1] = e[t] + ma*e[t-1].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Arma11 {
    ar: f64,
    ma: f64,
}

impl Arma11 {
    pub fn new(ar: f64, ma: f64) -> Result<Self> {
        if !ar.is_finite() || !ma.is_finite() || ar.abs() >= 1. || ma.abs() >= 1. {
            return Err(NoiseError::Invalid(
                "stationary invertible ARMA(1,1) parameters",
            ));
        }
        if ar + ma == 0. {
            Ok(Self { ar: 0., ma: 0. })
        } else {
            Ok(Self { ar, ma })
        }
    }

    pub fn ar(self) -> f64 {
        self.ar
    }

    pub fn ma(self) -> f64 {
        self.ma
    }
}

#[derive(Debug, Clone)]
struct Step {
    previous_observed: f64,
    previous_innovation: f64,
    scale: f64,
}

/// Prepared transform with unit marginal variance and one coefficient pair
/// shared across independent runs. Gaps preserve elapsed within-run time.
/// Only retained rows are passed to the transform.
#[derive(Debug, Clone)]
pub struct StationaryArma11 {
    steps: Vec<Step>,
    log_determinant: f64,
}

impl StationaryArma11 {
    pub fn new(selection: &ObservationSelection, model: Arma11) -> Result<Self> {
        let (a, b) = (model.ar, model.ma);
        let stationary = (1. - a) * (1. + a);
        let excess = (a + b).powi(2);
        let denom = stationary + excess;
        let innovation = stationary / denom;
        let initial_excess = excess / denom;
        let rows = selection.retained_indices();
        let mut steps = Vec::with_capacity(rows.len());
        let mut log_determinant = 0.;
        let mut end = 0;
        let mut run_lengths = selection.original_run_lengths().iter();
        let mut previous = None;
        let mut variance = 1.;
        let mut delta = initial_excess;
        for &row in rows {
            while row >= end {
                end += run_lengths.next().expect("validated row within runs");
                previous = None;
            }
            let Some(previous_row) = previous.replace(row) else {
                variance = 1.;
                delta = initial_excess;
                steps.push(Step {
                    previous_observed: 0.,
                    previous_innovation: 0.,
                    scale: 1.,
                });
                continue;
            };
            let elapsed = row - previous_row - 1;
            // Pow on the magnitude avoids loss of parity for large integer gaps.
            let (power, complement) = if elapsed == 0 {
                (1., 0.)
            } else if a == 0. {
                (0., 1.)
            } else {
                let exponent = elapsed as f64 * a.abs().ln();
                let magnitude = exponent.exp();
                let sign = if a < 0. && elapsed % 2 == 1 { -1. } else { 1. };
                (sign * magnitude, -(2. * exponent).exp_m1())
            };
            let previous_innovation = power * b * (innovation / variance);
            delta = initial_excess * complement
                + power.powi(2) * b.powi(2) * (innovation / variance) * delta;
            variance = innovation + delta;
            if !variance.is_finite() || variance <= 0. {
                return Err(NoiseError::Invalid("invalid ARMA innovation variance"));
            }
            steps.push(Step {
                previous_observed: a * power,
                previous_innovation,
                scale: variance.sqrt().recip(),
            });
            log_determinant += variance.ln();
        }
        Ok(Self {
            steps,
            log_determinant,
        })
    }

    /// Invert whitening on retained rows. Independent unit-variance innovations
    /// give a unit marginal variance stationary series, including across gaps.
    /// The first retained observation of each run starts independently.
    pub fn color(&self, innovations: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        if innovations.nrows() != self.steps.len() || innovations.ncols() == 0 {
            return Err(NoiseError::Invalid("ARMA innovation dimensions"));
        }
        let mut series = innovations.to_owned();
        for (i, step) in self.steps.iter().enumerate() {
            for j in 0..series.ncols() {
                let mut value = innovations[(i, j)] / step.scale;
                if i > 0 {
                    value += step.previous_observed * series[(i - 1, j)]
                        + step.previous_innovation
                            * (innovations[(i - 1, j)] / self.steps[i - 1].scale);
                }
                if !value.is_finite() {
                    return Err(NoiseError::Invalid("nonfinite ARMA simulation"));
                }
                series[(i, j)] = value;
            }
        }
        Ok(series)
    }

    /// Bytes reserved for the per-row scalar recurrence coefficients.
    pub fn coefficient_bytes(&self) -> usize {
        self.steps.capacity() * std::mem::size_of::<Step>()
    }

    /// Log determinant of the retained observations' correlation matrix.
    pub fn log_determinant(&self) -> f64 {
        self.log_determinant
    }

    /// Storage needed by a transform on this many retained observations.
    pub fn required_coefficient_bytes(rows: usize) -> Option<usize> {
        rows.checked_mul(std::mem::size_of::<Step>())
    }

    /// Like whitening into an output view, reusing one scalar per feature.
    /// Previous contents are overwritten on the first retained observation.
    pub fn apply_into_with_workspace(
        &self,
        values: ArrayView2<'_, f64>,
        mut out: ArrayViewMut2<'_, f64>,
        innovation: &mut [f64],
    ) -> Result<()> {
        if values.nrows() != self.observations()
            || values.ncols() == 0
            || values.dim() != out.dim()
            || innovation.len() < values.ncols()
            || !crate::finite::all_finite(values)
        {
            return Err(NoiseError::Invalid(
                "ARMA input or output dimensions or values",
            ));
        }
        let mut innovation = ndarray::ArrayViewMut1::from(&mut innovation[..values.ncols()]);
        for (i, step) in self.steps.iter().enumerate() {
            let current = values.row(i);
            let mut target = out.row_mut(i);
            if step.previous_observed == 0. && step.previous_innovation == 0. {
                Zip::from(&mut innovation)
                    .and(&mut target)
                    .and(current)
                    .for_each(|v, y, &x| {
                        *v = x;
                        *y = x * step.scale;
                    });
            } else {
                Zip::from(&mut innovation)
                    .and(&mut target)
                    .and(current)
                    .and(values.row(i - 1))
                    .for_each(|v, y, &x, &prev| {
                        *v = (-step.previous_innovation)
                            .mul_add(*v, (-step.previous_observed).mul_add(prev, x));
                        *y = *v * step.scale;
                    });
            }
        }
        if !crate::finite::all_finite(out.view()) {
            return Err(NoiseError::Invalid("ARMA whitening overflow"));
        }
        Ok(())
    }
}

impl WhiteningPlan for StationaryArma11 {
    fn observations(&self) -> usize {
        self.steps.len()
    }

    fn apply(&self, values: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        let mut result = Array2::zeros(values.raw_dim());
        self.apply_into(values, result.view_mut())?;
        Ok(result)
    }

    fn apply_into(&self, values: ArrayView2<'_, f64>, out: ArrayViewMut2<'_, f64>) -> Result<()> {
        if values.dim() != out.dim() || values.nrows() != self.observations() {
            return Err(NoiseError::Invalid(
                "ARMA input or output dimensions or values",
            ));
        }
        self.apply_into_with_workspace(values, out, &mut vec![0.; values.ncols()])
    }
}
