//! AFNI-compatible truncated-correlation backend for controlled comparisons.
use crate::{FitError, Result};
use fmri_noise::{Arma11, ObservationSelection};
use ndarray::{Array2, ArrayView2, ArrayViewMut2, Zip};

#[derive(Debug)]
pub(super) struct BandedArma11 {
    rows: Vec<usize>,
    lower: Vec<f64>,
    log_determinant: f64,
}

pub(super) fn lag_one(arma: Arma11) -> f64 {
    let (a, b) = (arma.ar(), arma.ma());
    (a + b) * (1. + a * b) / (1. + 2. * a * b + b * b)
}

pub(super) fn bandwidth(arma: Arma11, cutoff: f64) -> usize {
    let a = arma.ar().abs();
    let lam = lag_one(arma).abs();
    if lam < cutoff {
        0
    } else if a == 0. {
        1
    } else {
        1 + ((cutoff / lam).ln() / a.ln()).ceil() as usize
    }
}

impl BandedArma11 {
    /// Row offsets include the diagonal, even for a zero-width band. Compute
    /// them before allocating coefficients or doing any Cholesky work.
    pub(super) fn within_budget(
        selection: &ObservationSelection,
        arma: Arma11,
        cutoff: f64,
        budget: usize,
    ) -> Result<Option<Self>> {
        let a = arma.ar();
        let lam = lag_one(arma);
        let width = bandwidth(arma, cutoff);
        let times = selection.retained_indices();
        let mut ends = selection.original_run_lengths().iter().scan(0, |sum, len| {
            *sum += len;
            Some(*sum)
        });
        let row_count = times
            .len()
            .checked_add(1)
            .ok_or(FitError::Invalid("band row count overflow"))?;
        let Some(available) = row_count
            .checked_mul(std::mem::size_of::<usize>())
            .and_then(|bytes| budget.checked_sub(bytes))
        else {
            return Ok(None);
        };
        let max_entries = available / std::mem::size_of::<f64>();
        if max_entries < times.len() {
            return Ok(None);
        }
        let mut rows = Vec::with_capacity(row_count);
        rows.push(0usize);
        let mut start = 0;
        let mut run_end = 0;
        for (i, &time) in times.iter().enumerate() {
            while time >= run_end {
                run_end = ends.next().expect("validated row within runs");
                start = i;
            }
            while time - times[start] > width {
                start += 1;
            }
            let end = rows[i]
                .checked_add(i - start + 1)
                .ok_or(FitError::Invalid("band coefficient count overflow"))?;
            if end > max_entries {
                return Ok(None);
            }
            rows.push(end);
        }
        // The cap of 0.9 bounds the bandwidth for the admitted cutoff.
        let mut correlation = Vec::with_capacity(width + 1);
        correlation.push(1.);
        let mut lagged = lam;
        for _ in 1..=width {
            correlation.push(lagged);
            lagged *= a;
        }
        let mut lower: Vec<f64> = Vec::with_capacity(rows[times.len()]);
        let mut log_determinant = 0.;
        for (i, &time) in times.iter().enumerate() {
            let current = rows[i];
            let start = i + 1 - (rows[i + 1] - current);
            for j in start..i {
                let earlier = rows[j];
                let earlier_diagonal = rows[j + 1] - 1;
                let earlier_start = j - (earlier_diagonal - earlier);
                let mut covariance = correlation[time - times[j]];
                for k in start.max(earlier_start)..j {
                    covariance -= lower[earlier + k - earlier_start] * lower[current + k - start];
                }
                lower.push(covariance / lower[earlier_diagonal]);
            }
            let diagonal_squared = 1. - lower[current..].iter().map(|x| x * x).sum::<f64>();
            if diagonal_squared <= 0. || !diagonal_squared.is_finite() {
                return Err(FitError::Invalid(
                    "AFNI cutoff covariance is not positive definite",
                ));
            }
            lower.push(diagonal_squared.sqrt());
            log_determinant += diagonal_squared.ln();
        }
        Ok(Some(Self {
            rows,
            lower,
            log_determinant,
        }))
    }

    pub(super) fn numeric_bytes(&self) -> usize {
        self.rows.capacity() * std::mem::size_of::<usize>()
            + self.lower.capacity() * std::mem::size_of::<f64>()
    }

    pub(super) fn log_determinant(&self) -> f64 {
        self.log_determinant
    }

    pub(super) fn apply(&self, values: ArrayView2<'_, f64>) -> Array2<f64> {
        let mut out = values.to_owned();
        self.apply_in_place(out.view_mut());
        out
    }

    pub(super) fn apply_in_place(&self, mut out: ArrayViewMut2<'_, f64>) {
        for (i, row) in self.rows.windows(2).enumerate() {
            let end = row[1] - 1;
            let coefficients = &self.lower[row[0]..end];
            let (earlier, mut tail) = out.view_mut().split_at(ndarray::Axis(0), i);
            let mut target = tail.row_mut(0);
            for (j, &coefficient) in coefficients.iter().enumerate() {
                let previous = earlier.row(i - coefficients.len() + j);
                Zip::from(&mut target).and(previous).for_each(|y, &p| {
                    *y = (-coefficient).mul_add(p, *y);
                });
            }
            let inverse = self.lower[end].recip();
            target.mapv_inplace(|x| x * inverse);
        }
    }
}
