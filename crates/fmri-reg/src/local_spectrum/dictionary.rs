//! Shape library and the design-projected DCT likelihood used for pooling.
use super::{product, softmax};
use crate::{FitError, Result};
use ndarray::{Array1, Array2, ArrayView2, Axis};
use std::f64::consts::PI;

// Equal mass within each family. Components are dimensionless correlations
// at observed lags. Log weights encode the family weights, not voxel labels.
fn library(n: usize, tr: f64) -> (Array2<f64>, Vec<f64>) {
    let mut values = Vec::new();
    let mut prior = Vec::new();
    let mut group = |mass: f64, functions: &mut Vec<Vec<f64>>| {
        let logp = (mass / functions.len() as f64).ln();
        for row in functions.drain(..) {
            prior.push(logp);
            values.extend(row);
        }
    };
    let seq =
        |a: f64, b: f64, m: usize| (0..m).map(move |i| a + (b - a) * i as f64 / (m - 1) as f64);
    let geo = |a: f64, b: f64, m: usize| seq(a.ln(), b.ln(), m).map(f64::exp);
    let row =
        |f: &dyn Fn(usize, f64) -> f64| (0..n).map(|i| f(i, i as f64 * tr)).collect::<Vec<f64>>();
    let white = |i: usize| f64::from(i == 0);
    let mut shapes = vec![row(&|i, _| white(i))];
    group(1., &mut shapes);
    for a in seq(-0.75, 0.975, 70) {
        shapes.push(row(&|i, _| a.powi(i as i32)));
    }
    group(1., &mut shapes);
    for a in seq(-0.6, 0.975, 33) {
        for b in seq(-0.8, 0.8, 19) {
            let first = (a + b) * (1. + a * b) / (1. + 2. * a * b + b * b);
            shapes.push(row(&|i, _| {
                if i == 0 {
                    1.
                } else {
                    first * a.powi(i as i32 - 1)
                }
            }));
        }
    }
    group(1., &mut shapes);
    for noise in [&[0.][..], &[0.20, 0.45, 0.65]] {
        for a in geo(0.6, 7., 7) {
            for b in geo(8., 85., 5) {
                for f in seq(0.12, 0.82, 6) {
                    for &w in noise {
                        shapes.push(row(&|i, t| {
                            w * white(i)
                                + (1. - w) * ((1. - f) * (-t / a).exp() + f * (-t / b).exp())
                        }));
                    }
                }
            }
        }
        group(0.6, &mut shapes);
    }
    // Logarithmically spaced scales approximate power-law backgrounds.
    for exponent in seq(-0.6, 0.8, 14) {
        for lo in [0.1, 0.7] {
            for hi in [35., 135., 400.] {
                let taus: Vec<_> = geo(lo, hi, 20)
                    .map(|tau| (tau, tau.powf(exponent)))
                    .collect();
                let total: f64 = taus.iter().map(|x| x.1).sum();
                let mixture = row(&|_, t| {
                    taus.iter()
                        .map(|&(tau, w)| w * (-t / tau).exp())
                        .sum::<f64>()
                        / total
                });
                for w in [0., 0.25, 0.60] {
                    shapes.push(row(&|i, _| w * white(i) + (1. - w) * mixture[i]));
                }
            }
        }
    }
    group(0.9, &mut shapes);
    // Every positive Fourier frequency is eligible. There is no tuning
    // to stimulus timing or the frequency of any simulated nuisance.
    for damping in [4., 14., 28.] {
        for bin in 1..=n / 2 {
            let peak = row(&|i, t| {
                (-t / damping).exp() * (2. * PI * bin as f64 * i as f64 / n as f64).cos()
            });
            for (p, tau) in [(0.32, 2.), (0.56, 5.), (0.84, 5.)] {
                for w in [0.11, 0.23, 0.37, 0.58] {
                    shapes.push(row(&|i, t| {
                        (1. - w) * (p * (-t / tau).exp() + (1. - p) * white(i)) + w * peak[i]
                    }));
                }
            }
        }
        group(0.5, &mut shapes);
    }
    (
        Array2::from_shape_vec((prior.len(), n), values).unwrap(),
        prior,
    )
}

pub(super) struct Bank {
    dct: Array2<f64>,
    shapes: Array2<f64>,
    inv: Array2<f64>,
    log_average: Array1<f64>,
    log_prior: Vec<f64>,
    df: f64,
}

impl Bank {
    pub(super) fn new(q: ArrayView2<'_, f64>, tr: f64) -> Result<Self> {
        let n = q.nrows();
        let (shapes, log_prior) = library(n, tr);
        let dct = Array2::from_shape_fn((n, n), |(k, i)| {
            let value = (PI * (i as f64 + 0.5) * k as f64 / n as f64).cos();
            value * (if k == 0 { 1. } else { 2. } / n as f64).sqrt()
        });
        let projected = &dct - &dct.dot(&q).dot(&q.t());
        // Row k evaluated against a lag sequence gives
        // d_k' (I - QQ') V (I - QQ') d_k. Ignore annihilated frequencies.
        let mut h = Array2::zeros((n, n));
        for (mut row, f) in h.rows_mut().into_iter().zip(projected.rows()) {
            let data = f.as_slice().unwrap();
            row[0] = f.dot(&f);
            for j in 1..n {
                row[j] = 2. * data[j..].iter().zip(data).map(|(a, b)| a * b).sum::<f64>();
            }
        }
        let keep: Vec<_> = (0..n).filter(|&k| h[(k, 0)] > 1e-7).collect();
        if keep.is_empty() {
            return Err(FitError::Invalid("no retained cosine directions"));
        }
        let dct = dct.select(Axis(0), &keep);
        let h = h.select(Axis(0), &keep);
        let leverage = h.column(0);
        let df = leverage.sum();
        let ts = shapes.t().as_standard_layout().to_owned();
        let mut inv = product(h.view(), ts.view());
        let mut log_average = Array1::<f64>::zeros(inv.ncols());
        for ((i, j), x) in inv.indexed_iter_mut() {
            if *x <= 0. || !x.is_finite() {
                return Err(FitError::Invalid("invalid projected dictionary variance"));
            }
            log_average[j] += leverage[i] * x.ln() / df;
            *x = leverage[i] / *x;
        }
        Ok(Self {
            dct,
            shapes,
            inv,
            log_average,
            log_prior,
            df,
        })
    }

    pub(super) fn power(&self, r: ArrayView2<'_, f64>) -> Array2<f64> {
        product(self.dct.view(), r).mapv_into(|x| x * x)
    }

    // Average the pooled, scale-profiled shape likelihood over the finite
    // dictionary. Temper by 1/10 to limit pseudo-replication. DCT coordinates
    // are correlated after projection; this is a working composite likelihood.
    pub(super) fn fit(&self, power: ArrayView2<'_, f64>, counts: &[f64]) -> Result<Array2<f64>> {
        let mut weights = product(power, self.inv.view());
        for (i, mut row) in weights.rows_mut().into_iter().enumerate() {
            for (j, x) in row.iter_mut().enumerate() {
                *x =
                    self.log_prior[j] - 0.05 * self.df * counts[i] * (x.ln() + self.log_average[j]);
            }
            softmax(row)?;
        }
        Ok(product(weights.view(), self.shapes.view()))
    }
}
