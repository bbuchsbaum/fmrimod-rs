//! Experimental pointwise inference from a fixed design and a target time series.
//!
//! Each simulated direction lets us integrate the exact Student pivot under
//! one possible Gaussian generating covariance. A regularized system matches
//! the resulting rejection rates across a finite ARMA grid. Estimating the
//! covariance is part of every simulation. No reference voxels are required.
//!
//! This is an approximation. The grid, design, censoring, Gaussian assumption
//! and simulation precision matter. The in-bank diagnostics are **not** an
//! independent qualification. Results do not control spatial multiplicity.
//! See the ordinary-inference study for failures under misspecification.
//!
//! ```
//! # use fmri_reg::Result;
//! # use fmri_noise::ObservationSelection;
//! # use ndarray::{ArrayView1, ArrayView2};
//! # fn example(x: ArrayView2<'_, f64>, times: ObservationSelection,
//! #     c: ArrayView1<'_, f64>, iid: ArrayView2<'_, f64>,
//! #     targets: ArrayView2<'_, f64>) -> Result<()> {
//! use fmri_reg::output::ordinary::{arma_grid, DirectionalDesign};
//! let design = DirectionalDesign::new(x, times, c, 1e-12, arma_grid()?)?;
//! // Supply independent standard normal draws, retained times by replicate.
//! let prepared = design.prepare(iid, 32 << 20, 4)?;
//! for result in prepared.fit_block(targets)? {
//!     let t = result?;
//!     println!("{} {:?}", t.effect, t.interval_95());
//! }
//! # Ok(()) }
//! ```

use crate::reml::{PreparedReml, RemlDesign, RemlSearch, RemlVoxel};
use crate::{FitError, MatrixBackend, Result};
use fmri_noise::{Arma11, ObservationSelection, StationaryArma11};
use nalgebra::{DMatrix, DVector};
use ndarray::{ArrayView1, ArrayView2, Axis};
use statrs::distribution::{Continuous, ContinuousCDF, StudentsT};

/// Two-sided nominal levels corresponding to all three-element arrays below.
pub const LEVELS: [f64; 3] = [0.05, 0.01, 0.001];

/// Study grid. Increasing resolution near the AR boundary, both signs of
/// the MA coefficient, one representative of exact white noise.
pub fn arma_grid() -> Result<Vec<Arma11>> {
    let mut grid = Vec::new();
    for a in [0, 150, 300, 450, 600, 700, 800, 875, 925, 950, 975, 990] {
        for b in (-800..=800).step_by(200) {
            if a + b != 0 || a == 0 {
                grid.push(Arma11::new(a as f64 / 1000., b as f64 / 1000.)?);
            }
        }
    }
    Ok(grid)
}

/// Calibration indexed by covariance. The first two corrections are applied
/// when this shape wins. The last two diagnostics average over all winners
/// when the same shape is the simulated truth.
#[derive(Debug, Clone, Copy)]
pub struct ShapeCalibration {
    pub noise: Arma11,
    pub se_factor: f64,
    /// Multipliers of the unadjusted model SE, in [`LEVELS`] order.
    pub critical: [f64; 3],
    pub simulated_rejection: [f64; 3],
    pub simulated_mean_se_over_sd: f64,
}

/// Optimization diagnostics before enforcing nested thresholds. Report the
/// maximum projected gradient of half the regularized objective at each level.
#[derive(Debug, Clone, Copy)]
pub struct CalibrationDiagnostics {
    pub draws_per_shape: usize,
    pub projected_gradient: [f64; 3],
    pub iterations: [usize; 3],
    pub nesting_repairs: usize,
}

/// Marginal contrast summary. Use the returned half-widths directly.
/// The mean-SE adjustment and the tail calibration are separate.
#[derive(Debug, Clone, Copy)]
pub struct DirectionalT {
    pub noise: Arma11,
    pub effect: f64,
    pub model_se: f64,
    /// Targets the repeated-sample SD, averaged over noise selection.
    pub adjusted_se: f64,
    /// Two-sided half-widths in [`LEVELS`] order.
    pub half_widths: [f64; 3],
}

impl DirectionalT {
    pub fn interval_95(&self) -> (f64, f64) {
        (
            self.effect - self.half_widths[0],
            self.effect + self.half_widths[0],
        )
    }
}

/// A retained design, one estimable contrast and an exhaustive shape grid.
/// Neither the target outcomes nor their selected shapes define this grid.
pub struct DirectionalDesign {
    selection: ObservationSelection,
    model: RemlDesign,
    shapes: Vec<Arma11>,
    search: RemlSearch,
}

pub struct PreparedDirectional<'a> {
    model: PreparedReml<'a>,
    shapes: Vec<ShapeCalibration>,
    diagnostics: CalibrationDiagnostics,
}

struct Direction {
    winner: usize,
    ratio: f64,
    shift: f64,
}

fn pivot(voxel: &RemlVoxel) -> Result<(Arma11, f64, f64)> {
    match voxel {
        RemlVoxel::Fit { noise, tests, .. } => {
            let e = tests[0].effects[0];
            let s = tests[0].standard_errors[0];
            if e.is_finite() && s.is_finite() && s > 0. {
                return Ok((*noise, e, s));
            }
            Err(FitError::DegenerateVariance)
        }
        RemlVoxel::ExactFit { .. } => Err(FitError::DegenerateVariance),
        RemlVoxel::Invalid => Err(FitError::Invalid("invalid directional input or fit")),
    }
}

impl DirectionalDesign {
    pub fn new(
        x: ArrayView2<'_, f64>,
        selection: ObservationSelection,
        contrast: ArrayView1<'_, f64>,
        relative_tolerance: f64,
        candidates: impl IntoIterator<Item = Arma11>,
    ) -> Result<Self> {
        let mut shapes = Vec::new();
        for shape in candidates {
            if !shapes.contains(&shape) {
                shapes.push(shape);
            }
        }
        let search = RemlSearch::exhaustive(shapes.iter().copied())?;
        let model = RemlDesign::new(
            x,
            selection.clone(),
            &[contrast.insert_axis(Axis(0))],
            None,
            relative_tolerance,
        )?;
        Ok(Self {
            selection,
            model,
            shapes,
            search,
        })
    }

    pub fn with_backend(mut self, backend: MatrixBackend) -> Self {
        self.model = self.model.with_backend(backend);
        self
    }

    pub fn residual_df(&self) -> usize {
        self.model.residual_df()
    }

    fn simulate(
        &self,
        model: &PreparedReml<'_>,
        noise: Arma11,
        innovations: ArrayView2<'_, f64>,
    ) -> Result<Vec<Direction>> {
        let filter = StationaryArma11::new(&self.selection, noise)?;
        let fixed = RemlSearch::exhaustive([noise])?;
        let known = self.model.prepare_search(&fixed, usize::MAX)?;
        let mut out = Vec::with_capacity(innovations.ncols());
        for block in innovations.axis_chunks_iter(Axis(1), 256) {
            let y = filter.color(block)?;
            let oracle = known.fit_block(y.view())?;
            let selected = model.fit_block(y.view())?;
            for (exact, chosen) in oracle.voxels.iter().zip(&selected.voxels) {
                let (_, center, se) = pivot(exact)?;
                let (shape, estimate, sd) = pivot(chosen)?;
                let winner = self
                    .shapes
                    .iter()
                    .position(|s| *s == shape)
                    .ok_or(FitError::Invalid("unregistered covariance"))?;
                let ratio = sd / se;
                let shift = (estimate - center) / se;
                if !ratio.is_finite() || ratio <= 0. || !shift.is_finite() {
                    return Err(FitError::DegenerateVariance);
                }
                out.push(Direction {
                    winner,
                    ratio,
                    shift,
                });
            }
        }
        Ok(out)
    }

    /// Prepare once per design, selection, contrast and grid. Supply independent
    /// standard Gaussian innovations in retained-row order, independent of all
    /// targets. Use many directions and repeat with a fresh bank to check stability.
    /// The same draws are reused at every generating shape. Any failed simulation
    /// fails the preparation. The cache budget covers REML factors only, excluding
    /// caller data, O(shapes * draws + shapes²) calibration scratch and one
    /// 256-column simulation block with fitting scratch per worker.
    pub fn prepare(
        &self,
        innovations: ArrayView2<'_, f64>,
        factor_bytes: usize,
        workers: usize,
    ) -> Result<PreparedDirectional<'_>> {
        if workers == 0
            || innovations.nrows() != self.selection.retained_indices().len()
            || innovations.ncols() == 0
            || innovations.iter().any(|x| !x.is_finite())
        {
            return Err(FitError::Invalid(
                "invalid directional draws or worker count",
            ));
        }
        let model = self.model.prepare_search(&self.search, factor_bytes)?;
        let count = self.shapes.len().min(workers);
        let mut rows: Vec<Vec<Direction>> = (0..self.shapes.len()).map(|_| Vec::new()).collect();
        std::thread::scope(|scope| -> Result<()> {
            let handles = self
                .shapes
                .chunks(self.shapes.len().div_ceil(count))
                .zip(rows.chunks_mut(self.shapes.len().div_ceil(count)))
                .map(|(shapes, part)| {
                    let model = &model;
                    std::thread::Builder::new()
                        .spawn_scoped(scope, move || -> Result<()> {
                            for (&shape, row) in shapes.iter().zip(part) {
                                *row = self.simulate(model, shape, innovations)?;
                            }
                            Ok(())
                        })
                        .map_err(|_| FitError::Invalid("unable to start calibration worker"))
                })
                .collect::<Result<Vec<_>>>()?;
            for handle in handles {
                handle
                    .join()
                    .map_err(|_| FitError::Invalid("calibration worker failed"))??;
            }
            Ok(())
        })?;
        let (shapes, diagnostics) = calibrate(&self.shapes, &rows, self.residual_df())?;
        Ok(PreparedDirectional {
            model,
            shapes,
            diagnostics,
        })
    }
}

impl PreparedDirectional<'_> {
    pub fn calibrations(&self) -> &[ShapeCalibration] {
        &self.shapes
    }
    pub fn diagnostics(&self) -> CalibrationDiagnostics {
        self.diagnostics
    }
    pub fn cached_numeric_bytes(&self) -> usize {
        self.model.cached_numeric_bytes()
    }

    /// Estimate each column independently on retained rows. Preserve invalid
    /// or degenerate features as errors at their original column indices.
    pub fn fit_block(&self, data: ArrayView2<'_, f64>) -> Result<Vec<Result<DirectionalT>>> {
        let fit = self.model.fit_block(data)?;
        Ok(fit
            .voxels
            .iter()
            .map(|v| {
                let (noise, effect, model_se) = pivot(v)?;
                let cal = self
                    .shapes
                    .iter()
                    .find(|s| s.noise == noise)
                    .ok_or(FitError::Invalid("unregistered covariance"))?;
                let adjusted_se = model_se * cal.se_factor;
                let half_widths = cal.critical.map(|q| q * model_se);
                if !adjusted_se.is_finite()
                    || adjusted_se <= 0.
                    || half_widths.iter().any(|&h| {
                        h <= 0.
                            || !(effect - h).is_finite()
                            || !(effect + h).is_finite()
                            || effect - h >= effect + h
                    })
                {
                    return Err(FitError::DegenerateVariance);
                }
                Ok(DirectionalT {
                    noise,
                    effect,
                    model_se,
                    adjusted_se,
                    half_widths,
                })
            })
            .collect())
    }
}

// Fit a correction near 1. The positive penalty regularizes weakly identified
// directions. This is squared-error matching, not a worst-case size bound.
fn ridge(a: &DMatrix<f64>, b: &DVector<f64>) -> Result<DVector<f64>> {
    let mut normal = a.transpose() * a;
    for i in 0..normal.nrows() {
        normal[(i, i)] += PENALTY;
    }
    let result = normal
        .cholesky()
        .ok_or(FitError::Invalid("singular calibration system"))?
        .solve(&(a.transpose() * b));
    if result.iter().any(|z| !z.is_finite()) {
        return Err(FitError::Invalid("nonfinite calibration correction"));
    }
    Ok(result)
}

// Evaluate Student tails many times per simulated direction. Cubic Hermite
// interpolation uses exact endpoint values and slopes for both functions.
// Work on the upper tail to avoid cancellation, and use the distribution
// directly outside the table. See the direct comparison below.
const RESOLUTION: f64 = 512.;
const CELLS: usize = 6144;
const PENALTY: f64 = 0.005;

struct PivotLaw {
    student: StudentsT,
    table: Vec<[f64; 3]>,
}

impl PivotLaw {
    fn new(student: StudentsT, df: f64) -> Self {
        let table = (0..=CELLS)
            .map(|j| {
                let t = j as f64 / RESOLUTION;
                let pdf = student.pdf(t);
                [student.sf(t), pdf, -pdf * (df + 1.) * t / (df + t * t)]
            })
            .collect();
        Self { student, table }
    }

    fn point(&self, x: f64) -> (f64, f64) {
        let position = x.abs() * RESOLUTION;
        let i = position as usize;
        if i >= CELLS {
            return (self.student.cdf(x), self.student.pdf(x));
        }
        let u = position - i as f64;
        let v = 1. - u;
        let [f, p, d] = self.table[i];
        let [g, q, e] = self.table[i + 1];
        let interp = |a: f64, b: f64, c: f64, h: f64| {
            a + u * u * (3. - 2. * u) * (b - a) + u * v * (v * c - u * h) / RESOLUTION
        };
        let upper = interp(f, g, -p, -q);
        (if x > 0. { 1. - upper } else { upper }, interp(p, q, d, e))
    }

    // Under each generating covariance, whiten and project out the retained
    // design. Its residual direction is independent of the oracle Student pivot.
    // The winner, shift and ratio depend only on that direction. Conditional
    // rejection occurs for |T+shift| > q[winner]*ratio. Return its probability
    // and the magnitude of its derivative with respect to the cutoff.
    fn tail(&self, draw: &Direction, q: f64) -> (f64, f64) {
        let cut = q * draw.ratio;
        let (l, p) = self.point(draw.shift - cut);
        let (r, s) = self.point(-draw.shift - cut);
        (l + r, draw.ratio * (p + s))
    }

    fn linearize(
        &self,
        rows: &[Vec<Direction>],
        alpha: f64,
        base: f64,
        change: &DVector<f64>,
    ) -> (DMatrix<f64>, DVector<f64>, f64) {
        let n = rows.len();
        let mut a = DMatrix::zeros(n, n);
        let mut b = DVector::zeros(n);
        for (i, row) in rows.iter().enumerate() {
            let mut total = 0.;
            let divisor = row.len() as f64 * 5. * alpha;
            for draw in row {
                let j = draw.winner;
                let (tail, density) = self.tail(draw, base * (1. + change[j]));
                total += tail;
                a[(i, j)] += base * density / divisor;
            }
            b[i] = (total - alpha * row.len() as f64) / divisor;
        }
        let loss = b.norm_squared() + PENALTY * change.norm_squared();
        (a, b, loss)
    }

    fn thresholds(
        &self,
        rows: &[Vec<Direction>],
        alpha: f64,
    ) -> Result<(DVector<f64>, f64, usize)> {
        let n = rows.len();
        let base = self.student.inverse_cdf(1. - 0.5 * alpha);
        let mut z = DVector::zeros(n);
        let mut state = self.linearize(rows, alpha, base, &z);
        let mut damping = PENALTY;
        // Minimize the sum of squared size errors and a quadratic penalty
        // on departures from the fixed-covariance cutoff. Each candidate
        // update solves a damped, box-constrained quadratic approximation.
        for iteration in 0..=128 {
            let (a, b, loss) = &state;
            let rhs = a.transpose() * b - PENALTY * &z;
            let mut residual = 0_f64;
            for (&v, &g) in z.iter().zip(rhs.iter()) {
                residual = residual.max(((v + g).clamp(-0.35, 1.) - v).abs());
            }
            if !loss.is_finite() || rhs.iter().any(|g| !g.is_finite()) {
                return Err(FitError::Invalid("nonfinite directional objective"));
            }
            if residual <= 1e-8 || iteration == 128 {
                return Ok((z.map(|v| base * (1. + v)), residual, iteration));
            }
            let mut h = a.transpose() * a;
            for i in 0..n {
                h[(i, i)] += PENALTY + damping;
            }
            let mut step = DVector::zeros(n);
            for _ in 0..48 {
                let mut diff = 0_f64;
                for j in 0..n {
                    let d = (rhs[j] - h.column(j).dot(&step)) / h[(j, j)];
                    let next = (step[j] + d).clamp(-0.35 - z[j], 1. - z[j]);
                    diff = diff.max((next - step[j]).abs());
                    step[j] = next;
                }
                if diff <= 1e-10 {
                    break;
                }
            }
            let predicted =
                2. * rhs.dot(&step) - (a * &step).norm_squared() - PENALTY * step.norm_squared();
            let candidate = &z + step;
            let next = self.linearize(rows, alpha, base, &candidate);
            if next.2 < *loss && predicted > 0. {
                let rho = (loss - next.2) / predicted;
                if rho > 0.75 {
                    damping = (damping * 0.4).max(1e-9);
                }
                if rho < 0.25 {
                    damping *= 2.;
                }
                z = candidate;
                state = next;
            } else {
                damping *= 4.;
            }
        }
        unreachable!()
    }
}

fn calibrate(
    grid: &[Arma11],
    rows: &[Vec<Direction>],
    df: usize,
) -> Result<(Vec<ShapeCalibration>, CalibrationDiagnostics)> {
    let df = df as f64;
    let student =
        StudentsT::new(0., 1., df).map_err(|_| FitError::Invalid("invalid residual df"))?;
    let density_zero = student.pdf(0.);
    let law = PivotLaw::new(student, df);
    let c4 = density_zero * (2. * std::f64::consts::PI).sqrt();
    let n = grid.len();
    // E(SE_selected)/SD(effect) = c4 E(ratio) / sqrt(1+E(shift²)).
    // Applying a different correction to each winner gives a linear system.
    let mut a = DMatrix::zeros(n, n);
    for (i, row) in rows.iter().enumerate() {
        let m = row.len() as f64;
        let square = row.iter().map(|d| d.shift * d.shift).sum::<f64>() / m;
        if !square.is_finite() {
            return Err(FitError::DegenerateVariance);
        }
        let unit = c4 / (m * (1. + square).sqrt());
        for draw in row {
            a[(i, draw.winner)] += draw.ratio * unit;
        }
    }
    let one = DVector::from_element(n, 1.);
    let mut factors = ridge(&a, &(&one - &a * &one))?.map(|v| (1. + v).clamp(0.5, 2.));
    if n == 1 {
        factors[0] = 1.;
    } // Preserve ordinary known-shape GLS.
    let observed = &a * &factors;
    let mut shapes: Vec<_> = grid
        .iter()
        .enumerate()
        .map(|(i, &noise)| ShapeCalibration {
            noise,
            se_factor: factors[i],
            critical: [0.; 3],
            simulated_rejection: [0.; 3],
            simulated_mean_se_over_sd: observed[i],
        })
        .collect();
    let mut diagnostics = CalibrationDiagnostics {
        draws_per_shape: rows[0].len(),
        projected_gradient: [0.; 3],
        iterations: [0; 3],
        nesting_repairs: 0,
    };
    for (j, alpha) in LEVELS.iter().copied().enumerate() {
        let (quant, residual, iterations) = law.thresholds(rows, alpha)?;
        diagnostics.projected_gradient[j] = residual;
        diagnostics.iterations[j] = iterations;
        for (s, &q) in shapes.iter_mut().zip(quant.iter()) {
            if !q.is_finite() || q <= 0. {
                return Err(FitError::DegenerateVariance);
            }
            s.critical[j] = q;
            if j > 0 && q < s.critical[j - 1] {
                s.critical[j] = s.critical[j - 1];
                diagnostics.nesting_repairs += 1;
            }
        }
        for (i, row) in rows.iter().enumerate() {
            let risk = row
                .iter()
                .map(|d| law.tail(d, shapes[d.winner].critical[j]).0)
                .sum::<f64>()
                / row.len() as f64;
            if !risk.is_finite() || !shapes[i].simulated_mean_se_over_sd.is_finite() {
                return Err(FitError::Invalid("nonfinite simulated risk"));
            }
            shapes[i].simulated_rejection[j] = risk;
        }
    }
    Ok((shapes, diagnostics))
}

#[cfg(test)]
mod test {
    use super::*;
    #[test]
    fn tail_table_matches_direct_student() {
        for df in [1., 2., 12., 154., 8192.] {
            let t = StudentsT::new(0., 1., df).unwrap();
            let law = PivotLaw::new(t, df);
            for j in -2700..=2700 {
                let x = j as f64 / 203.;
                let (cdf, pdf) = law.point(x);
                assert!((cdf - t.cdf(x)).abs() < 1e-9, "df={df} x={x} cdf={cdf}");
                assert!((pdf - t.pdf(x)).abs() < 1e-10, "df={df} x={x} pdf={pdf}");
            }
        }
    }
}
