//! Adaptive estimation of stationary temporal correlation in a spatial field.
//!
//! This experimental estimator learns a small set of noise shapes from a map.
//! Voxel assignments depend on both a restricted Gaussian likelihood and the
//! prevalence of each shape locally and across the map. Only noise estimates
//! are shared. The final correlation is a convex combination of positive
//! definite Toeplitz matrices. This also defines an AR predictor at any order
//! below the run length. There is no claim that the process is finite-order AR.
//!
//! Use one regularly sampled, contiguous run. Include the intercept and any
//! drift regressors in the design. [crate::spatial::SpatialAr] also accepts
//! multiple runs and gaps. Use a fixed mask and a common analysis field when
//! comparing results. Splitting the map changes the learned shapes.
//!
//! ```
//! # use fmri_reg::{Result,local_spectrum::{LocalSpectrum, Neighborhoods},
//! #     temporal::TemporalDesign, spatial::VoxelGrid};
//! # use ndarray::{ArrayView1, ArrayView2};
//! # fn fit(d:TemporalDesign,y:ArrayView2<'_,f64>,c:ArrayView1<'_,f64>,
//! #        sites:Vec<[i32;3]>, tr:f64)->Result<()> {
//! let grid=VoxelGrid::new(sites,[2.,2.,2.])?;
//! let neighbors=Neighborhoods::new((0..y.ncols()).map(|j| grid.gaussian(j,5.65,6.48))
//!                              .collect::<Result<_>>()?)?;
//! let model=LocalSpectrum::new(d,tr)?;
//! let field=model.estimate(y,&neighbors,Default::default())?;
//! let rho=field.autocorrelation(0)?;
//! let ar6=field.predictor(0,6)?;
//! let test=field.t_contrast(0,y.slice(ndarray::s![..,0..1]),c)?;
//! # Ok(()) }
//! ```
//!
//! The Student interval conditions on the fitted shape. It does not account
//! for learning, spatial dependence, or misspecification. Assignment weights
//! are working weights, not calibrated posterior probabilities.
mod correction;
mod dictionary;
mod likelihood;

use crate::{
    components::CorrelationPlan, spatial::normalized_weights, temporal::TemporalDesign, FitError,
    MatrixBackend, Result, TContrast,
};
use correction::{Correction, LAGS};
use dictionary::Bank;
use nalgebra::DMatrix;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut1, Axis};

const FEATURES: usize = 18;

fn product(a: ArrayView2<'_, f64>, b: ArrayView2<'_, f64>) -> Array2<f64> {
    let mut c = Array2::zeros((a.nrows(), b.ncols()));
    MatrixBackend::default().multiply(a, b, c.view_mut());
    c
}

fn softmax(mut row: ArrayViewMut1<'_, f64>) -> Result<()> {
    let best = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    row.mapv_inplace(|v| (v - best).exp());
    let norm = row.sum();
    if !norm.is_finite() || norm <= 0. {
        return Err(FitError::Invalid("nonfinite spectral likelihood"));
    }
    row /= norm;
    Ok(())
}

/// A sparse graph indexed by response column. An empty row borrows only
/// from the whole field. Adjacent voxels need not have reciprocal weights.
pub struct Neighborhoods(Vec<Vec<(usize, f64)>>);
impl Neighborhoods {
    /// One row per voxel. Supply positive finite weights. A self edge
    /// (e.g. the center of a Gaussian kernel) is removed before normalization.
    pub fn new(mut rows: Vec<Vec<(usize, f64)>>) -> Result<Self> {
        let v = rows.len();
        if v == 0 {
            return Err(FitError::Invalid("empty spectral field"));
        }
        for (i, row) in rows.iter_mut().enumerate() {
            if row.iter().filter(|&&(j, _)| j == i).count() > 1
                || row
                    .iter()
                    .any(|&(j, w)| j == i && (!w.is_finite() || w <= 0.))
            {
                return Err(FitError::Invalid("invalid spectral self weight"));
            }
            row.retain(|&(j, _)| j != i);
            if !row.is_empty() {
                *row = normalized_weights(row, v)?;
            }
        }
        Ok(Self(rows))
    }
    fn smooth(&self, x: &Array2<f64>, share: f64, global: bool) -> Array2<f64> {
        let mut out = Array2::zeros(x.dim());
        let mean = x.mean_axis(Axis(0)).unwrap();
        for (i, edges) in self.0.iter().enumerate() {
            let mut v = out.row_mut(i);
            let origin = if global { mean.view() } else { x.row(i) };
            let local = if edges.is_empty() { 0. } else { share };
            v.scaled_add(1. - local, &origin);
            for &(j, w) in edges {
                v.scaled_add(local * w, &x.row(j));
            }
        }
        out
    }
}

/// Controls for the finite sequence of alternating pooling and assignment steps.
/// These are fixed iteration counts. The two steps use distinct objectives.
#[derive(Clone, Copy, Debug)]
pub struct SpectrumOptions {
    /// Maximum number of shapes. Empty clusters disappear.
    pub components: usize,
    pub iterations: usize,
    /// Fit a tapered correction on lags 0 through 13 after library pooling.
    pub correct_short_lags: bool,
}
impl Default for SpectrumOptions {
    fn default() -> Self {
        Self {
            components: 18,
            iterations: 5,
            correct_short_lags: true,
        }
    }
}

/// A design-specific shape library. Reuse across maps with the same design
/// and sampling rate. Its memory cost is quadratic in the number of frames.
pub struct LocalSpectrum {
    design: TemporalDesign,
    q: DMatrix<f64>,
    bank: Bank,
    correction: Correction,
}

impl LocalSpectrum {
    /// Prepare a single run with at least 19 frames and 14 residual degrees
    /// of freedom. The retained rows must be contiguous. TR is in seconds.
    pub fn new(design: TemporalDesign, tr_seconds: f64) -> Result<Self> {
        let selection = design.selection();
        if selection.original_run_lengths().len() != 1
            || selection
                .retained_indices()
                .windows(2)
                .any(|p| p[1] - p[0] != 1)
        {
            return Err(FitError::Invalid(
                "local spectrum requires one contiguous run",
            ));
        }
        if design.q.nrows() <= FEATURES
            || design.residual_df() < LAGS
            || !tr_seconds.is_finite()
            || tr_seconds <= 0.
        {
            return Err(FitError::Invalid(
                "sampling or residual dimensions for local spectrum",
            ));
        }
        let correction = Correction::new(design.q.view())?;
        let bank = Bank::new(design.q.view(), tr_seconds)?;
        let q = DMatrix::from_fn(design.q.nrows(), design.rank(), |i, j| design.q[(i, j)]);
        Ok(Self {
            design,
            q,
            bank,
            correction,
        })
    }
    pub fn design(&self) -> &TemporalDesign {
        &self.design
    }

    /// Estimate shapes from the whole supplied field, then recover each
    /// target's autocorrelation, predictor or GLS contrast on demand.
    pub fn estimate(
        &self,
        y: ArrayView2<'_, f64>,
        neighbors: &Neighborhoods,
        options: SpectrumOptions,
    ) -> Result<SpectrumField<'_>> {
        if options.components == 0 || options.iterations == 0 || neighbors.0.len() != y.ncols() {
            return Err(FitError::Invalid("spectral field size or options"));
        }
        let directions = self.design.residual_directions(y)?;
        let r = directions.as_standard_layout();
        let n = r.nrows();
        let v = r.ncols();
        let power = self.bank.power(r.view());
        let mut raw = Array2::<f64>::zeros((v, FEATURES + 1));
        for (mut row, series) in raw.rows_mut().into_iter().zip(r.columns()) {
            let data: Vec<_> = series.to_vec();
            row[0] = 1.;
            for h in 1..=FEATURES {
                row[h] = data[h..].iter().zip(&data).map(|(x, y)| x * y).sum::<f64>() * n as f64
                    / (n - h) as f64;
            }
        }
        let features = Array2::from_shape_fn((v, FEATURES), |(i, j)| {
            raw[(i, j + 1)] / ((j + 1) as f64).sqrt()
        });
        let mut membership = initialize(
            &neighbors.smooth(&features, 0.85, false),
            options.components.min(v),
        );
        let mut mass = membership.clone();
        let power_t = power.t().as_standard_layout().to_owned();
        let mut shapes = Array2::zeros((0, 0));
        let mut adjustment = Vec::new();
        for _ in 0..options.iterations {
            // Remove vanishing clusters before computing conditional means.
            let sum = mass.sum_axis(Axis(0));
            let keep: Vec<_> = (0..sum.len()).filter(|&j| sum[j] > 1e-8).collect();
            if keep.is_empty() {
                return Err(FitError::Invalid("no active spectral components"));
            }
            membership = membership.select(Axis(1), &keep);
            let counts = membership.sum_axis(Axis(0)).to_vec();
            let pooling =
                Array2::from_shape_fn((keep.len(), v), |(k, i)| mass[(i, keep[k])] / sum[keep[k]]);
            let spectra = product(pooling.view(), power_t.view());
            shapes = self.bank.fit(spectra.view(), &counts)?;
            adjustment = vec![0.; keep.len()];
            if options.correct_short_lags {
                let means = product(pooling.view(), raw.view());
                for (k, mut base) in shapes.rows_mut().into_iter().enumerate() {
                    adjustment[k] = self.correction.update(
                        base.as_slice_mut().unwrap(),
                        means.row(k).as_slice().unwrap(),
                        counts[k],
                    )?;
                }
            }
            let prior = neighbors.smooth(&membership, 0.70, true);
            mass = Array2::zeros(membership.dim());
            for (k, acf) in shapes.rows().into_iter().enumerate() {
                likelihood::assign(
                    acf.as_slice().unwrap(),
                    &self.q,
                    r.view(),
                    membership.column_mut(k),
                    mass.column_mut(k),
                )?;
            }
            for (mut row, weights) in membership.rows_mut().into_iter().zip(prior.rows()) {
                for (x, p) in row.iter_mut().zip(weights) {
                    *x += 1.25 * (p + 1e-8).ln();
                }
                softmax(row)?;
            }
            mass *= &membership;
        }
        Ok(SpectrumField {
            design: &self.design,
            shapes,
            membership,
            adjustment,
        })
    }
}

// Deterministic farthest-point seeds, followed by six Lloyd updates.
// Ties follow the original column order. No region IDs enter this fit.
fn initialize(x: &Array2<f64>, k: usize) -> Array2<f64> {
    let dist = |a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>| {
        a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f64>()
    };
    let mean = x.mean_axis(Axis(0)).unwrap();
    let mut index = (0..x.nrows())
        .min_by(|&i, &j| dist(x.row(i), mean.view()).total_cmp(&dist(x.row(j), mean.view())))
        .unwrap();
    let mut closest = vec![f64::INFINITY; x.nrows()];
    let mut centers = Array2::zeros((k, x.ncols()));
    for mut center in centers.rows_mut() {
        center.assign(&x.row(index));
        for (m, row) in closest.iter_mut().zip(x.rows()) {
            *m = m.min(dist(row, center.view()));
        }
        index = (0..x.nrows())
            .rev()
            .max_by(|&i, &j| closest[i].total_cmp(&closest[j]))
            .unwrap();
    }
    let mut r = Array2::<f64>::zeros((x.nrows(), k));
    for _ in 0..6 {
        let mut next = Array2::<f64>::zeros(centers.dim());
        let mut counts = vec![0usize; k];
        r.fill(0.);
        for (i, row) in x.rows().into_iter().enumerate() {
            let mut best = f64::INFINITY;
            let mut best_k = 0;
            for (j, center) in centers.rows().into_iter().enumerate() {
                let d = dist(row, center);
                if d < best {
                    best = d;
                    best_k = j;
                }
            }
            r[(i, best_k)] = 1.;
            counts[best_k] += 1;
            next.row_mut(best_k).scaled_add(1., &row);
        }
        for (i, mut center) in next.rows_mut().into_iter().enumerate() {
            center /= counts[i].max(1) as f64;
        }
        centers = next;
    }
    r
}

/// Noise estimates stored as K correlation sequences and a voxel by K
/// weight matrix. No time series or dense per-voxel covariance is retained.
pub struct SpectrumField<'a> {
    design: &'a TemporalDesign,
    shapes: Array2<f64>,
    membership: Array2<f64>,
    adjustment: Vec<f64>,
}
impl SpectrumField<'_> {
    /// One row per shape. Includes lag zero.
    pub fn shapes(&self) -> &Array2<f64> {
        &self.shapes
    }
    /// One row per voxel. Rows sum to one.
    pub fn weights(&self) -> &Array2<f64> {
        &self.membership
    }
    /// Final component-wise correction step (one for full, zero for disabled).
    pub fn correction_steps(&self) -> &[f64] {
        &self.adjustment
    }

    /// Correlation at lags zero through n - 1.
    pub fn autocorrelation(&self, voxel: usize) -> Result<Array1<f64>> {
        if voxel >= self.membership.nrows() {
            return Err(FitError::Invalid("spectral voxel index"));
        }
        let mut g = self.membership.row(voxel).dot(&self.shapes);
        let scale = g[0];
        g /= scale;
        Ok(g)
    }

    /// Coefficients predicting the current value from its previous 'order'
    /// values, most recent first, by the Yule-Walker equations.
    pub fn predictor(&self, voxel: usize, order: usize) -> Result<Vec<f64>> {
        if order == 0 || order >= self.shapes.ncols() {
            return Err(FitError::Invalid("spectral predictor order"));
        }
        let g = self.autocorrelation(voxel)?;
        let (f, _, _) = likelihood::innovations(&g.as_slice().unwrap()[..=order])
            .ok_or(FitError::Invalid("singular spectral predictor"))?;
        Ok(f[1..].iter().map(|v| -v).collect())
    }

    /// Full stationary whitening, including the start of the run.
    pub fn plan(&self, voxel: usize) -> Result<CorrelationPlan> {
        let g = self.autocorrelation(voxel)?;
        CorrelationPlan::new(DMatrix::from_fn(g.len(), g.len(), |i, j| g[i.abs_diff(j)]))
    }

    /// Conditional GLS. Pass the original target series on the selected rows.
    pub fn t_contrast(
        &self,
        voxel: usize,
        target: ArrayView2<'_, f64>,
        c: ArrayView1<'_, f64>,
    ) -> Result<TContrast> {
        self.design.t_contrast(&self.plan(voxel)?, target, c)
    }
}
