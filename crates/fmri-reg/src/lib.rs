//! Factor a design once, then fit borrowed time-by-feature blocks.
//!
//! SVD is used once at preparation to determine numerical rank. Block fitting
//! uses matrix products and retains only coefficients and residual variances.
//! Singular designs are allowed; contrasts must lie in the estimable row space.
use nalgebra::{linalg::SVD, DMatrix, Dyn};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut1, ArrayViewMut2};
mod backend;
pub mod components;
mod finite;
pub mod local_spectrum;
pub mod output;
#[cfg(feature = "dataset")]
pub mod output_dataset;
mod workspace;
pub use backend::MatrixBackend;
use statrs::distribution::{ContinuousCDF, FisherSnedecor, StudentsT};
use thiserror::Error;
pub use workspace::FitWorkspace;

#[derive(Debug, Error)]
pub enum FitError {
    #[error("invalid fit input: {0}")]
    Invalid(&'static str),
    #[error("contrast is not estimable at the design's numerical rank")]
    NotEstimable,
    #[error("contrast variance is zero or nonfinite")]
    DegenerateVariance,
    #[error(transparent)]
    Noise(#[from] fmri_noise::NoiseError),
}
pub type Result<T> = std::result::Result<T, FitError>;

/// Prepared least-squares problem. Rank threshold is relative to largest singular value.
#[derive(Debug)]
pub struct LinearModel {
    identity: std::sync::Arc<()>,
    design: Array2<f64>,
    inverse: Array2<f64>,
    covariance: Array2<f64>,
    row_space: Array2<f64>,
    rank: usize,
    tolerance: f64,
    backend: MatrixBackend,
}

/// Compact results. Variance is RSS / (observations - numerical rank).
#[derive(Debug)]
pub struct Fit<'a> {
    model: &'a LinearModel,
    coefficients: Array2<f64>,
    variance: Array1<f64>,
    df: usize,
}
impl Fit<'_> {
    pub fn coefficients(&self) -> &Array2<f64> {
        &self.coefficients
    }
    pub fn residual_variance(&self) -> &Array1<f64> {
        &self.variance
    }
    pub fn residual_df(&self) -> usize {
        self.df
    }
}

/// Borrowed fit results backed by a reusable workspace.
#[derive(Debug, Clone, Copy)]
pub struct FitView<'m, 'w> {
    model: &'m LinearModel,
    coefficients: ArrayView2<'w, f64>,
    variance: ArrayView1<'w, f64>,
    df: usize,
}
impl<'m, 'w> FitView<'m, 'w> {
    pub fn coefficients(&self) -> ArrayView2<'w, f64> {
        self.coefficients
    }
    pub fn residual_variance(&self) -> ArrayView1<'w, f64> {
        self.variance
    }
    pub fn residual_df(&self) -> usize {
        self.df
    }
    /// Copy compact outputs when the caller needs to retain them past the next fit.
    pub fn to_owned(&self) -> Fit<'m> {
        Fit {
            model: self.model,
            coefficients: self.coefficients.to_owned(),
            variance: self.variance.to_owned(),
            df: self.df,
        }
    }
}

#[derive(Debug)]
pub struct TContrast {
    pub effect: Array1<f64>,
    pub standard_error: Array1<f64>,
    pub statistic: Array1<f64>,
    pub p_value: Array1<f64>,
    pub df: usize,
}
#[derive(Debug)]
pub struct FContrast {
    pub statistic: Array1<f64>,
    pub p_value: Array1<f64>,
    pub numerator_df: usize,
    pub denominator_df: usize,
}

/// Joint F statistic per feature. `None` marks zero residual variance.
#[derive(Debug)]
pub struct FContrastMap {
    pub statistic: Array1<Option<f64>>,
    pub numerator_df: usize,
    pub denominator_df: usize,
}

// The default SVD can converge with inaccurate vectors, even on a
// well-conditioned design. Check before discarding any singular values.
fn checked_svd(matrix: ArrayView2<'_, f64>) -> Result<SVD<f64, Dyn, Dyn>> {
    let (n, p) = matrix.dim();
    let scale = matrix.iter().fold(0_f64, |m, x| m.max(x.abs()));
    let limit = (64. * f64::EPSILON * n.max(p) as f64) * scale;
    let reconstructs = |svd: &SVD<f64, Dyn, Dyn>| {
        let (Some(u), Some(vt)) = (&svd.u, &svd.v_t) else {
            return false;
        };
        // Check without allocating a second n by p buffer.
        matrix.indexed_iter().all(|((i, j), &value)| {
            let reconstructed = svd
                .singular_values
                .iter()
                .enumerate()
                .map(|(k, s)| u[(i, k)] * s * vt[(k, j)])
                .sum::<f64>();
            (value - reconstructed).abs() <= limit
        })
    };
    let input = DMatrix::from_fn(n, p, |i, j| matrix[(i, j)]);
    if let Some(svd) = SVD::try_new(input, true, true, 5. * f64::EPSILON, 1000) {
        if reconstructs(&svd) {
            return Ok(svd);
        }
    }
    let svd = jacobi_svd(matrix, scale)?;
    if !reconstructs(&svd) {
        return Err(FitError::Invalid("SVD failed to reconstruct input"));
    }
    Ok(svd)
}

// One-sided cyclic Jacobi fallback. Orthogonalize the columns by right
// rotations, accumulating V. Never form the full normal equations. Only
// nonzero singular vectors are used downstream.
fn jacobi_svd(matrix: ArrayView2<'_, f64>, scale: f64) -> Result<SVD<f64, Dyn, Dyn>> {
    let wide = matrix.nrows() < matrix.ncols();
    let a = if wide { matrix.reversed_axes() } else { matrix };
    let (n, p) = a.dim();
    let mut u = DMatrix::from_fn(n, p, |i, j| a[(i, j)] / scale);
    let mut v = DMatrix::<f64>::identity(p, p);
    for _ in 0..64 {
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
    Err(FitError::Invalid("Jacobi SVD did not converge"))
}

fn factor_design(
    design: ArrayView2<'_, f64>,
    tolerance: f64,
) -> Result<(SVD<f64, Dyn, Dyn>, usize)> {
    let (n, p) = design.dim();
    if n == 0
        || p == 0
        || !tolerance.is_finite()
        || tolerance <= 0.0
        || tolerance >= 1.0
        || design.iter().any(|x| !x.is_finite())
    {
        return Err(FitError::Invalid(
            "empty/nonfinite design or invalid rank tolerance",
        ));
    }
    let svd = checked_svd(design)?;
    let cutoff = svd.singular_values[0] * tolerance;
    let rank = svd
        .singular_values
        .iter()
        .take_while(|s| **s > cutoff)
        .count();
    if rank == 0 || rank >= n {
        return Err(FitError::Invalid(
            "no residual degrees of freedom or zero rank",
        ));
    }
    Ok((svd, rank))
}

impl LinearModel {
    /// Prepare a design; 1e-12 is a useful relative tolerance for well-scaled f64 designs.
    pub fn new(design: ArrayView2<'_, f64>, relative_tolerance: f64) -> Result<Self> {
        let (n, p) = design.dim();
        let (svd, rank) = factor_design(design, relative_tolerance)?;
        let u = svd.u.ok_or(FitError::Invalid("SVD did not produce U"))?;
        let vt = svd.v_t.ok_or(FitError::Invalid("SVD did not produce V"))?;
        let mut inverse = Array2::zeros((p, n));
        let mut covariance = Array2::zeros((p, p));
        let mut row_space = Array2::zeros((p, p));
        for k in 0..rank {
            let s = svd.singular_values[k];
            for i in 0..p {
                for j in 0..n {
                    inverse[(i, j)] += vt[(k, i)] * u[(j, k)] / s;
                }
                for j in 0..p {
                    covariance[(i, j)] += (vt[(k, i)] / s) * (vt[(k, j)] / s);
                    row_space[(i, j)] += vt[(k, i)] * vt[(k, j)];
                }
            }
        }
        if inverse
            .iter()
            .chain(covariance.iter())
            .any(|x| !f64::is_finite(*x))
        {
            return Err(FitError::Invalid("factorization overflow; rescale design"));
        }
        Ok(Self {
            identity: std::sync::Arc::new(()),
            design: design.to_owned(),
            inverse,
            covariance,
            row_space,
            rank,
            tolerance: relative_tolerance.max(64.0 * f64::EPSILON),
            backend: MatrixBackend::default(),
        })
    }
    pub fn rank(&self) -> usize {
        self.rank
    }
    pub fn residual_df(&self) -> usize {
        self.design.nrows() - self.rank
    }
    pub fn design(&self) -> &Array2<f64> {
        &self.design
    }
    pub fn unit_covariance(&self) -> &Array2<f64> {
        &self.covariance
    }

    /// Select the fitting backend; preparation and rank policy are unchanged.
    pub fn with_backend(mut self, backend: MatrixBackend) -> Self {
        self.backend = backend;
        self
    }
    pub fn backend(&self) -> MatrixBackend {
        self.backend
    }
    pub fn workspace(&self, max_features: usize) -> Result<FitWorkspace> {
        FitWorkspace::new(
            self.design.nrows(),
            self.design.ncols(),
            max_features,
            false,
        )
    }
    pub fn fit(&self, data: ArrayView2<'_, f64>) -> Result<Fit<'_>> {
        self.validate_data(data)?;
        let mut workspace = self.workspace(data.ncols())?;
        self.fit_buffers_validated(
            data,
            &mut workspace.coefficients,
            &mut workspace.fitted,
            &mut workspace.variance,
        )?;
        Ok(workspace.into_fit(self, data.ncols()))
    }
    /// Fit without allocating numeric outputs. Smaller tail blocks reuse the same
    /// buffers with contiguous layout. Backend packing scratch may still allocate.
    pub fn fit_into<'m, 'w>(
        &'m self,
        data: ArrayView2<'_, f64>,
        workspace: &'w mut FitWorkspace,
    ) -> Result<FitView<'m, 'w>> {
        workspace.check(
            self.design.nrows(),
            self.design.ncols(),
            data.ncols(),
            false,
        )?;
        self.fit_buffers(
            data,
            &mut workspace.coefficients,
            &mut workspace.fitted,
            &mut workspace.variance,
        )?;
        Ok(workspace.view(self, data.ncols()))
    }
    fn validate_shape(&self, data: ArrayView2<'_, f64>) -> Result<()> {
        if data.nrows() != self.design.nrows() || data.ncols() == 0 {
            return Err(FitError::Invalid("data dimensions"));
        }
        Ok(())
    }
    fn validate_data(&self, data: ArrayView2<'_, f64>) -> Result<()> {
        self.validate_shape(data)?;
        if !finite::all_finite(data) {
            return Err(FitError::Invalid("nonfinite data"));
        }
        Ok(())
    }
    fn fit_buffers(
        &self,
        data: ArrayView2<'_, f64>,
        coefficients: &mut [f64],
        fitted: &mut [f64],
        variance: &mut [f64],
    ) -> Result<()> {
        self.validate_data(data)?;
        self.fit_buffers_validated(data, coefficients, fitted, variance)
    }
    fn fit_buffers_validated(
        &self,
        data: ArrayView2<'_, f64>,
        coefficients: &mut [f64],
        fitted: &mut [f64],
        variance: &mut [f64],
    ) -> Result<()> {
        let (n, b) = data.dim();
        let p = self.design.ncols();
        let mut coefficients =
            ArrayViewMut2::from_shape((p, b), &mut coefficients[..p * b]).unwrap();
        let mut fitted = ArrayViewMut2::from_shape((n, b), &mut fitted[..n * b]).unwrap();
        self.backend
            .multiply(self.inverse.view(), data, coefficients.view_mut());
        self.backend
            .multiply(self.design.view(), coefficients.view(), fitted.view_mut());
        let mut variance = ArrayViewMut1::from(&mut variance[..b]);
        variance.fill(0.);
        // Form explicit residuals before squaring, in one contiguous pass. The
        // difference of squared norms would lose precision near perfect fits.
        for (prediction, observed) in fitted.rows().into_iter().zip(data.rows()) {
            ndarray::Zip::from(&mut variance)
                .and(prediction)
                .and(observed)
                .for_each(|sum, &f, &y| {
                    let r = f - y;
                    *sum += r * r;
                });
        }
        variance /= self.residual_df() as f64;
        if coefficients
            .iter()
            .chain(variance.iter())
            .any(|x| !x.is_finite())
        {
            return Err(FitError::Invalid("fit overflow; rescale inputs"));
        }
        Ok(())
    }
    fn check_contrast(&self, c: ArrayView1<'_, f64>) -> Result<()> {
        if c.len() != self.design.ncols() || c.iter().any(|x| !x.is_finite()) {
            return Err(FitError::Invalid(
                "contrast dimensions or nonfinite weights",
            ));
        }
        let scale = c.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        if scale == 0.0 {
            return Err(FitError::Invalid("zero contrast"));
        }
        let normalized = &c / scale;
        let projection = self.row_space.dot(&normalized);
        let error = (&projection - &normalized).mapv(|x| x * x).sum().sqrt();
        if error > self.tolerance * 8.0 * normalized.dot(&normalized).sqrt() {
            return Err(FitError::NotEstimable);
        }
        Ok(())
    }
    pub fn t_contrast(
        &self,
        data: ArrayView2<'_, f64>,
        c: ArrayView1<'_, f64>,
    ) -> Result<TContrast> {
        self.fit(data)?.t_contrast(c)
    }
    pub fn f_contrast(
        &self,
        data: ArrayView2<'_, f64>,
        c: ArrayView2<'_, f64>,
    ) -> Result<FContrast> {
        self.fit(data)?.f_contrast(c)
    }
}

impl<'m> Fit<'m> {
    pub fn as_view(&self) -> FitView<'m, '_> {
        FitView {
            model: self.model,
            coefficients: self.coefficients.view(),
            variance: self.variance.view(),
            df: self.df,
        }
    }
    pub fn t_contrast(&self, c: ArrayView1<'_, f64>) -> Result<TContrast> {
        self.as_view().t_contrast(c)
    }
    pub fn f_contrast(&self, c: ArrayView2<'_, f64>) -> Result<FContrast> {
        self.as_view().f_contrast(c)
    }
    pub fn f_contrast_map(&self, c: ArrayView2<'_, f64>) -> Result<FContrastMap> {
        self.as_view().f_contrast_map(c)
    }
}
impl FitView<'_, '_> {
    /// Evaluate a contrast without refitting; inference uses the original design factorization.
    pub fn t_contrast(&self, c: ArrayView1<'_, f64>) -> Result<TContrast> {
        self.model.check_contrast(c)?;
        let fit = self;
        let v = output::variance_factor(self.model, c)?;
        if !v.is_finite() || v <= 0.0 || fit.variance.iter().any(|s| *s <= 0.0) {
            return Err(FitError::DegenerateVariance);
        }
        let effect = c.dot(&fit.coefficients);
        let standard_error = fit.variance.mapv(|s| (s * v).sqrt());
        if standard_error.iter().any(|s| !s.is_finite() || *s <= 0.0) {
            return Err(FitError::DegenerateVariance);
        }
        let statistic = &effect / &standard_error;
        if effect
            .iter()
            .chain(statistic.iter())
            .any(|v| !v.is_finite())
        {
            return Err(FitError::Invalid(
                "contrast overflow; rescale weights or inputs",
            ));
        }
        let dist = StudentsT::new(0.0, 1.0, fit.df as f64)
            .map_err(|_| FitError::Invalid("t degrees of freedom"))?;
        let p_value = statistic.mapv(|t| 2.0 * dist.sf(t.abs()));
        Ok(TContrast {
            effect,
            standard_error,
            statistic,
            p_value,
            df: fit.df,
        })
    }
    /// Joint test of independent estimable contrast rows. Redundant rows are rejected.
    pub fn f_contrast(&self, c: ArrayView2<'_, f64>) -> Result<FContrast> {
        let (statistic, q) = self.f_statistics(c, false)?;
        let dist = FisherSnedecor::new(q as f64, self.df as f64)
            .map_err(|_| FitError::Invalid("F degrees of freedom"))?;
        let p_value = statistic.mapv(|f| dist.sf(f));
        Ok(FContrast {
            statistic,
            p_value,
            numerator_df: q,
            denominator_df: self.df,
        })
    }

    /// Joint F contrast with feature-level validity and model-level estimability.
    pub fn f_contrast_map(&self, c: ArrayView2<'_, f64>) -> Result<FContrastMap> {
        let (statistic, q) = self.f_statistics(c, true)?;
        Ok(FContrastMap {
            statistic: statistic.mapv(|f| f.is_finite().then_some(f)),
            numerator_df: q,
            denominator_df: self.df,
        })
    }

    fn f_statistics(
        &self,
        c: ArrayView2<'_, f64>,
        allow_zero: bool,
    ) -> Result<(Array1<f64>, usize)> {
        if c.nrows() == 0 {
            return Err(FitError::Invalid("empty F contrast"));
        }
        for row in c.rows() {
            self.model.check_contrast(row)?;
        }
        let fit = self;
        if !allow_zero && fit.variance.iter().any(|s| *s <= 0.0) {
            return Err(FitError::DegenerateVariance);
        }
        let q = c.nrows();
        let dependent =
            || FitError::Invalid("F contrast rows are dependent or numerically singular");
        if q > self.model.rank {
            return Err(dependent());
        }
        // Normalize the weights first to remove arbitrary units, then give
        // each row of H = C X^+ unit norm, carrying both scales into C beta.
        // SVD of H avoids squaring its condition number in H H'.
        let mut weights = c.to_owned();
        for mut row in weights.rows_mut() {
            let scale = row.iter().fold(0_f64, |m, x| m.max(x.abs()));
            row /= scale;
        }
        let mut h = weights.dot(&self.model.inverse);
        let max_variance = fit.variance.iter().copied().fold(0., f64::max);
        for ((mut column, mut row), original) in h
            .rows_mut()
            .into_iter()
            .zip(weights.rows_mut())
            .zip(c.rows())
        {
            let scale = column.dot(&column).sqrt();
            if !scale.is_finite() || scale == 0. {
                return Err(dependent());
            }
            // Preserve the direct API's overflow error in the caller's units.
            let units = original.iter().fold(0_f64, |m, x| m.max(x.abs()));
            if !((units * scale).powi(2) * max_variance).is_finite() {
                return Err(FitError::DegenerateVariance);
            }
            column /= scale;
            row /= scale;
        }
        let svd = checked_svd(h.t())?;
        let singular = svd.singular_values;
        if singular
            .iter()
            .any(|s| !s.is_finite() || *s <= singular[0] * self.model.tolerance)
        {
            return Err(dependent());
        }
        let rotation = svd.v_t.ok_or_else(dependent)?;
        let effects = weights.dot(&fit.coefficients);
        let mut statistic = Array1::zeros(self.coefficients.ncols());
        for v in 0..self.coefficients.ncols() {
            if allow_zero && fit.variance[v] == 0.0 {
                statistic[v] = f64::NAN;
                continue;
            }
            let mut sum = 0.0;
            for k in 0..q {
                let z: f64 = (0..q).map(|i| rotation[(k, i)] * effects[(i, v)]).sum();
                sum += (z / singular[k]).powi(2);
            }
            statistic[v] = sum / (q as f64 * fit.variance[v]);
            if !statistic[v].is_finite() {
                return Err(FitError::Invalid(
                    "F statistic overflow; rescale weights or inputs",
                ));
            }
        }
        Ok((statistic, q))
    }
}

/// Known-parameter GLS with one run-aware transform shared by design and data.
pub struct GlsModel<P = fmri_noise::Ar1Plan> {
    noise: P,
    model: LinearModel,
}
impl<P: fmri_noise::WhiteningPlan> GlsModel<P> {
    pub fn new(design: ArrayView2<'_, f64>, noise: P, tolerance: f64) -> Result<Self> {
        let transformed = noise.apply(design)?;
        if transformed.dim() != design.dim() {
            return Err(FitError::Invalid("whitening must preserve matrix shape"));
        }
        Ok(Self {
            model: LinearModel::new(transformed.view(), tolerance)?,
            noise,
        })
    }
    pub fn with_backend(mut self, backend: MatrixBackend) -> Self {
        self.model = self.model.with_backend(backend);
        self
    }
    pub fn backend(&self) -> MatrixBackend {
        self.model.backend()
    }
    pub fn workspace(&self, max_features: usize) -> Result<FitWorkspace> {
        FitWorkspace::new(
            self.model.design.nrows(),
            self.model.design.ncols(),
            max_features,
            true,
        )
    }
    pub fn fit(&self, data: ArrayView2<'_, f64>) -> Result<Fit<'_>> {
        // Preserve the custom-plan contract and reject invalid built-in inputs
        // before allocating fitting buffers.
        let transformed = self.noise.apply(data)?;
        if transformed.dim() != data.dim() {
            return Err(FitError::Invalid("whitening must preserve matrix shape"));
        }
        self.model.fit(transformed.view())
    }
    pub fn fit_into<'m, 'w>(
        &'m self,
        data: ArrayView2<'_, f64>,
        workspace: &'w mut FitWorkspace,
    ) -> Result<FitView<'m, 'w>> {
        workspace.check(
            self.model.design.nrows(),
            self.model.design.ncols(),
            data.ncols(),
            true,
        )?;
        self.model.validate_shape(data)?;
        let (n, b) = data.dim();
        let mut transformed =
            ArrayViewMut2::from_shape((n, b), &mut workspace.transformed[..n * b]).unwrap();
        self.noise.apply_into(data, transformed.view_mut())?;
        self.model.fit_buffers(
            transformed.view(),
            &mut workspace.coefficients,
            &mut workspace.fitted,
            &mut workspace.variance,
        )?;
        Ok(workspace.view(&self.model, b))
    }
    pub fn t_contrast(
        &self,
        data: ArrayView2<'_, f64>,
        c: ArrayView1<'_, f64>,
    ) -> Result<TContrast> {
        self.fit(data)?.t_contrast(c)
    }
}

#[cfg(feature = "dataset")]
pub mod dataset;

fn prepare_ar_correction(
    design: ArrayView2<'_, f64>,
    noise_data: ArrayView2<'_, f64>,
    run_lengths: Vec<usize>,
    valid: Option<&[bool]>,
    max_lag: usize,
    pooling: fmri_noise::Pooling,
    tolerance: f64,
) -> Result<(fmri_noise::Ar1Estimator, Array2<f64>)> {
    if noise_data.nrows() != design.nrows() || noise_data.ncols() == 0 {
        return Err(FitError::Invalid("data dimensions"));
    }
    if !finite::all_finite(noise_data) {
        return Err(FitError::Invalid("nonfinite data"));
    }
    let (svd, rank) = factor_design(design, tolerance)?;
    let u = svd.u.ok_or(FitError::Invalid("SVD did not produce U"))?;
    let q = Array2::from_shape_fn((design.nrows(), rank), |(i, j)| u[(i, j)]);
    // Project directly onto the retained left singular vectors to avoid
    // subtracting fitted values reconstructed from ill-conditioned coefficients.
    let residuals = &noise_data - &q.dot(&q.t().dot(&noise_data));
    let correction =
        fmri_noise::Ar1Estimator::from_orthonormal_basis(q, run_lengths, valid, max_lag, pooling)?;
    Ok((correction, residuals))
}

/// Explicit choices for design-corrected, run-aware AR(1) noise estimation.
pub struct Ar1Options {
    pub run_lengths: Vec<usize>,
    /// False excludes a row from noise estimation and resets filtering after it.
    /// It does not remove that row from the final regression objective.
    pub noise_valid: Option<Vec<bool>>,
    pub correction_max_lag: usize,
    pub pooling: fmri_noise::Pooling,
}
impl GlsModel {
    /// Prepare one-step feasible GLS from OLS residuals of representative data.
    /// The caller may supply a deterministic feature subset for noise estimation;
    /// subsequent `fit` calls accept any feature blocks with these same time rows.
    pub fn estimate_ar1(
        design: ArrayView2<'_, f64>,
        noise_data: ArrayView2<'_, f64>,
        options: Ar1Options,
        tolerance: f64,
    ) -> Result<Self> {
        let (estimator, residuals) = prepare_ar_correction(
            design,
            noise_data,
            options.run_lengths,
            options.noise_valid.as_deref(),
            options.correction_max_lag,
            options.pooling,
            tolerance,
        )?;
        let plan = estimator.fit(residuals.view())?;
        Self::new(design, plan, tolerance)
    }
}

impl<P: fmri_noise::WhiteningPlan> GlsModel<P> {
    pub fn noise_plan(&self) -> &P {
        &self.noise
    }
    /// Numerical rank of the whitened design, at the model's rank tolerance.
    pub fn rank(&self) -> usize {
        self.model.rank()
    }
    /// Original observation count minus the whitened design's numerical rank.
    pub fn residual_df(&self) -> usize {
        self.model.residual_df()
    }
}

/// Fixed-order AR settings; no automatic order reduction or IID fallback.
pub struct ArOptions {
    pub run_lengths: Vec<usize>,
    pub noise_valid: Option<Vec<bool>>,
    pub order: usize,
    pub correction_max_lag: usize,
    pub pooling: fmri_noise::Pooling,
    pub startup: fmri_noise::ArStart,
}
impl GlsModel<fmri_noise::ArPlan> {
    pub fn estimate_ar(
        design: ArrayView2<'_, f64>,
        noise_data: ArrayView2<'_, f64>,
        options: ArOptions,
        tolerance: f64,
    ) -> Result<Self> {
        if options.order == 0 || options.correction_max_lag < options.order {
            return Err(fmri_noise::NoiseError::Invalid(
                "positive AR order and correction budget >= order required",
            )
            .into());
        }
        let (correction, residuals) = prepare_ar_correction(
            design,
            noise_data,
            options.run_lengths,
            options.noise_valid.as_deref(),
            options.correction_max_lag,
            options.pooling,
            tolerance,
        )?;
        let estimator =
            fmri_noise::ArEstimator::from_correction(correction, options.order, options.startup)?;
        Self::new(design, estimator.fit(residuals.view())?, tolerance)
    }
}

#[cfg(feature = "dataset")]
pub mod selection;

pub mod selected_estimation;

pub mod reml;
pub mod spatial;
pub mod temporal;
