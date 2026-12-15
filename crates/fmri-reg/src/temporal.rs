//! A fixed retained design shared by spatial and covariance-component estimators.
//!
//! Supply already selected rows, time by feature, in the order specified by
//! [ObservationSelection]. Use [ObservationSelection::select] on original data.
//! Covariance estimation and GLS use the same retained column space. A change
//! of weighting cannot reinstate an excluded singular direction.
use crate::{factor_design, FitError, LinearModel, Result, TContrast};
use fmri_noise::{ObservationSelection, WhiteningPlan};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

/// Retained time rows, orthonormal design basis and contrast transformation.
#[derive(Clone, Debug)]
pub struct TemporalDesign {
    pub(crate) selection: ObservationSelection,
    pub(crate) q: Array2<f64>,
    vt: Array2<f64>,
    singular: Array1<f64>,
    tolerance: f64,
}

impl TemporalDesign {
    pub fn new(
        selected_design: ArrayView2<'_, f64>,
        selection: ObservationSelection,
        relative_tolerance: f64,
    ) -> Result<Self> {
        if selection.retained_indices().len() != selected_design.nrows() {
            return Err(FitError::Invalid("selected design row count"));
        }
        let (svd, rank) = factor_design(selected_design, relative_tolerance)?;
        let u = svd
            .u
            .ok_or(FitError::Invalid("missing left singular vectors"))?;
        let v = svd
            .v_t
            .ok_or(FitError::Invalid("missing right singular vectors"))?;
        Ok(Self {
            selection,
            q: Array2::from_shape_fn((u.nrows(), rank), |ij| u[ij]),
            vt: Array2::from_shape_fn((rank, v.ncols()), |ij| v[ij]),
            singular: Array1::from_shape_fn(rank, |k| svd.singular_values[k]),
            tolerance: relative_tolerance.max(64.0 * f64::EPSILON),
        })
    }

    pub fn selection(&self) -> &ObservationSelection {
        &self.selection
    }
    pub fn rank(&self) -> usize {
        self.q.ncols()
    }
    pub fn residual_df(&self) -> usize {
        self.q.nrows() - self.rank()
    }

    /// Transform an estimable contrast to the fixed orthonormal design.
    pub(crate) fn contrast(&self, c: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
        if c.len() != self.vt.ncols() || c.iter().any(|x| !x.is_finite()) {
            return Err(FitError::Invalid("contrast dimensions or values"));
        }
        let scale = c.iter().map(|x| x.abs()).fold(0., f64::max);
        if scale == 0. {
            return Err(FitError::Invalid("zero contrast"));
        }
        let unit = &c / scale;
        let z = self.vt.dot(&unit);
        let err = &unit - &self.vt.t().dot(&z);
        if err.dot(&err).sqrt() > 8. * self.tolerance * unit.dot(&unit).sqrt() {
            return Err(FitError::NotEstimable);
        }
        let result = (z * scale) / &self.singular;
        if result.iter().any(|x| !x.is_finite()) {
            return Err(FitError::Invalid("contrast overflow"));
        }
        Ok(result)
    }

    /// A stable projection of each series, scaled to unit residual sum of
    /// squares. This controls the contribution of high-amplitude neighbors.
    /// An unresolved series must be masked upstream, never replaced by IID.
    pub(crate) fn residual_directions(&self, y: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        if y.nrows() != self.q.nrows() || y.ncols() == 0 || !crate::finite::all_finite(y) {
            return Err(FitError::Invalid("noise sample dimensions or values"));
        }
        let mut r = y.to_owned();
        for mut column in r.columns_mut() {
            let scale = column.iter().map(|x| x.abs()).fold(0., f64::max);
            if scale == 0. {
                return Err(FitError::DegenerateVariance);
            }
            column /= scale;
        }
        r -= &self.q.dot(&self.q.t().dot(&r));
        let floor = 64. * f64::EPSILON * self.q.nrows() as f64;
        for mut column in r.columns_mut() {
            let len = column.dot(&column).sqrt();
            if !len.is_finite() || len <= floor {
                return Err(FitError::DegenerateVariance);
            }
            column /= len;
        }
        Ok(r)
    }

    /// A two-sided Student test conditional on the supplied whitening plan.
    /// Apply the identical transform to the retained basis and each response.
    /// The degrees of freedom exclude design rank only. Estimation of the noise
    /// model or selection of neighbors is not accounted for.
    pub fn t_contrast<P: WhiteningPlan>(
        &self,
        plan: &P,
        selected_y: ArrayView2<'_, f64>,
        contrast: ArrayView1<'_, f64>,
    ) -> Result<TContrast> {
        let c = self.contrast(contrast)?;
        if selected_y.nrows() != self.q.nrows()
            || selected_y.ncols() == 0
            || plan.observations() != self.q.nrows()
        {
            return Err(FitError::Invalid("selected GLS dimensions"));
        }
        let xw = plan.apply(self.q.view())?;
        let yw = plan.apply(selected_y)?;
        if xw.dim() != self.q.dim() || yw.dim() != selected_y.dim() {
            return Err(FitError::Invalid("whitening changed shape"));
        }
        let model = LinearModel::new(xw.view(), 64. * f64::EPSILON)?;
        if model.rank() != self.rank() {
            return Err(FitError::Invalid("whitening lost retained rank"));
        }
        model.t_contrast(yw.view(), c.view())
    }
}
