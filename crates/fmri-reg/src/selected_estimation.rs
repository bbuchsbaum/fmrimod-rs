//! One-step stationary AR(1) feasible GLS on explicitly retained observations.
use crate::{GlsModel, Result};
use fmri_noise::{
    selected_estimation::{
        SelectedAr1Diagnostics, SelectedAr1Estimator, SelectedArDiagnostics, SelectedArEstimator,
    },
    ArStart, GapPolicy, ObservationSelection, Pooling, SelectedArPlan,
};
use ndarray::{Array2, ArrayView2};
/// No automatic lag reduction or stationarity clipping. The correction truncates
/// covariance after max_lag. Global pooling assumes a shared stationary ACVF;
/// Run pooling solves coupled run-specific ACVFs and requires data in every run.
pub struct SelectedAr1Options {
    pub selection: ObservationSelection,
    pub gaps: GapPolicy,
    pub pooling: Pooling,
    pub max_lag: usize,
    pub relative_tolerance: f64,
}
pub struct EstimatedSelectedAr1 {
    pub model: GlsModel<SelectedArPlan>,
    pub diagnostics: SelectedAr1Diagnostics,
}
/// Select original X and representative noise data, fit OLS, correct its residual
/// lag moments, then prepare one-step GLS. Subsequent fits take *selected* data.
/// Inference is conditional on the estimated coefficient and ignores its uncertainty.
pub fn estimate_selected_ar1(
    original_design: ArrayView2<'_, f64>,
    original_noise_data: ArrayView2<'_, f64>,
    options: SelectedAr1Options,
) -> Result<EstimatedSelectedAr1> {
    let x = options.selection.select(original_design)?;
    let mut residuals = options.selection.select(original_noise_data)?;
    let estimator = SelectedAr1Estimator::new(
        x.view(),
        options.selection,
        options.gaps,
        options.pooling,
        options.max_lag,
        options.relative_tolerance,
    )?;
    estimator.residualize_into(residuals.view_mut())?;
    let (noise, diagnostics) = estimator.fit(residuals.view())?;
    Ok(EstimatedSelectedAr1 {
        model: GlsModel::new(x.view(), noise, options.relative_tolerance)?,
        diagnostics,
    })
}

/// Stationary fixed-order settings. Correction lag budget must be at least order.
pub struct SelectedArOptions {
    pub selection: ObservationSelection,
    pub gaps: GapPolicy,
    pub pooling: Pooling,
    pub order: usize,
    pub max_lag: usize,
    pub relative_tolerance: f64,
}
pub struct EstimatedSelectedAr {
    pub model: GlsModel<SelectedArPlan>,
    pub diagnostics: SelectedArDiagnostics,
}
/// One-step stationary fixed AR(p) FGLS. Corrects the entire specified lag budget,
/// then solves Yule-Walker without shrinking, clipping or reducing the AR order.
pub fn estimate_selected_ar(
    original_design: ArrayView2<'_, f64>,
    original_noise_data: ArrayView2<'_, f64>,
    options: SelectedArOptions,
) -> Result<EstimatedSelectedAr> {
    let x = options.selection.select(original_design)?;
    let representatives = options.selection.select(original_noise_data)?;
    let diagnostics = estimate_selected_ar_parameters(x.view(), representatives, &options)?;
    let noise = SelectedArPlan::new(
        options.selection,
        diagnostics.coefficients.clone(),
        ArStart::Stationary,
        options.gaps,
    )?;
    Ok(EstimatedSelectedAr {
        model: GlsModel::new(x.view(), noise, options.relative_tolerance)?,
        diagnostics,
    })
}

/// Estimate noise parameters only. The design and representative data must
/// already contain the retained rows in the order specified by the selection.
/// Consumes the representative matrix to reuse its storage for residuals.
/// Use this when fitting another selection on the same original runs.
pub fn estimate_selected_ar_parameters(
    selected_design: ArrayView2<'_, f64>,
    mut representatives: Array2<f64>,
    options: &SelectedArOptions,
) -> Result<SelectedArDiagnostics> {
    let correction = SelectedAr1Estimator::new(
        selected_design,
        options.selection.clone(),
        options.gaps,
        options.pooling,
        options.max_lag,
        options.relative_tolerance,
    )?;
    correction.residualize_into(representatives.view_mut())?;
    Ok(SelectedArEstimator::new(correction, options.order)?.estimate(representatives.view())?)
}
