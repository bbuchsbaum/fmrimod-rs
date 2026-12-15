//! Pointwise two-sided inference for a single contrast with estimated noise.
//!
//! Matched controls require exchangeability of the absolute studentized errors
//! (conditional on any shared training data). Choose them independently of
//! target outcomes. All controls must have zero true contrast. Neighboring
//! voxels, residuals and members of the training pool are not automatic nulls.
//! A parametric REML bootstrap is an approximate alternative with different
//! assumptions. Neither method corrects for multiple comparisons.

//!
//! With independently trained GLS and a prepared voxelwise search, supply
//! target first, then held-out controls. The contrast must be the same for all
//! columns. The REML example uses the first registered single-row test.
//!
//! ```
//! # use fmri_reg::{GlsModel, Result, reml::PreparedReml};
//! # use fmri_noise::WhiteningPlan;
//! # use ndarray::{ArrayView1, ArrayView2};
//! # fn compare<P: WhiteningPlan>(gls: &GlsModel<P>, reml: &PreparedReml<'_>,
//! #     contrast: ArrayView1<'_, f64>, panel: ArrayView2<'_, f64>) -> Result<()> {
//! use fmri_reg::output::calibration::{matched_gls, matched_reml};
//! let shared = matched_gls(gls, contrast, panel)?;
//! let voxel = matched_reml(reml, 0, panel)?;
//! for t in [shared, voxel] {
//!     println!("{} [{}, {}] p={}", t.effect, t.lower_95, t.upper_95, t.p_value);
//! }
//! # Ok(()) }
//! ```
//!
//! Without controls, a model-based sensitivity analysis can instead use
//! independent Gaussian innovations. Reuse the preparation across target blocks.
//!
//! ```
//! # use fmri_reg::Result;
//! # use fmri_noise::ObservationSelection;
//! # use ndarray::{ArrayView1, ArrayView2};
//! # fn example(x: ArrayView2<'_, f64>, selection: ObservationSelection,
//! #    contrast: ArrayView1<'_, f64>, iid: ArrayView2<'_, f64>,
//! #    targets: ArrayView2<'_, f64>) -> Result<()> {
//! use fmri_reg::output::calibration::{BootstrapDesign, persistent_search};
//! let design = BootstrapDesign::new(x, selection, contrast, 1e-12)?;
//! let search = persistent_search()?;
//! let mut bootstrap = design.prepare(&search, 32 << 20, iid)?;
//! for result in bootstrap.fit_block(targets)? {
//!     let (noise, t) = result?;
//!     println!("AR={} MA={} p={}", noise.ar(), noise.ma(), t.p_value);
//! }
//! # Ok(()) }
//! ```

use crate::reml::{PreparedReml, RemlDesign, RemlSearch, RemlVoxel};
use crate::{FitError, GlsModel, Result};
use fmri_noise::{Arma11, ObservationSelection, StationaryArma11, WhiteningPlan};
use ndarray::{ArrayView1, ArrayView2, Axis};

/// The model SE is unchanged. Use the calibrated endpoints and two-sided
/// p-value for a zero null. Bounds are closed, with ties counted against rejection.
#[derive(Debug, Clone, Copy)]
pub struct CalibratedT {
    pub effect: f64,
    pub model_se: f64,
    pub critical_95: f64,
    pub lower_95: f64,
    pub upper_95: f64,
    pub p_value: f64,
    pub references: usize,
}

struct Reference(Vec<f64>);
impl Reference {
    fn new(mut scores: Vec<f64>) -> Result<Self> {
        if scores.len() < 19 || scores.iter().any(|s| !s.is_finite()) {
            return Err(FitError::Invalid("need at least 19 finite null statistics"));
        }
        for s in &mut scores {
            *s = s.abs();
        }
        scores.sort_unstable_by(f64::total_cmp);
        Ok(Self(scores))
    }
    fn apply(&self, effect: f64, se: f64) -> Result<CalibratedT> {
        let n = self.0.len() + 1;
        // ceil(.95 * n) in one-based indexing, with the target included.
        let critical = self.0[n - n / 20 - 1];
        let radius = critical * se;
        let statistic = (effect / se).abs();
        let lower = effect - radius;
        let upper = effect + radius;
        if se <= 0.
            || !se.is_finite()
            || !statistic.is_finite()
            || radius <= 0.
            || !lower.is_finite()
            || !upper.is_finite()
            || lower >= upper
        {
            return Err(FitError::DegenerateVariance);
        }
        let below = self.0.partition_point(|&s| s < statistic);
        Ok(CalibratedT {
            effect,
            model_se: se,
            critical_95: critical,
            lower_95: lower,
            upper_95: upper,
            p_value: (n - below) as f64 / n as f64,
            references: n - 1,
        })
    }
}

/// Fit the target and at least 19 matched zero-contrast controls under one
/// frozen GLS model. Supply time by feature data with the target first.
/// Estimate the shared AR filter on a separate sample. Reusing any column
/// from this matrix to train the filter invalidates the rank argument.
pub fn matched_gls<P: WhiteningPlan>(
    model: &GlsModel<P>,
    contrast: ArrayView1<'_, f64>,
    target_and_controls: ArrayView2<'_, f64>,
) -> Result<CalibratedT> {
    let t = model.t_contrast(target_and_controls, contrast)?;
    Reference::new(t.statistic.iter().skip(1).copied().collect())?
        .apply(t.effect[0], t.standard_error[0])
}

fn pivot(voxel: &RemlVoxel, index: usize) -> Result<(Arma11, f64, f64)> {
    match voxel {
        RemlVoxel::Fit { noise, tests, .. } => {
            let test = tests
                .get(index)
                .filter(|t| t.effects.len() == 1)
                .ok_or(FitError::Invalid("expected a single-row REML contrast"))?;
            let se = test.standard_errors[0];
            if se <= 0. || !se.is_finite() {
                return Err(FitError::DegenerateVariance);
            }
            Ok((*noise, test.effects[0], se))
        }
        _ => Err(FitError::Invalid("invalid or exact calibration fit")),
    }
}

fn reference(voxels: &[RemlVoxel], index: usize) -> Result<Reference> {
    Reference::new(
        voxels
            .iter()
            .map(|v| {
                let (_, effect, se) = pivot(v, index)?;
                Ok(effect / se)
            })
            .collect::<Result<_>>()?,
    )
}

/// Refit the entire REML search separately for every column. The first column
/// is the target, the rest are at least 19 exchangeable null controls.
/// The zero-based test index must refer to a single contrast row.
pub fn matched_reml(
    model: &PreparedReml<'_>,
    test_index: usize,
    target_and_controls: ArrayView2<'_, f64>,
) -> Result<CalibratedT> {
    let fit = model.fit_block(target_and_controls)?;
    let (_, effect, se) = pivot(&fit.voxels[0], test_index)?;
    reference(&fit.voxels[1..], test_index)?.apply(effect, se)
}

/// Exhaustive stationary search used in the bootstrap coverage study.
/// The AR spacing tightens above 0.7, up to 0.99. MA ranges from -0.8 to
/// 0.8 in steps of 0.2. Restrict lag-one correlation to nonnegative values.
/// This is an opt-in grid. Calibration still depends on design and noise.
pub fn persistent_search() -> Result<RemlSearch> {
    let mut grid = Vec::new();
    for a in [
        0, 100, 200, 300, 400, 500, 600, 700, 750, 800, 850, 900, 925, 950, 975, 990,
    ] {
        for b in (-800..=800).step_by(200) {
            if a + b >= 0 {
                grid.push(Arma11::new(a as f64 / 1000., b as f64 / 1000.)?);
            }
        }
    }
    RemlSearch::exhaustive(grid)
}

/// Bind a retained design, selection and single contrast for parametric
/// bootstrap-t. The same selection must govern coloring and model fitting.
pub struct BootstrapDesign {
    design: RemlDesign,
    selection: ObservationSelection,
}

impl BootstrapDesign {
    pub fn new(
        x: ArrayView2<'_, f64>,
        selection: ObservationSelection,
        contrast: ArrayView1<'_, f64>,
        relative_tolerance: f64,
    ) -> Result<Self> {
        let design = RemlDesign::new(
            x,
            selection.clone(),
            &[contrast.insert_axis(Axis(0))],
            None,
            relative_tolerance,
        )?;
        Ok(Self { design, selection })
    }

    /// Supply independent standard Gaussian draws, retained times by replicate.
    /// Use many more than the rank minimum of 19 (e.g. 1999). Each selected
    /// covariance gets the same draws, independent of all target observations.
    /// The factor budget excludes the innovation bank, simulated block and
    /// one sorted vector of statistics per distinct selected pair.
    pub fn prepare<'a, 'draws>(
        &'a self,
        search: &'a RemlSearch,
        factor_bytes: usize,
        innovations: ArrayView2<'draws, f64>,
    ) -> Result<RemlBootstrap<'a, 'draws>> {
        if innovations.nrows() != self.selection.retained_indices().len()
            || innovations.ncols() < 19
            || innovations.iter().any(|x| !x.is_finite())
        {
            return Err(FitError::Invalid("invalid bootstrap innovation bank"));
        }
        Ok(RemlBootstrap {
            model: self.design.prepare_search(search, factor_bytes)?,
            selection: &self.selection,
            innovations,
            cache: Vec::new(),
        })
    }
}

/// Re-select the covariance in every null replicate. Studentization removes
/// the unknown overall scale. Translation by design columns leaves residual
/// selection unchanged, so zero coefficients suffice under the Gaussian null.
/// Calibration uses the fitted covariance and can still fail near boundaries.
pub struct RemlBootstrap<'a, 'draws> {
    model: PreparedReml<'a>,
    selection: &'a ObservationSelection,
    innovations: ArrayView2<'draws, f64>,
    cache: Vec<(Arma11, Reference)>,
}

impl RemlBootstrap<'_, '_> {
    /// Number of distinct fitted pairs already simulated for this preparation.
    pub fn cached_pairs(&self) -> usize {
        self.cache.len()
    }

    /// In retained row order. Individual failed target or null fits return
    /// errors at their feature positions. No reference draws are discarded.
    pub fn fit_block(
        &mut self,
        targets: ArrayView2<'_, f64>,
    ) -> Result<Vec<Result<(Arma11, CalibratedT)>>> {
        let fit = self.model.fit_block(targets)?;
        Ok(fit
            .voxels
            .iter()
            .map(|v| {
                let (noise, effect, se) = pivot(v, 0)?;
                let index = match self.cache.iter().position(|(p, _)| *p == noise) {
                    Some(i) => i,
                    None => {
                        let data = StationaryArma11::new(self.selection, noise)?
                            .color(self.innovations)?;
                        let nulls = self.model.fit_block(data.view())?;
                        let bank = reference(&nulls.voxels, 0)?;
                        self.cache.push((noise, bank));
                        self.cache.len() - 1
                    }
                };
                Ok((noise, self.cache[index].1.apply(effect, se)?))
            })
            .collect())
    }
}
