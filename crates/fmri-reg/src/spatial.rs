//! Spatially regularized, stationary AR(p) with explicit neighborhoods.
//!
//! Estimate bias-corrected covariance moments once per response, then average
//! them with local weights **before** solving the Yule-Walker equations.
//! The data, fitted effects and GLS residual scales are never spatially smoothed.
//! Surface, volume and tissue neighborhoods use the same sparse weight interface.
//!
//! ```
//! # use fmri_reg::{Result, temporal::TemporalDesign, spatial::SpatialAr};
//! # use fmri_noise::GapPolicy;
//! # use ndarray::{ArrayView1, ArrayView2};
//! # fn example(d: TemporalDesign, y: ArrayView2<'_, f64>, c: ArrayView1<'_, f64>) -> Result<()> {
//! let ar = SpatialAr::new(d, GapPolicy::Preserve, 6, 18)?;
//! let field = ar.prepare(y)?;
//! let local = field.estimate(&[(0, 1.), (1, 0.5), (3, 0.5)])?;
//! let test = local.t_contrast(y.slice(ndarray::s![.., 0..1]), c)?;
//! # Ok(()) }
//! ```
use crate::{temporal::TemporalDesign, FitError, Result, TContrast};
use fmri_noise::{
    selected_estimation::SelectedAr1Estimator, ArPlan, ArStart, GapPolicy, Pooling, SelectedArPlan,
};
use ndarray::{Array2, ArrayView1, ArrayView2, Axis};
use std::collections::HashMap;

/// Indexed regular grid with physical voxel spacing. The voxel list is in
/// response column order. Missing grid sites never contribute to a neighborhood.
pub struct VoxelGrid {
    index: HashMap<[i32; 3], usize>,
    sites: Vec<[i32; 3]>,
    spacing_mm: [f64; 3],
}

impl VoxelGrid {
    pub fn new(sites: Vec<[i32; 3]>, spacing_mm: [f64; 3]) -> Result<Self> {
        let index: HashMap<_, _> = sites
            .iter()
            .copied()
            .enumerate()
            .map(|(i, p)| (p, i))
            .collect();
        if sites.is_empty()
            || index.len() != sites.len()
            || spacing_mm.iter().any(|v| !v.is_finite() || *v <= 0.)
        {
            return Err(FitError::Invalid("grid sites or spacing"));
        }
        Ok(Self {
            index,
            sites,
            spacing_mm,
        })
    }

    /// Gaussian weights within a spherical cutoff. Values are not normalized.
    /// For tissue-restricted sharing, supply a restricted grid or remove edges
    /// before passing weights to [ArField::estimate].
    pub fn gaussian(
        &self,
        voxel: usize,
        fwhm_mm: f64,
        radius_mm: f64,
    ) -> Result<Vec<(usize, f64)>> {
        if voxel >= self.sites.len()
            || !fwhm_mm.is_finite()
            || fwhm_mm <= 0.
            || !radius_mm.is_finite()
            || radius_mm < 0.
        {
            return Err(FitError::Invalid("Gaussian neighborhood parameters"));
        }
        let origin = self.sites[voxel];
        let limit = self.spacing_mm.map(|s| (radius_mm / s).floor() as i32);
        let mut result = Vec::new();
        let mut add = |j, site: [i32; 3]| {
            let d = std::array::from_fn::<_, 3, _>(|k| {
                (site[k] as f64 - origin[k] as f64) * self.spacing_mm[k]
            });
            let dist = d[0].hypot(d[1]).hypot(d[2]);
            if dist <= radius_mm {
                let w = (-4. * std::f64::consts::LN_2 * (dist / fwhm_mm).powi(2)).exp();
                if w > 0. {
                    result.push((j, w));
                }
            }
        };
        let cells = limit
            .iter()
            .fold(1usize, |v, &r| v.saturating_mul(2 * r as usize + 1));
        if cells > self.sites.len() {
            for (j, site) in self.sites.iter().enumerate() {
                add(j, *site);
            }
        } else {
            let range =
                |k: usize| origin[k].saturating_sub(limit[k])..=origin[k].saturating_add(limit[k]);
            for x in range(0) {
                for y in range(1) {
                    for z in range(2) {
                        if let Some(&j) = self.index.get(&[x, y, z]) {
                            add(j, [x, y, z]);
                        }
                    }
                }
            }
        }
        result.sort_unstable_by_key(|&(i, _)| i);
        Ok(result)
    }
}

/// Prepared design correction, shared over all target columns. One temporal
/// shape is fitted across runs for each neighborhood. Lag products never cross
/// a run. Beyond the explicit correction budget the covariance is treated as zero
/// for bias correction only. The final AR transform retains its full tail.
pub struct SpatialAr {
    design: TemporalDesign,
    correction: SelectedAr1Estimator,
    gaps: GapPolicy,
    order: usize,
}

impl SpatialAr {
    pub fn new(
        design: TemporalDesign,
        gaps: GapPolicy,
        order: usize,
        max_lag: usize,
    ) -> Result<Self> {
        if order == 0 || max_lag < order {
            return Err(FitError::Invalid(
                "AR order must be positive and within the lag budget",
            ));
        }
        let correction = SelectedAr1Estimator::new(
            design.q.view(),
            design.selection.clone(),
            gaps,
            Pooling::Global,
            max_lag,
            1e-12,
        )?;
        Ok(Self {
            design,
            correction,
            gaps,
            order,
        })
    }

    pub fn design(&self) -> &TemporalDesign {
        &self.design
    }

    /// Prepare a map or tile (including its halo). All input columns must
    /// have finite retained data and resolvable residuals. After preparation
    /// only order + 1 moments are retained for each column.
    pub fn prepare(&self, selected_data: ArrayView2<'_, f64>) -> Result<ArField<'_>> {
        let r = self.design.residual_directions(selected_data)?;
        let mut moments = Array2::<f64>::zeros((r.ncols(), self.order + 1));
        for (mut out, column) in moments.rows_mut().into_iter().zip(r.columns()) {
            let m = self.correction.moments(column.insert_axis(Axis(1)))?;
            if m.design_rank != self.design.rank() {
                return Err(FitError::Invalid("correction rank mismatch"));
            }
            for (v, &g) in out.iter_mut().zip(&m.corrected_acvf[0]) {
                *v = g * m.residual_scale.powi(2);
            }
        }
        Ok(ArField { ar: self, moments })
    }
}

/// Per-location moments reused across neighborhoods.
pub struct ArField<'a> {
    ar: &'a SpatialAr,
    moments: Array2<f64>,
}

pub(crate) fn normalized_weights(
    weights: &[(usize, f64)],
    size: usize,
) -> Result<Vec<(usize, f64)>> {
    if weights.is_empty()
        || weights
            .iter()
            .any(|&(j, w)| j >= size || !w.is_finite() || w <= 0.)
    {
        return Err(FitError::Invalid("empty or invalid spatial weights"));
    }
    let mut weights = weights.to_vec();
    weights.sort_unstable_by_key(|&(j, _)| j);
    if weights.windows(2).any(|w| w[0].0 == w[1].0) {
        return Err(FitError::Invalid("duplicate spatial index"));
    }
    let maximum = weights.iter().map(|&(_, w)| w).fold(0., f64::max);
    let sum = weights.iter().map(|&(_, w)| w / maximum).sum::<f64>();
    for (_, w) in &mut weights {
        *w = (*w / maximum) / sum;
    }
    Ok(weights)
}

impl<'a> ArField<'a> {
    /// Weights address columns in the prepared block. They need not sum to
    /// one. Excluding the target is possible but does not ensure independence.
    pub fn estimate(&self, weights: &[(usize, f64)]) -> Result<LocalAr<'a>> {
        let w = normalized_weights(weights, self.moments.nrows())?;
        let mut g = vec![0.; self.ar.order + 1];
        for &(j, a) in &w {
            for (v, &m) in g.iter_mut().zip(self.moments.row(j)) {
                *v += a * m;
            }
        }
        let scale = g[0];
        if !scale.is_finite() || scale <= 0. {
            return Err(FitError::DegenerateVariance);
        }
        for v in &mut g {
            *v /= scale;
        }
        let (phi, retained) = stable_solution(&g)?;
        for v in &mut g[1..] {
            *v *= retained;
        }
        Ok(LocalAr {
            ar: self.ar,
            phi,
            acf: g,
            retained,
            weight_count: 1. / w.iter().map(|(_, x)| x * x).sum::<f64>(),
        })
    }
}

// Durbin recursion. Bound near-singular startup matrices as well as
// nonstationary solutions. Scaling off-diagonals toward zero mixes the
// Toeplitz matrix with I, preserving the unit diagonal.
fn recursion(g: &[f64], keep: f64) -> Option<Vec<f64>> {
    let mut phi = Vec::<f64>::with_capacity(g.len() - 1);
    let mut variance = 1.;
    for k in 1..g.len() {
        let pred = phi
            .iter()
            .zip(g[1..k].iter().rev())
            .map(|(a, b)| a * b)
            .sum::<f64>();
        let a = (g[k] - pred) * keep / variance;
        if !a.is_finite() || a.abs() >= 0.999 {
            return None;
        }
        variance *= 1. - a * a;
        if variance < 1e-5 {
            return None;
        }
        for j in 0..phi.len().div_ceil(2) {
            let rev = phi.len() - 1 - j;
            (phi[j], phi[rev]) = (phi[j] - a * phi[rev], phi[rev] - a * phi[j]);
        }
        phi.push(a);
    }
    Some(phi)
}

fn stable_solution(g: &[f64]) -> Result<(Vec<f64>, f64)> {
    if let Some(phi) = recursion(g, 1.) {
        return Ok((phi, 1.));
    }
    let (mut lo, mut hi) = (0., 1.);
    let mut best = None;
    for _ in 0..48 {
        let mid = (lo + hi) / 2.;
        if let Some(phi) = recursion(g, mid) {
            best = Some((phi, mid));
            lo = mid;
        } else {
            hi = mid;
        }
    }
    best.ok_or(FitError::Invalid("unresolvable local AR covariance"))
}

/// Stationary solution for one neighborhood. Use the original selected
/// response at the target for the final fit.
pub struct LocalAr<'a> {
    ar: &'a SpatialAr,
    phi: Vec<f64>,
    acf: Vec<f64>,
    retained: f64,
    weight_count: f64,
}
impl LocalAr<'_> {
    pub fn coefficients(&self) -> &[f64] {
        &self.phi
    }
    /// Fraction of nonzero-lag covariance retained for stability (one if no repair).
    pub fn retained_fraction(&self) -> f64 {
        self.retained
    }
    /// Reciprocal sum of squared normalized weights. Spatial dependence
    /// precludes interpreting this as a number of independent observations.
    pub fn weight_count(&self) -> f64 {
        self.weight_count
    }
    /// Stationary autocorrelation from lag zero through the requested lag.
    pub fn autocorrelation(&self, max_lag: usize) -> Vec<f64> {
        let mut g = self.acf.clone();
        g.truncate(max_lag.saturating_add(1));
        while g.len() <= max_lag {
            let next = self
                .phi
                .iter()
                .zip(g.iter().rev())
                .map(|(a, b)| a * b)
                .sum();
            g.push(next);
        }
        g
    }
    pub fn plan(&self) -> Result<SelectedArPlan> {
        let sel = self.ar.design.selection();
        Ok(SelectedArPlan::new(
            sel.clone(),
            vec![self.phi.clone(); sel.original_run_lengths().len()],
            ArStart::Stationary,
            self.ar.gaps,
        )?)
    }

    /// Plug-in GLS, conditional on the estimated AR shape.
    pub fn t_contrast(
        &self,
        selected_y: ArrayView2<'_, f64>,
        contrast: ArrayView1<'_, f64>,
    ) -> Result<TContrast> {
        let d = &self.ar.design;
        let sel = d.selection();
        if sel.retained_indices().len() == sel.original_observations() {
            let runs = sel.original_run_lengths();
            let plan = ArPlan::new(
                runs.to_vec(),
                vec![self.phi.clone(); runs.len()],
                ArStart::Stationary,
            )?;
            d.t_contrast(&plan, selected_y, contrast)
        } else {
            d.t_contrast(&self.plan()?, selected_y, contrast)
        }
    }
}
