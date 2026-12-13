//! Experimental, run-level choice of how to share temporal noise estimates.
//!
//! Choose one method for a fixed spatial mask by predicting the residual
//! directions in contiguous temporal blocks. The validation observations
//! belong to the same run and can be dependent. Only independent runs or
//! simulations can assess the procedure. Refit on every observation for GLS.
//! Reported Student tests condition on both the selection and fitted noise.
//!
//! Provide one regularly sampled, contiguous run with an intercept, the full
//! nuisance design and a fixed mask. Rows are retained time points. Locations
//! and assessment indices follow response-column order. Select assessment
//! locations before inspecting outcomes. Changing the mask changes the fit.
use fmri_noise::{GapPolicy, ObservationSelection};
use fmri_reg::{
    local_spectrum::{LocalSpectrum, Neighborhoods, SpectrumField},
    spatial::{ArField, SpatialAr, VoxelGrid},
    temporal::TemporalDesign,
    FitError, LinearModel, Result, TContrast,
};
use nalgebra::{DMatrix, DVector};
use ndarray::{s, Array1, Array2, ArrayView1, ArrayView2};

const GAP: usize = 4;
const RTOL: f64 = 1.0e-12;

/// Alternatives compared under the same validation design.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pooling {
    /// Spatial memberships and whole-field shapes.
    Adaptive,
    /// Spatially weighted covariance moments and order-six prediction.
    LocalAr6,
    /// Whole-field shapes, without a spatial neighborhood prior.
    Nonspatial,
}

impl Pooling {
    /// Order of the three columns in [PoolingDecision::loss].
    pub const METHODS: [Self; 3] = [Self::Adaptive, Self::LocalAr6, Self::Nonspatial];
}

/// Lower loss is better. Require 95% common support in each direction.
#[derive(Clone, Copy, Debug)]
pub struct PoolingDecision {
    pub selected: Pooling,
    /// Rows train on the first and last segment, respectively. Average the
    /// rows equally, even if the common location counts differ slightly.
    pub loss: [[f64; 3]; 2],
    pub common: [usize; 2],
    pub requested: usize,
}

// The residual projection M is shared across all validation locations.
// M V M + (I-M) is block diagonal in the residual and design subspaces.
// Its determinant equals |U' V U| for any orthonormal residual basis U.
struct Validation {
    projection: DMatrix<f64>,
    df: usize,
}

impl Validation {
    fn new(x: ArrayView2<'_, f64>) -> Result<Self> {
        let n = x.nrows();
        let model = LinearModel::new(x, RTOL)?;
        if model.residual_df() < 14 {
            return Err(FitError::Invalid(
                "insufficient validation residual degrees of freedom",
            ));
        }
        let identity = Array2::<f64>::eye(n);
        let inverse = model.fit(identity.view())?;
        let p = &identity - &x.dot(inverse.coefficients());
        let m = DMatrix::from_fn(n, n, |i, j| p[(i, j)]);
        let projection = (&m + m.transpose()) * 0.5;
        let err = (&projection * &projection - &projection).norm();
        if !err.is_finite() || err > 1e-7 || (&projection - m).norm() > 1e-7 {
            return Err(FitError::Invalid("unstable validation projection"));
        }
        Ok(Self {
            projection,
            df: model.residual_df(),
        })
    }

    fn direction(&self, y: ArrayView1<'_, f64>) -> Option<DVector<f64>> {
        let scale = y.iter().map(|a| a.abs()).fold(0., f64::max);
        if scale == 0. {
            return None;
        }
        let z = &self.projection * DVector::from_iterator(y.len(), y.iter().map(|v| v / scale));
        let norm = z.norm();
        (norm.is_finite() && norm > 64. * f64::EPSILON * y.len() as f64).then(|| z / norm)
    }

    fn loss(&self, rho: &[f64], z: &DVector<f64>) -> Option<f64> {
        let n = z.len();
        let m = &self.projection;
        let v = DMatrix::from_fn(n, n, |i, j| rho[i.abs_diff(j)]);
        let b = m * v * m + DMatrix::identity(n, n) - m;
        let l = b.cholesky()?.l();
        let w = l.solve_lower_triangular(z)?;
        let loss =
            l.diagonal().iter().map(|v| v.ln()).sum::<f64>() / self.df as f64 + w.norm().ln();
        loss.is_finite().then_some(loss)
    }
}

struct Models {
    spectrum: LocalSpectrum,
    ar: SpatialAr,
}
impl Models {
    fn new(x: ArrayView2<'_, f64>, sel: ObservationSelection, tr: f64) -> Result<Self> {
        let design = TemporalDesign::new(x, sel, RTOL)?;
        let spectrum = LocalSpectrum::new(design.clone(), tr)?;
        let budget = ((32. / tr).round() as usize).clamp(8, 18);
        let ar = SpatialAr::new(design, GapPolicy::Preserve, 6, budget)?;
        Ok(Self { spectrum, ar })
    }
}

struct Fold {
    models: Models,
    test: Validation,
    start: usize,
}

/// Reusable for maps with identical acquisition, design and voxel ordering.
/// One run, at least 68 retained observations. Each segment must support
/// both models and have at least 14 residual degrees of freedom.
pub struct PoolingPlan {
    graph: Vec<Vec<(usize, f64)>>,
    local: Neighborhoods,
    empty: Neighborhoods,
    folds: [Fold; 2],
    full: Models,
    rows: usize,
}

impl PoolingPlan {
    /// Supply the full selected design and physical grid spacing in mm.
    /// One Gaussian kernel uses a 2.4 mm SD and a 6.48 mm radius.
    pub fn new(
        x: ArrayView2<'_, f64>,
        selection: ObservationSelection,
        tr_seconds: f64,
        sites: Vec<[i32; 3]>,
        spacing_mm: [f64; 3],
    ) -> Result<Self> {
        let rows = x.nrows();
        if rows < 68 {
            return Err(FitError::Invalid(
                "pooling needs at least 68 retained observations",
            ));
        }
        let half = (rows - GAP) / 2;
        let size = sites.len();
        let grid = VoxelGrid::new(sites, spacing_mm)?;
        let full = Models::new(x, selection, tr_seconds)?;
        let graph = (0..size)
            .map(|j| grid.gaussian(j, 2.4 * (8. * std::f64::consts::LN_2).sqrt(), 6.48))
            .collect::<Result<Vec<_>>>()?;
        let local = Neighborhoods::new(graph.clone())?;
        let empty = Neighborhoods::new(vec![vec![]; size])?;
        let make = |start: usize| -> Result<Fold> {
            let end = start + half;
            let sel = ObservationSelection::new(vec![half], (0..half).collect())?;
            let models = Models::new(x.slice(s![start..end, ..]), sel, tr_seconds)?;
            let test = Validation::new(x.slice(s![rows - end..rows - start, ..]))?;
            Ok(Fold {
                models,
                test,
                start,
            })
        };
        Ok(Self {
            graph,
            local,
            empty,
            folds: [make(0)?, make(rows - half)?],
            full,
            rows,
        })
    }

    /// Compare three training fits on a prechosen subset. No holdout
    /// outcome is used for estimating that fold's temporal covariance.
    /// A gap of four frames (five for odd lengths) separates segments.
    pub fn choose(&self, y: ArrayView2<'_, f64>, assessment: &[usize]) -> Result<PoolingDecision> {
        if y.dim() != (self.rows, self.graph.len()) || !y.iter().all(|v| v.is_finite()) {
            return Err(FitError::Invalid("pooling response dimensions or values"));
        }
        let mut ids = assessment.to_vec();
        ids.sort_unstable();
        if ids.is_empty()
            || ids[ids.len() - 1] >= self.graph.len()
            || ids.windows(2).any(|p| p[0] == p[1])
        {
            return Err(FitError::Invalid("invalid pooling assessment indices"));
        }
        let half = (self.rows - GAP) / 2;
        let mut loss = [[0.; 3]; 2];
        let mut common = [0; 2];
        for (i, fold) in self.folds.iter().enumerate() {
            let train = y.slice(s![fold.start..fold.start + half, ..]);
            let start = self.rows - half - fold.start;
            let test = y.slice(s![start..start + half, ..]);
            let f = &fold.models;
            let adaptive = f
                .spectrum
                .estimate(train, &self.local, Default::default())?;
            let global = f
                .spectrum
                .estimate(train, &self.empty, Default::default())?;
            let ar = f.ar.prepare(train)?;
            for &j in &ids {
                let Some(z) = fold.test.direction(test.column(j)) else {
                    continue;
                };
                let Ok(local) = ar.estimate(&self.graph[j]) else {
                    continue;
                };
                let a = adaptive.autocorrelation(j)?.to_vec();
                let b = local.autocorrelation(half - 1);
                let c = global.autocorrelation(j)?.to_vec();
                if let [Some(u), Some(v), Some(w)] = [a, b, c].map(|r| fold.test.loss(&r, &z)) {
                    common[i] += 1;
                    for (l, x) in loss[i].iter_mut().zip([u, v, w]) {
                        *l += x;
                    }
                }
            }
            if (common[i] as f64) < 0.95 * ids.len() as f64 {
                return Err(FitError::Invalid(
                    "pooling validation below 95% common support",
                ));
            }
            for l in &mut loss[i] {
                *l /= common[i] as f64;
            }
        }
        let score = |j: usize| loss[0][j] + loss[1][j];
        let mut best = 0;
        for j in 1..3 {
            if score(j) < score(best) {
                best = j;
            }
        }
        Ok(PoolingDecision {
            selected: Pooling::METHODS[best],
            loss,
            common,
            requested: ids.len(),
        })
    }

    /// Choose once for the mask, then refit the winner on the complete run.
    /// Failed fits return errors and never trigger a switch to another method.
    pub fn fit<'a, 'y>(
        &'a self,
        y: ArrayView2<'y, f64>,
        assessment: &[usize],
    ) -> Result<PoolingFit<'a, 'y>> {
        let decision = self.choose(y, assessment)?;
        let field = match decision.selected {
            Pooling::LocalAr6 => Field::Ar(self.full.ar.prepare(y)?, &self.graph),
            _ => {
                let neighbors = if decision.selected == Pooling::Adaptive {
                    &self.local
                } else {
                    &self.empty
                };
                Field::Spectrum(
                    self.full
                        .spectrum
                        .estimate(y, neighbors, Default::default())?,
                )
            }
        };
        Ok(PoolingFit { decision, field, y })
    }
}

enum Field<'a> {
    Ar(ArField<'a>, &'a [Vec<(usize, f64)>]),
    Spectrum(SpectrumField<'a>),
}

/// Borrows the original time series to keep each fit paired with its column.
pub struct PoolingFit<'a, 'y> {
    decision: PoolingDecision,
    field: Field<'a>,
    y: ArrayView2<'y, f64>,
}
impl PoolingFit<'_, '_> {
    pub fn decision(&self) -> PoolingDecision {
        self.decision
    }

    fn check(&self, voxel: usize) -> Result<()> {
        if voxel >= self.y.ncols() {
            Err(FitError::Invalid("pooling target index"))
        } else {
            Ok(())
        }
    }

    /// Estimated correlation from lag zero through n − 1.
    pub fn autocorrelation(&self, voxel: usize) -> Result<Array1<f64>> {
        self.check(voxel)?;
        match &self.field {
            Field::Ar(field, g) => Ok(Array1::from(
                field
                    .estimate(&g[voxel])?
                    .autocorrelation(self.y.nrows() - 1),
            )),
            Field::Spectrum(field) => field.autocorrelation(voxel),
        }
    }

    /// Predict the current observation from the last six, most recent first.
    pub fn predictor6(&self, voxel: usize) -> Result<Vec<f64>> {
        self.check(voxel)?;
        match &self.field {
            Field::Ar(field, g) => Ok(field.estimate(&g[voxel])?.coefficients().to_vec()),
            Field::Spectrum(field) => field.predictor(voxel, 6),
        }
    }

    /// Conditional Student test. Accounts for design rank only.
    pub fn t_contrast(&self, voxel: usize, c: ArrayView1<'_, f64>) -> Result<TContrast> {
        self.check(voxel)?;
        let y = self.y.slice(s![.., voxel..=voxel]);
        match &self.field {
            Field::Ar(field, g) => field.estimate(&g[voxel])?.t_contrast(y, c),
            Field::Spectrum(field) => field.t_contrast(voxel, y, c),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use sha2::{Digest, Sha256};

    #[test]
    fn projected_direction_agrees_with_independent_r_residual_basis() {
        let data: Value =
            serde_json::from_str(include_str!("../tests/fixtures/pooling.json")).unwrap();
        let hash = data["sha256"].as_str().unwrap();
        assert_eq!(hash.len(), 64);
        // When invoked from the workspace check fresh R provenance. The
        // separate evidence tree is absent from the packaged crate.
        let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(data["source"].as_str().unwrap());
        if script.exists() {
            let source = std::fs::read(script).unwrap();
            assert_eq!(format!("{:x}", Sha256::digest(source)), hash);
        }
        let x = Array2::from_shape_fn((43, 5), |(i, j)| data["design"][i][j].as_f64().unwrap());
        let values =
            |a: &Value| Array1::from(serde_json::from_value::<Vec<f64>>(a.clone()).unwrap());
        let y = values(&data["y"]);
        let test = Validation::new(x.view()).unwrap();
        assert_eq!(test.df, 39);
        for scaled in [y.clone(), -&y * 1.0e100 + &x.column(1) * 1.0e101] {
            let z = test.direction(scaled.view()).unwrap();
            for j in 0..4 {
                let a = values(&data["acf"][j]);
                let expected = data["scores"][j].as_f64().unwrap();
                let observed = test.loss(a.as_slice().unwrap(), &z).unwrap();
                assert!((expected - observed).abs() < 1e-10, "{expected} {observed}");
            }
        }
    }
}
