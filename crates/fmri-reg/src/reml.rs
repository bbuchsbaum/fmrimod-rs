//! Voxelwise stationary ARMA(1,1) restricted likelihood on retained rows.
use crate::{FitError, FitWorkspace, MatrixBackend, Result};
#[path = "reml_band.rs"]
mod band;
use band::{lag_one, BandedArma11};
use fmri_noise::factor::checked_matrix_svd;
use fmri_noise::{Arma11, ObservationSelection, StationaryArma11, WhiteningPlan};
use nalgebra::DMatrix;
use ndarray::{Array2, ArrayView2, ArrayViewMut2, Zip};
use std::{collections::BTreeMap, sync::Arc};

/// Candidate order for either a small exhaustive grid or a coarse-to-fine search.
#[derive(Debug, Clone)]
pub struct RemlSearch {
    candidates: Vec<Arma11>,
    grid: Option<Grid>,
    afni_cutoff: Option<f64>,
}

#[derive(Debug, Clone)]
struct Grid {
    ar_steps: usize,
    ma_steps: usize,
    first_stride: usize,
    slots: Vec<Option<usize>>,
}

impl RemlSearch {
    /// Evaluate the supplied candidates in order. Duplicate models are removed.
    pub fn exhaustive(candidates: impl IntoIterator<Item = Arma11>) -> Result<Self> {
        let mut unique = Vec::new();
        for candidate in candidates {
            if !unique.contains(&candidate) {
                unique.push(candidate);
            }
        }
        if unique.is_empty() {
            return Err(FitError::Invalid("empty REML candidate grid"));
        }
        Ok(Self {
            candidates: unique,
            grid: None,
            afni_cutoff: None,
        })
    }

    /// Search an AR/MA grid and refine around each feature's best candidate.
    /// Starts at white noise. By default, positive AR and lag-one correlation
    /// are required. The covariance always has its full stationary tail.
    pub fn refined(level: u32, max_ar: f64, max_ma: f64, allow_negative: bool) -> Result<Self> {
        if !(3..=7).contains(&level)
            || !(0. ..1.).contains(&max_ar)
            || !(0. ..1.).contains(&max_ma)
            || max_ar == 0.
            || max_ma == 0.
        {
            return Err(FitError::Invalid("invalid REML grid bounds or level"));
        }
        let ar_half_steps = 1usize << level;
        let ma_steps = ar_half_steps * 2;
        let ar_steps = ar_half_steps * if allow_negative { 2 } else { 1 };
        let ar_center = if allow_negative { ar_half_steps } else { 0 };
        let ma_center = ma_steps / 2;
        let mut candidates = vec![Arma11::new(0., 0.)?];
        let mut slots = Vec::with_capacity((ar_steps + 1) * (ma_steps + 1));
        for j in 0..=ma_steps {
            let b = (j as f64 - ma_center as f64) * (max_ma / ma_center as f64);
            for i in 0..=ar_steps {
                let a = (i as f64 - ar_center as f64) * (max_ar / ar_half_steps as f64);
                let model = Arma11::new(a, b)?;
                if i == ar_center && j == ma_center {
                    slots.push(Some(0));
                } else if a + b == 0. || (!allow_negative && a + b < 0.) {
                    slots.push(None);
                } else {
                    slots.push(Some(candidates.len()));
                    candidates.push(model);
                }
            }
        }
        Ok(Self {
            candidates,
            afni_cutoff: None,
            grid: Some(Grid {
                ar_steps,
                ma_steps,
                first_stride: (1 << (level - 2)) * if allow_negative { 2 } else { 1 },
                slots,
            }),
        })
    }
    /// Use the AFNI band truncation and candidate cutoff for matched comparisons.
    /// The default AFNI cutoff is 0.0001. Exact stationary fits use the default
    /// search configuration without this override.
    pub fn with_afni_cutoff(mut self, cutoff: f64) -> Result<Self> {
        if !cutoff.is_finite()
            || cutoff <= 0.
            || cutoff > 0.01
            || self
                .candidates
                .iter()
                .any(|a| a.ar().abs() > 0.9 || a.ma().abs() > 0.9)
        {
            return Err(FitError::Invalid(
                "AFNI cutoff or ARMA parameter outside its range",
            ));
        }
        self.afni_cutoff = Some(cutoff);
        Ok(self)
    }
}

/// Per-voxel test on a set of estimable linear functions.
#[derive(Debug, PartialEq)]
pub struct RemlTest {
    pub effects: Vec<f64>,
    pub standard_errors: Vec<f64>,
    pub t: Vec<f64>,
    pub f: f64,
    pub numerator_df: usize,
}

/// Outcome of a voxelwise fit. Masking is the responsibility of the caller.
#[derive(Debug, PartialEq)]
pub enum RemlVoxel {
    Fit {
        noise: Arma11,
        coefficients: Vec<f64>,
        variance: f64,
        objective: f64,
        tests: Vec<RemlTest>,
        full_f: Option<f64>,
    },
    /// Y has no resolvable component outside the retained design.
    ExactFit { coefficients: Vec<f64> },
    /// A retained sample was non-finite, or the fit could not represent its scale.
    Invalid,
}

#[derive(Debug)]
pub struct RemlFit {
    pub voxels: Vec<RemlVoxel>,
    pub residual_df: usize,
    pub full_f_numerator_df: usize,
    pub candidate_evaluations: usize,
    pub candidate_preparations: usize,
}

/// Fit on one retained design and repeated bounded voxel blocks. Original
/// contrast weights are checked in the design's retained estimable row space.
#[derive(Debug)]
pub struct RemlDesign {
    selection: ObservationSelection,
    basis: Array2<f64>,
    lift: DMatrix<f64>,
    contrasts: Vec<ContrastSpec>,
    full: Option<ContrastSpec>,
    backend: MatrixBackend,
}

#[derive(Debug)]
struct ContrastSpec {
    weights: DMatrix<f64>,
    rank: usize,
}

enum CovarianceFactor {
    Exact(StationaryArma11),
    Banded(BandedArma11),
}

impl CovarianceFactor {
    fn within_budget(
        selection: &ObservationSelection,
        arma: Arma11,
        cutoff: Option<f64>,
        budget: usize,
    ) -> Result<Option<Self>> {
        if let Some(c) = cutoff {
            Ok(BandedArma11::within_budget(selection, arma, c, budget)?.map(Self::Banded))
        } else {
            let plan = StationaryArma11::new(selection, arma)?;
            Ok((plan.coefficient_bytes() <= budget).then_some(Self::Exact(plan)))
        }
    }

    fn numeric_bytes(&self) -> usize {
        match self {
            Self::Exact(plan) => plan.coefficient_bytes(),
            Self::Banded(plan) => plan.numeric_bytes(),
        }
    }

    fn apply(&self, input: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        match self {
            Self::Exact(plan) => Ok(plan.apply(input)?),
            Self::Banded(plan) => Ok(plan.apply(input)),
        }
    }

    fn log_determinant(&self) -> f64 {
        match self {
            Self::Exact(plan) => plan.log_determinant(),
            Self::Banded(plan) => plan.log_determinant(),
        }
    }
}

struct Factor {
    noise: CovarianceFactor,
    q: Array2<f64>,
    r: DMatrix<f64>,
    log_determinants: f64,
}

// Compact prefixes keep arbitrary candidate groups and tail blocks contiguous.
// The gathered data is dead after whitening, so the same storage can hold
// explicit residuals for near cancellation and for the winning fit.
struct CandidateBlock<'w> {
    work: ArrayViewMut2<'w, f64>,
    whitened: ArrayViewMut2<'w, f64>,
    gamma: ArrayViewMut2<'w, f64>,
    innovation: &'w mut [f64],
}

impl<'w> CandidateBlock<'w> {
    fn buffers(workspace: &'w mut FitWorkspace, width: usize) -> Self {
        let (n, r) = (workspace.n, workspace.p);
        let time =
            |v: &'w mut [f64]| ArrayViewMut2::from_shape((n, width), &mut v[..n * width]).unwrap();
        Self {
            work: time(&mut workspace.fitted),
            innovation: &mut workspace.variance[..width],
            whitened: time(&mut workspace.transformed),
            gamma: ArrayViewMut2::from_shape((r, width), &mut workspace.coefficients[..r * width])
                .unwrap(),
        }
    }

    fn project(
        backend: MatrixBackend,
        factor: &Factor,
        residual: &Array2<f64>,
        features: &[usize],
        workspace: &'w mut FitWorkspace,
    ) -> Result<Self> {
        let mut block = Self::buffers(workspace, features.len());
        let identity =
            features.len() == residual.ncols() && features.iter().copied().eq(0..residual.ncols());
        let gather = |dest: &mut ArrayViewMut2<'_, f64>| {
            for (mut target, source) in dest.rows_mut().into_iter().zip(residual.rows()) {
                for (out, &index) in target.iter_mut().zip(features) {
                    *out = source[index];
                }
            }
        };
        match &factor.noise {
            CovarianceFactor::Exact(plan) => {
                let innovation = &mut *block.innovation;
                if identity {
                    plan.apply_into_with_workspace(
                        residual.view(),
                        block.whitened.view_mut(),
                        innovation,
                    )?;
                } else {
                    gather(&mut block.work);
                    plan.apply_into_with_workspace(
                        block.work.view(),
                        block.whitened.view_mut(),
                        innovation,
                    )?;
                }
            }
            CovarianceFactor::Banded(plan) => {
                if identity {
                    block.whitened.assign(residual);
                } else {
                    gather(&mut block.whitened);
                }
                plan.apply_in_place(block.whitened.view_mut());
            }
        }
        backend.multiply(factor.q.t(), block.whitened.view(), block.gamma.view_mut());
        Ok(block)
    }

    fn explicit_residuals(&mut self, backend: MatrixBackend, q: &Array2<f64>) {
        backend.multiply(q.view(), self.gamma.view(), self.work.view_mut());
        Zip::from(&mut self.work)
            .and(&self.whitened)
            .for_each(|pred, &value| *pred = value - *pred);
    }
}

/// Read-only factor cache shared by bounded voxel blocks. Only factors
/// that fit the requested byte limit are retained.
pub struct PreparedReml<'a> {
    design: &'a RemlDesign,
    search: &'a RemlSearch,
    factors: BTreeMap<usize, Arc<Factor>>,
    numeric_bytes: usize,
}

impl PreparedReml<'_> {
    pub fn cached_factors(&self) -> usize {
        self.factors.len()
    }

    /// Numeric data retained by the cache. Excludes allocator metadata.
    pub fn cached_numeric_bytes(&self) -> usize {
        self.numeric_bytes
    }

    /// Allocate reusable candidate buffers for one worker. Working bytes
    /// exclude the selected response, search bookkeeping, outputs and cache.
    pub fn workspace(&self, capacity: usize) -> Result<FitWorkspace> {
        let (n, r) = self.design.basis.dim();
        FitWorkspace::new(n, r, capacity, true)
    }

    /// Reuse projection and whitening buffers across blocks. A smaller tail
    /// block can use a workspace sized for the largest preceding block.
    pub fn fit_block_with_workspace(
        &self,
        data: ArrayView2<'_, f64>,
        workspace: &mut FitWorkspace,
    ) -> Result<RemlFit> {
        let (n, r) = self.design.basis.dim();
        if data.nrows() != n {
            return Err(FitError::Invalid("REML block dimensions"));
        }
        workspace.check(n, r, data.ncols(), true)?;
        self.design
            .fit_using(data.to_owned(), self.search, &self.factors, workspace)
    }

    pub fn fit_block(&self, data: ArrayView2<'_, f64>) -> Result<RemlFit> {
        self.design
            .fit_with_factors(data, self.search, &self.factors)
    }
}

#[derive(Clone, Copy)]
struct Best {
    candidate: usize,
    score: f64,
}

impl RemlDesign {
    /// The number of rows must match the selection. Baseline columns describe
    /// the nested null model for the optional full F statistic.
    /// Rank selection and contrast estimability follow [`crate::LinearModel::new`].
    pub fn new(
        selected_design: ArrayView2<'_, f64>,
        selection: ObservationSelection,
        contrasts: &[ArrayView2<'_, f64>],
        baseline_columns: Option<&[usize]>,
        relative_tolerance: f64,
    ) -> Result<Self> {
        let (n, p) = selected_design.dim();
        if n != selection.retained_indices().len() {
            return Err(FitError::Invalid("REML design does not match selection"));
        }
        let (design, rank) = crate::factor_design(selected_design, relative_tolerance)?;
        let estimability =
            crate::estimability_tolerance(p, design.singular_values.as_slice(), rank);
        let u = design.u.unwrap().columns(0, rank).into_owned();
        let vt = design.v_t.unwrap().rows(0, rank).into_owned();
        let lift = DMatrix::from_fn(p, rank, |i, j| vt[(j, i)] / design.singular_values[j]);
        let contrasts = contrasts
            .iter()
            .map(|c| {
                if c.ncols() != p || c.nrows() == 0 || c.iter().any(|x| !x.is_finite()) {
                    return Err(FitError::Invalid(
                        "invalid REML contrast dimensions or weights",
                    ));
                }
                let c = DMatrix::from_fn(c.nrows(), p, |i, j| c[(i, j)]);
                // Test unit-scaled rows without forming a p by p projector.
                // Keep the original units when reporting effects and errors.
                let mut scaled = c.transpose();
                for mut row in scaled.column_iter_mut() {
                    let scale = row.amax();
                    if scale == 0. {
                        return Err(FitError::Invalid("zero REML contrast row"));
                    }
                    row /= scale;
                }
                let error = &scaled - vt.transpose() * (&vt * &scaled);
                for (row, e) in scaled.column_iter().zip(error.column_iter()) {
                    crate::check_row_space(estimability, e.norm(), row.norm())?;
                }
                let mapped = c * &lift;
                if mapped.iter().any(|x| !x.is_finite()) {
                    return Err(FitError::Invalid("REML contrast mapping overflow"));
                }
                let normalized = normalize_columns(&mapped.transpose())?;
                let singular = checked_matrix_svd(&normalized)
                    .map_err(FitError::Invalid)?
                    .singular_values;
                let rank = singular
                    .iter()
                    .take_while(|&&v| v > relative_tolerance * singular[0])
                    .count();
                Ok(ContrastSpec {
                    weights: mapped,
                    rank,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let full = if let Some(columns) = baseline_columns {
            if columns.iter().any(|&c| c >= p) {
                return Err(FitError::Invalid("baseline column outside design"));
            }
            // Alpha in col(U'X_baseline) represents the nested null.
            let mut null = DMatrix::identity(rank, rank);
            if !columns.is_empty() {
                let z = DMatrix::from_fn(n, columns.len(), |i, j| selected_design[(i, columns[j])]);
                let sub = checked_matrix_svd(&(u.transpose() * z)).map_err(FitError::Invalid)?;
                let reduced_rank = sub
                    .singular_values
                    .iter()
                    .take_while(|&&s| s > relative_tolerance * design.singular_values[0])
                    .count();
                let q = sub.u.as_ref().unwrap().columns(0, reduced_rank);
                null -= q * q.transpose();
                let orthogonal = checked_matrix_svd(&null)
                    .map_err(FitError::Invalid)?
                    .u
                    .unwrap();
                null = orthogonal.columns(0, rank - reduced_rank).into_owned();
            }
            (null.ncols() != 0).then(|| ContrastSpec {
                weights: null.transpose(),
                rank: null.ncols(),
            })
        } else {
            None
        };
        let basis = Array2::from_shape_fn((n, rank), |(i, j)| u[(i, j)]);
        Ok(Self {
            selection,
            basis,
            lift,
            contrasts,
            full,
            backend: MatrixBackend::default(),
        })
    }

    pub fn with_backend(mut self, backend: MatrixBackend) -> Self {
        self.backend = backend;
        self
    }

    pub fn residual_df(&self) -> usize {
        self.basis.nrows() - self.basis.ncols()
    }

    fn factor(&self, arma: Arma11, cutoff: Option<f64>) -> Result<Factor> {
        let noise = CovarianceFactor::within_budget(&self.selection, arma, cutoff, usize::MAX)?
            .ok_or(FitError::Invalid("REML factor size overflow"))?;
        self.factor_transform(noise)
    }

    fn factor_transform(&self, noise: CovarianceFactor) -> Result<Factor> {
        #[cfg(test)]
        cache_screen::ATTEMPTS.set(cache_screen::ATTEMPTS.get() + 1);
        let whitened = noise.apply(self.basis.view())?;
        let (n, r) = whitened.dim();
        let a = DMatrix::from_fn(n, r, |i, j| whitened[(i, j)]);
        let (q, r) = a.qr().unpack();
        let log_determinants =
            noise.log_determinant() + 2. * r.diagonal().iter().map(|s| s.abs().ln()).sum::<f64>();
        if !log_determinants.is_finite() {
            return Err(FitError::Invalid(
                "whitened REML design lost numerical rank",
            ));
        }
        Ok(Factor {
            noise,
            q: Array2::from_shape_fn(q.shape(), |(i, j)| q[(i, j)]),
            r,
            log_determinants,
        })
    }

    /// Prepare a shared factor cache. Prioritize white noise and the coarse
    /// grid. Factorization outside the cache remains local to each block.
    pub fn prepare_search<'a>(
        &'a self,
        search: &'a RemlSearch,
        cache_bytes: usize,
    ) -> Result<PreparedReml<'a>> {
        if cache_bytes == 0 {
            return Ok(PreparedReml {
                design: self,
                search,
                factors: BTreeMap::new(),
                numeric_bytes: 0,
            });
        }
        let eligible = |i: usize| {
            !search
                .afni_cutoff
                .is_some_and(|cutoff| i != 0 && lag_one(search.candidates[i]).abs() < cutoff)
        };
        let mut order = vec![0];
        if let Some(grid) = &search.grid {
            for j in (0..=grid.ma_steps).step_by(grid.first_stride) {
                for i in (0..=grid.ar_steps).step_by(grid.first_stride) {
                    let k = i + j * (grid.ar_steps + 1);
                    if let Some(candidate) =
                        grid.slots[k].filter(|&candidate| candidate != 0 && eligible(candidate))
                    {
                        order.push(candidate);
                    }
                }
            }
        }
        let mut added = vec![false; search.candidates.len()];
        for &candidate in &order {
            added[candidate] = true;
        }
        order.extend(
            (1..search.candidates.len())
                .filter(|&i| !added[i] && (search.grid.is_none() || eligible(i))),
        );
        let mut factors = BTreeMap::new();
        let mut numeric_bytes = 0;
        let (n, r) = self.basis.dim();
        let overflow = || FitError::Invalid("REML cache byte overflow");
        let qr_bytes = n
            .checked_add(r)
            .and_then(|rows| rows.checked_mul(r))
            .and_then(|values| values.checked_mul(std::mem::size_of::<f64>()))
            .ok_or_else(overflow)?;
        let minimum_transform = if search.afni_cutoff.is_none() {
            StationaryArma11::required_coefficient_bytes(n).ok_or_else(overflow)?
        } else {
            // A later band can be narrower. Only the diagonal and offsets
            // are mandatory across all widths.
            n.checked_mul(std::mem::size_of::<usize>() + std::mem::size_of::<f64>())
                .and_then(|v| v.checked_add(std::mem::size_of::<usize>()))
                .ok_or_else(overflow)?
        };
        let minimum_bytes = qr_bytes
            .checked_add(minimum_transform)
            .ok_or_else(overflow)?;
        for i in order {
            let remaining = cache_bytes - numeric_bytes;
            if remaining < minimum_bytes {
                break;
            }
            let Some(noise) = CovarianceFactor::within_budget(
                &self.selection,
                search.candidates[i],
                search.afni_cutoff,
                remaining - qr_bytes,
            )?
            else {
                if search.afni_cutoff.is_none() {
                    break;
                }
                continue;
            };
            let bytes = noise
                .numeric_bytes()
                .checked_add(qr_bytes)
                .ok_or_else(overflow)?;
            if bytes > remaining {
                return Err(FitError::Invalid("REML transform exceeded its reservation"));
            }
            let factor = self.factor_transform(noise)?;
            numeric_bytes += bytes;
            factors.insert(i, Arc::new(factor));
        }
        Ok(PreparedReml {
            design: self,
            search,
            factors,
            numeric_bytes,
        })
    }

    /// Fit one bounded contiguous block. The caller chooses its feature
    /// width. Preparation is one factor at a time and search state is per voxel.
    pub fn fit_block(&self, data: ArrayView2<'_, f64>, search: &RemlSearch) -> Result<RemlFit> {
        self.fit_with_factors(data, search, &BTreeMap::new())
    }

    fn fit_with_factors(
        &self,
        data: ArrayView2<'_, f64>,
        search: &RemlSearch,
        cache: &BTreeMap<usize, Arc<Factor>>,
    ) -> Result<RemlFit> {
        let (n, count) = data.dim();
        if n != self.basis.nrows() || count == 0 {
            return Err(FitError::Invalid("REML block dimensions"));
        }
        let mut workspace = FitWorkspace::new(n, self.basis.ncols(), count, true)?;
        self.fit_using(data.to_owned(), search, cache, &mut workspace)
    }

    fn fit_using(
        &self,
        mut residual: Array2<f64>,
        search: &RemlSearch,
        cache: &BTreeMap<usize, Arc<Factor>>,
        workspace: &mut FitWorkspace,
    ) -> Result<RemlFit> {
        let (n, count) = residual.dim();
        let r = self.basis.ncols();
        workspace.check(n, r, count, true)?;
        let mut voxels: Vec<_> = (0..count).map(|_| RemlVoxel::Invalid).collect();
        let mut valid = vec![true; count];
        let mut y_scale = vec![0_f64; count];
        for (v, mut col) in residual.columns_mut().into_iter().enumerate() {
            if col.iter().any(|x| !x.is_finite()) {
                valid[v] = false;
                col.fill(0.);
            } else {
                y_scale[v] = col.iter().map(|x| x.abs()).fold(0., f64::max);
            }
        }
        // Deflate twice to protect small residuals next to large fitted signals.
        // Retain only the original coordinates and the deflated response.
        let mut alpha_ols = Array2::zeros((r, count));
        {
            let mut block = CandidateBlock::buffers(workspace, count);
            self.backend
                .multiply(self.basis.t(), residual.view(), alpha_ols.view_mut());
            self.backend
                .multiply(self.basis.view(), alpha_ols.view(), block.work.view_mut());
            residual -= &block.work;
            self.backend
                .multiply(self.basis.t(), residual.view(), block.gamma.view_mut());
            alpha_ols += &block.gamma;
            self.backend
                .multiply(self.basis.view(), block.gamma.view(), block.work.view_mut());
            residual -= &block.work;
        }
        let mut scales = vec![0.; count];
        for (v, mut col) in residual.columns_mut().into_iter().enumerate() {
            if !valid[v] {
                continue;
            }
            let scale = col.iter().map(|x| x.abs()).fold(0., f64::max);
            if !col.iter().all(|x| x.is_finite())
                || !alpha_ols.column(v).iter().all(|x| x.is_finite())
            {
                valid[v] = false;
            } else if scale <= 32. * f64::EPSILON * y_scale[v] {
                valid[v] = false;
                let alpha = DMatrix::from_fn(self.basis.ncols(), 1, |i, _| alpha_ols[(i, v)]);
                let beta = &self.lift * alpha;
                if beta.iter().all(|x| x.is_finite()) {
                    voxels[v] = RemlVoxel::ExactFit {
                        coefficients: beta.as_slice().to_vec(),
                    };
                }
            } else {
                scales[v] = scale;
                col.mapv_inplace(|x| x / scale);
            }
        }
        let active: Vec<_> = (0..count).filter(|&v| valid[v]).collect();
        let mut best: Vec<_> = (0..count)
            .map(|_| Best {
                candidate: 0,
                score: f64::INFINITY,
            })
            .collect();
        let mut preparations = 0;
        let mut acquire = |candidate| -> Result<Arc<Factor>> {
            if let Some(saved) = cache.get(&candidate) {
                return Ok(Arc::clone(saved));
            }
            preparations += 1;
            Ok(Arc::new(self.factor(
                search.candidates[candidate],
                search.afni_cutoff,
            )?))
        };
        let mut evaluations = 0;
        let mut visit = |candidate: usize, features: &[usize], best: &mut [Best]| -> Result<()> {
            if features.is_empty() {
                return Ok(());
            }
            let factor = acquire(candidate)?;
            let mut block =
                CandidateBlock::project(self.backend, &factor, &residual, features, workspace)?;
            let error_multiplier = 64. * f64::EPSILON * (n + r) as f64;
            let mut direct = false;
            for (local, &v) in features.iter().enumerate() {
                let energy = norm_squared(block.whitened.column(local));
                let projection = norm_squared(block.gamma.column(local));
                let difference = energy - projection;
                let rss = if difference > 1e8 * error_multiplier * (energy + projection) {
                    difference
                } else {
                    if !direct {
                        block.explicit_residuals(self.backend, &factor.q);
                        direct = true;
                    }
                    norm_squared(block.work.column(local))
                };
                let score = self.residual_df() as f64 * rss.ln() + factor.log_determinants;
                if !score.is_finite() {
                    return Err(FitError::Invalid("nonfinite REML candidate score"));
                }
                evaluations += 1;
                if score < best[v].score {
                    best[v] = Best { candidate, score };
                }
            }
            Ok(())
        };
        if let Some(grid) = &search.grid {
            let mut seen = vec![Vec::new(); count];
            let mut positions = vec![(0, 0); search.candidates.len()];
            for (flat, slot) in grid.slots.iter().enumerate() {
                if let Some(candidate) = slot {
                    positions[*candidate] =
                        (flat % (grid.ar_steps + 1), flat / (grid.ar_steps + 1));
                }
            }
            visit(0, &active, &mut best)?;
            for &v in &active {
                seen[v].push(0);
            }
            let mut stride = grid.first_stride;
            let mut full_grid = true;
            loop {
                let mut requests: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
                for &v in &active {
                    let (i, j) = positions[best[v].candidate];
                    let (ilo, ihi, jlo, jhi) = if full_grid {
                        (0, grid.ar_steps, 0, grid.ma_steps)
                    } else {
                        let radius = 2 * stride;
                        (
                            i.saturating_sub(radius),
                            (i + radius).min(grid.ar_steps),
                            j.saturating_sub(radius),
                            (j + radius).min(grid.ma_steps),
                        )
                    };
                    for j in (jlo..=jhi).step_by(stride) {
                        for i in (ilo..=ihi).step_by(stride) {
                            let slot = i + j * (grid.ar_steps + 1);
                            if let Some(candidate) = grid.slots[slot] {
                                let below_cutoff = search.afni_cutoff.is_some_and(|cutoff| {
                                    candidate != 0
                                        && lag_one(search.candidates[candidate]).abs() < cutoff
                                });
                                if !below_cutoff && !seen[v].contains(&candidate) {
                                    seen[v].push(candidate);
                                    requests.entry(candidate).or_default().push(v);
                                }
                            }
                        }
                    }
                }
                for (candidate, features) in requests {
                    visit(candidate, &features, &mut best)?;
                }
                if stride == 1 {
                    break;
                }
                stride /= 2;
                full_grid = false;
            }
        } else {
            for k in 0..search.candidates.len() {
                visit(k, &active, &mut best)?;
            }
        }
        let mut winners: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for v in active {
            winners.entry(best[v].candidate).or_default().push(v);
        }
        for (candidate, features) in winners {
            let arma = search.candidates[candidate];
            let factor = acquire(candidate)?;
            let mut block =
                CandidateBlock::project(self.backend, &factor, &residual, &features, workspace)?;
            block.explicit_residuals(self.backend, &factor.q);
            let gamma = block.gamma;
            // Solve in place, then convert the residual correction to the full
            // response coefficients without another rank-by-block allocation.
            let mut alpha = DMatrix::from_fn(r, features.len(), |i, j| gamma[(i, j)]);
            if !factor.r.solve_upper_triangular_mut(&mut alpha) {
                return Err(FitError::Invalid("singular whitened REML design"));
            }
            for (j, &v) in features.iter().enumerate() {
                for i in 0..r {
                    alpha[(i, j)] = alpha_ols[(i, v)] + scales[v] * alpha[(i, j)];
                }
            }
            let gamma_full = &factor.r * &alpha;
            let beta = &self.lift * &alpha;
            let geometry = self
                .contrasts
                .iter()
                .map(|c| ContrastGeometry::new(&factor.r, c))
                .collect::<Result<Vec<_>>>()?;
            let full = self
                .full
                .as_ref()
                .map(|c| ContrastGeometry::new(&factor.r, c))
                .transpose()?;
            for (j, v) in features.into_iter().enumerate() {
                let sigma = (norm_squared(block.work.column(j)) / self.residual_df() as f64).sqrt()
                    * scales[v];
                let variance = sigma.powi(2);
                let objective = best[v].score + 2. * self.residual_df() as f64 * scales[v].ln();
                if variance <= 0.
                    || !variance.is_finite()
                    || !objective.is_finite()
                    || beta.column(j).iter().any(|x| !x.is_finite())
                {
                    continue;
                }
                let gamma = gamma_full.column(j);
                let tests = geometry
                    .iter()
                    .map(|g| g.test(&gamma, sigma))
                    .collect::<Vec<_>>();
                let full_f = full.as_ref().map(|g| g.f(&gamma, sigma));
                if tests.iter().any(|t| {
                    !t.f.is_finite()
                        || t.effects
                            .iter()
                            .chain(&t.standard_errors)
                            .chain(&t.t)
                            .any(|x| !x.is_finite())
                }) || full_f.is_some_and(|f| !f.is_finite())
                {
                    continue;
                }
                voxels[v] = RemlVoxel::Fit {
                    noise: arma,
                    coefficients: beta.column(j).iter().copied().collect(),
                    variance,
                    objective,
                    tests,
                    full_f,
                };
            }
        }
        Ok(RemlFit {
            voxels,
            residual_df: self.residual_df(),
            full_f_numerator_df: self.full.as_ref().map_or(0, |f| f.rank),
            candidate_evaluations: evaluations,
            candidate_preparations: preparations,
        })
    }
}

type Column<'a> = nalgebra::DVectorView<'a, f64>;

struct ContrastGeometry {
    mapped: DMatrix<f64>,
    norms: Vec<f64>,
    orthonormal: DMatrix<f64>,
}

impl ContrastGeometry {
    fn new(r: &DMatrix<f64>, c: &ContrastSpec) -> Result<Self> {
        let mapped = r
            .transpose()
            .solve_lower_triangular(&c.weights.transpose())
            .ok_or(FitError::Invalid("singular REML contrast geometry"))?;
        let norms: Vec<_> = mapped.column_iter().map(|x| x.norm()).collect();
        let normalized = normalize_columns(&mapped)?;
        let svd = checked_matrix_svd(&normalized).map_err(FitError::Invalid)?;
        if svd.singular_values[c.rank - 1] <= 64. * f64::EPSILON * svd.singular_values[0] {
            return Err(FitError::Invalid(
                "numerically singular REML contrast geometry",
            ));
        }
        let orthonormal = svd.u.unwrap().columns(0, c.rank).into_owned();
        Ok(Self {
            mapped,
            norms,
            orthonormal,
        })
    }

    fn f(&self, gamma: &Column<'_>, sigma: f64) -> f64 {
        self.orthonormal
            .column_iter()
            .map(|column| (column.dot(gamma) / sigma).powi(2))
            .sum::<f64>()
            / self.orthonormal.ncols() as f64
    }

    fn test(&self, gamma: &Column<'_>, sigma: f64) -> RemlTest {
        let effects: Vec<_> = self
            .mapped
            .column_iter()
            .map(|column| column.dot(gamma))
            .collect();
        let standard_errors: Vec<_> = self.norms.iter().map(|s| s * sigma).collect();
        RemlTest {
            t: effects
                .iter()
                .zip(&standard_errors)
                .map(|(e, s)| e / s)
                .collect(),
            effects,
            standard_errors,
            f: self.f(gamma, sigma),
            numerator_df: self.orthonormal.ncols(),
        }
    }
}

fn norm_squared(x: ndarray::ArrayView1<'_, f64>) -> f64 {
    x.iter().map(|v| v * v).sum()
}

// Column rescaling preserves the represented hypothesis and avoids selecting
// a different numerical rank merely because contrast rows use different units.
fn normalize_columns(weights: &DMatrix<f64>) -> Result<DMatrix<f64>> {
    let mut matrix = weights.clone();
    for mut c in matrix.column_iter_mut() {
        let norm = c.norm();
        if norm == 0. || !norm.is_finite() {
            return Err(FitError::Invalid("unrepresentable REML contrast geometry"));
        }
        c /= norm;
    }
    Ok(matrix)
}

/// REML fitted to a source in ordered blocks with declared original observation
/// IDs. Available with the dataset feature.
#[cfg(feature = "dataset")]
#[derive(Debug)]
pub struct BoundReml {
    design: RemlDesign,
    observation_ids: fmri_data::Axis<fmri_data::ObservationId>,
    cache_bytes: usize,
}

#[cfg(feature = "dataset")]
impl BoundReml {
    /// Prepare from the original design. The same row selection is applied to
    /// the source. Nonfinite values in excluded data rows are ignored.
    pub fn new(
        original_design: ArrayView2<'_, f64>,
        selection: ObservationSelection,
        observation_ids: Vec<fmri_data::ObservationId>,
        contrasts: &[ArrayView2<'_, f64>],
        baseline_columns: Option<&[usize]>,
        relative_tolerance: f64,
    ) -> Result<Self> {
        if observation_ids.len() != selection.original_observations() {
            return Err(FitError::Invalid("REML observation ID length"));
        }
        let observation_ids = fmri_data::Axis::new(observation_ids, Vec::new())
            .map_err(|_| FitError::Invalid("invalid REML observation IDs"))?;
        let selected = selection.select(original_design)?;
        let design = RemlDesign::new(
            selected.view(),
            selection,
            contrasts,
            baseline_columns,
            relative_tolerance,
        )?;
        Ok(Self {
            design,
            observation_ids,
            cache_bytes: 0,
        })
    }

    pub fn with_backend(mut self, backend: MatrixBackend) -> Self {
        self.design = self.design.with_backend(backend);
        self
    }

    /// Reserve up to this many numeric bytes for immutable factors shared
    /// across workers. The reservation is within the run's working budget.
    pub fn with_factor_cache_bytes(mut self, bytes: usize) -> Self {
        self.cache_bytes = bytes;
        self
    }

    /// Deliver fits in feature order. Bit-for-bit equality is not required
    /// between numerical backends. An error leaves earlier sink calls intact.
    pub fn run_assay(
        &self,
        assay: &fmri_data::Assay,
        search: &RemlSearch,
        options: crate::dataset::BlockOptions,
        mut sink: impl FnMut(&[fmri_data::FeatureId], &RemlFit) -> Result<()>,
    ) -> Result<()> {
        use fmri_data::{ExecutionContext, MemoryBudget};
        let context = ExecutionContext::new(MemoryBudget::new(options.working_bytes));
        let mut reader = context.open(assay.source());
        self.run_reader(
            assay.observation_ids(),
            &mut reader,
            search,
            options,
            |range, fit| sink(&assay.feature_ids()[range], fit),
        )
    }

    /// Run on an original-row reader, such as an explicitly converted NIfTI
    /// source. Feature indices in the sink refer to the reader's stable order.
    pub fn run_reader(
        &self,
        observation_ids: &[fmri_data::ObservationId],
        reader: &mut dyn fmri_data::ArrayReader,
        search: &RemlSearch,
        options: crate::dataset::BlockOptions,
        mut sink: impl FnMut(std::ops::Range<usize>, &RemlFit) -> Result<()>,
    ) -> Result<()> {
        if self.observation_ids.ids() != observation_ids {
            return Err(FitError::Invalid(
                "REML design and source observation IDs differ",
            ));
        }
        let working_bytes =
            options
                .working_bytes
                .checked_sub(self.cache_bytes)
                .ok_or(FitError::Invalid(
                    "REML factor cache exceeds working budget",
                ))?;
        let kernel = RemlKernel {
            design: &self.design,
            search,
            cache_bytes: self.cache_bytes,
            prepared: std::sync::OnceLock::new(),
        };
        crate::dataset::run_blocks(
            &kernel,
            reader,
            crate::dataset::BlockOptions {
                working_bytes,
                ..options
            },
            |range, fit| sink(range, fit),
        )
    }
}

#[cfg(feature = "dataset")]
struct RemlKernel<'a> {
    design: &'a RemlDesign,
    search: &'a RemlSearch,
    cache_bytes: usize,
    prepared: std::sync::OnceLock<PreparedReml<'a>>,
}

#[cfg(feature = "dataset")]
struct Worker {
    scratch: FitWorkspace,
    output: Option<RemlFit>,
}

#[cfg(feature = "dataset")]
impl crate::dataset::BlockKernel for RemlKernel<'_> {
    type Workspace = Worker;
    type View<'k, 'w>
        = &'w RemlFit
    where
        Self: 'k;

    fn observations(&self) -> usize {
        self.design.selection.original_observations()
    }

    // Conservative bound on the documented direct numeric buffers. As in
    // the shared executor, this excludes allocator overhead and sink retention.
    fn workspace_bytes(&self, capacity: usize) -> Result<usize> {
        let (n, r) = self.design.basis.dim();
        let p = self.design.lift.nrows();
        let overflow = || FitError::Invalid("REML working byte overflow");
        let mul = |a: usize, b: usize| a.checked_mul(b).ok_or_else(overflow);
        let sum = |xs: &[usize]| {
            xs.iter()
                .try_fold(0usize, |a, b| a.checked_add(*b).ok_or_else(overflow))
        };
        let contrast_rows = self.design.contrasts.iter().try_fold(0usize, |a, c| {
            a.checked_add(c.weights.nrows()).ok_or_else(overflow)
        })?;
        let contrast_tests = self.design.contrasts.len();
        let visits_per_feature = if let Some(grid) = &self.search.grid {
            let first = mul(
                grid.ar_steps / grid.first_stride + 1,
                grid.ma_steps / grid.first_stride + 1,
            )?;
            sum(&[first, 1, 25 * grid.first_stride.ilog2() as usize])?
        } else {
            1
        };
        let width = self.search.afni_cutoff.map_or(0, |c| {
            self.search
                .candidates
                .iter()
                .map(|&a| band::bandwidth(a, c))
                .max()
                .unwrap_or(0)
        });
        // One reusable time-by-block gather/residual buffer, a whitening
        // buffer, rank coordinates and the innovation vector, plus selected Y.
        let scratch = FitWorkspace::required_bytes(n, r, capacity, true)?;
        let selected = mul(n, capacity)?;
        let block_rows = sum(&[
            mul(8, r)?,
            p,
            mul(3, contrast_rows)?,
            mul(4, contrast_tests)?,
            mul(4, visits_per_feature)?,
            32,
        ])?;
        let block = mul(mul(2, block_rows)?, capacity)?;
        let factors = sum(&[
            mul(mul(8, n)?, r)?,
            mul(mul(8, r)?, r)?,
            mul(mul(8, contrast_rows)?, r)?,
            mul(n, width.min(n.saturating_sub(1)) + 10)?,
            width,
            mul(2, self.search.candidates.len())?,
        ])?;
        sum(&[scratch, mul(8, sum(&[selected, block, factors])?)?])
    }

    fn workspace(&self, capacity: usize) -> Result<Self::Workspace> {
        // run_blocks creates workspaces only after validating reader costs
        // and the full worker budget. Share one cache across all workers.
        if self.prepared.get().is_none() {
            let prepared = self.design.prepare_search(self.search, self.cache_bytes)?;
            let _ = self.prepared.set(prepared);
        }
        let (n, r) = self.design.basis.dim();
        Ok(Worker {
            scratch: FitWorkspace::new(n, r, capacity, true)?,
            output: None,
        })
    }

    fn execute(&self, data: ArrayView2<'_, f64>, workspace: &mut Self::Workspace) -> Result<()> {
        workspace.output = None;
        let prepared = self
            .prepared
            .get()
            .ok_or(FitError::Invalid("missing REML search cache"))?;
        let selected = data.select(ndarray::Axis(0), self.design.selection.retained_indices());
        workspace.output = Some(self.design.fit_using(
            selected,
            self.search,
            &prepared.factors,
            &mut workspace.scratch,
        )?);
        Ok(())
    }

    fn view<'k, 'w>(
        &'k self,
        workspace: &'w Self::Workspace,
        _: usize,
    ) -> Result<Self::View<'k, 'w>> {
        workspace
            .output
            .as_ref()
            .ok_or(FitError::Invalid("REML workspace was not fitted"))
    }
}

#[cfg(test)]
mod cache_screen {
    use super::*;

    std::thread_local! {pub(super) static ATTEMPTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };}

    #[test]
    #[cfg_attr(debug_assertions, ignore = "release cache boundary screen")]
    fn refined_cache_prepares_only_reserved_factors() {
        let x = Array2::from_shape_fn((300, 32), |(i, j)| {
            ((i as f64 + 0.5) * std::f64::consts::PI * j as f64 / 300.).cos()
        });
        let selection = ObservationSelection::new(vec![150; 2], (0..300).collect()).unwrap();
        let design = RemlDesign::new(x.view(), selection, &[], None, 1e-12).unwrap();
        let grid = RemlSearch::refined(5, 0.8, 0.8, false).unwrap();
        let mut counts = Vec::new();
        for budget in [(8 << 20) - 8192, 8 << 20] {
            ATTEMPTS.set(0);
            let cache = design.prepare_search(&grid, budget).unwrap();
            eprintln!(
                "budget {budget}: {} calls, {} retained, {} bytes",
                ATTEMPTS.get(),
                cache.cached_factors(),
                cache.cached_numeric_bytes()
            );
            assert_eq!(cache.cached_factors(), 90);
            assert_eq!(cache.cached_numeric_bytes(), 8297280);
            counts.push(ATTEMPTS.get());
        }
        assert_eq!(counts, [90, 90]);
    }

    #[test]
    fn cache_boundaries_skip_wide_bands_and_preserve_all_results() {
        let rows: Vec<_> = (0..84).filter(|i| i % 11 != 2).collect();
        let n = rows.len();
        let sel = ObservationSelection::new(vec![48, 36], rows).unwrap();
        let x = Array2::from_shape_fn((n, 3), |(i, j)| (i as f64 * j as f64 * 0.05).cos());
        let y = Array2::from_shape_fn((n, 5), |(i, j)| (i as f64 * (0.31 + j as f64 * 0.17)).sin());
        let c = ndarray::array![[0., 1., 0.], [0., 0., 1.]];
        let design = RemlDesign::new(x.view(), sel, &[c.view()], Some(&[0]), 1e-12).unwrap();
        let candidates = [
            Arma11::new(0., 0.).unwrap(),
            Arma11::new(0.8, 0.2).unwrap(),
            Arma11::new(0., 0.4).unwrap(),
        ];
        for cutoff in [None, Some(0.0001)] {
            let mut search = RemlSearch::exhaustive(candidates).unwrap();
            search.afni_cutoff = cutoff;
            let reference = design.fit_block(y.view(), &search).unwrap();
            let sizes = candidates.map(|candidate| {
                let f = design.factor(candidate, cutoff).unwrap();
                f.noise.numeric_bytes() + (f.q.len() + f.r.len()) * std::mem::size_of::<f64>()
            });
            let [white, wide, narrow] = sizes;
            if cutoff.is_some() {
                assert!(wide > narrow && narrow > white);
            }
            let two = if cutoff.is_some() {
                vec![0, 2]
            } else {
                vec![0, 1]
            };
            for (budget, keys) in [
                (0, vec![]),
                (white - 1, vec![]),
                (white, vec![0]),
                (white + 1, vec![0]),
                (white + narrow - 1, vec![0]),
                (white + narrow, two),
                (white + wide + narrow, vec![0, 1, 2]),
            ] {
                ATTEMPTS.set(0);
                let cache = design.prepare_search(&search, budget).unwrap();
                assert_eq!(ATTEMPTS.get(), keys.len());
                assert_eq!(cache.factors.keys().copied().collect::<Vec<_>>(), keys);
                assert_eq!(
                    cache.cached_numeric_bytes(),
                    keys.iter().map(|&i| sizes[i]).sum::<usize>()
                );
                assert!(cache.cached_numeric_bytes() <= budget);
                let fit = cache.fit_block(y.view()).unwrap();
                assert_eq!(fit.voxels, reference.voxels);
                assert_eq!(fit.candidate_evaluations, reference.candidate_evaluations);
                assert_eq!(fit.residual_df, reference.residual_df);
            }
        }
    }

    #[test]
    #[cfg(feature = "dataset")]
    fn rejected_worker_budget_never_initializes_the_shared_cache() {
        use crate::dataset::{BlockKernel, BlockOptions};
        use fmri_data::{
            ExecutionContext, MemoryBudget, NumericBlock, ObservationId, SourceSpec, Values,
        };
        let ids: Vec<_> = (0..32)
            .map(|i| ObservationId::new(format!("row{i}")).unwrap())
            .collect();
        let selection = ObservationSelection::new(vec![16; 2], (0..32).collect()).unwrap();
        let bound = BoundReml::new(
            Array2::ones((32, 1)).view(),
            selection,
            ids.clone(),
            &[],
            None,
            1e-12,
        )
        .unwrap()
        .with_factor_cache_bytes(8192);
        let search =
            RemlSearch::exhaustive([Arma11::new(0., 0.).unwrap(), Arma11::new(0.2, 0.1).unwrap()])
                .unwrap();
        let kernel = RemlKernel {
            design: &bound.design,
            search: &search,
            cache_bytes: 8192,
            prepared: std::sync::OnceLock::new(),
        };
        assert!(kernel.workspace_bytes(usize::MAX).is_err());
        let src =
            SourceSpec::memory(NumericBlock::new([32, 5], Values::F64(vec![0.; 32 * 5])).unwrap());
        let ctx = ExecutionContext::new(MemoryBudget::new(1 << 20));
        let mut reader = ctx.open(&src);
        let mut opts = BlockOptions {
            block_features: 2,
            workers: 2,
            working_bytes: 8192 + 2 * kernel.workspace_bytes(2).unwrap(),
        };
        ATTEMPTS.set(0);
        assert!(bound
            .run_reader(&ids, &mut reader, &search, opts, |_, _| panic!(
                "sink invoked"
            ))
            .is_err());
        assert_eq!(ATTEMPTS.get(), 0);
        opts.working_bytes += 1 << 20;
        bound
            .run_reader(&ids, &mut reader, &search, opts, |_, _| Ok(()))
            .unwrap();
        assert_eq!(ATTEMPTS.get(), 2, "one cache shared by all workers");
    }
}
