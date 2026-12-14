//! Exact profile for common compound-symmetric sampling covariance and
//! matching fixed/random visit spaces. The full likelihood checks the result.
use super::*;

struct Profile {
    scatter: DMatrix<f64>,
    to_parameters: DMatrix<f64>,
    common: f64,
    residual_ss: f64,
    residual_df: f64,
    between_df: f64,
}

impl Profile {
    // In orthonormal visit coordinates the covariance of the first q
    // scores must dominate B=diag(u+common,u). Whiten the sample covariance
    // by B, then fit its eigenvalues subject to a lower bound of one.
    fn at(&self, u: f64) -> Option<(DMatrix<f64>, f64)> {
        let q = self.scatter.nrows();
        let root = DVector::from_fn(q, |i, _| {
            if i == 0 {
                (u + self.common).sqrt()
            } else {
                u.sqrt()
            }
        });
        let a = DMatrix::from_fn(q, q, |i, j| self.scatter[(i, j)] / root[i] / root[j]);
        if a.iter().any(|x| !x.is_finite()) {
            return None;
        }
        let eig = a.symmetric_eigen();
        let mut g = DMatrix::zeros(q, q);
        // u² times the derivative of twice the profiled negative log likelihood.
        let mut score = self.residual_df * u - self.residual_ss;
        for k in 0..q {
            let gap = eig.eigenvalues[k] - 1.;
            if gap > 0. {
                let r = root.component_mul(&eig.eigenvectors.column(k));
                g += gap * (&r * r.transpose());
            } else {
                for i in 0..q {
                    score -=
                        self.between_df * gap * (u / root[i] * eig.eigenvectors[(i, k)]).powi(2);
                }
            }
        }
        Some((
            &self.to_parameters * g * self.to_parameters.transpose(),
            score,
        ))
    }
}

impl PreparedRepeatedModel {
    fn balanced_layout(&self, j: usize) -> bool {
        let blocks = &self.cohort.blocks;
        let n = blocks.len();
        let (m, q) = self.z[0].shape();
        if n < 2 || m <= q || self.design.columns.len() != q || self.constant != Some(0) {
            return false;
        }
        let s = &self.cohort.covariance[j].blocks[0].values;
        let off = s[(0, 1)];
        if off < 0.
            || s.indexed_iter()
                .any(|((i, k), &x)| x != if i == k { s[(0, 0)] } else { off })
        {
            return false;
        }
        for (i, rows) in blocks.iter().enumerate() {
            if rows.len() != m
                || self.z[i] != self.z[0]
                || (q == 2
                    && rows
                        .iter()
                        .zip(&blocks[0])
                        .any(|(&r, &r0)| self.design.values[(r, 1)] != self.design.values[(r0, 1)]))
                || self.cohort.covariance[j].blocks[i].values != *s
            {
                return false;
            }
            if q == 2
                && rows
                    .iter()
                    .any(|&r| self.design.values[(r, 1)] != self.model.time.as_ref().unwrap()[r])
            {
                return false;
            }
        }
        true
    }

    /// Independent-subject t tests on the per-participant visit coefficients.
    /// Requires a common complete layout and covariance as for the balanced
    /// profile. Under iid Gaussian participant coefficients each test has
    /// n_subjects - 1 df. No component estimates or plug-in SEs are used.
    pub fn balanced_student_t(&self, feature: usize) -> Result<Vec<crate::Estimate>> {
        use statrs::distribution::{ContinuousCDF, StudentsT};
        if feature >= self.cohort.covariance.len() || !self.balanced_layout(feature) {
            return Err(Error::Invalid("expected common balanced visit model"));
        }
        let y = read_effect(&self.cohort, feature, self.working_bytes)?;
        if y.iter().any(|v| !v.is_finite()) {
            return Err(Error::Invalid("missing repeated effect"));
        }
        let blocks = &self.cohort.blocks;
        let n = blocks.len();
        let m = blocks[0].len();
        let x = DMatrix::from_fn(m, self.design.columns.len(), |i, j| {
            self.design.values[(blocks[0][i], j)]
        });
        let geometry = Geometry::new(&x, self.model.rank_tolerance)
            .ok_or(Error::Invalid("visit design rank loss"))?;
        let anchor = y[blocks[0][0]];
        let scores = geometry.inverse * DMatrix::from_fn(m, n, |i, j| y[blocks[j][i]] - anchor);
        let student = StudentsT::new(0., 1., (n - 1) as f64)
            .map_err(|_| Error::Invalid("visit residual df"))?;
        let mut out = Vec::with_capacity(self.contrasts.len());
        for c in &self.contrasts {
            let weights = DVector::from_iterator(c.weights.len(), c.weights.iter().copied());
            let values = weights.transpose() * &scores;
            let mean = values.sum() / n as f64;
            let effect = mean + (c.weights[0] / x[(0, 0)]) * anchor;
            let standard_error = (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>()
                / (n as f64 * (n - 1) as f64))
                .sqrt();
            let statistic = effect / standard_error;
            if !statistic.is_finite() || !standard_error.is_finite() || standard_error <= 0. {
                return Err(Error::Invalid("degenerate balanced participant contrast"));
            }
            out.push(crate::Estimate {
                effect,
                standard_error,
                statistic,
                p_value: 2. * student.cdf(-statistic.abs()),
                distribution: crate::Distribution::StudentT { df: n - 1 },
            });
        }
        Ok(out)
    }

    fn balanced_profile(&self, j: usize, y: &DVector<f64>, scale: f64) -> Option<(Profile, f64)> {
        if !self.balanced_layout(j) {
            return None;
        }
        let blocks = &self.cohort.blocks;
        let n = blocks.len();
        let (m, q) = self.z[0].shape();
        let s = &self.cohort.covariance[j].blocks[0].values;
        let off = s[(0, 1)];
        let floor = (s[(0, 0)] - off) / scale;
        if floor <= 0. || !floor.is_finite() {
            return None;
        }
        // Orthonormal columns U and the inverse of R in Z=UR.
        let mut u = self.z[0].clone();
        let len = (m as f64).sqrt();
        u.column_mut(0).fill(1. / len);
        let mut inv = DMatrix::identity(q, q);
        inv[(0, 0)] = 1. / len;
        if q == 2 {
            let center = u.column(1).sum() / m as f64;
            for value in u.column_mut(1).iter_mut() {
                *value -= center;
            }
            let length = u.column(1).norm();
            if length <= self.model.rank_tolerance * len {
                return None;
            }
            u.column_mut(1).scale_mut(1. / length);
            inv[(0, 1)] = -center / length;
            inv[(1, 1)] = 1. / length;
        }
        let observations = DMatrix::from_fn(m, n, |i, k| y[blocks[k][i]]);
        let mut scores = u.transpose() * &observations;
        let residual_ss = (observations - &u * &scores).norm_squared();
        for mut row in scores.row_iter_mut() {
            let mean = row.sum() / n as f64;
            for value in row.iter_mut() {
                *value -= mean;
            }
        }
        let between_df =
            (n - usize::from(self.model.likelihood == RepeatedLikelihood::Reml)) as f64;
        let scatter = &scores * scores.transpose() / between_df;
        Some((
            Profile {
                scatter,
                to_parameters: inv,
                common: m as f64 * off / scale,
                residual_ss,
                residual_df: (n * (m - q)) as f64,
                between_df,
            },
            floor,
        ))
    }

    pub(super) fn balanced_fit(
        &self,
        j: usize,
        y: &DVector<f64>,
        scale: f64,
        count: &mut usize,
    ) -> Option<(Evaluation, f64)> {
        // Reserve a full-space evaluation. Decline this shortcut on a tight
        // budget rather than spending the general optimizer's last attempt.
        if self.model.max_evaluations < 64 {
            return None;
        }
        let (profile, floor) = self.balanced_profile(j, y, scale)?;
        let eta = self.model.residual_variance == ResidualVariance::Estimate;
        let mut lo = floor;
        let mut hi = (profile.residual_ss / profile.residual_df).max(floor);
        *count += 1;
        let (mut g, slope) = profile.at(lo)?;
        if eta && hi > lo && slope < 0. {
            // The omitted visit directions have variance u. In precision
            // coordinates w=1/u, covariance feasibility is H^{-1} <=
            // diag(w/(1+common*w),w). This defines a convex feasible set.
            // The objective is convex in (H^{-1},w), so one root suffices.
            *count += 1;
            let (candidate, derivative) = profile.at(hi)?;
            g = candidate;
            for _ in 0..50 {
                if derivative <= 0. || hi - lo <= 1e-13 * hi {
                    break;
                }
                let mid = lo + (hi - lo) * 0.5;
                *count += 1;
                let (mid_g, mid_derivative) = profile.at(mid)?;
                if mid_derivative > 0. {
                    hi = mid;
                    g = mid_g;
                } else {
                    lo = mid;
                }
            }
        } else {
            hi = floor;
        }
        if *count >= self.model.max_evaluations {
            return None;
        }
        let mut params = pack(&g, hi - floor, eta);
        let q = self.z[0].ncols();
        project(&mut params, q, eta);
        *count += 1;
        let result = self.eval(j, y, scale, &params)?;
        let pg = projected_norm(&params, &result.gradient, q, eta);
        (pg <= self.model.tolerance).then_some((result, pg))
    }
}
