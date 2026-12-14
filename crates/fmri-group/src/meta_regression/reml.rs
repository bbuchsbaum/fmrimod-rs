//! Nonnegative scalar REML. T = tr(P), D = y'P²y where P is the
//! residual precision. The derivative of twice the negative restricted
//! log likelihood is T - D. It can change sign more than once.
use super::*;

const LIMIT: usize = 256;
const SCORE_TOL: f64 = 2e-11;

#[derive(Clone, Copy)]
struct Point {
    tau: f64,
    objective: f64,
    trace: f64,
    quadratic: f64,
    // Negative logarithmic derivatives of T and D. Both are decreasing.
    trace_rate: f64,
    quadratic_rate: f64,
}

impl Point {
    fn score(self) -> f64 {
        self.quadratic - self.trace
    }

    fn stationary(self) -> bool {
        self.score().abs() <= SCORE_TOL * self.trace
    }
}

impl WeightedFit {
    fn profile(&self, v: &[f64], tau: f64) -> Result<(Point, bool)> {
        let p = self.r.nrows();
        let scale = self.variance_scale;
        let (trace, fallback) = self.dl_denominator()?;
        let d = self.derivative_magnitude;
        // For V=diag(v+t), omit the t-independent sum log(v).
        // The QR used weights scale/V and then normalized each column.
        let objective = self.q + sum(v.iter().map(|&x| (tau / x).ln_1p())) - p as f64 * scale.ln()
            + 2. * sum((0..p).map(|j| self.r[(j, j)].abs().ln() + self.column_scales[j].ln()));

        // Work with scale*P to avoid forming powers of a large precision.
        // tr(P²) = tr(W²) - 2 tr(H W²) + ||Q' W Q||²_F for H=QQ'.
        let (t2, c) = if let Some(total) = self.scalar_sum {
            let w = &self.weights;
            let z = sum(w.iter().map(|wi| wi * wi)) / total;
            let t2 = sum(w.iter().map(|wi| wi * wi * (1. - 2. * wi / total))) + z * z;
            // Project W r off the normalized intercept without subtracting norms.
            let component = sum(w
                .iter()
                .zip(&self.standardized)
                .map(|(wi, r)| wi.sqrt() * wi * r))
                / total;
            let c = sum(w
                .iter()
                .zip(&self.standardized)
                .map(|(wi, r)| (wi * r - wi.sqrt() * component).powi(2)));
            (t2, c)
        } else {
            let q = self.qr.q();
            let mut t2 = sum(self
                .weights
                .iter()
                .enumerate()
                .map(|(i, &w)| w * w * (1. - 2. * sum((0..p).map(|j| q[(i, j)].powi(2))))));
            for j in 0..p {
                for k in 0..=j {
                    let z = sum(self
                        .weights
                        .iter()
                        .enumerate()
                        .map(|(i, &w)| w * q[(i, j)] * q[(i, k)]));
                    t2 += if j == k { z * z } else { 2. * z * z };
                }
            }
            let mut wr = DVector::from_iterator(
                v.len(),
                self.weights
                    .iter()
                    .zip(&self.standardized)
                    .map(|(w, r)| w * r),
            );
            self.qr.q_tr_mul(&mut wr);
            let c = sum(wr.iter().skip(p).map(|r| r * r));
            (t2, c)
        };
        // Very high leverage can cancel the trace-of-square expression.
        // In this case use bounds instead of trusting a noisy derivative.
        let unreliable = t2 <= 1e-9 * sum(self.weights.iter().map(|w| w * w));
        let trace_rate = if unreliable {
            f64::NAN
        } else {
            (t2 / trace) / scale
        };
        let quadratic_rate = if d == 0. {
            0.
        } else {
            (2. * c / (d * scale)) / scale
        };
        let point = Point {
            tau,
            objective,
            trace: trace / scale,
            quadratic: d,
            trace_rate,
            quadratic_rate,
        };
        if !objective.is_finite()
            || !d.is_finite()
            || !point.trace.is_finite()
            || point.trace <= 0.
            || !quadratic_rate.is_finite()
        {
            return Err(MetaStatus::NumericalFailure);
        }
        Ok((point, fallback))
    }
}

type Result<T> = std::result::Result<T, MetaStatus>;

struct Search<'a> {
    plan: &'a mut PreparedMetaRegression,
    count: &'a mut Counter,
    diag: &'a mut MetaDiagnostics,
    best: Point,
    minimum: f64,
    maximum: f64,
}

impl Search<'_> {
    fn at(&mut self, tau: f64) -> Result<Point> {
        if self.count.evaluations >= LIMIT {
            return Err(MetaStatus::NonConvergence);
        }
        self.plan.evaluate(tau, self.count)?;
        let (point, fallback) = self.plan.workspace.profile(&self.plan.v, tau)?;
        self.diag.dl_complement_fallback |= fallback;
        Ok(point)
    }

    fn consider(&mut self, x: Point) {
        // At a flat boundary prefer the smaller variance on numerical ties.
        let tol = 32. * f64::EPSILON * (1. + x.objective.abs() + self.best.objective.abs());
        if x.objective < self.best.objective - tol
            || ((x.objective - self.best.objective).abs() <= tol && x.tau < self.best.tau)
        {
            self.best = x;
        }
    }

    // Solve a bracketed maximum of restricted likelihood. Use the tangent
    // to log(D/T), with a bisection guard against an escaping Newton step.
    fn solve(&mut self, mut a: Point, mut b: Point) -> Result<()> {
        if a.score() < 0. || b.score() > 0. {
            return Ok(());
        }
        loop {
            self.diag.bracket = Some([a.tau, b.tau]);
            let x = if (a.score() / a.trace).abs() < (b.score() / b.trace).abs() {
                a
            } else {
                b
            };
            if x.stationary() {
                self.consider(x);
                return Ok(());
            }
            let next = x.tau + (x.quadratic / x.trace).ln() / (x.quadratic_rate - x.trace_rate);
            let t = if next > a.tau && next < b.tau {
                self.diag.newton_steps += 1;
                next
            } else {
                self.diag.bisection_steps += 1;
                a.tau + 0.5 * (b.tau - a.tau)
            };
            if t == a.tau || t == b.tau {
                return Err(MetaStatus::NumericalFailure);
            }
            let mid = self.at(t)?;
            if mid.score() > 0. {
                a = mid;
            } else {
                b = mid;
            }
        }
    }

    // In orthonormal error contrasts T=sum 1/(lambda+t), D=sum z²/(lambda+t)².
    // Each rate is a positive weighted mean of decreasing reciprocals times
    // its exponent. The weights also shift toward smaller reciprocals.
    // Endpoint bounds therefore certify monotonicity of D/T on a subinterval.
    fn scan(&mut self, a: Point, b: Point, depth: usize) -> Result<()> {
        if a.quadratic < b.trace || b.quadratic > a.trace {
            return Ok(());
        }
        let t_upper = if a.trace_rate.is_finite() {
            a.trace_rate
        } else {
            1. / (self.minimum + a.tau)
        };
        let t_lower = if b.trace_rate.is_finite() {
            b.trace_rate
        } else {
            1. / (self.maximum + b.tau)
        };
        if t_upper < b.quadratic_rate {
            return self.solve(a, b);
        }
        if t_lower > a.quadratic_rate {
            return Ok(());
        }
        if depth >= 64 {
            return Err(MetaStatus::NonConvergence);
        }
        let mid = a.tau + (b.tau - a.tau) * 0.5;
        if mid <= a.tau || mid >= b.tau {
            return Err(MetaStatus::NumericalFailure);
        }
        self.diag.bisection_steps += 1;
        let x = self.at(mid)?;
        self.scan(a, x, depth + 1)?;
        self.scan(x, b, depth + 1)
    }

    fn run(&mut self) -> Result<()> {
        let origin = self.best;
        if origin.quadratic == 0. {
            return Ok(());
        }
        // Beyond max(v)-2 min(v), 2/(max(v)+t) >= 1/(min(v)+t)
        // so D/T is decreasing for every possible residual spectrum.
        let threshold = (self.maximum - 2. * self.minimum).max(0.);
        let tail = if threshold > 0. {
            let b = self.at(threshold)?;
            self.scan(origin, b, 0)?;
            b
        } else {
            origin
        };
        if tail.score() > 0. {
            let mut t = self.maximum;
            loop {
                let b = self.at(t)?;
                if b.score() <= 0. {
                    self.solve(tail, b)?;
                    break;
                }
                t *= 2.;
                if !t.is_finite() {
                    return Err(MetaStatus::NumericalFailure);
                }
            }
        } else if tail.stationary() {
            self.consider(tail);
        }
        Ok(())
    }
}

impl PreparedMetaRegression {
    pub(super) fn estimate_reml(
        &mut self,
        count: &mut Counter,
        diag: &mut MetaDiagnostics,
    ) -> Result<()> {
        let min = self.workspace.variance_scale;
        let max = self.v.iter().copied().fold(0., f64::max);
        if min == max {
            diag.tau_squared = ((self.workspace.q / diag.residual_df as f64) - 1.).max(0.) * min;
            diag.convergence = TauConvergence::ClosedForm;
        } else {
            let (origin, fallback) = self.workspace.profile(&self.v, 0.)?;
            diag.dl_complement_fallback = fallback;
            let mut search = Search {
                plan: self,
                count,
                diag,
                best: origin,
                minimum: min,
                maximum: max,
            };
            search.run()?;
            diag.tau_squared = search.best.tau;
            diag.convergence = TauConvergence::Converged;
        }
        if diag.tau_squared == 0. {
            diag.convergence = TauConvergence::Boundary;
        }
        // Other stationary points may have been evaluated after the winner.
        if count.evaluations > 1 || diag.tau_squared > 0. {
            if count.evaluations >= LIMIT {
                return Err(MetaStatus::NonConvergence);
            }
            self.evaluate(diag.tau_squared, count)?;
        }
        diag.bracket = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fmri_data::ObservationId;
    use ndarray::Array2;
    use serde_json::Value;

    #[test]
    fn restricted_objective_and_score_agree_with_dense_contrasts_and_finite_differences() {
        let doc: Value =
            serde_json::from_str(include_str!("../../tests/fixtures/reml.json")).unwrap();
        for case in doc["cases"].as_array().unwrap() {
            let n = case["n"].as_u64().unwrap() as usize;
            let p = case["p"].as_u64().unwrap() as usize;
            let read = |s: &str| {
                case[s]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap())
                    .collect::<Vec<f64>>()
            };
            let d = GroupDesign::new(
                (0..n)
                    .map(|i| ObservationId::new(format!("s{i}")).unwrap())
                    .collect(),
                (0..p).map(|i| format!("x{i}")).collect(),
                Array2::from_shape_vec((n, p), read("x")).unwrap(),
            )
            .unwrap();
            let rows = (0..n).collect::<Vec<_>>();
            let v = read("v");
            let y = read("y");
            let at = |t| {
                weighted_fit(&d, &rows, &y, &v, t, Some(0), 1e-12)
                    .unwrap()
                    .profile(&v, t)
                    .unwrap()
                    .0
            };
            let delta = at(case["tau"].as_f64().unwrap()).objective - at(0.).objective;
            assert!((delta - case["delta"].as_f64().unwrap()).abs() < 1e-8);
            let t = 0.37;
            let h = 1e-5;
            let a = at(t - h);
            let b = at(t + h);
            let x = at(t);
            let slope = (b.objective - a.objective) / (2. * h);
            let curvature = (a.score() - b.score()) / (2. * h);
            let analytic = x.quadratic * x.quadratic_rate - x.trace * x.trace_rate;
            assert!((slope + x.score()).abs() < 1e-7 * (1. + slope.abs()));
            assert!((curvature - analytic).abs() < 1e-7 * (1. + curvature.abs()));
        }
    }
}
