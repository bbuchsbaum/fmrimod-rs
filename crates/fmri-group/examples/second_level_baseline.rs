//! S0. Run via evidence/second-level/baseline/run.sh on the pinned baseline tree.
#[path = "../tests/common/mod.rs"]
mod common;
use fmri_group::*;
use ndarray::Array2;
use serde_json::json;
use statrs::distribution::{ContinuousCDF, StudentsT};
use std::time::Instant;

#[derive(Default)]
struct Summary {
    n: usize,
    failed: usize,
    boundary: usize,
    sums: [f64; 7],
    samples: Vec<(usize, [f64; 7])>,
}

impl Summary {
    fn record(&mut self, index: usize, values: Option<[f64; 7]>) {
        assert_eq!(index, self.n);
        self.n += 1;
        if let Some(row) = values {
            assert!(row.iter().all(|v| v.is_finite()));
            self.boundary += usize::from(row[6] == 0.);
            for (sum, value) in self.sums.iter_mut().zip(row) {
                *sum += value;
            }
            if index < 25 {
                self.samples.push((index, row));
            }
        } else {
            self.failed += 1;
        }
    }
}

fn main() {
    for (n, features) in [(30usize, 100_000usize), (100, 200_000)] {
        let seed = 719413u64 + (n - 30) as u64;
        let mut state = seed;
        let mut uniform = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((state >> 11) as f64) + 0.5) / 9007199254740992.
        };
        let variance = Array2::from_shape_fn((n, features), |_| 0.1 + uniform());
        let y = Array2::from_shape_fn((n, features), |ij| {
            (-2. * uniform().ln()).sqrt()
                * (std::f64::consts::TAU * uniform()).cos()
                * (variance[ij] + 0.4).sqrt()
        });
        for j in 0..25 {
            println!(
                "{}",
                json!({"kind":"input","seed":seed,"n":n,"j":j,"y":y.column(j).to_vec(),"v":variance.column(j).to_vec()})
            );
        }
        let c = common::cohort(y, Some(variance));
        for p in [1, 3] {
            let d = GroupDesign::new(
                c.frame().observations().ids().to_vec(),
                (0..p).map(|j| format!("x{j}")).collect(),
                Array2::from_shape_fn((n, p), |(i, k)| match k {
                    0 => 1.,
                    1 => (i as f64 - (n - 1) as f64 / 2.) / (n as f64 / 2.),
                    _ => (i % 2) as f64 - 0.5,
                }),
            )
            .unwrap();
            let contrast = GroupContrast::named("mean", &d, &[("x0", 1.)]).unwrap();
            for method in ["OLS", "FE", "DL", "PM"] {
                let spec = MetaOutputSpec {
                    contrasts: vec![contrast.clone()],
                    uncertainty: MetaUncertainty::Marginal,
                    p_values: true,
                    confidence_level: Some(0.95),
                };
                let options = MetaRegressionOptions {
                    heterogeneity: match method {
                        "DL" => HeterogeneityEstimator::DerSimonianLaird,
                        "PM" => HeterogeneityEstimator::PauleMandel,
                        _ => HeterogeneityEstimator::CommonEffect,
                    },
                    inference: if method == "PM" {
                        MetaInference::ModifiedKnappHartung
                    } else {
                        MetaInference::Normal
                    },
                    ..Default::default()
                };
                let start = Instant::now();
                let mut ols = (method == "OLS").then(|| {
                    PreparedOls::new(&d, std::slice::from_ref(&contrast), FitOptions::default())
                        .unwrap()
                });
                let mut meta = (method != "OLS")
                    .then(|| PreparedMetaRegression::new(&d, spec, options).unwrap());
                let crit = -StudentsT::new(0., 1., (n - p) as f64)
                    .unwrap()
                    .inverse_cdf(0.025);
                let prepare = start.elapsed().as_secs_f64();
                for trial in 0..6 {
                    let mut s = Summary::default();
                    let start = Instant::now();
                    let (receipt, evaluations) = if let Some(plan) = &mut ols {
                        let receipt = plan
                            .fit(&c, |b| {
                                for (j, r) in b.features.into_iter().enumerate() {
                                    s.record(
                                        b.start + j,
                                        r.estimates[0].as_ref().map(|e| {
                                            let half = crit * e.standard_error;
                                            [
                                                e.effect,
                                                e.standard_error,
                                                e.statistic,
                                                e.p_value,
                                                e.effect - half,
                                                e.effect + half,
                                                0.,
                                            ]
                                        }),
                                    );
                                }
                                Ok(())
                            })
                            .unwrap();
                        (receipt, 0)
                    } else {
                        let rec = meta
                            .as_mut()
                            .unwrap()
                            .fit(&c, |b| {
                                for (j, r) in b.features.into_iter().enumerate() {
                                    s.record(
                                        b.start + j,
                                        r.estimates.map(|e| {
                                            let ci = e.confidence_intervals.unwrap()[0];
                                            [
                                                e.effects[0],
                                                e.standard_errors.unwrap()[0],
                                                e.statistics.unwrap()[0],
                                                e.p_values.unwrap()[0],
                                                ci[0],
                                                ci[1],
                                                r.diagnostics.unwrap().tau_squared,
                                            ]
                                        }),
                                    );
                                }
                                Ok(())
                            })
                            .unwrap();
                        (rec.run, rec.weighted_evaluations)
                    };
                    let seconds = start.elapsed().as_secs_f64();
                    assert_eq!(s.n, features);
                    println!(
                        "{}",
                        json!({"kind":"fit","n":n,"features":features,"p":p,"method":method,"trial":trial,
                      "prepare":prepare,"seconds":seconds,"failed":s.failed,"zero_tau":s.boundary,"sum":s.sums,
                      "evaluations":evaluations,"factorizations":receipt.factorizations,
                      "workspace":receipt.numeric_working_bytes,"samples":if trial==0{s.samples}else{Vec::new()}})
                    );
                }
            }
        }
    }
}
