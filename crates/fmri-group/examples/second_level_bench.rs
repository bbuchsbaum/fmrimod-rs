//! Cost study. No arguments for profiling, or pass n, features and worker count.
#[path = "../tests/common/mod.rs"]
mod common;
use fmri_group::*;
use ndarray::Array2;
use serde_json::json;

use std::time::Instant;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
struct CountAlloc;
static COUNT: AtomicBool = AtomicBool::new(false);
static CALLS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
fn allocation(n: usize) {
    if COUNT.load(Ordering::Relaxed) {
        CALLS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(n, Ordering::Relaxed);
    }
}
unsafe impl GlobalAlloc for CountAlloc {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        allocation(l.size());
        System.alloc(l)
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        allocation(l.size());
        System.alloc_zeroed(l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        allocation(n);
        System.realloc(p, l, n)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l)
    }
}
#[global_allocator]
static ALLOC: CountAlloc = CountAlloc;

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
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|s| s.parse().unwrap())
        .collect();
    let n = args.first().copied().unwrap_or(30);
    let features = args.get(1).copied().unwrap_or(10000);
    let workers = args.get(2).copied().unwrap_or(1);
    let trials = if args.len() < 4 { 4 } else { 6 };
    let methods = if args.len() < 4 {
        vec!["PM", "REML"]
    } else {
        vec!["PM"]
    };
    {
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
            for &method in &methods {
                let spec = MetaOutputSpec {
                    contrasts: vec![contrast.clone()],
                    uncertainty: MetaUncertainty::Marginal,
                    p_values: true,
                    confidence_level: Some(0.95),
                };
                let options = MetaRegressionOptions {
                    execution: FitOptions {
                        block_features: 2048,
                        ..Default::default()
                    },
                    heterogeneity: match method {
                        "REML" => HeterogeneityEstimator::Reml,
                        "PM" => HeterogeneityEstimator::PauleMandel,
                        _ => HeterogeneityEstimator::CommonEffect,
                    },
                    inference: if method == "PM" || method == "REML" {
                        MetaInference::ModifiedKnappHartung
                    } else {
                        MetaInference::Normal
                    },
                    ..Default::default()
                };
                let start = Instant::now();
                let mut plan = PreparedMetaRegression::new(&d, spec, options).unwrap();
                let prepare = start.elapsed().as_secs_f64();
                for trial in 0..trials {
                    let mut s = Summary::default();
                    CALLS.store(0, Ordering::Relaxed);
                    BYTES.store(0, Ordering::Relaxed);
                    COUNT.store(trial == 0, Ordering::Relaxed);
                    let start = Instant::now();
                    let rec = plan
                        .fit_parallel(&c, workers, |b| {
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
                    let (receipt, evaluations) = (rec.run, rec.weighted_evaluations);
                    COUNT.store(false, Ordering::Relaxed);
                    let seconds = start.elapsed().as_secs_f64();
                    assert_eq!(s.n, features);
                    println!(
                        "{}",
                        json!({"kind":"fit","workers":workers,"allocations":CALLS.load(Ordering::Relaxed),"alloc_bytes":BYTES.load(Ordering::Relaxed),"n":n,"features":features,"p":p,"method":method,"trial":trial,
                      "prepare":prepare,"seconds":seconds,"failed":s.failed,"zero_tau":s.boundary,"sum":s.sums,
                      "evaluations":evaluations,"factorizations":receipt.factorizations,
                      "workspace":receipt.numeric_working_bytes,"samples":if trial==0{s.samples}else{Vec::new()}})
                    );
                }
            }
        }
    }
}
