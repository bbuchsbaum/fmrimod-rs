//! Copy to crates/fmri-reg/examples/transpose.rs in each scratch checkout.
//! Measure Q'Y directly with the same private kernel as REML.
#[path = "../src/backend.rs"]
mod backend;
use backend::MatrixBackend;
use ndarray::Array2;
use std::{hint::black_box, time::Instant};

fn main() {
    for (n, r) in [(300, 32), (1200, 8)] {
        let q = Array2::from_shape_fn((n, r), |(i, j)| {
            let weight = if j == 0 { 1. } else { 2. };
            (weight / n as f64).sqrt()
                * ((i as f64 + 0.5) * std::f64::consts::PI * j as f64 / n as f64).cos()
        });
        for b in [1, 8, 128, 1024] {
            let y = Array2::from_shape_fn((n, b), |(i, j)| ((i * 7 + j * 3) as f64 * 0.37).sin());
            let expected = q.t().dot(&y);
            for backend in [
                MatrixBackend::Portable,
                #[cfg(all(feature = "accelerate", target_os = "macos"))]
                MatrixBackend::Accelerate,
            ] {
                let mut target = Array2::zeros((r, b));
                backend.multiply(q.t(), y.view(), target.view_mut());
                let error = (&target - &expected)
                    .iter()
                    .fold(0_f64, |m, v| m.max(v.abs()));
                assert!(error < 1e-11);
                let iters = (2048 / b).clamp(8, 500);
                let mut us = [0.; 5];
                for v in &mut us {
                    let t = Instant::now();
                    for _ in 0..iters {
                        backend.multiply(black_box(q.t()), black_box(y.view()), target.view_mut());
                        black_box(&target);
                    }
                    *v = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
                }
                println!(
                    "{}",
                    serde_json::json!({"backend":format!("{backend:?}"),"n":n,"r":r,"features":b,"max_error":error,"iterations":iters,"warm_us":us})
                );
            }
        }
    }
}
