//! SL1 benchmark bridge for already validated, complete two-assay arrays.
#[path = "../tests/common/mod.rs"]
mod common;
use fmri_group::*;
use ndarray::Array2;
use std::{
    io::{Read, Write},
    time::Instant,
};
fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let n: usize = args[1].parse().unwrap();
    let features: usize = args[2].parse().unwrap();
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    if args[0] == "generate" {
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
        for a in [y, variance] {
            for v in a {
                out.write_all(&(v as f32).to_le_bytes()).unwrap();
            }
        }
        out.flush().unwrap();
        return;
    }
    let workers = args[3].parse().unwrap();
    let p = args[4].parse().unwrap();
    let mut input = std::io::stdin().lock();
    let mut data = |rows, cols| {
        let mut b = vec![0u8; rows * cols * 4];
        input.read_exact(&mut b).unwrap();
        Array2::from_shape_vec(
            (rows, cols),
            b.chunks_exact(4)
                .map(|v| f32::from_le_bytes(v.try_into().unwrap()) as f64)
                .collect(),
        )
        .unwrap()
    };
    let cohort = common::cohort(data(n, features), Some(data(n, features)));
    let x = Array2::from_shape_vec(
        (n, p),
        std::fs::read_to_string("x.txt")
            .unwrap()
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect(),
    )
    .unwrap();
    let design = GroupDesign::new(
        cohort.frame().observations().ids().to_vec(),
        (0..p).map(|j| format!("x{j}")).collect(),
        x,
    )
    .unwrap();
    let con = GroupContrast::named("mean", &design, &[("x0", 1.)]).unwrap();
    let options = MetaRegressionOptions {
        heterogeneity: match args[0].as_str() {
            "PM" => HeterogeneityEstimator::PauleMandel,
            "REML" => HeterogeneityEstimator::Reml,
            _ => panic!(),
        },
        inference: MetaInference::ModifiedKnappHartung,
        execution: FitOptions {
            block_features: 2048,
            ..Default::default()
        },
        ..Default::default()
    };
    let spec = MetaOutputSpec {
        contrasts: vec![con],
        uncertainty: MetaUncertainty::Marginal,
        p_values: true,
        confidence_level: None,
    };
    let mut plan = PreparedMetaRegression::new(&design, spec, options).unwrap();
    let start = Instant::now();
    let mut seen = 0;
    let receipt = plan
        .fit_parallel(&cohort, workers, |b| {
            assert_eq!(seen, b.start);
            for row in b.features {
                let e = row.estimates.expect("complete fit");
                for val in [
                    e.effects[0],
                    e.statistics.unwrap()[0],
                    e.p_values.unwrap()[0],
                ] {
                    out.write_all(&(val as f32).to_le_bytes()).unwrap();
                }
                seen += 1;
            }
            Ok(())
        })
        .unwrap();
    out.flush().unwrap();
    assert_eq!(seen, features);
    eprintln!(
        "{}",
        serde_json::json!({"fit_and_emit":start.elapsed().as_secs_f64(),"workers":receipt.workers,"numeric":receipt.run.numeric_working_bytes,"evaluations":receipt.weighted_evaluations})
    );
}
