//! Synthetic SL2 bridge. Read a complete participant-major float32 matrix.
#[path = "../tests/common/mod.rs"]
mod common;
use fmri_group::*;
use ndarray::Array2;
use std::io::{Read, Write};
fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let n: usize = args[0].parse().unwrap();
    let k: usize = args[1].parse().unwrap();
    let p: usize = args[2].parse().unwrap();
    let mut bytes = vec![0; 4 * n * k];
    std::io::stdin().read_exact(&mut bytes).unwrap();
    let y = Array2::from_shape_vec(
        (n, k),
        bytes
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()) as f64)
            .collect(),
    )
    .unwrap();
    drop(bytes);
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    if p == 0 {
        for col in y.columns() {
            let row = match participant_mean_95(col) {
                Ok(f) => [
                    f.mean,
                    f.standard_error,
                    f.statistic,
                    f.p_value,
                    f.interval_95[0],
                    f.interval_95[1],
                    f.skewness,
                ],
                Err(_) => [f64::NAN; 7],
            };
            for x in row {
                out.write_all(&x.to_le_bytes()).unwrap();
            }
        }
    } else {
        let cohort = common::cohort(y, None);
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
        let c = GroupContrast::named("mean", &design, &[("x0", 1.)]).unwrap();
        let mut seen = 0;
        fit_ols(
            &cohort,
            &design,
            &[c],
            FitOptions {
                block_features: 2048,
                ..Default::default()
            },
            |block| {
                assert_eq!(block.start, seen);
                for f in block.features {
                    let e = f.estimates[0].as_ref().unwrap();
                    for v in [e.effect, e.statistic, e.p_value] {
                        out.write_all(&(v as f32).to_le_bytes())?;
                    }
                    seen += 1;
                }
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(seen, k);
    }
    out.flush().unwrap();
}
