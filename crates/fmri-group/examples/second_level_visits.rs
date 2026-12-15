//! SL1 visit bridge. One 30 x 3 cohort per input record.
#[allow(dead_code, unused_imports)]
mod fixtures {
    include!("../tests/repeated_numerics.rs");
    pub fn ragged(
        y: Vec<f64>,
        sizes: &[usize],
        x: Array2<f64>,
        blocks: Vec<Array2<f64>>,
        model: RepeatedModel,
    ) -> fmri_group::Result<PreparedRepeatedModel> {
        prepared_blocks(y, sizes, x, blocks, model)
    }
}
use fmri_group::*;
use ndarray::Array2;
use std::io::{Read, Write};

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let cell = std::env::args().nth(1).unwrap();
    let slope = cell != "ri30";
    let unequal = cell == "unequal_visits";
    let sizes = (0..30)
        .map(|i| if unequal && i % 3 == 0 { 2 } else { 3 })
        .collect::<Vec<_>>();
    let t = sizes
        .iter()
        .flat_map(|&m| (0..m).map(|i| i as f64 - 1.))
        .collect::<Vec<_>>();
    let j = usize::from(slope);
    let x = Array2::from_shape_fn((t.len(), j + 1), |(i, k)| if k == 0 { 1. } else { t[i] });
    let blocks = sizes
        .iter()
        .map(|&m| Array2::from_shape_fn((m, m), |(i, k)| if i == k { 0.3 } else { 0.05 }))
        .collect::<Vec<_>>();
    let model = RepeatedModel {
        random_effects: if slope {
            RandomEffects::InterceptSlope
        } else {
            RandomEffects::Intercept
        },
        residual_variance: if slope {
            ResidualVariance::Estimate
        } else {
            ResidualVariance::FixedZero
        },
        time: slope.then_some(t),
        max_evaluations: 4096,
        ..Default::default()
    };
    let mut bytes = vec![];
    std::io::stdin().read_to_end(&mut bytes)?;
    assert_eq!(bytes.len() % 720, 0);
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    let mut failures = std::collections::BTreeMap::new();
    for row in bytes.chunks_exact(720) {
        let y = row
            .chunks_exact(8)
            .enumerate()
            .filter(|(i, _)| i % 3 < sizes[i / 3])
            .map(|(_, b)| f64::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let plan = fixtures::ragged(y, &sizes, x.clone(), blocks.clone(), model.clone())?;
        let fit = plan.fit_feature(0)?;
        let mut values = [f64::NAN; 10];
        if let Some(e) = fit.estimates {
            let test = if unequal {
                None
            } else {
                Some(plan.balanced_student_t(0)?)
            };
            values = [
                e.beta[j],
                e.beta_covariance[(j, j)].sqrt(),
                e.g[(j, j)],
                e.eta,
                e.objective,
                e.g[(0, 0)],
                e.g[(0, j)],
                test.as_ref().map_or(f64::NAN, |a| a[j].effect),
                test.as_ref().map_or(f64::NAN, |a| a[j].standard_error),
                test.as_ref().map_or(f64::NAN, |a| a[j].p_value),
            ];
        } else {
            *failures
                .entry(format!("{:?}", fit.status))
                .or_insert(0usize) += 1;
        }
        for a in values {
            out.write_all(&a.to_le_bytes())?;
        }
    }
    out.flush()?;
    eprintln!("{}", serde_json::to_string(&failures)?);
    Ok(())
}
