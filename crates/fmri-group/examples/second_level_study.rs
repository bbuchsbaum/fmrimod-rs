//! File bridge for synthetic second-level comparisons. One column per draw.
#[path = "../tests/common/mod.rs"]
mod common;
use fmri_group::*;
use ndarray::Array2;
use serde_json::Value;
use std::{
    fs,
    io::{BufWriter, Write},
    time::Instant,
};

fn data(name: &str, rows: usize, cols: usize) -> Array2<f64> {
    let bytes = fs::read(name).unwrap();
    assert_eq!(bytes.len(), rows * cols * 8);
    Array2::from_shape_vec(
        (rows, cols),
        bytes
            .chunks_exact(8)
            .map(|x| f64::from_le_bytes(x.try_into().unwrap()))
            .collect(),
    )
    .unwrap()
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let input: Value = serde_json::from_slice(&fs::read("layout.json").unwrap()).unwrap();
    let n = input["n"].as_u64().unwrap() as usize;
    let k = input["features"].as_u64().unwrap() as usize;
    let c: Vec<f64> = serde_json::from_value(input["contrast"].clone()).unwrap();
    let cohort = common::cohort(data("y.bin", n, k), Some(data("v.bin", n, k)));
    let design = GroupDesign::new(
        cohort.frame().observations().ids().to_vec(),
        (0..c.len()).map(|j| format!("x{j}")).collect(),
        data("x.bin", n, c.len()),
    )
    .unwrap();
    let terms = design
        .columns()
        .iter()
        .zip(c)
        .map(|(s, w)| (s.as_str(), w))
        .collect::<Vec<_>>();
    let con = GroupContrast::named("target", &design, &terms).unwrap();
    for name in args {
        let (method, policy) = name.split_once('-').unwrap();
        let options = MetaRegressionOptions {
            heterogeneity: match method {
                "PM" => HeterogeneityEstimator::PauleMandel,
                "REML" => HeterogeneityEstimator::Reml,
                "DL" => HeterogeneityEstimator::DerSimonianLaird,
                "FE" => HeterogeneityEstimator::CommonEffect,
                _ => panic!("unknown estimator"),
            },
            inference: match policy {
                "mKH" => MetaInference::ModifiedKnappHartung,
                "z" => MetaInference::Normal,
                _ => panic!("unknown inference"),
            },
            ..Default::default()
        };
        let spec = MetaOutputSpec {
            contrasts: vec![con.clone()],
            uncertainty: MetaUncertainty::Marginal,
            p_values: true,
            confidence_level: Some(0.95),
        };
        let mut plan = PreparedMetaRegression::new(&design, spec, options).unwrap();
        let mut records = Vec::with_capacity(k);
        let mut failures = std::collections::BTreeMap::new();
        let start = Instant::now();
        let receipt = plan
            .fit(&cohort, |b| {
                assert_eq!(b.start, records.len());
                for f in b.features {
                    if let (Some(e), Some(h)) = (f.estimates, f.diagnostics) {
                        let limits = e.confidence_intervals.unwrap()[0];
                        records.push([
                            e.effects[0],
                            e.standard_errors.unwrap()[0],
                            e.statistics.unwrap()[0],
                            e.p_values.unwrap()[0],
                            limits[0],
                            limits[1],
                            h.tau_squared,
                            h.q_final,
                            h.evaluations as f64,
                        ]);
                    } else {
                        *failures.entry(format!("{:?}", f.status)).or_insert(0usize) += 1;
                        records.push([f64::NAN; 9]);
                    }
                }
                Ok(())
            })
            .unwrap();
        let seconds = start.elapsed().as_secs_f64();
        assert_eq!(records.len(), k);
        let mut file = BufWriter::new(fs::File::create(format!("{name}.bin")).unwrap());
        for row in records {
            for x in row {
                file.write_all(&x.to_le_bytes()).unwrap();
            }
        }
        file.flush().unwrap();
        println!(
            "{}",
            serde_json::json!({"method":name,"seconds":seconds,"failures":failures,
            "evaluations":receipt.weighted_evaluations,"workspace":receipt.run.numeric_working_bytes})
        );
    }
}
