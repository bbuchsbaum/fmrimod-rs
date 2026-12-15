//! Research driver for evidence/ar-comparison/selection.py. The input header
//! is one JSON line, followed by one or more little-endian float32 images.
use fmri_noise::ObservationSelection;
use fmrimod::pooling::{Pooling, PoolingDecision, PoolingPlan};
use ndarray::{Array1, Array2};
use serde_json::{json, Value};
use std::error::Error;
use std::io::{self, BufRead, Read};

fn report(decision: PoolingDecision) -> Value {
    let label = match decision.selected {
        Pooling::Adaptive => "adaptive",
        Pooling::LocalAr6 => "local-AR6",
        Pooling::Nonspatial => "nonspatial",
    };
    json!({"selected":label,"loss":decision.loss,"common":decision.common,"requested":decision.requested})
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut input = io::stdin().lock();
    let mut line = String::new();
    input.read_line(&mut line)?;
    let mut h: Value = serde_json::from_str(&line)?;
    // Keep the exact binary64 design of the external provider packet.
    let x: Vec<Vec<u64>> = serde_json::from_value(h["x_bits"].take())?;
    let sites: Vec<[i32; 3]> = serde_json::from_value(h["sites"].take())?;
    let spacing = serde_json::from_value(h["spacing"].take())?;
    let tr = h["tr"].as_f64().ok_or("missing repetition time")?;
    let maps = h["maps"].as_u64().ok_or("missing image count")?;
    let ids: Vec<usize> = serde_json::from_value(h["assessment"].take())?;
    let targets: Vec<usize> = serde_json::from_value(h["check"].take())?;
    let n = x.len();
    let p = x.first().ok_or("empty design")?.len();
    let v = sites.len();
    if p == 0 || x.iter().any(|r| r.len() != p) || maps == 0 {
        return Err("invalid design or image count".into());
    }
    let x = Array2::from_shape_vec(
        (n, p),
        x.into_iter().flatten().map(f64::from_bits).collect(),
    )?;
    let mut c = Array1::zeros(p);
    c[p - 1] = 1.;
    let sel = ObservationSelection::new(vec![n], (0..n).collect())?;
    let plan = PoolingPlan::new(x.view(), sel, tr, sites, spacing)?;
    let mut bytes = vec![0u8; n * v * 4];
    for _ in 0..maps {
        input.read_exact(&mut bytes)?;
        let y = Array2::from_shape_vec(
            (n, v),
            bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64)
                .collect(),
        )?;
        let out = if targets.is_empty() {
            match plan.choose(y.view(), &ids) {
                Ok(decision) => report(decision),
                Err(err) => json!({"error":err.to_string()}),
            }
        } else {
            let fit = plan.fit(y.view(), &ids)?;
            let mut out = report(fit.decision());
            let mut checks = Vec::new();
            for &j in &targets {
                let test = fit.t_contrast(j, c.view())?;
                checks.push(json!({"voxel":j,"rho":fit.autocorrelation(j)?.to_vec(),
                     "ar":fit.predictor6(j)?,"effect":test.effect[0],"se":test.standard_error[0],"df":test.df}));
            }
            out["checks"] = Value::Array(checks);
            out
        };
        println!("{out}");
    }
    if input.read(&mut [0u8; 1])? != 0 {
        return Err("unexpected image bytes".into());
    }
    Ok(())
}
