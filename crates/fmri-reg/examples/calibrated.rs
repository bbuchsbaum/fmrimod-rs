//! Evidence runner for evidence/afni-reml/calibrated/study.py.
//! Little-endian time by feature matrices on stdin, generated independently in Python.
use fmri_noise::{
    selected_estimation::{SelectedAr1Estimator, SelectedArEstimator},
    Arma11, GapPolicy, ObservationSelection, Pooling,
};
use fmri_reg::{
    output::calibration::{matched_gls, matched_reml, BootstrapDesign, CalibratedT},
    reml::{RemlDesign, RemlSearch},
    GlsModel, LinearModel,
};
use ndarray::{array, Array2, Axis};
use serde_json::{json, Value};
use std::{
    error::Error,
    io::{self, Read},
    time::Instant,
};

fn read(input: &mut impl Read, n: usize, p: usize) -> io::Result<Array2<f64>> {
    let mut bytes = vec![0; 8 * n * p];
    input.read_exact(&mut bytes)?;
    Ok(Array2::from_shape_fn((n, p), |(i, j)| {
        let k = 8 * (i * p + j);
        f64::from_le_bytes(bytes[k..k + 8].try_into().unwrap())
    }))
}

fn record(t: CalibratedT) -> Value {
    json!([
        t.effect,
        t.model_se,
        t.critical_95,
        t.lower_95,
        t.upper_95,
        t.p_value
    ])
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = std::env::args()
        .nth(1)
        .ok_or("provide a JSON specification")?;
    let spec: Value = serde_json::from_str(&args)?;
    let rows: Vec<usize> = serde_json::from_value(spec["rows"].clone())?;
    let lengths: Vec<usize> = serde_json::from_value(spec["lengths"].clone())?;
    let count = spec["count"].as_u64().ok_or("count")? as usize;
    let n = rows.len();
    let selection = ObservationSelection::new(lengths, rows)?;
    let mut input = io::stdin().lock();
    let x = read(&mut input, n, 3)?;
    let y = read(&mut input, n, count)?;
    let innovations = read(&mut input, n, 1999)?;
    let c = array![[0., 0., 1.]];
    let ols = LinearModel::new(x.view(), 1e-12)?;
    let correction = SelectedAr1Estimator::new(
        x.view(),
        selection.clone(),
        GapPolicy::Preserve,
        Pooling::Global,
        12,
        1e-12,
    )
    .and_then(|cor| SelectedArEstimator::new(cor, 1));
    let design = RemlDesign::new(x.view(), selection.clone(), &[c.view()], None, 1e-12)?;
    let stock = RemlSearch::refined(3, 0.8, 0.8, false)?;
    let prepared = design.prepare_search(&stock, 32 << 20)?;
    let mut shared = Vec::new();
    let mut voxel = Vec::new();
    let (mut gls_time, mut reml_time) = (0., 0.);
    for j in 0..count {
        let training = read(&mut input, n, 64)?;
        let mut block = read(&mut input, n, 40)?;
        block.column_mut(0).assign(&y.column(j));
        let start = Instant::now();
        let fit = || -> Result<Value, Box<dyn Error>> {
            let estimator = correction.as_ref().map_err(|e| e.to_string())?;
            let residual = &training - &x.dot(ols.fit(training.view())?.coefficients());
            let (plan, diag) = estimator.fit(residual.view())?;
            let model = GlsModel::new(x.view(), plan, 1e-12)?;
            let t = matched_gls(&model, c.row(0), block.view())?;
            Ok(json!([record(t), diag.coefficients[0][0]]))
        };
        shared.push(fit().unwrap_or_else(|e| json!(e.to_string())));
        gls_time += start.elapsed().as_secs_f64();
        let start = Instant::now();
        voxel.push(
            matched_reml(&prepared, 0, block.view())
                .map(record)
                .unwrap_or_else(|e| json!(e.to_string())),
        );
        reml_time += start.elapsed().as_secs_f64();
    }
    if input.read(&mut [0])? != 0 {
        return Err("unexpected extra bytes".into());
    }
    let start = Instant::now();
    let mut grid = Vec::new();
    for a in [
        0, 100, 200, 300, 400, 500, 600, 700, 750, 800, 850, 900, 925, 950, 975, 990,
    ] {
        for b in (-800..=800).step_by(200) {
            if a + b >= 0 {
                grid.push(Arma11::new(a as f64 / 1000., b as f64 / 1000.)?);
            }
        }
    }
    let search = RemlSearch::exhaustive(grid)?;
    let bound = BootstrapDesign::new(x.view(), selection, c.row(0), 1e-12)?;
    let mut bank = bound.prepare(&search, 32 << 20, innovations.view())?;
    let mut bootstrap = Vec::new();
    for block in y.axis_chunks_iter(Axis(1), 256) {
        for fit in bank.fit_block(block)? {
            bootstrap.push(match fit {
                Ok((noise, t)) => json!([record(t), noise.ar(), noise.ma()]),
                Err(e) => json!(e.to_string()),
            });
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    println!(
        "{}",
        json!({"shared":shared,"voxel":voxel,"bootstrap":bootstrap,
        "seconds":[gls_time,reml_time,elapsed],"pairs":bank.cached_pairs()})
    );
    Ok(())
}
