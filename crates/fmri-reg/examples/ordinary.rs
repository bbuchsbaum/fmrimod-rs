//! Binary evidence runner for evidence/ordinary-inference. JSON configuration
//! on argv, then X, contrast, innovations and feature-major target vectors as
//! little-endian f64. Stream eight f64 values per attempted feature on stdout.
//! Emit calibration and timing information separately on stderr.
use fmri_noise::{Arma11, ObservationSelection};
use fmri_reg::{
    output::ordinary::{arma_grid, DirectionalDesign, PreparedDirectional},
    reml::{PreparedReml, RemlDesign, RemlSearch, RemlVoxel},
    FitError, MatrixBackend, Result,
};
use ndarray::Array2;
use serde_json::{json, Value};
use std::{
    error::Error,
    io::{self, Read, Write},
    time::{Duration, Instant},
};

fn read(input: &mut impl Read, n: usize, p: usize, transposed: bool) -> io::Result<Array2<f64>> {
    let mut buf = vec![0; 8 * n * p];
    input.read_exact(&mut buf)?;
    Ok(Array2::from_shape_fn((n, p), |(i, j)| {
        let index = if transposed { j * n + i } else { i * p + j };
        let k = index * 8;
        f64::from_le_bytes(buf[k..k + 8].try_into().unwrap())
    }))
}

type Item = [f64; 8];

fn invalid(exact: bool) -> Item {
    let mut row = [f64::NAN; 8];
    row[7] = if exact { 1. } else { 2. };
    row
}

enum Runner<'a> {
    Selected(PreparedDirectional<'a>),
    Baseline(PreparedReml<'a>),
}

impl Runner<'_> {
    fn block(&self, y: &Array2<f64>) -> Result<Vec<Item>> {
        Ok(match self {
            Self::Selected(prepared) => prepared
                .fit_block(y.view())?
                .into_iter()
                .map(|item| match item {
                    Ok(t) => [
                        t.effect,
                        t.model_se,
                        t.adjusted_se,
                        t.half_widths[0],
                        t.half_widths[1],
                        t.half_widths[2],
                        t.noise.ar(),
                        t.noise.ma(),
                    ],
                    Err(e) => invalid(matches!(e, FitError::DegenerateVariance)),
                })
                .collect(),
            Self::Baseline(prepared) => prepared
                .fit_block(y.view())?
                .voxels
                .into_iter()
                .map(|voxel| match voxel {
                    RemlVoxel::Fit { tests, noise, .. } => [
                        tests[0].effects[0],
                        tests[0].standard_errors[0],
                        tests[0].standard_errors[0],
                        0.,
                        0.,
                        0.,
                        noise.ar(),
                        noise.ma(),
                    ],
                    RemlVoxel::ExactFit { .. } => invalid(true),
                    RemlVoxel::Invalid => invalid(false),
                })
                .collect(),
        })
    }
}

fn main() -> std::result::Result<(), Box<dyn Error>> {
    let spec: Value = serde_json::from_str(&std::env::args().nth(1).ok_or("spec")?)?;
    let rows: Vec<usize> = serde_json::from_value(spec["rows"].clone())?;
    let lengths = serde_json::from_value(spec["lengths"].clone())?;
    let n = rows.len();
    let selection = ObservationSelection::new(lengths, rows)?;
    let p = spec["p"].as_u64().ok_or("columns")? as usize;
    let draws = spec["draws"].as_u64().ok_or("draws")? as usize;
    let count = spec["count"].as_u64().ok_or("count")? as usize;
    let block = spec["block"].as_u64().unwrap_or(256) as usize;
    let workers = spec["workers"].as_u64().unwrap_or(1) as usize;
    let cache = spec["cache"].as_u64().unwrap_or(32 << 20) as usize;
    if block == 0 || workers == 0 || workers > 256 {
        return Err("invalid execution settings".into());
    }
    let backend = match spec["backend"].as_str() {
        Some("portable") => MatrixBackend::Portable,
        #[cfg(all(feature = "accelerate", target_os = "macos"))]
        Some("accelerate") => MatrixBackend::Accelerate,
        None => MatrixBackend::default(),
        _ => return Err("unsupported backend".into()),
    };
    let grid = match spec["grid"].as_array() {
        Some(values) => values
            .iter()
            .map(|v| {
                Ok(Arma11::new(
                    v[0].as_f64().ok_or("ar")?,
                    v[1].as_f64().ok_or("ma")?,
                )?)
            })
            .collect::<std::result::Result<Vec<_>, Box<dyn Error>>>()?,
        None => arma_grid()?,
    };
    let mut input = io::stdin().lock();
    let mut output = io::BufWriter::new(io::stdout().lock());
    let x = read(&mut input, n, p, false)?;
    let c = read(&mut input, 1, p, false)?;
    let z = read(&mut input, n, draws, false)?;
    let start = Instant::now();
    let (adjusted, base, search);
    let (runner, df, diagnostics, calibration, cached) = if draws > 0 {
        adjusted = DirectionalDesign::new(x.view(), selection, c.row(0), 1e-12, grid)?
            .with_backend(backend);
        let prepared = adjusted.prepare(z.view(), cache, workers)?;
        let diag = prepared.diagnostics();
        let details = json!({"projected_gradient":diag.projected_gradient,"iterations":diag.iterations,"nesting_repairs":diag.nesting_repairs});
        let table: Vec<Value> = prepared
            .calibrations()
            .iter()
            .map(|s| {
                json!([
                    s.noise.ar(),
                    s.noise.ma(),
                    s.se_factor,
                    s.critical,
                    s.simulated_rejection,
                    s.simulated_mean_se_over_sd
                ])
            })
            .collect();
        let bytes = prepared.cached_numeric_bytes();
        (
            Runner::Selected(prepared),
            adjusted.residual_df(),
            details,
            table,
            bytes,
        )
    } else {
        base =
            RemlDesign::new(x.view(), selection, &[c.view()], None, 1e-12)?.with_backend(backend);
        search = RemlSearch::exhaustive(grid)?;
        let prepared = base.prepare_search(&search, cache)?;
        let bytes = prepared.cached_numeric_bytes();
        (
            Runner::Baseline(prepared),
            base.residual_df(),
            Value::Null,
            vec![],
            bytes,
        )
    };
    let setup = start.elapsed();
    let mut fitting = Duration::ZERO;
    let mut remaining = count;
    while remaining > 0 {
        let mut blocks = vec![];
        while remaining > 0 && blocks.len() < workers {
            let num = remaining.min(block);
            blocks.push(read(&mut input, n, num, true)?);
            remaining -= num;
        }
        let t = Instant::now();
        let result = std::thread::scope(|scope| -> Result<Vec<Vec<Item>>> {
            let handles = blocks
                .iter()
                .map(|y| scope.spawn(|| runner.block(y)))
                .collect::<Vec<_>>();
            handles
                .into_iter()
                .map(|h| h.join().expect("worker failed"))
                .collect()
        })?;
        fitting += t.elapsed();
        for row in result.into_iter().flatten() {
            for value in row {
                output.write_all(&value.to_le_bytes())?;
            }
        }
    }
    if input.read(&mut [0])? != 0 {
        return Err("extra input".into());
    }
    output.flush()?;
    eprintln!(
        "{}",
        json!({"residual_df":df,"backend":format!("{backend:?}"),"workers":workers,
        "cached_bytes":cached,"diagnostics":diagnostics,"calibration":calibration,
        "setup":setup.as_secs_f64(),"fitting":fitting.as_secs_f64(),"total":start.elapsed().as_secs_f64()})
    );
    Ok(())
}
