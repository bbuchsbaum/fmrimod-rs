//! Small independent-provider runner for evidence/afni-reml/afni_baseline.py.
use fmri_noise::{Arma11, ObservationSelection};
use fmri_reg::reml::{RemlDesign, RemlSearch, RemlVoxel};
use ndarray::{s, Array2};
use serde_json::{json, Value};
use std::{
    error::Error,
    fs,
    io::{BufWriter, Write},
    time::Instant,
};

fn matrix(value: &Value) -> Array2<f64> {
    let rows = value.as_array().expect("matrix rows");
    Array2::from_shape_fn((rows.len(), rows[0].as_array().unwrap().len()), |(i, j)| {
        rows[i][j].as_f64().unwrap()
    })
}

fn indices(value: &Value) -> Vec<usize> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect()
}

fn shared_ar(
    x: &Array2<f64>,
    y: &Array2<f64>,
    selection: ObservationSelection,
    contrast: &Array2<f64>,
    targets: usize,
) -> Result<(), Box<dyn Error>> {
    use fmri_noise::{GapPolicy, Pooling};
    use fmri_reg::selected_estimation::{estimate_selected_ar, SelectedArOptions};
    if targets == 0 || targets >= y.ncols() || contrast.nrows() != 1 {
        return Err(
            "shared AR comparison needs a t contrast and independent noise features".into(),
        );
    }
    let n = selection.original_observations();
    let mut original_x = Array2::zeros((n, x.ncols()));
    let mut noise = Array2::zeros((n, y.ncols() - targets));
    for (i, &row) in selection.retained_indices().iter().enumerate() {
        original_x.row_mut(row).assign(&x.row(i));
        noise.row_mut(row).assign(&y.slice(s![i, targets..]));
    }
    let fit = estimate_selected_ar(
        original_x.view(),
        noise.view(),
        SelectedArOptions {
            selection,
            gaps: GapPolicy::Preserve,
            pooling: Pooling::Global,
            order: 1,
            max_lag: 12,
            relative_tolerance: 1e-12,
        },
    )?;
    let a = fit.diagnostics.coefficients[0][0];
    let contrast = fit
        .model
        .fit(y.slice(s![.., ..targets]))?
        .t_contrast(contrast.row(0))?;
    let voxels: Vec<_> = (0..targets)
        .map(|j| {
            json!({
                "a": a, "b": 0.,
                "tests": [{ "effect": [contrast.effect[j]], "se": [contrast.standard_error[j]] }],
            })
        })
        .collect();
    println!("{}", json!({"voxels": voxels, "df": contrast.df}));
    Ok(())
}

// A new independent 64-column panel for each target. Cache only quantities
// determined by the design and lag policy, never the estimated coefficients.
fn redraw(
    x: &Array2<f64>,
    y: &Array2<f64>,
    selection: ObservationSelection,
    contrast: &Array2<f64>,
    path: &str,
) -> Result<(), Box<dyn Error>> {
    use fmri_noise::{
        selected_estimation::{SelectedAr1Estimator, SelectedArEstimator},
        GapPolicy, Pooling,
    };
    use fmri_reg::{GlsModel, LinearModel};
    use std::io::Read;
    let ols = LinearModel::new(x.view(), 1e-12)?;
    let correction = SelectedAr1Estimator::new(
        x.view(),
        selection,
        GapPolicy::Preserve,
        Pooling::Global,
        12,
        1e-12,
    )
    .and_then(|c| SelectedArEstimator::new(c, 1));
    let mut input = fs::File::open(path)?;
    let mut bytes = vec![0; 4 * x.nrows() * 64];
    if input.metadata()?.len() != (bytes.len() * y.ncols()) as u64 {
        return Err("representative panel file length".into());
    }
    let mut panel = Array2::zeros((x.nrows(), 64));
    let mut voxels = Vec::with_capacity(y.ncols());
    for j in 0..y.ncols() {
        input.read_exact(&mut bytes)?;
        for (value, b) in panel.iter_mut().zip(bytes.chunks_exact(4)) {
            *value = f32::from_le_bytes(b.try_into()?) as f64;
        }
        let fit = || -> Result<Value, Box<dyn Error>> {
            let estimator = correction.as_ref().map_err(|e| e.to_string())?;
            let residual = &panel - &x.dot(ols.fit(panel.view())?.coefficients());
            let (plan, diag) = estimator.fit(residual.view())?;
            let model = GlsModel::new(x.view(), plan, 1e-12)?;
            let test = model.t_contrast(y.slice(s![.., j..j + 1]), contrast.row(0))?;
            Ok(json!({"a":diag.coefficients[0][0],"b":0.,
                "tests":[{"effect":[test.effect[0]],"se":[test.standard_error[0]]}]}))
        };
        voxels.push(fit().unwrap_or_else(|e| json!({"status":e.to_string()})));
    }
    println!("{}", json!({"voxels":voxels}));
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("usage: afni_reml CASE.json")?;
    let f: Value = serde_json::from_slice(&fs::read(path)?)?;
    let x = matrix(&f["x"]);
    let y = if let Some(path) = f["y_f32le"].as_str() {
        let bytes = fs::read(path)?;
        if bytes.len() % 4 != 0 {
            return Err("bad f32 signal file length".into());
        }
        let values = bytes
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()) as f64)
            .collect();
        Array2::from_shape_vec(
            (
                x.nrows(),
                f["features"].as_u64().ok_or("missing feature count")? as usize,
            ),
            values,
        )?
    } else {
        matrix(&f["y"])
    };
    let contrasts: Vec<_> = f["contrasts"]
        .as_array()
        .unwrap()
        .iter()
        .map(matrix)
        .collect();
    let views: Vec<_> = contrasts.iter().map(|m| m.view()).collect();
    let selection = ObservationSelection::new(indices(&f["run_lengths"]), indices(&f["rows"]))?;
    let mode = f["mode"].as_str().ok_or("missing comparison mode")?;
    if mode == "redraw" {
        return redraw(
            &x,
            &y,
            selection,
            contrasts.first().ok_or("missing contrast")?,
            f["panels"]
                .as_str()
                .ok_or("missing representative panels")?,
        );
    }
    if mode == "shared_ar" {
        let targets = f["target_features"]
            .as_u64()
            .ok_or("missing target count")? as usize;
        return shared_ar(
            &x,
            &y,
            selection,
            contrasts.first().ok_or("missing t contrast")?,
            targets,
        );
    }
    let start = Instant::now();
    let model = RemlDesign::new(
        x.view(),
        selection,
        &views,
        Some(&indices(&f["baseline"])),
        1e-12,
    )?;

    let grid = f["grid"].as_u64().unwrap_or(3) as u32;
    let search = match mode {
        "ols" => RemlSearch::exhaustive([Arma11::new(0., 0.)?])?,
        "fixed" => RemlSearch::exhaustive([Arma11::new(0.75, 0.25)?])?.with_afni_cutoff(0.0001)?,
        "adaptive" => RemlSearch::refined(grid, 0.8, 0.8, false)?.with_afni_cutoff(0.0001)?,
        "expanded" => RemlSearch::refined(grid, 0.96, 0.96, false)?,
        "exact" => RemlSearch::refined(grid, 0.8, 0.8, false)?,
        _ => return Err("unknown comparison mode".into()),
    };
    let prepare_search =
        model.prepare_search(&search, f["cache_bytes"].as_u64().unwrap_or(0) as usize)?;
    let preparation = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let width = f["block_features"]
        .as_u64()
        .map_or(y.ncols(), |v| v as usize);
    let workers = f["workers"].as_u64().unwrap_or(1) as usize;
    if width == 0 || workers == 0 {
        return Err("positive block features and workers required".into());
    }
    let blocks = y.ncols().div_ceil(width);
    let fit_blocks = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for worker in 0..workers.min(blocks) {
            let (prepared, y) = (&prepare_search, &y);
            handles.push(scope.spawn(move || -> fmri_reg::Result<Vec<_>> {
                let mut workspace = prepared.workspace(width.min(y.ncols()))?;
                (worker..blocks)
                    .step_by(workers)
                    .map(|i| {
                        let start = i * width;
                        let end = start.saturating_add(width).min(y.ncols());
                        prepared
                            .fit_block_with_workspace(y.slice(s![.., start..end]), &mut workspace)
                            .map(|fit| (i, fit))
                    })
                    .collect()
            }));
        }
        let mut fits = Vec::with_capacity(blocks);
        for handle in handles {
            fits.extend(handle.join().expect("benchmark worker panicked")?);
        }
        fits.sort_unstable_by_key(|(index, _)| *index);
        Ok::<_, fmri_reg::FitError>(fits)
    })?;
    let first = &fit_blocks.first().ok_or("no benchmark features")?.1;
    let (df, full_df) = (first.residual_df, first.full_f_numerator_df);
    let preparations: usize = fit_blocks
        .iter()
        .map(|(_, f)| f.candidate_preparations)
        .sum();
    let evaluations: usize = fit_blocks
        .iter()
        .map(|(_, f)| f.candidate_evaluations)
        .sum();
    let fit_seconds = start.elapsed().as_secs_f64();
    let summary = json!({
        "df": df, "full_df": full_df,
        "preparations": preparations, "evaluations": evaluations,
        "cached_factors": prepare_search.cached_factors(),
        "cached_bytes": prepare_search.cached_numeric_bytes(),
        "preparation_seconds": preparation, "fit_seconds": fit_seconds,
    });
    let mut output = BufWriter::new(std::io::stdout().lock());
    let header = summary.to_string();
    write!(output, "{},\"voxels\":[", &header[..header.len() - 1])?;
    for (i, v) in fit_blocks
        .into_iter()
        .flat_map(|(_, f)| f.voxels)
        .enumerate()
    {
        if i != 0 {
            write!(output, ",")?;
        }
        let voxel = match v {
            RemlVoxel::Fit {
                noise,
                coefficients,
                variance,
                objective,
                tests,
                full_f,
            } => json!({
                "a": noise.ar(), "b": noise.ma(), "beta": coefficients, "variance": variance,
                "objective": objective, "full_f": full_f,
                "tests": tests.iter().map(|t| json!({
                    "effect": t.effects, "se": t.standard_errors, "t": t.t,
                    "f": t.f, "df": t.numerator_df,
                })).collect::<Vec<_>>(),
            }),
            RemlVoxel::ExactFit { coefficients } => {
                json!({ "status": "exact", "beta": coefficients })
            }
            RemlVoxel::Invalid => json!({ "status": "invalid" }),
        };
        serde_json::to_writer(&mut output, &voxel)?;
    }
    output.write_all(b"]}\n")?;
    output.flush()?;
    Ok(())
}
