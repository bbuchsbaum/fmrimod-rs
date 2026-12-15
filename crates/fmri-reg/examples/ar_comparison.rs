//! Matched comparison runner. Read a JSON header from argv, then a common
//! design (row-major f64), voxel coordinates (i32 triples), and repeated
//! target indices (u64) and time-by-voxel images (row-major f32). All little
//! endian. No simulated labels, contrasts by regime, or truth enter here.
//! Each output row is effect, SE, df, ACF at lags 1..L. Failed rows are NaNs.
use fmri_noise::{GapPolicy, ObservationSelection};
use fmri_reg::{
    components::{FastDesign, FastOptions},
    local_spectrum::{LocalSpectrum, Neighborhoods, SpectrumOptions},
    reml::{PreparedReml, RemlDesign, RemlSearch, RemlVoxel},
    spatial::{SpatialAr, VoxelGrid},
    temporal::TemporalDesign,
    FitError, Result, TContrast,
};
use ndarray::{s, Array1, Array2, ArrayView2, Axis};
use serde_json::{json, Value};
use std::{
    error::Error,
    io::{self, Read, Write},
    time::Instant,
};

fn bytes<const N: usize>(source: &mut impl Read, n: usize) -> io::Result<Vec<[u8; N]>> {
    let mut b = vec![0; n * N];
    source.read_exact(&mut b)?;
    Ok(b.chunks_exact(N).map(|x| x.try_into().unwrap()).collect())
}

fn fill(row: &mut [f64], test: &TContrast, j: usize, rho: &[f64]) {
    row[0] = test.effect[j];
    row[1] = test.standard_error[j];
    row[2] = test.df as f64;
    let size = row.len();
    row[3..].copy_from_slice(&rho[1..size - 2]);
}

fn local_ar(
    ar: &SpatialAr,
    y: ArrayView2<'_, f64>,
    ids: &[usize],
    c: &Array1<f64>,
    graph: Option<&[Vec<(usize, f64)>]>,
    out: &mut Array2<f64>,
) -> Result<usize> {
    let field = ar.prepare(y)?;
    let mut shrunk = 0;
    for (mut row, &id) in out.rows_mut().into_iter().zip(ids) {
        let own = [(id, 1.)];
        let w = graph.map(|g| g[id].as_slice()).unwrap_or(&own);
        if let Ok(fit) = field.estimate(w) {
            if fit.retained_fraction() < 1. - 1e-12 {
                shrunk += 1;
            }
            let rho = fit.autocorrelation(row.len() - 3);
            if let Ok(test) = fit.t_contrast(y.slice(s![.., id..=id]), c.view()) {
                fill(row.as_slice_mut().unwrap(), &test, 0, &rho);
            }
        }
    }
    Ok(shrunk)
}

fn reml(
    prepared: &PreparedReml<'_>,
    y: ArrayView2<'_, f64>,
    out: &mut Array2<f64>,
) -> Result<usize> {
    let fit = prepared.fit_block(y)?;
    for (mut row, item) in out.rows_mut().into_iter().zip(fit.voxels) {
        if let RemlVoxel::Fit { noise, tests, .. } = item {
            let (a, b) = (noise.ar(), noise.ma());
            row[0] = tests[0].effects[0];
            row[1] = tests[0].standard_errors[0];
            row[2] = fit.residual_df as f64;
            row[3] = (a + b) * (1. + a * b) / (1. + 2. * a * b + b * b);
            for k in 4..row.len() {
                row[k] = row[k - 1] * a;
            }
        }
    }
    Ok(fit.candidate_evaluations)
}

fn fast(
    model: &FastDesign,
    map: ArrayView2<'_, f64>,
    targets: ArrayView2<'_, f64>,
    c: &Array1<f64>,
    out: &mut Array2<f64>,
) -> Result<usize> {
    let fit = model.estimate(map, FastOptions::default())?;
    let test = model.design().t_contrast(fit.plan(), targets, c.view())?;
    let a = fit.plan().correlation();
    let rho = a.row(0);
    for (j, mut row) in out.rows_mut().into_iter().enumerate() {
        fill(
            row.as_slice_mut().unwrap(),
            &test,
            j,
            rho.as_slice().unwrap(),
        );
    }
    Ok(fit.objective.len() - 1)
}

fn spectral(
    model: &LocalSpectrum,
    y: ArrayView2<'_, f64>,
    ids: &[usize],
    c: &Array1<f64>,
    graph: &Neighborhoods,
    settings: SpectrumOptions,
    out: &mut Array2<f64>,
) -> Result<usize> {
    let field = model.estimate(y, graph, settings)?;
    for (mut row, &id) in out.rows_mut().into_iter().zip(ids) {
        let rho = field.autocorrelation(id)?;
        if let Ok(test) = field.t_contrast(id, y.slice(s![.., id..=id]), c.view()) {
            fill(
                row.as_slice_mut().unwrap(),
                &test,
                0,
                rho.as_slice().unwrap(),
            );
        }
    }
    Ok(field.shapes().nrows())
}

fn main() -> std::result::Result<(), Box<dyn Error>> {
    let spec: Value = serde_json::from_str(&std::env::args().nth(1).ok_or("missing settings")?)?;
    let size = |k: &str| spec[k].as_u64().unwrap() as usize;
    let (n, p, v, t, l) = (
        size("n"),
        size("p"),
        size("voxels"),
        size("targets"),
        size("lags"),
    );
    let tr = spec["tr"].as_f64().ok_or("TR")?;
    let spacing = serde_json::from_value(spec["spacing"].clone())?;
    let methods: Vec<String> = serde_json::from_value(spec["methods"].clone())?;
    if n <= p || p == 0 || t == 0 || t > v || l == 0 || l >= n || methods.is_empty() {
        return Err("invalid dimensions".into());
    }
    let mut input = io::stdin().lock();
    let mut output = io::BufWriter::new(io::stdout().lock());
    let x = Array2::from_shape_vec(
        (n, p),
        bytes(&mut input, n * p)?
            .into_iter()
            .map(f64::from_le_bytes)
            .collect(),
    )?;
    let ijk: Vec<_> = bytes(&mut input, 3 * v)?
        .into_iter()
        .map(i32::from_le_bytes)
        .collect();
    let sites = ijk.chunks_exact(3).map(|a| [a[0], a[1], a[2]]).collect();
    let mut c = Array1::<f64>::zeros(p);
    c[p - 1] = 1.;
    let start = Instant::now();
    let grid = VoxelGrid::new(sites, spacing)?;
    let graph = (0..v)
        .map(|i| grid.gaussian(i, 2.4 * (8. * std::f64::consts::LN_2).sqrt(), 6.48))
        .collect::<Result<Vec<_>>>()?;
    let neighbors = Neighborhoods::new(graph.clone())?;
    let independent = Neighborhoods::new(vec![vec![]; v])?;
    let selection = ObservationSelection::new(vec![n], (0..n).collect())?;
    let d = TemporalDesign::new(x.view(), selection.clone(), 1e-12)?;
    let requested = |names: &[&str]| methods.iter().any(|s| names.contains(&s.as_str()));
    let correction_lag = ((32. / tr).round() as usize).clamp(8, 18);
    let ar1 = requested(&["local-AR1"])
        .then(|| SpatialAr::new(d.clone(), GapPolicy::Preserve, 1, correction_lag))
        .transpose()?;
    let ar6 = requested(&["local-AR6", "voxel-AR6"])
        .then(|| SpatialAr::new(d.clone(), GapPolicy::Preserve, 6, correction_lag))
        .transpose()?;
    let shared = requested(&["FAST-Rust"])
        .then(|| FastDesign::new(d.clone(), tr))
        .transpose()?;
    let local = requested(&["adaptive", "nonspatial", "library", "shared-shape"])
        .then(|| LocalSpectrum::new(d, tr))
        .transpose()?;
    let rd = RemlDesign::new(
        x.view(),
        selection,
        &[c.view().insert_axis(Axis(0))],
        None,
        1e-12,
    )?;
    let stock = RemlSearch::refined(3, 0.8, 0.8, false)?;
    let wider = RemlSearch::refined(4, 0.98, 0.90, true)?;
    let standard = requested(&["REML"])
        .then(|| rd.prepare_search(&stock, 32 << 20))
        .transpose()?;
    let wide = requested(&["REML-wide"])
        .then(|| rd.prepare_search(&wider, 96 << 20))
        .transpose()?;
    eprintln!(
        "{}",
        json!({"setup_s":start.elapsed().as_secs_f64(),"threads":1,
                           "backend":format!("{:?}",fmri_reg::MatrixBackend::default())})
    );
    for m in 0..size("maps") {
        let ids: Vec<_> = bytes(&mut input, t)?
            .into_iter()
            .map(|z| u64::from_le_bytes(z) as usize)
            .collect();
        if ids.iter().any(|&i| i >= v) {
            return Err("invalid ID".into());
        }
        let data = bytes(&mut input, n * v)?;
        let map = Array2::from_shape_vec(
            (n, v),
            data.into_iter()
                .map(|x| f32::from_le_bytes(x) as f64)
                .collect(),
        )?;
        let y = map.view();
        let target = y.select(Axis(1), &ids);
        let mut report = serde_json::Map::new();
        for key in &methods {
            let begin = Instant::now();
            let mut out = Array2::<f64>::from_elem((t, 3 + l), f64::NAN);
            let result = match key.as_str() {
                "REML" => reml(standard.as_ref().unwrap(), target.view(), &mut out),
                "REML-wide" => reml(wide.as_ref().unwrap(), target.view(), &mut out),
                "FAST-Rust" => fast(shared.as_ref().unwrap(), y, target.view(), &c, &mut out),
                "local-AR1" => local_ar(ar1.as_ref().unwrap(), y, &ids, &c, Some(&graph), &mut out),
                "local-AR6" => local_ar(ar6.as_ref().unwrap(), y, &ids, &c, Some(&graph), &mut out),
                "voxel-AR6" => local_ar(ar6.as_ref().unwrap(), y, &ids, &c, None, &mut out),
                "adaptive" | "nonspatial" | "library" | "shared-shape" => {
                    let mut settings = SpectrumOptions::default();
                    let mut g = &neighbors;
                    match key.as_str() {
                        "nonspatial" => g = &independent,
                        "library" => settings.correct_short_lags = false,
                        "shared-shape" => settings.components = 1,
                        _ => {}
                    }
                    spectral(local.as_ref().unwrap(), y, &ids, &c, g, settings, &mut out)
                }
                _ => return Err(FitError::Invalid("unknown comparison method").into()),
            };
            let elapsed = begin.elapsed().as_secs_f64();
            if result.is_err() {
                out.fill(f64::NAN);
            }
            let failures = out
                .rows()
                .into_iter()
                .filter(|r| r.iter().any(|x| !x.is_finite()))
                .count();
            report.insert(key.clone(),json!({"seconds":elapsed,"diagnostic":result.as_ref().ok(),
                                  "failures":failures,"error":result.as_ref().err().map(|e|e.to_string())}));
            for &x in &out {
                output.write_all(&x.to_le_bytes())?;
            }
        }
        output.flush()?;
        eprintln!("{}", json!({"map":m,"methods":report}));
    }
    let mut extra = [0u8; 1];
    if input.read(&mut extra)? != 0 {
        return Err("extra input".into());
    }
    Ok(())
}
