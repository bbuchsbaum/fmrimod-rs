//! Ordered file reader and non-retaining sink for the matched AFNI benchmark.
use fmri_data::{ExecutionContext, MemoryBudget, ObservationId, SourceSpec};
use fmri_noise::ObservationSelection;
use fmri_reg::{
    dataset::BlockOptions,
    reml::{BoundReml, RemlSearch, RemlVoxel},
    FitError,
};
use ndarray::Array2;
use serde_json::{json, Value};
use std::{
    error::Error,
    fs,
    io::{BufWriter, Write},
    time::Instant,
};

fn main() -> Result<(), Box<dyn Error>> {
    let case: Value = serde_json::from_slice(&fs::read("case.json")?)?;
    let number = |key: &str| case[key].as_u64().unwrap() as usize;
    let indices = |key: &str| {
        case[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect()
    };
    let matrix = |v: &Value| {
        let rows = v.as_array().unwrap();
        Array2::from_shape_fn((rows.len(), rows[0].as_array().unwrap().len()), |(i, j)| {
            rows[i][j].as_f64().unwrap()
        })
    };
    if case["mode"] != "adaptive" {
        return Err("requires adaptive case".into());
    }
    let selection = ObservationSelection::new(indices("run_lengths"), indices("rows"))?;
    let n = selection.original_observations();
    let ids = (0..n)
        .map(|i| ObservationId::new(i.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let x = matrix(&case["x"]);
    let mut original = Array2::zeros((n, x.ncols()));
    for (i, &row) in selection.retained_indices().iter().enumerate() {
        original.row_mut(row).assign(&x.row(i));
    }
    let contrasts: Vec<_> = case["contrasts"]
        .as_array()
        .unwrap()
        .iter()
        .map(matrix)
        .collect();
    let views: Vec<_> = contrasts.iter().map(|c| c.view()).collect();
    let source = SourceSpec::feature_major_f64_file("original.f64", [n, number("features")])?;
    let options = BlockOptions {
        block_features: number("block_features"),
        workers: number("workers"),
        working_bytes: 512 << 20,
    };
    let ctx = ExecutionContext::new(MemoryBudget::new(options.working_bytes));
    let mut reader = ctx.open(&source);
    let mut out = BufWriter::new(std::io::stdout().lock());
    let start = Instant::now();
    let baseline: Vec<usize> = indices("baseline");
    let model = BoundReml::new(
        original.view(),
        selection,
        ids.clone(),
        &views,
        Some(&baseline),
        1e-12,
    )?
    .with_factor_cache_bytes(number("cache_bytes"));
    let search =
        RemlSearch::refined(number("grid") as u32, 0.8, 0.8, false)?.with_afni_cutoff(0.0001)?;
    let setup = start.elapsed().as_secs_f64();
    let mut next = 0;
    let mut sink_seconds = 0.;
    let mut rebuilds = 0;
    let start = Instant::now();
    model.run_reader(&ids, &mut reader, &search, options, |range, fit| {
        let sink = Instant::now();
        assert_eq!(range.start, next);
        assert_eq!(range.len(), fit.voxels.len());
        next = range.end;
        rebuilds += fit.candidate_preparations;
        for voxel in &fit.voxels {
            let RemlVoxel::Fit {
                noise,
                coefficients,
                variance,
                objective,
                tests,
                full_f,
            } = voxel
            else {
                return Err(FitError::Invalid("unexpected invalid benchmark voxel"));
            };
            let record = json!({
                "a":noise.ar(),"b":noise.ma(),"beta":coefficients,"variance":variance,
                "objective":objective,"full_f":full_f,
                "tests":tests.iter().map(|t|json!({"effect":t.effects,"se":t.standard_errors,
                    "t":t.t,"f":t.f,"df":t.numerator_df})).collect::<Vec<_>>()
            });
            writeln!(out, "{record}").map_err(|_| FitError::Invalid("benchmark sink write"))?;
        }
        sink_seconds += sink.elapsed().as_secs_f64();
        Ok(())
    })?;
    out.flush()?;
    assert_eq!(next, number("features"));
    eprintln!(
        "{}",
        json!({"setup_seconds":setup,"reader_cache_fit_sink_seconds":start.elapsed().as_secs_f64(),
        "sink_seconds_overlapping":sink_seconds,"rebuilds":rebuilds,"features":next})
    );
    Ok(())
}
