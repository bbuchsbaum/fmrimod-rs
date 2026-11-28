//! Fit the AFNI parity fixture directly from NIfTI, then export effect and t maps.
use fmrimod::{
    dataset::{
        nifti::{write_nifti_map, NiftiSource},
        MemoryBudget, ObservationId,
    },
    reml::{BlockOptions, BoundReml, ObservationSelection, RemlSearch, RemlVoxel},
};
use ndarray::Array2;
use serde_json::Value;
use std::{error::Error, fs, path::Path};

fn indices(value: &Value) -> Vec<usize> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect()
}

fn matrix(value: &Value) -> Array2<f64> {
    let rows = value.as_array().unwrap();
    Array2::from_shape_fn((rows.len(), rows[0].as_array().unwrap().len()), |(i, j)| {
        rows[i][j].as_f64().unwrap()
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [input, case, output] = args.as_slice() else {
        return Err("usage: voxelwise_reml_maps INPUT.nii rust_adaptive.json NEW_DIRECTORY".into());
    };
    let source = NiftiSource::new(input, None, None)?;
    let f: Value = serde_json::from_slice(&fs::read(case)?)?;
    let kept = indices(&f["rows"]);
    let selection = ObservationSelection::new(indices(&f["run_lengths"]), kept.clone())?;
    let x = matrix(&f["x"]);
    if x.nrows() != kept.len() || source.shape()[0] != selection.original_observations() {
        return Err("design selection does not match NIfTI observations".into());
    }
    let mut original = Array2::zeros((source.shape()[0], x.ncols()));
    for (i, row) in kept.into_iter().enumerate() {
        original.row_mut(row).assign(&x.row(i));
    }
    let contrasts: Vec<_> = f["contrasts"]
        .as_array()
        .unwrap()
        .iter()
        .map(matrix)
        .collect();
    let weights: Vec<_> = contrasts.iter().map(|c| c.view()).collect();
    let ids = (0..source.shape()[0])
        .map(|i| ObservationId::new(format!("scan-{i}")))
        .collect::<Result<Vec<_>, _>>()?;
    let bound = BoundReml::new(
        original.view(),
        selection,
        ids.clone(),
        &weights,
        Some(&indices(&f["baseline"])),
        1e-12,
    )?
    .with_factor_cache_bytes(1_000_000);
    let search = RemlSearch::refined(3, 0.8, 0.8, false)?.with_afni_cutoff(0.0001)?;
    let mut reader = source.open_reader()?;
    let mut effects = Vec::new();
    let mut t = Vec::new();
    let mut valid = Vec::new();
    bound.run_reader(
        &ids,
        &mut reader,
        &search,
        BlockOptions {
            block_features: 8,
            workers: 2,
            working_bytes: 8_000_000,
        },
        |_, fit| {
            for v in &fit.voxels {
                if let RemlVoxel::Fit { tests, .. } = v {
                    effects.push(tests[0].effects[0]);
                    t.push(tests[0].t[0]);
                    valid.push(1.);
                } else {
                    effects.push(0.);
                    t.push(0.);
                    valid.push(0.);
                }
            }
            Ok(())
        },
    )?;
    fs::create_dir(output)?;
    for (name, values) in [("effect.nii", effects), ("t.nii", t), ("valid.nii", valid)] {
        write_nifti_map(
            Path::new(output).join(name),
            source.space(),
            &values,
            0.,
            MemoryBudget::new(8_000_000),
        )?;
    }
    Ok(())
}
