//! SL1 per-subject stationary selected AR fits. Input is rows of 160 scans.
use fmri_noise::{
    selected_estimation::SelectedAr1Estimator, ArStart, GapPolicy, ObservationSelection, Pooling,
    SelectedArPlan,
};
use fmri_reg::{GlsModel, LinearModel};
use ndarray::{array, Array2};
use std::{
    collections::BTreeMap,
    io::{self, Read, Write},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rho: f64 = std::env::args().nth(1).unwrap().parse()?;
    let selection = ObservationSelection::new(
        vec![160],
        (0..160)
            .filter(|&j| ![18, 62, 103, 139].iter().any(|&i| j >= i && j < i + 3))
            .collect(),
    )?;
    let design = Array2::from_shape_fn((160, 2), |(i, j)| {
        if j == 0 {
            1.
        } else {
            ((i / 10) % 2) as f64 - 0.5
        }
    });
    let x = selection.select(design.view())?;
    let ols = LinearModel::new(x.view(), 1e-12)?;
    let estimator = SelectedAr1Estimator::new(
        x.view(),
        selection.clone(),
        GapPolicy::Preserve,
        Pooling::Global,
        5,
        1e-12,
    )?;
    let control = GlsModel::new(
        x.view(),
        SelectedArPlan::new(
            selection.clone(),
            vec![vec![rho]],
            ArStart::Stationary,
            GapPolicy::Preserve,
        )?,
        1e-12,
    )?;
    let mut bytes = vec![];
    io::stdin().read_to_end(&mut bytes)?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut failures = BTreeMap::new();
    assert_eq!(bytes.len() % 1280, 0);
    for row in bytes.chunks_exact(1280) {
        let original = Array2::from_shape_vec(
            (160, 1),
            row.chunks_exact(8)
                .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
                .collect(),
        )?;
        let y = selection.select(original.view())?;
        let fit = |m: &GlsModel<SelectedArPlan>| -> fmri_reg::Result<[f64; 2]> {
            let test = m.fit(y.view())?.t_contrast(array![0., 1.].view())?;
            Ok([test.effect[0], test.standard_error[0].powi(2)])
        };
        let fixed = fit(&control)?;
        let estimated = (|| -> Result<_, Box<dyn std::error::Error>> {
            let residual = &y - &x.dot(ols.fit(y.view())?.coefficients());
            let (plan, diag) = estimator.fit(residual.view())?;
            let z = fit(&GlsModel::new(x.view(), plan, 1e-12)?)?;
            Ok([z[0], z[1], diag.coefficients[0]])
        })()
        .unwrap_or_else(|e| {
            *failures.entry(e.to_string()).or_insert(0usize) += 1;
            [f64::NAN; 3]
        });
        for a in estimated.into_iter().chain(fixed) {
            out.write_all(&a.to_le_bytes())?;
        }
    }
    out.flush()?;
    eprintln!("{}", serde_json::to_string(&failures)?);
    Ok(())
}
