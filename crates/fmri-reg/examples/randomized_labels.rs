//! Evidence runner. Arguments are number of times, nuisance columns,
//! assignments including observed, and outcomes. Read each matrix in that
//! order on stdin as little-endian row-major f64. Output one JSON object.
use fmri_reg::{output::randomization::RandomizedContrast, MatrixBackend};
use ndarray::Array2;
use serde_json::json;
use std::{
    error::Error,
    io::{self, Read},
};

fn main() -> Result<(), Box<dyn Error>> {
    let sizes = std::env::args()
        .skip(1)
        .map(|s| s.parse::<usize>())
        .collect::<Result<Vec<_>, _>>()?;
    let [n, p, b, v] = sizes[..] else {
        return Err("expected four dimensions".into());
    };
    let mut input = io::stdin().lock();
    let mut read = |columns: usize| -> io::Result<Array2<f64>> {
        let mut buf = vec![0; 8 * n * columns];
        input.read_exact(&mut buf)?;
        Ok(Array2::from_shape_fn((n, columns), |(i, j)| {
            let index = (i * columns + j) * 8;
            f64::from_le_bytes(buf[index..index + 8].try_into().unwrap())
        }))
    };
    let nuisance = read(p)?;
    let assignments = read(b)?;
    let response = read(v)?;
    if input.read(&mut [0])? != 0 {
        return Err("trailing input".into());
    }
    let test = RandomizedContrast::new(nuisance.view(), assignments.view(), 1e-12)?;
    let backend = if std::env::var_os("ORDINARY_PORTABLE").is_some() {
        MatrixBackend::Portable
    } else {
        MatrixBackend::default()
    };
    let test = test.with_backend(backend);
    let fits = test
        .fit_block(response.view())?
        .into_iter()
        .map(|fit| {
            let t = fit?;
            Ok(json!([t.effect, t.interval_95, t.p_value]))
        })
        .collect::<fmri_reg::Result<Vec<_>>>()?;
    println!(
        "{}",
        json!({"fits":fits,"ties":test.certain_ties(),"assignments":test.assignments(),
        "backend":format!("{backend:?}")})
    );
    Ok(())
}
