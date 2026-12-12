//! Time repeated hypothesis edits on one retained, full-rank 300 x 32 fit.
use fmri_reg::LinearModel;
use ndarray::Array2;
use std::{hint::black_box, time::Instant};
fn main() {
    let x = Array2::from_shape_fn((300, 32), |(i, j)| {
        ((i as f64 + 0.5) * j as f64 * std::f64::consts::PI / 300.).cos()
    });
    let y = Array2::from_shape_fn((300, 1024), |(i, j)| {
        x[(i, 1)] + ((i * 103 + j * 59) as f64).sin()
    });
    let model = LinearModel::new(x.view(), 1e-12).unwrap();
    let fit = model.fit(y.view()).unwrap();
    let c = x.slice(ndarray::s![0..2, ..]);
    for _ in 0..6 {
        let start = Instant::now();
        let mut t = 0.;
        for _ in 0..250 {
            t += black_box(fit.t_contrast(c.row(0)).unwrap()).statistic[0];
        }
        let elapsed = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let mut f = 0.;
        for _ in 0..250 {
            f += black_box(fit.f_contrast(c).unwrap()).statistic[0];
        }
        println!("{elapsed} {} {t} {f}", start.elapsed().as_secs_f64());
    }
}
