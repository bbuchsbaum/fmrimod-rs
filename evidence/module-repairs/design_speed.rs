use fmri_design::validation::validate_contrasts;
use ndarray::Array2;
use std::time::Instant;
#[test]
fn contrasts() {
    let (n, p, k) = (480, 64, 32);
    let mut x = Array2::<f64>::from_shape_fn((n, p), |(i, j)| ((i * j) as f64 * 0.005).cos());
    for i in 0..n {
        x[[i, 1]] = x[[i, 2]];
    }
    let names = (0..p)
        .map(|j| {
            if j == 0 {
                "Intercept".into()
            } else {
                format!("x{j}")
            }
        })
        .collect::<Vec<_>>();
    let w = Array2::from_shape_fn((p, k), |(i, j)| if i == j { 1. } else { 0. });

    let mut micros = Vec::new();
    for r in 0..6 {
        let now = Instant::now();
        let v = validate_contrasts(&x, &w, &names, 1e-8);
        if r > 0 {
            micros.push(now.elapsed().as_micros());
        }
        assert_eq!(v.len(), 32);
        for (j, c) in v.iter().enumerate() {
            assert_eq!(c.name, format!("contrast#{}", j + 1));
            assert_eq!(c.contrast_type, "F");
            assert_eq!(c.nonzero_weights, 1);
            assert_eq!(c.full_rank, Some(true));
            assert_eq!(c.orthogonal_to_intercept, j != 0);
            assert!(!c.sum_to_zero);
            // At tolerance 1e-8 R retains 57 singular directions. Each
            // tested unit vector has projection error greater than 0.01.
            assert!(!c.estimable);
        }
    }
    println!("contrast validation us {micros:?}");
}
