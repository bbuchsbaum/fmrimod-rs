#[path = "support/cache.rs"]
#[allow(dead_code)]
mod cached;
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
    let mut samples = [vec![], vec![]];
    for r in 0..6 {
        let mut results = [String::new(), String::new()];
        for variant in [r % 2, 1 - r % 2] {
            let now = Instant::now();
            let (us, out) = if variant == 0 {
                let v = validate_contrasts(&x, &w, &names, 1e-8);
                (now.elapsed().as_micros(), format!("{v:?}"))
            } else {
                let v = cached::validate_contrasts(&x, &w, &names, 1e-8);
                (now.elapsed().as_micros(), format!("{v:?}"))
            };
            results[variant] = out;
            if r > 0 {
                samples[variant].push(us);
            }
        }
        assert_eq!(results[0], results[1]);
    }
    println!("validation vs shared factorization us {samples:?}");
}
