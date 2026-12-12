use fmri_noise::{ArPlan, ArStart, Pooling};
use fmri_reg::{Ar1Options, ArOptions, GlsModel, LinearModel};
use ndarray::Array2;
use serde_json::Value;
fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/arp.json")).unwrap()
}
fn vector(v: &Value) -> Vec<f64> {
    if let Some(a) = v.as_array() {
        a.iter().map(|v| v.as_f64().unwrap()).collect()
    } else {
        vec![v.as_f64().unwrap()]
    }
}
fn matrix(v: &Value) -> Array2<f64> {
    let a = v.as_array().unwrap();
    Array2::from_shape_fn((a.len(), a[0].as_array().unwrap().len()), |(i, j)| {
        a[i][j].as_f64().unwrap()
    })
}
fn close<'a>(a: impl IntoIterator<Item = &'a f64>, b: impl IntoIterator<Item = &'a f64>, tol: f64) {
    let a: Vec<_> = a.into_iter().collect();
    let b: Vec<_> = b.into_iter().collect();
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(b) {
        assert!((*a - b).abs() < tol * (1.0 + b.abs()), "{a} != {b}");
    }
}
#[test]
fn conditional_feasible_gls_matches_current_r_full_fit() {
    let f = fixture();
    let x = matrix(&f["X"]);
    let noise = matrix(&f["noise"]);
    let mut valid = vec![true; 160];
    for i in f["censor"].as_array().unwrap() {
        valid[i.as_u64().unwrap() as usize - 1] = false;
    }
    for c in f["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["corrected"] == true)
    {
        let model = GlsModel::estimate_ar(
            x.view(),
            noise.view(),
            ArOptions {
                run_lengths: vec![80, 80],
                noise_valid: Some(valid.clone()),
                order: c["order"].as_u64().unwrap() as usize,
                correction_max_lag: 10,
                pooling: if c["pooling"] == "run" {
                    Pooling::Run
                } else {
                    Pooling::Global
                },
                startup: ArStart::ZeroHistory,
            },
            1e-12,
        )
        .unwrap();
        let fit = model.fit(noise.view()).unwrap();
        close(fit.coefficients(), &matrix(&c["beta"]), 2e-8);
        close(fit.residual_variance(), &vector(&c["variance"]), 2e-8);
    }
}

#[test]
fn full_grid_ar_uses_the_rank_tolerance_of_the_ols_projection() {
    let (n, tolerance) = (160, 1e-6);
    let u = |i: usize| if (i / 4).is_multiple_of(2) { 1.0 } else { -1.0 };
    let w = |i: usize| if (i / 8).is_multiple_of(2) { 1.0 } else { -1.0 };
    let x = Array2::from_shape_fn((n, 3), |(i, j)| match j {
        0 => 1.0,
        1 => u(i) + 1e-8 * w(i),
        _ => u(i) - 1e-8 * w(i),
    });
    let y = Array2::from_shape_fn((n, 8), |(i, j)| {
        let (t, f) = (i as f64, j as f64);
        0.7 * w(i) + (0.31 * t + 0.1 * f).sin() + 0.4 * (0.931 * t + 0.7 * f).cos()
    });
    assert_eq!(LinearModel::new(x.view(), tolerance).unwrap().rank(), 2);
    assert_eq!(LinearModel::new(x.view(), 1e-12).unwrap().rank(), 3);

    let reference: Value = serde_json::from_str(include_str!("fixtures/rank_ar.json")).unwrap();
    for case in reference["cases"].as_array().unwrap() {
        let rank = case["rank"].as_u64().unwrap() as usize;
        let order = case["order"].as_u64().unwrap() as usize;
        let tolerance = if rank == 2 { 1e-6 } else { 1e-12 };
        let expected = vector(&case["phi"]);
        let check = |phi: &[f64], t: fmri_reg::TContrast| {
            assert_eq!(t.df, case["df"].as_u64().unwrap() as usize);
            for (name, values, oracle) in [
                ("phi", phi, expected.clone()),
                (
                    "effect",
                    t.effect.as_slice().unwrap(),
                    vector(&case["effect"]),
                ),
                (
                    "se",
                    t.standard_error.as_slice().unwrap(),
                    vector(&case["se"]),
                ),
                ("t", t.statistic.as_slice().unwrap(), vector(&case["t"])),
                ("p", t.p_value.as_slice().unwrap(), vector(&case["p"])),
            ] {
                let error = values
                    .iter()
                    .zip(&oracle)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0., f64::max);
                eprintln!("rank={rank} order={order} {name} max_abs={error:e}");
                // At rank three the 1e8 condition number costs ~2e-8
                // in effect units. Dividing by SE (~0.01) amplifies it in t.
                let limit = match (rank, name) {
                    (2, "phi" | "se") => 1e-10,
                    (2, "effect") | (3, "phi" | "se") => 1e-8,
                    (2, _) | (3, "effect") => 1e-7,
                    _ => 1e-5,
                };
                assert_eq!(values.len(), oracle.len());
                assert!(
                    values
                        .iter()
                        .zip(&oracle)
                        .all(|(a, b)| (a - b).abs() < limit),
                    "{name} error {error}"
                );
            }
        };
        let contrast = ndarray::array![0., 1., 1.];
        if order == 1 {
            let model = GlsModel::estimate_ar1(
                x.view(),
                y.view(),
                Ar1Options {
                    run_lengths: vec![n],
                    noise_valid: None,
                    correction_max_lag: 10,
                    pooling: Pooling::Run,
                },
                tolerance,
            )
            .unwrap();
            check(
                model.noise_plan().coefficients(),
                model.t_contrast(y.view(), contrast.view()).unwrap(),
            );
        }
        let model = GlsModel::estimate_ar(
            x.view(),
            y.view(),
            ArOptions {
                run_lengths: vec![n],
                noise_valid: None,
                order,
                correction_max_lag: 10,
                pooling: Pooling::Run,
                startup: ArStart::Stationary,
            },
            tolerance,
        )
        .unwrap();
        check(
            &model.noise_plan().coefficients()[0],
            model.t_contrast(y.view(), contrast.view()).unwrap(),
        );
    }
}
#[test]
fn stationary_gls_matches_independent_dense_covariance_solve() {
    let f = fixture();
    for c in f["known"].as_array().unwrap() {
        let x = matrix(&c["X"]);
        let y = matrix(&c["Y"]);
        let starts: Vec<_> = c["resets"]
            .as_array()
            .unwrap()
            .iter()
            .map(|i| i.as_u64().unwrap() as usize)
            .collect();
        let plan = ArPlan::new(
            vec![x.nrows()],
            vec![vector(&c["phi"])],
            ArStart::Stationary,
        )
        .unwrap()
        .with_resets(&starts)
        .unwrap();
        let model = GlsModel::new(x.view(), plan, 1e-12).unwrap();
        let fit = model.fit(y.view()).unwrap();
        close(fit.coefficients(), &matrix(&c["beta"]), 2e-8);
        close(fit.residual_variance(), &vector(&c["variance"]), 2e-8);
    }
}
#[cfg(feature = "dataset")]
#[test]
fn aligned_gls_blocks_preserve_ids_and_reject_permuted_rows() {
    use fmri_data::{
        Assay, AssayAnnotations, ExecutionContext, FeatureId, MemoryBudget, NumericBlock,
        ObservationId, SourceSpec, Values,
    };
    use fmri_reg::dataset::{fit_blocks, BoundModel};
    let x = Array2::from_shape_fn((16, 2), |(i, j)| if j == 0 { 1.0 } else { i as f64 / 16.0 });
    let y = Array2::from_shape_fn((16, 7), |(i, j)| (i as f64 * 0.7 + j as f64).sin());
    let ids: Vec<_> = (0..16)
        .map(|i| ObservationId::new(format!("run-1/scan-{i}")).unwrap())
        .collect();
    let features: Vec<_> = (0..7)
        .map(|i| FeatureId::new(format!("voxel-{i}")).unwrap())
        .collect();
    let source = SourceSpec::memory(
        NumericBlock::new([16, 7], Values::F64(y.iter().copied().collect())).unwrap(),
    );
    let assay = Assay::new(
        "bold",
        source.clone(),
        ids.clone(),
        features.clone(),
        AssayAnnotations::default(),
    )
    .unwrap();
    let plan = ArPlan::new(vec![16], vec![vec![0.5, -0.2]], ArStart::Stationary).unwrap();
    let model = GlsModel::new(x.view(), plan, 1e-12).unwrap();
    let dense = model.fit(y.view()).unwrap();
    let bound = BoundModel::new(&model, ids.clone()).unwrap();
    let mut seen = Vec::new();
    bound
        .fit_assay(&assay, 3, 10000, |ids, fit| {
            let start = seen.len();
            seen.extend_from_slice(ids);
            for j in 0..ids.len() {
                for i in 0..2 {
                    assert!(
                        (fit.coefficients()[(i, j)] - dense.coefficients()[(i, start + j)]).abs()
                            < 1e-12
                    );
                }
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(seen, features);
    let mut swapped = ids.clone();
    swapped.swap(0, 1);
    assert!(BoundModel::new(&model, swapped)
        .unwrap()
        .fit_assay(&assay, 3, 10000, |_, _| panic!("must reject before sink"))
        .is_err());
    let mut duplicates = ids;
    duplicates[1] = duplicates[0].clone();
    assert!(BoundModel::new(&model, duplicates).is_err());
    // Budget that would cover OLS but cannot cover the additional GLS transformed buffer.
    let ctx = ExecutionContext::new(MemoryBudget::new(10000));
    let mut reader = ctx.open(&source);
    assert!(fit_blocks(&model, &mut reader, 3, 1000, |_, _| panic!(
        "budget must fail before sink"
    ))
    .is_err());
}

#[test]
fn stationary_gls_keeps_orthogonal_contrasts_invariant_to_nuisance_signal() {
    use fmri_reg::MatrixBackend;
    for (n, p, rho) in [(128, 12, 0.2), (1200, 8, 0.8)] {
        // The operation order matters to the original SVD failure.
        let x = Array2::from_shape_fn((n, p), |(i, j)| {
            ((i as f64 + 0.5) * std::f64::consts::PI * j as f64 / n as f64).cos()
        });
        let y = Array2::from_shape_fn((n, 2), |(i, j)| {
            let z = if i % 2 == 0 { 0.25 } else { -0.25 };
            z + 1000. * j as f64 * x[(i, p - 1)]
        });
        let mut c = ndarray::Array1::zeros(p);
        c[p - 4] = 1.;
        for backend in [
            MatrixBackend::Portable,
            #[cfg(all(feature = "accelerate", target_os = "macos"))]
            MatrixBackend::Accelerate,
        ] {
            let plan =
                ArPlan::new(vec![n / 2; 2], vec![vec![rho]; 2], ArStart::Stationary).unwrap();
            let model = GlsModel::new(x.view(), plan, 1e-12)
                .unwrap()
                .with_backend(backend);
            // Full rank implies GLS(X) = I regardless of the covariance.
            let identity = model.fit(x.view()).unwrap();
            for ((i, j), beta) in identity.coefficients().indexed_iter() {
                assert!(
                    (beta - f64::from(i == j)).abs() < 1e-11,
                    "{backend:?} {n} ({i},{j}) = {beta}"
                );
            }
            // Reversal symmetry makes the even cosine slope zero for this
            // antisymmetric response, even after adding a fitted odd cosine.
            let test = model.t_contrast(y.view(), c.view()).unwrap();
            assert!(test.statistic.iter().all(|t| t.abs() < 1e-8));
            assert!((test.standard_error[0] - test.standard_error[1]).abs() < 1e-10);
        }
    }
}
