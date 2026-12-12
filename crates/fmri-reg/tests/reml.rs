use fmri_noise::{Arma11, ObservationSelection, StationaryArma11, WhiteningPlan};
use fmri_reg::reml::{RemlDesign, RemlSearch, RemlVoxel};
use ndarray::{array, s, Array2};
use serde_json::Value;

fn matrix(value: &Value) -> Array2<f64> {
    let rows = value.as_array().unwrap();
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

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 2e-9 * expected.abs().max(1.),
        "actual {actual:.16e} != expected {expected:.16e}"
    );
}

fn near_relative(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 3e-8 * expected.abs().max(1e-10),
        "actual {actual:.16e} != expected {expected:.16e}"
    );
}

#[test]
fn fixed_and_searched_reml_match_independent_dense_reference() {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/arma_reml.json")).unwrap();
    let selection =
        ObservationSelection::new(indices(&fixture["run_lengths"]), indices(&fixture["rows"]))
            .unwrap();
    let x = matrix(&fixture["x"]);
    let y = matrix(&fixture["y"]);
    let contrasts: Vec<_> = fixture["contrasts"]
        .as_array()
        .unwrap()
        .iter()
        .map(matrix)
        .collect();
    let views: Vec<_> = contrasts.iter().map(|c| c.view()).collect();
    let baseline = indices(&fixture["baseline"]);
    let design =
        RemlDesign::new(x.view(), selection.clone(), &views, Some(&baseline), 1e-12).unwrap();
    assert!(RemlDesign::new(
        x.view(),
        selection.clone(),
        &[array![[0., 1., 0., 0., 0., 0.]].view()],
        None,
        1e-12
    )
    .is_err());
    let candidates: Vec<_> = matrix(&fixture["candidates"])
        .rows()
        .into_iter()
        .map(|row| Arma11::new(row[0], row[1]).unwrap())
        .collect();
    let verify = |voxel: &RemlVoxel, candidate: usize, v: usize| {
        let expected = &fixture["fits"][candidate];
        let RemlVoxel::Fit {
            noise,
            coefficients,
            variance,
            objective,
            tests,
            full_f,
        } = voxel
        else {
            panic!("expected fit for candidate {candidate}, feature {v}");
        };
        assert_eq!(*noise, candidates[candidate]);
        for (i, &b) in coefficients.iter().enumerate() {
            close(b, expected["beta"][i][v].as_f64().unwrap());
        }
        near_relative(*variance, expected["variance"][v].as_f64().unwrap());
        close(*objective, expected["score"][v].as_f64().unwrap());
        let close_statistic = |actual: f64, expected: f64| {
            if v == y.ncols() - 1 {
                // The 1e4 offset and 1e-3 residual permit amplified f64
                // error in small contrasts even after accurate RSS recovery.
                assert!(
                    (actual - expected).abs() <= 5e-7 * expected.abs().max(1.),
                    "{actual:.16e} != {expected:.16e}"
                );
            } else {
                close(actual, expected);
            }
        };
        close_statistic(full_f.unwrap(), expected["full_f"][v].as_f64().unwrap());
        for (k, test) in tests.iter().enumerate() {
            let expected = &expected["tests"][k];
            assert_eq!(test.numerator_df, expected["df"].as_u64().unwrap() as usize);
            close_statistic(test.f, expected["f"][v].as_f64().unwrap());
            for j in 0..test.effects.len() {
                close(test.effects[j], expected["effect"][j][v].as_f64().unwrap());
                near_relative(
                    test.standard_errors[j],
                    expected["se"][j][v].as_f64().unwrap(),
                );
                close_statistic(test.t[j], expected["t"][j][v].as_f64().unwrap());
            }
        }
    };
    for (k, candidate) in candidates.iter().copied().enumerate() {
        let noise = StationaryArma11::new(&selection, candidate).unwrap();
        close(
            noise.log_determinant(),
            fixture["fits"][k]["logdet"].as_f64().unwrap(),
        );
        let whitened = noise.apply(y.view()).unwrap();
        for (i, &actual) in whitened.column(0).iter().enumerate() {
            close(
                actual,
                fixture["fits"][k]["white_probe"][i].as_f64().unwrap(),
            );
        }
        let fit = design
            .fit_block(y.view(), &RemlSearch::exhaustive([candidate]).unwrap())
            .unwrap();
        assert_eq!(fit.full_f_numerator_df, 2);
        assert_eq!(
            fit.residual_df,
            fixture["fits"][k]["df"].as_u64().unwrap() as usize
        );
        for (v, voxel) in fit.voxels.iter().enumerate() {
            verify(voxel, k, v);
        }
    }
    let search = RemlSearch::exhaustive(candidates.iter().copied()).unwrap();
    let best = indices(&fixture["winners"]);
    let cached = design.prepare_search(&search, 250_000).unwrap();
    assert_eq!(cached.cached_factors(), candidates.len() - 1);
    assert!((1..=250_000).contains(&cached.cached_numeric_bytes()));
    let from_cache = cached.fit_block(y.view()).unwrap();
    assert_eq!(from_cache.candidate_preparations, 0);
    for (v, voxel) in from_cache.voxels.iter().enumerate() {
        verify(voxel, best[v], v);
    }
    assert!(best.windows(2).any(|w| w[0] != w[1]));
    let fit = design.fit_block(y.view(), &search).unwrap();
    assert_eq!(
        fit.candidate_evaluations,
        y.ncols() * (candidates.len() - 1)
    );
    for (v, voxel) in fit.voxels.iter().enumerate() {
        verify(voxel, best[v], v);
        let single = design.fit_block(y.slice(s![.., v..=v]), &search).unwrap();
        verify(&single.voxels[0], best[v], v);
    }
}

#[test]
fn refined_search_is_block_invariant_and_preserves_voxel_status() {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/arma_reml.json")).unwrap();
    let selection =
        ObservationSelection::new(indices(&fixture["run_lengths"]), indices(&fixture["rows"]))
            .unwrap();
    let x = matrix(&fixture["x"]);
    let fixture_y = matrix(&fixture["y"]);
    let mut y = Array2::zeros((x.nrows(), fixture_y.ncols() + 2));
    y.slice_mut(s![.., ..fixture_y.ncols()]).assign(&fixture_y);
    y.column_mut(fixture_y.ncols()).assign(&x.column(0));
    y[(0, fixture_y.ncols() + 1)] = f64::NAN;
    let design = RemlDesign::new(x.view(), selection, &[], None, 1e-12).unwrap();
    let search = RemlSearch::refined(3, 0.8, 0.8, false).unwrap();
    let fit = design.fit_block(y.view(), &search).unwrap();
    assert!(matches!(
        fit.voxels[fixture_y.ncols()],
        RemlVoxel::ExactFit { .. }
    ));
    assert!(matches!(
        fit.voxels[fixture_y.ncols() + 1],
        RemlVoxel::Invalid
    ));
    for (v, result) in fit.voxels[..fixture_y.ncols()].iter().enumerate() {
        let one = design.fit_block(y.slice(s![.., v..=v]), &search).unwrap();
        let RemlVoxel::Fit {
            noise, objective, ..
        } = result
        else {
            panic!("voxel {v} failed")
        };
        let RemlVoxel::Fit {
            noise: one_noise,
            objective: one_objective,
            ..
        } = one.voxels[0]
        else {
            panic!("voxel {v} failed alone")
        };
        assert_eq!(*noise, one_noise);
        close(*objective, one_objective);
    }
}

#[cfg(feature = "dataset")]
#[test]
fn original_row_reader_checks_ids_and_budget_before_fitting() {
    use fmri_data::{
        Assay, AssayAnnotations, FeatureId, NumericBlock, ObservationId, SourceSpec, Values,
    };
    use fmri_reg::{dataset::BlockOptions, reml::BoundReml};
    let fixture: Value = serde_json::from_str(include_str!("fixtures/arma_reml.json")).unwrap();
    let rows = indices(&fixture["rows"]);
    let selection =
        ObservationSelection::new(indices(&fixture["run_lengths"]), rows.clone()).unwrap();
    let count = selection.original_observations();
    let kept_x = matrix(&fixture["x"]);
    let kept_y = matrix(&fixture["y"]);
    let mut x = Array2::from_elem((count, kept_x.ncols()), f64::NAN);
    let mut y = Array2::from_elem((count, kept_y.ncols()), f64::NAN);
    for (i, &row) in rows.iter().enumerate() {
        x.row_mut(row).assign(&kept_x.row(i));
        y.row_mut(row).assign(&kept_y.row(i));
    }
    let ids: Vec<_> = (0..count)
        .map(|i| ObservationId::new(format!("scan-{i}")).unwrap())
        .collect();
    let features: Vec<_> = (0..kept_y.ncols())
        .map(|i| FeatureId::new(format!("voxel-{i}")).unwrap())
        .collect();
    let assay = |ids: Vec<ObservationId>| {
        Assay::new(
            "bold",
            SourceSpec::memory(
                NumericBlock::new(
                    [count, kept_y.ncols()],
                    Values::F64(y.iter().copied().collect()),
                )
                .unwrap(),
            ),
            ids,
            features.clone(),
            AssayAnnotations::default(),
        )
        .unwrap()
    };
    let source = assay(ids.clone());
    let mut wrong = ids.clone();
    wrong.swap(0, 1);
    let bound = BoundReml::new(x.view(), selection, ids, &[], None, 1e-12)
        .unwrap()
        .with_factor_cache_bytes(250_000);
    let search = RemlSearch::refined(3, 0.8, 0.8, false)
        .unwrap()
        .with_afni_cutoff(0.0001)
        .unwrap();
    let options = BlockOptions {
        block_features: 3,
        workers: 2,
        working_bytes: 2_000_000,
    };
    assert!(bound
        .run_assay(&assay(wrong), &search, options, |_, _| panic!(
            "fit with wrong IDs"
        ))
        .is_err());
    let tiny = BlockOptions {
        working_bytes: 1,
        ..options
    };
    assert!(bound
        .run_assay(&source, &search, tiny, |_, _| panic!("fit exceeded budget"))
        .is_err());
    let flatten = |opts| {
        let mut delivered = Vec::new();
        bound
            .run_assay(&source, &search, opts, |ids, fit| {
                for (id, voxel) in ids.iter().zip(&fit.voxels) {
                    let RemlVoxel::Fit {
                        noise, objective, ..
                    } = voxel
                    else {
                        panic!("excluded values leaked")
                    };
                    delivered.push((id.clone(), *noise, *objective));
                }
                Ok(())
            })
            .unwrap();
        delivered
    };
    let parallel = flatten(options);
    let serial = flatten(BlockOptions {
        block_features: 1,
        workers: 1,
        ..options
    });
    assert_eq!(parallel.len(), features.len());
    for ((feature, a, objective), (_, b, reference)) in parallel.into_iter().zip(serial) {
        assert!(features.contains(&feature));
        assert_eq!(a, b);
        close(objective, reference);
    }
}

#[test]
fn stationary_cosine_design_is_identified_in_reml() {
    use fmri_noise::{ArPlan, ArStart};
    let (n, p) = (128, 12);
    let x = Array2::from_shape_fn((n, p), |(i, j)| {
        ((i as f64 + 0.5) * std::f64::consts::PI * j as f64 / n as f64).cos()
    });
    // This well-conditioned input can have a converged SVD with wrong vectors.
    let w = ArPlan::new(vec![n / 2; 2], vec![vec![0.2]; 2], ArStart::Stationary)
        .unwrap()
        .apply(x.view())
        .unwrap();
    let selection = ObservationSelection::new(vec![n / 2; 2], (0..n).collect()).unwrap();
    let search = RemlSearch::exhaustive([Arma11::new(0., 0.).unwrap()]).unwrap();
    let design = RemlDesign::new(w.view(), selection, &[], None, 1e-12).unwrap();
    assert_eq!(design.residual_df(), n - p);
    let fit = design.fit_block(w.view(), &search).unwrap();
    for (j, voxel) in fit.voxels.iter().enumerate() {
        let (RemlVoxel::ExactFit { coefficients } | RemlVoxel::Fit { coefficients, .. }) = voxel
        else {
            panic!("invalid self-fit")
        };
        for (i, &beta) in coefficients.iter().enumerate() {
            close(beta, f64::from(i == j));
        }
        assert!(matches!(voxel, RemlVoxel::ExactFit { .. }));
    }
}

#[test]
fn reused_scratch_matches_fresh_hot_and_uncached_tail_blocks() {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/arma_reml.json")).unwrap();
    let selection =
        ObservationSelection::new(indices(&fixture["run_lengths"]), indices(&fixture["rows"]))
            .unwrap();
    let x = matrix(&fixture["x"]);
    let mut y = matrix(&fixture["y"]);
    y.column_mut(0).assign(&x.column(0));
    y[(1, 1)] = f64::NAN;
    let contrasts: Vec<_> = fixture["contrasts"]
        .as_array()
        .unwrap()
        .iter()
        .map(matrix)
        .collect();
    let views: Vec<_> = contrasts.iter().map(|c| c.view()).collect();
    let design = RemlDesign::new(
        x.view(),
        selection.clone(),
        &views,
        Some(&indices(&fixture["baseline"])),
        1e-12,
    )
    .unwrap();
    let (n, b) = y.dim();
    for banded in [false, true] {
        let mut search = RemlSearch::refined(3, 0.8, 0.8, false).unwrap();
        if banded {
            search = search.with_afni_cutoff(0.0001).unwrap();
        }
        for budget in [0, 8 << 20] {
            let prepared = design.prepare_search(&search, budget).unwrap();
            let mut workspace = prepared.workspace(b).unwrap();
            let bytes = workspace.working_bytes();
            assert_eq!(bytes, (2 * n + n - design.residual_df() + 1) * b * 8);
            assert!(prepared.workspace(usize::MAX).is_err());
            assert!(prepared
                .fit_block_with_workspace(y.view(), &mut prepared.workspace(b - 1).unwrap())
                .is_err());
            assert!(prepared
                .fit_block_with_workspace(y.slice(s![1.., ..]), &mut workspace)
                .is_err());
            for data in [
                y.view(),
                y.slice(s![.., 0..2]),
                y.slice(s![.., 2..]),
                y.slice(s![..,..;-1]),
                y.slice(s![.., 2..3]),
                y.view(),
            ] {
                let got = prepared
                    .fit_block_with_workspace(data, &mut workspace)
                    .unwrap();
                let reference = design.fit_block(data, &search).unwrap();
                assert_eq!(got.voxels, reference.voxels);
                assert_eq!(got.candidate_evaluations, reference.candidate_evaluations);
                assert_eq!(bytes, workspace.working_bytes());
                if budget > 0 {
                    assert_eq!(got.candidate_preparations, 0);
                }
            }
        }
    }
    let plan = StationaryArma11::new(&selection, Arma11::new(0.4, 0.1).unwrap()).unwrap();
    let mut out = Array2::zeros(x.dim());
    let mut innovation = vec![f64::NAN; x.ncols()];
    assert!(plan
        .apply_into_with_workspace(x.view(), out.view_mut(), &mut innovation[1..])
        .is_err());
    plan.apply_into_with_workspace(x.view(), out.view_mut(), &mut innovation)
        .unwrap();
    assert_eq!(out, plan.apply(x.view()).unwrap());
    assert_eq!(
        StationaryArma11::required_coefficient_bytes(n),
        Some(plan.coefficient_bytes())
    );
    assert_eq!(
        StationaryArma11::required_coefficient_bytes(usize::MAX),
        None
    );
}

#[test]
fn almost_collinear_whitened_response_uses_explicit_rss() {
    // Strong persistence makes the alternating part dominate both whitened
    // vectors. The tiny orthogonal component still determines the likelihood.
    let n = 32;
    let rho = 1. - 1e-11_f64;
    let sign = |i: usize| if i.is_multiple_of(2) { 1. } else { -1. };
    let x = Array2::from_shape_fn((n, 1), |(i, _)| 1. + 0.05 * sign(i));
    let y = Array2::from_shape_fn((n, 1), |(i, _)| sign(i) - 0.05);
    let innovation = (1. - rho) * (1. + rho);
    let whiten = |a: &Array2<f64>| {
        ndarray::Array1::from_shape_fn(n, |i| {
            if i == 0 {
                a[(0, 0)]
            } else {
                (a[(i, 0)] - rho * a[(i - 1, 0)]) / innovation.sqrt()
            }
        })
    };
    let (wx, wy) = (whiten(&x), whiten(&y));
    let beta = wx.dot(&wy) / wx.dot(&wx);
    let rss = (&wy - &(&wx * beta)).mapv(|v| v * v).sum();
    assert!(rss < 1e-8 * wy.dot(&wy));
    let df = (n - 1) as f64;
    let objective =
        df * rss.ln() + df * innovation.ln() + (wx.dot(&wx) / x.column(0).dot(&x.column(0))).ln();
    let selection = ObservationSelection::new(vec![n], (0..n).collect()).unwrap();
    let design = RemlDesign::new(x.view(), selection, &[array![[1.]].view()], None, 1e-12).unwrap();
    let search = RemlSearch::exhaustive([Arma11::new(rho, 0.).unwrap()]).unwrap();
    let fit = design.fit_block(y.view(), &search).unwrap();
    let RemlVoxel::Fit {
        variance,
        coefficients,
        objective: score,
        ..
    } = &fit.voxels[0]
    else {
        panic!("expected finite fit")
    };
    close(coefficients[0], beta);
    near_relative(*variance, rss / df);
    assert!(
        (score - objective).abs() < 1e-7,
        "score {score}, oracle {objective}"
    );
}
