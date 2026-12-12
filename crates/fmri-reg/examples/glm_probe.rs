//! Matched single-worker benchmark. Compile the same source on both revisions.
//! Numeric output is written separately for field-by-field comparisons.
use fmri_noise::{
    ArPlan, ArStart, GapPolicy, ObservationSelection, Pooling, SelectedArPlan, WhiteningPlan,
};
use fmri_reg::{
    reml::{RemlDesign, RemlSearch, RemlVoxel},
    selected_estimation::{estimate_selected_ar, SelectedArOptions},
    FitView, GlsModel, LinearModel, MatrixBackend,
};
use ndarray::{s, Array1, Array2};
use serde_json::json;
use std::{
    alloc::{GlobalAlloc, Layout, System},
    fs::File,
    hint::black_box,
    io::{BufWriter, Write},
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
    time::Instant,
};

// Count requested allocation traffic, not RSS. Each probe runs in one thread.
struct Counter;
static CALLS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
fn count(n: usize) {
    CALLS.fetch_add(1, Relaxed);
    BYTES.fetch_add(n, Relaxed);
}
// SAFETY: all allocation contracts and layouts are forwarded unchanged to System.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, n: usize) -> *mut u8 {
        count(n);
        unsafe { System.realloc(ptr, layout, n) }
    }
}
#[global_allocator]
static ALLOC: Counter = Counter;

fn measure(key: &str, iters: usize, mut f: impl FnMut()) {
    CALLS.store(0, Relaxed);
    BYTES.store(0, Relaxed);
    let start = Instant::now();
    f();
    let first = start.elapsed().as_secs_f64();
    let calls = CALLS.load(Relaxed);
    let bytes = BYTES.load(Relaxed);
    let mut ms = [0.; 5];
    for sample in &mut ms {
        let start = Instant::now();
        for _ in 0..iters {
            f();
        }
        *sample = start.elapsed().as_secs_f64() * 1e3 / iters as f64;
    }
    println!(
        "{}",
        json!({"key":key,"first_ms":first*1e3,"warm_ms":ms,"calls":calls,"requested_bytes":bytes,"iterations":iters})
    );
}

struct Output(BufWriter<File>);
impl Output {
    fn push(&mut self, values: impl IntoIterator<Item = f64>) {
        for v in values {
            assert!(v.is_finite());
            self.0.write_all(&v.to_le_bytes()).unwrap();
        }
    }
    fn fit(&mut self, fit: FitView<'_, '_>) {
        self.push(fit.coefficients().iter().copied());
        self.push(fit.residual_variance().iter().copied());
        let mut c = Array1::zeros(fit.coefficients().nrows());
        c[1] = 1.;
        let t = fit.t_contrast(c.view()).unwrap();
        for a in [t.effect, t.standard_error, t.statistic, t.p_value] {
            self.push(a);
        }
    }
}

fn design(n: usize, p: usize) -> Array2<f64> {
    Array2::from_shape_fn((n, p), |(i, j)| {
        ((i as f64 + 0.5) * std::f64::consts::PI * j as f64 / n as f64).cos()
    })
}
fn responses(n: usize, b: usize) -> Array2<f64> {
    let mut seed = 312731u64;
    Array2::from_shape_fn((n, b), |_| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 11) as f64 / 4503599627370496. - 1.
    })
}
fn blocks(out: &mut Output, backend: MatrixBackend, n: usize, p: usize, b: usize) {
    let x = design(n, p);
    let y = responses(n, 8192);
    let slice = y.slice(s![.., 20..20 + b]);
    let packed = slice.to_owned();
    let label = format!("{n}/{p}/{b}");
    measure(&format!("ols/{label}/prepare"), 1, || {
        black_box(LinearModel::new(x.view(), 1e-12).unwrap());
    });
    let model = LinearModel::new(x.view(), 1e-12)
        .unwrap()
        .with_backend(backend);
    let mut w = model.workspace(b).unwrap();
    for (name, data) in [("slice", slice), ("packed", packed.view())] {
        out.fit(model.fit_into(data, &mut w).unwrap());
        measure(&format!("ols/{label}/{name}"), 4, || {
            black_box(model.fit_into(data, &mut w).unwrap());
        });
    }
    measure(&format!("ols/{label}/copy-and-fit"), 3, || {
        black_box(model.fit_into(slice.to_owned().view(), &mut w).unwrap());
    });
    let sel = ObservationSelection::new(vec![n / 2; 2], (0..n).filter(|i| i % 25 != 12).collect())
        .unwrap();
    let xs = sel.select(x.view()).unwrap();
    let ys = sel.select(packed.view()).unwrap();
    let all = ObservationSelection::new(vec![n / 2; 2], (0..n).collect()).unwrap();
    let phi = vec![vec![0.4, -0.15, 0.08, -0.04]; 2];
    let full = GlsModel::new(
        x.view(),
        ArPlan::new(vec![n / 2; 2], phi.clone(), ArStart::Stationary).unwrap(),
        1e-12,
    )
    .unwrap()
    .with_backend(backend);
    let mut wf = full.workspace(b).unwrap();
    out.fit(full.fit_into(packed.view(), &mut wf).unwrap());
    measure(&format!("full-ar4/{label}"), 3, || {
        black_box(full.fit_into(packed.view(), &mut wf).unwrap());
    });
    for order in [1, 4] {
        let phi = vec![phi[0][..order].to_vec(); 2];
        for (name, selection, gap, design, y) in [
            ("all", &all, GapPolicy::Preserve, &x, &packed),
            ("restart", &sel, GapPolicy::Restart, &xs, &ys),
            ("preserve", &sel, GapPolicy::Preserve, &xs, &ys),
        ] {
            let key = format!("selected-ar{order}/{label}/{name}");
            let make = || {
                SelectedArPlan::new(selection.clone(), phi.clone(), ArStart::Stationary, gap)
                    .unwrap()
            };
            measure(&format!("{key}/prepare"), 1, || {
                black_box(make());
            });
            let gls = GlsModel::new(design.view(), make(), 1e-12)
                .unwrap()
                .with_backend(backend);
            let mut ws = gls.workspace(b).unwrap();
            let mut transformed = Array2::zeros(y.dim());
            gls.noise_plan()
                .apply_into(y.view(), transformed.view_mut())
                .unwrap();
            out.push(
                gls.noise_plan()
                    .apply(design.view())
                    .unwrap()
                    .iter()
                    .copied(),
            );
            out.push(transformed.iter().copied());
            out.fit(gls.fit_into(y.view(), &mut ws).unwrap());
            measure(&format!("{key}/whiten"), 2, || {
                gls.noise_plan()
                    .apply_into(y.view(), transformed.view_mut())
                    .unwrap();
                black_box(&transformed);
            });
            measure(&format!("{key}/fit"), 2, || {
                black_box(gls.fit_into(y.view(), &mut ws).unwrap());
            });
        }
    }
    let noise = responses(n, 64);
    let estimate = || {
        estimate_selected_ar(
            x.view(),
            noise.view(),
            SelectedArOptions {
                selection: sel.clone(),
                gaps: GapPolicy::Preserve,
                pooling: Pooling::Global,
                order: 4,
                max_lag: 10,
                relative_tolerance: 1e-12,
            },
        )
        .unwrap()
    };
    let est = estimate();
    out.push(est.diagnostics.coefficients.iter().flatten().copied());
    out.push(est.diagnostics.corrected_acvf.iter().flatten().copied());
    out.fit(est.model.fit(ys.view()).unwrap().as_view());
    measure(&format!("estimate-ar4/{label}"), 1, || {
        black_box(estimate());
    });
}

fn reml(out: &mut Output, backend: MatrixBackend) {
    let x = design(300, 32);
    let mut c = Array2::zeros((2, 32));
    c[(0, 1)] = 1.;
    c[(1, 2)] = 1.;
    let sel = ObservationSelection::new(vec![150; 2], (0..300).collect()).unwrap();
    let model = RemlDesign::new(x.view(), sel, &[c.view()], Some(&[0]), 1e-12)
        .unwrap()
        .with_backend(backend);
    let grid = RemlSearch::refined(5, 0.8, 0.8, false).unwrap();
    for bytes in [(8 << 20) - 8192, 8 << 20] {
        let cache = model.prepare_search(&grid, bytes).unwrap();
        out.push([
            cache.cached_factors() as f64,
            cache.cached_numeric_bytes() as f64,
        ]);
        measure(&format!("cache/{bytes}"), 1, || {
            black_box(model.prepare_search(&grid, bytes).unwrap());
        });
    }
    let y = responses(300, 256);
    for banded in [false, true] {
        let mut search = RemlSearch::refined(3, 0.8, 0.8, false).unwrap();
        if banded {
            search = search.with_afni_cutoff(0.0001).unwrap();
        }
        let prep = model.prepare_search(&search, 32 << 20).unwrap();
        let fit = prep.fit_block(y.view()).unwrap();
        out.push([
            fit.candidate_evaluations as f64,
            fit.candidate_preparations as f64,
        ]);
        for voxel in fit.voxels {
            let RemlVoxel::Fit {
                noise,
                coefficients,
                variance,
                objective,
                tests,
                full_f,
            } = voxel
            else {
                panic!("invalid benchmark fit")
            };
            out.push([noise.ar(), noise.ma(), variance, objective, full_f.unwrap()]);
            out.push(coefficients);
            for t in tests {
                out.push(t.effects);
                out.push(t.standard_errors);
                out.push(t.t);
                out.push([t.f, t.numerator_df as f64]);
            }
        }
        measure(if banded { "reml/banded" } else { "reml/exact" }, 1, || {
            black_box(prep.fit_block(y.view()).unwrap());
        });
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let backend = match args.next().as_deref() {
        Some("portable") => MatrixBackend::Portable,
        #[cfg(all(feature = "accelerate", target_os = "macos"))]
        Some("accelerate") => MatrixBackend::Accelerate,
        _ => panic!("backend required"),
    };
    let mut out = Output(BufWriter::new(File::create(args.next().unwrap()).unwrap()));
    for (n, p, b) in [
        (300, 8, 128),
        (300, 32, 128),
        (300, 32, 1024),
        (1200, 8, 128),
        (1200, 32, 256),
    ] {
        blocks(&mut out, backend, n, p, b);
    }
    reml(&mut out, backend);
    out.0.flush().unwrap();
}
