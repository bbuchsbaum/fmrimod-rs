//! Copy to crates/fmrimod/examples/selected_setup.rs in each scratch checkout.
use fmrimod::{
    dataset::{Axis, FeatureAxis, FeatureId, FeatureSpace, IndexSpace, ObservationId},
    noise::{GapPolicy, ObservationSelection, Pooling},
    outputs::{DesignColumn, DesignColumns},
    regression::MatrixBackend,
    session::{LoadedSubject, ModelSpec, NoisePolicy, SelectedNoise, SessionError, SubjectSession},
};
use ndarray::Array2;
use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
    time::Instant,
};

struct Meter;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static CALLS: AtomicUsize = AtomicUsize::new(0);
fn add(bytes: usize) {
    CALLS.fetch_add(1, Relaxed);
    let now = LIVE.fetch_add(bytes, Relaxed) + bytes;
    PEAK.fetch_max(now, Relaxed);
}
// SAFETY: delegate the exact request and layout to the system allocator.
// Count only successful Rust requests, excluding native backend allocations.
unsafe impl GlobalAlloc for Meter {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            add(l.size());
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(l) };
        if !p.is_null() {
            add(l.size());
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Relaxed);
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, l, n) };
        if !q.is_null() {
            LIVE.fetch_sub(l.size(), Relaxed);
            add(n);
        }
        q
    }
}
#[global_allocator]
static METER: Meter = Meter;

fn run(n: usize, p: usize, distinct: bool, repeat: usize) {
    let observations: Vec<_> = (0..n)
        .map(|i| ObservationId::new(format!("t{i}")).unwrap())
        .collect();
    let ids: Vec<_> = (0..64)
        .map(|i| FeatureId::new(format!("v{i}")).unwrap())
        .collect();
    let space = IndexSpace::new("test", ids.clone()).unwrap();
    let axis =
        FeatureAxis::new(Axis::new(ids, vec![]).unwrap(), FeatureSpace::Index(space)).unwrap();
    let mut seed = 312731u64;
    let y = Array2::from_shape_fn((n, 64), |_| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 11) as f64 / 4503599627370496. - 1.
    });
    let mut session = SubjectSession::new(
        LoadedSubject::from_f64(y, observations.clone(), axis, "synthetic", "1").unwrap(),
    );
    let selection =
        ObservationSelection::new(vec![n / 2; 2], (0..n).filter(|i| i % 25 != 12).collect())
            .unwrap();
    let noise_rows = distinct.then(|| {
        ObservationSelection::new(
            vec![n / 2; 2],
            selection
                .retained_indices()
                .iter()
                .copied()
                .filter(|i| i % 25 != 20)
                .collect(),
        )
        .unwrap()
    });
    let spec = ModelSpec {
        design: Array2::from_shape_fn((n, p), |(i, j)| {
            ((i as f64 + 0.5) * std::f64::consts::PI * j as f64 / n as f64).cos()
        }),
        observation_ids: observations,
        columns: DesignColumns::new(
            (0..p)
                .map(|j| DesignColumn::new(format!("x{j}"), "1", "cos").unwrap())
                .collect(),
        )
        .unwrap(),
        noise: NoisePolicy::Selected {
            selection,
            noise: SelectedNoise::EstimateAr {
                noise_rows,
                order: 4,
                correction_max_lag: 10,
                pooling: Pooling::Global,
                gaps: GapPolicy::Preserve,
                feature_indices: (0..64).collect(),
            },
        },
        tolerance: 1e-12,
        backend: MatrixBackend::Portable,
    };
    let Err(SessionError::Budget { required, .. }) = session.prepare(&spec, 0) else {
        panic!("budget must reject")
    };
    assert!(matches!(
        session.prepare(&spec, required - 1),
        Err(SessionError::Budget { .. })
    ));
    eprintln!("prepare {n} {p} {distinct} {repeat}");
    let start = LIVE.load(Relaxed);
    CALLS.store(0, Relaxed);
    PEAK.store(start, Relaxed);
    let t = Instant::now();
    let status = session.prepare(&spec, required).unwrap();
    let elapsed = t.elapsed().as_secs_f64() * 1e3;
    let peak = PEAK.load(Relaxed) - start;
    let retained = LIVE.load(Relaxed) - start;
    let calls = CALLS.load(Relaxed);
    let receipt = status.receipt();
    let d = receipt.selected_noise_diagnostics.as_ref().unwrap();
    println!(
        "{}",
        serde_json::json!({"n":n,"p":p,"distinct":distinct,"repeat":repeat,"ms":elapsed,
        "required_numeric_bytes":required,"calls":calls,"peak_extra_live_bytes":peak,"retained_bytes":retained,
        "peak_above_retained_bytes":peak-retained,"rank":receipt.rank,"df":receipt.residual_df,
        "noise_rank":d.design_rank,"phi":d.coefficients,"pairs":d.pair_counts,"moments":d.corrected_acvf,
        "condition":d.correction_condition,"scale":d.residual_scale})
    );
}
fn main() {
    for repeat in 0..6 {
        for (n, p) in [(300, 32), (1200, 8)] {
            for different in [false, true] {
                run(n, p, different, repeat);
            }
        }
    }
}
