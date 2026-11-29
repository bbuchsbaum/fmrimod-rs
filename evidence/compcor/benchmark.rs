use std::num::NonZeroUsize;
use std::time::Instant;

use fmrimod::{
    confounds::{estimate_compcor, CompCorOptions, CompCorPool},
    dataset::{FeatureAxis, FeatureId, FeatureSpace, IndexSpace, MemoryBudget, ObservationId},
    noise::ObservationSelection,
    session::LoadedSubject,
};
use ndarray::Array2;

fn main() {
    let block: usize = std::env::args().nth(1).unwrap().parse().unwrap();
    let (scans, voxels) = (180, 8_000);
    let factors = |i: usize, j: usize| {
        (i as f64 / 2.7).sin() * (1.0 + (j % 13) as f64 / 10.0)
            + (i as f64 / 8.0).cos() * (0.5 - (j % 17) as f64 / 15.0)
    };
    let data = Array2::from_shape_fn((scans, voxels), |(i, j)| {
        100.0 + i as f64 * 0.002 + factors(i, j)
    });
    let rows = (0..scans)
        .map(|i| ObservationId::new(format!("scan-{i}")).unwrap())
        .collect();
    let grid = FeatureSpace::Index(
        IndexSpace::new(
            "synthetic",
            (0..voxels)
                .map(|i| FeatureId::new(format!("voxel-{i}")).unwrap())
                .collect(),
        )
        .unwrap(),
    );
    let source = LoadedSubject::from_f64(
        data,
        rows,
        FeatureAxis::from_space(grid.clone()).unwrap(),
        "synthetic",
        "v1",
    )
    .unwrap();
    let selection = ObservationSelection::new(vec![scans], (0..scans).collect()).unwrap();
    let drift = Array2::from_shape_fn((scans, 1), |(i, _)| i as f64);
    let start = Instant::now();
    let result = estimate_compcor(
        &source,
        &selection,
        drift.view(),
        CompCorPool::Anatomical(&grid),
        CompCorOptions {
            components: NonZeroUsize::new(2).unwrap(),
            block_features: NonZeroUsize::new(block).unwrap(),
            budget: MemoryBudget::new(128 << 20),
        },
    )
    .unwrap();
    let elapsed = start.elapsed().as_secs_f64();
    let run = &result.receipt().runs[0];
    let scores = &result.scores()[0];
    let mut a: Vec<_> = (0..scans).map(|i| (i as f64 / 2.7).sin()).collect();
    let mut b: Vec<_> = (0..scans).map(|i| (i as f64 / 8.0).cos()).collect();
    for signal in [&mut a, &mut b] {
        let middle = (scans - 1) as f64 / 2.0;
        let mean = signal.iter().sum::<f64>() / scans as f64;
        let sum_t2 = (0..scans).map(|i| (i as f64 - middle).powi(2)).sum::<f64>();
        let slope = signal
            .iter()
            .enumerate()
            .map(|(i, x)| (i as f64 - middle) * x)
            .sum::<f64>()
            / sum_t2;
        for (i, x) in signal.iter_mut().enumerate() {
            *x -= mean + slope * (i as f64 - middle);
        }
    }
    let normalize = |signal: &mut [f64]| {
        let norm = signal.iter().map(|x| x * x).sum::<f64>().sqrt();
        for x in signal {
            *x /= norm;
        }
    };
    normalize(&mut a);
    let overlap = a.iter().zip(&b).map(|(x, y)| x * y).sum::<f64>();
    for (&x, y) in a.iter().zip(&mut b) {
        *y -= x * overlap;
    }
    normalize(&mut b);
    let mut projector_error = 0.0_f64;
    for i in 0..scans {
        for j in 0..scans {
            let expected = a[i] * a[j] + b[i] * b[j];
            let actual = scores.row(i).dot(&scores.row(j)) / (scans - 1) as f64;
            projector_error = projector_error.max((actual - expected).abs());
        }
    }
    assert!(projector_error < 1e-11);
    assert_eq!(run.reference_voxels.len(), voxels);
    assert_eq!(run.effective_rank, 2);
    println!(
        "block={block} elapsed={elapsed:.6} singular={:.8},{:.8} projector_error={projector_error:.3e}",
        run.singular_values[0], run.singular_values[1],
    );
}
