//! Example with two regions of different persistence, one run, no censoring.
//! This illustrates data layout and model calls, not interval calibration.
use fmri_noise::{GapPolicy, ObservationSelection};
use fmri_reg::{
    components::{FastDesign, FastOptions},
    local_spectrum::{LocalSpectrum, Neighborhoods, SpectrumOptions},
    spatial::{SpatialAr, VoxelGrid},
    temporal::TemporalDesign,
    Result,
};
use ndarray::{array, s, Array2};

fn main() -> Result<()> {
    let n = 128;
    let sites: Vec<_> = (0..16)
        .flat_map(|i| (0..12).map(move |j| [i, j, 0]))
        .collect();
    let tr = 2.;
    let x = Array2::from_shape_fn((n, 3), |(i, j)| {
        let t = i as f64 * tr;
        [
            1.,
            (i as f64 - 63.5) / 64.,
            (std::f64::consts::TAU * t / 40.).sin(),
        ][j]
    });
    let contrast = array![0., 0., 1.];
    let mut y = Array2::zeros((n, sites.len()));
    // Deterministic, unit variance uniform innovations for the example.
    let mut seed = 12378256u64;
    for (j, site) in sites.iter().enumerate() {
        let a: f64 = if site[0] < 8 { 0.15 } else { 0.78 };
        let mut error = 0.;
        for i in 0..n + 100 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = (seed >> 11) as f64 / (1u64 << 53) as f64;
            error = a * error + (1. - a * a).sqrt() * 12_f64.sqrt() * (u - 0.5);
            if i >= 100 {
                let k = i - 100;
                y[(k, j)] = 250. + x[(k, 1)] + 0.6 * x[(k, 2)] + error;
            }
        }
    }
    // Enumerate locations in the same order as response columns.
    let grid = VoxelGrid::new(sites, [2.5, 2.5, 3.])?;
    let fwhm = 2.4 * (8. * std::f64::consts::LN_2).sqrt();
    let kernel = |i| grid.gaussian(i, fwhm, 6.48);
    let neighbors = Neighborhoods::new((0..y.ncols()).map(kernel).collect::<Result<_>>()?)?;
    let selection = ObservationSelection::new(vec![n], (0..n).collect())?;
    let d = TemporalDesign::new(x.view(), selection, 1e-12)?;
    let spatial = SpatialAr::new(d.clone(), GapPolicy::Preserve, 6, 16)?;
    let spectral = LocalSpectrum::new(d.clone(), tr)?;
    let fast = FastDesign::new(d, tr)?;
    let ar = spatial.prepare(y.view())?;
    let estimates = spectral.estimate(y.view(), &neighbors, SpectrumOptions::default())?;
    let common = fast.estimate(y.view(), FastOptions::default())?;
    // Contrasts keep their original spatial and signal resolution.
    println!("voxel method      lag1    effect   conditional_SE");
    for i in [4 * 12 + 6, 12 * 12 + 6] {
        let target = y.slice(s![.., i..=i]);
        let local = ar.estimate(&kernel(i)?)?;
        let rows = [
            (
                "local-AR6",
                local.autocorrelation(1)[1],
                local.t_contrast(target, contrast.view())?,
            ),
            (
                "pooled",
                common.plan().correlation()[(0, 1)],
                fast.design()
                    .t_contrast(common.plan(), target, contrast.view())?,
            ),
            (
                "adaptive",
                estimates.autocorrelation(i)?[1],
                estimates.t_contrast(i, target, contrast.view())?,
            ),
        ];
        for (name, lag, test) in rows {
            println!(
                "{i:5} {name:10} {lag:6.3}  {:7.3}   {:7.3}",
                test.effect[0], test.standard_error[0]
            );
        }
        println!(
            "adaptive AR(6) prediction weights {:.3?}",
            estimates.predictor(i, 6)?
        );
    }
    Ok(())
}
