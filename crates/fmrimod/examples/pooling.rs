//! Choose a pooling method from a single mask without activation labels.
//! Usage: cargo run --release -p fmrimod --example pooling
use fmri_noise::ObservationSelection;
use fmri_reg::Result;
use fmrimod::pooling::PoolingPlan;
use ndarray::{array, Array2};

fn main() -> Result<()> {
    let n = 180;
    let tr = 1.5;
    let sites: Vec<_> = (0..16)
        .flat_map(|i| (0..14).map(move |j| [i, j, 0]))
        .collect();
    let x = Array2::from_shape_fn((n, 3), |(i, j)| {
        let t = i as f64 * tr;
        [1., t / 270., (t * std::f64::consts::TAU / 30.).sin()][j]
    });
    let mut y = Array2::zeros((n, sites.len()));
    let mut seed = 4119583u64;
    // A field of AR(1) time series with different persistence in two regions.
    for (j, site) in sites.iter().enumerate() {
        let a: f64 = if site[0] < 8 { 0.12 } else { 0.75 };
        let mut error = 0.;
        for k in 0..n + 90 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = (seed >> 11) as f64 / (1u64 << 53) as f64;
            error = a * error + (1. - a * a).sqrt() * 12_f64.sqrt() * (u - 0.5);
            if k >= 90 {
                y[(k - 90, j)] = 100. + 0.25 * x[(k - 90, 2)] + error;
            }
        }
    }
    // A fixed set of spatial columns. Selection uses no activation mask.
    let assessment: Vec<_> = (0..sites.len()).collect();
    let selection = ObservationSelection::new(vec![n], (0..n).collect())?;
    let plan = PoolingPlan::new(x.view(), selection, tr, sites, [2.5, 2.5, 3.])?;
    let fit = plan.fit(y.view(), &assessment)?;
    println!("{:?}", fit.decision());
    for j in [63, 175] {
        let test = fit.t_contrast(j, array![0., 0., 1.].view())?;
        println!(
            "voxel {j}, lag one {:.3}, effect {:.3}, conditional SE {:.3}",
            fit.autocorrelation(j)?[1],
            test.effect[0],
            test.standard_error[0]
        );
        println!("six-lag predictor {:.3?}", fit.predictor6(j)?);
    }
    Ok(())
}
