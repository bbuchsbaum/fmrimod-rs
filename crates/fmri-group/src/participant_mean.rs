//! Equal-participant inference for a complete sample of independent effects.
use crate::Status;
use ndarray::ArrayView1;
use statrs::distribution::{ContinuousCDF, StudentsT};

/// Experimental, two-sided inference for the arithmetic population mean.
/// The reported statistic is the transformed pivot at a zero mean.
#[derive(Clone, Copy, Debug)]
pub struct ParticipantMean {
    pub n: usize,
    pub mean: f64,
    pub standard_error: f64,
    pub skewness: f64,
    pub statistic: f64,
    pub p_value: f64,
    pub interval_95: [f64; 2],
}

// G(t) = ((1 + a*t)^3 - 1)/(3*a) + a/2 is monotone even
// far in the tails. Rationalize its inverse to cover a = 0 exactly.
fn inverse(z: f64, a: f64) -> f64 {
    let v = z - a * 0.5;
    let r = (1. + 3. * a * v).cbrt();
    3. * v / (1. + r + r * r)
}

/// Estimate an unadjusted population mean with one effect per independent,
/// identically distributed participant. Ignores precision by construction.
/// Use only for complete, comparable, unbiased effects. Missing effects fail
/// explicitly. Three observations are needed to define adjusted skewness.
///
/// Experimental Hall-style cubic transform with adjusted sample skewness
/// and Student t critical values. Approximate even under Gaussian sampling.
/// Does not estimate heterogeneity, correct bias in the individual effects,
/// or handle selection, covariates or repeated observations. Choose before
/// looking at results. See the SL2 study for evaluated regimes and limits.
pub fn participant_mean_95(effects: ArrayView1<'_, f64>) -> Result<ParticipantMean, Status> {
    let n = effects.len();
    if n < 3 {
        return Err(Status::InsufficientObservations);
    }
    if effects.iter().any(|v| !v.is_finite()) {
        return Err(Status::MissingObservation);
    }
    let anchor = effects[0];
    let scale = effects
        .iter()
        .map(|y| (y - anchor).abs())
        .fold(0., f64::max);
    if scale == 0. {
        return Err(Status::DegenerateVariance);
    }
    if !scale.is_finite() {
        return Err(Status::NumericalFailure);
    }
    let m = n as f64;
    let centered = || effects.iter().map(|y| (y - anchor) / scale);
    let offset = centered().sum::<f64>() / m;
    let mean = anchor + scale * offset;
    let (mut ss, mut third) = (0., 0.);
    for x in centered() {
        let d = x - offset;
        ss += d * d;
        third += d * d * d;
    }
    let sd = (ss / (m - 1.)).sqrt();
    let standard_error = scale * (sd / m.sqrt());
    let skewness = m * third / ((m - 1.) * (m - 2.) * sd.powi(3));
    let a = skewness / (3. * m.sqrt());
    let t = mean / standard_error;
    let at = a * t;
    let statistic = t * (1. + at * (1. + at / 3.)) + a * 0.5;
    if !statistic.is_finite() || !standard_error.is_normal() {
        return Err(Status::NumericalFailure);
    }
    let reference = StudentsT::new(0., 1., m - 1.).unwrap();
    let critical = reference.inverse_cdf(0.975);
    let interval_95 = [critical, -critical].map(|z| mean - standard_error * inverse(z, a));
    let p_value = 2. * reference.sf(statistic.abs());
    if !interval_95.iter().all(|z| z.is_finite())
        || interval_95[0] >= interval_95[1]
        || !(0.0..=1.0).contains(&p_value)
    {
        return Err(Status::NumericalFailure);
    }
    Ok(ParticipantMean {
        n,
        mean,
        standard_error,
        skewness,
        statistic,
        p_value,
        interval_95,
    })
}
