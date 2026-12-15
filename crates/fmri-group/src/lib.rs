//! Identified independent-subject group analysis over bounded feature blocks.
//!
//! One scalar first-level estimand per cohort. OLS estimates residual scale;
//! common-effect, DL, PM and REML meta-regression treat supplied sampling variances as
//! fixed for inference, retaining their original provenance in the run receipt.
//! Weighted regression supports named group contrasts and their joint covariance.
//! Repeated participants use the separate covariance-bound repeated-model API.
//! Group permutations require explicit symmetry/exchangeability assumptions;
//! their declared-family max-T correction spans execution blocks.
mod cohort;
mod fit;
mod influence;
mod meta_regression;
mod multiplicity;
mod participant_mean;
mod portable;
mod repeated;
mod resampling;
pub use cohort::*;
pub use fit::*;
pub use influence::*;
pub use meta_regression::*;
pub use multiplicity::*;
pub use participant_mean::*;
pub use portable::*;
pub use repeated::*;
pub use resampling::*;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid group input: {0}")]
    Invalid(&'static str),
    #[error("group working buffer budget exceeded")]
    Budget,
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Dataset(#[from] fmri_data::FmriDatasetError),
    #[error(transparent)]
    Fit(#[from] fmri_reg::FitError),
}
pub type Result<T> = std::result::Result<T, Error>;
fn nonblank(s: &str) -> bool {
    !s.trim().is_empty()
}
