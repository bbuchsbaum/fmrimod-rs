//! First-level voxelwise stationary ARMA(1,1) REML.
//!
//! Prepare an original-row design with [BoundReml], then fit an assay or a
//! reader in ordered voxel blocks. The search estimates covariance per voxel.
//! Reported contrast uncertainty conditions on the selected covariance.
pub use fmri_noise::{Arma11, ObservationSelection};
pub use fmri_reg::dataset::BlockOptions;
pub use fmri_reg::reml::{
    BoundReml, PreparedReml, RemlDesign, RemlFit, RemlSearch, RemlTest, RemlVoxel,
};
