//! Event specifications for fMRI design matrices.

pub mod cells;
pub mod dataframe_conversion;
pub mod event_basis;
pub mod event_factor;
pub mod event_hrf;
pub mod event_matrix;
pub mod event_term;
pub mod event_variable;

// Re-export main event types
pub use cells::Cells;
pub use dataframe_conversion::{events_from_dataframe, FromDataFrame};
pub use event_basis::EventBasis;
pub use event_factor::EventFactor;
pub use event_hrf::HrfEvent;
pub use event_matrix::EventMatrix;
pub use event_term::EventTerm;
pub use event_variable::EventVariable;

use crate::types::{DurationArray, OnsetArray, TimeArray, ValidationError};

/// Visit (event, sample) pairs. Variable and factor events cover centered
/// acquisition intervals. Matrix and expanded basis events sample at points.
/// At abutting block edges use the center time to choose exactly one side.
/// Genuine simultaneous events always contribute separately.
fn visit_samples(
    onsets: &OnsetArray,
    durations: &DurationArray,
    points: &TimeArray,
    centered_single_tr: Option<f64>,
    mut add: impl FnMut(usize, usize),
) -> Result<(), ValidationError> {
    if points.is_empty() || points.iter().any(|v| !v.is_finite()) {
        return Err(ValidationError::InvalidParameter(
            "expected nonempty finite sampling times".into(),
        ));
    }
    let mut starts = Vec::new();
    let mut ends = Vec::new();
    if centered_single_tr.is_some() {
        for (&start, &duration) in onsets.iter().zip(durations) {
            if duration > 0. {
                starts.push(start);
                ends.push(start + duration);
            }
        }
        starts.sort_by(f64::total_cmp);
        ends.sort_by(f64::total_cmp);
    }
    // Compare adjacent edges within a few units of floating point roundoff.
    let tolerance = |t: f64| 4. * f64::EPSILON * t.abs().max(1.);
    let touches = |edges: &[f64], t: f64| {
        let i = edges.partition_point(|&x| x < t - tolerance(t));
        edges.get(i).is_some_and(|&x| x <= t + tolerance(t))
    };
    for (i, (&start, &duration)) in onsets.iter().zip(durations).enumerate() {
        if duration == 0. {
            let (j, _) = points
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| (**a - start).abs().total_cmp(&(**b - start).abs()))
                .unwrap();
            add(i, j);
            continue;
        }
        let end = start + duration;
        let shared_start = touches(&ends, start);
        let shared_end = touches(&starts, end);
        for (j, &time) in points.iter().enumerate() {
            let active = if let Some(default_tr) = centered_single_tr {
                let tr = if j + 1 < points.len() {
                    points[j + 1] - time
                } else if j > 0 {
                    time - points[j - 1]
                } else {
                    default_tr
                };
                let after = if shared_start {
                    time >= start - tolerance(start)
                } else {
                    time + tr / 2. > start
                };
                let before = if shared_end {
                    time < end - tolerance(end)
                } else {
                    time - tr / 2. < end
                };
                after && before
            } else {
                time >= start && time < end
            };
            if active {
                add(i, j);
            }
        }
    }
    Ok(())
}
