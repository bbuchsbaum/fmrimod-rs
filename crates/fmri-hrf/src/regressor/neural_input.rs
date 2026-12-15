//! Neural input generation for fMRI regressors.

use crate::error::Result;
use ndarray::Array1;
use std::collections::HashMap;

/// Generate neural input time series from events.
///
/// This function creates a boxcar time series representing neural activity,
/// where each event contributes its amplitude during its duration.
/// Labels are bin starts on the requested grid. Impulses occupy the containing
/// bin. Blocks include both endpoint bins, clipped to the requested window.
/// Overlapping contributions add. This sampled trace is separate from HRF
/// convolution, which integrates block contributions at sub-bin precision.
///
/// # Arguments
/// * `onsets` - Event onset times
/// * `durations` - Event durations
/// * `amplitudes` - Event amplitudes
/// * `start` - Start time
/// * `end` - End time
/// * `resolution` - Time resolution
///
/// # Returns
/// Tuple of (time_points, neural_input_values)
pub fn neural_input_core(
    onsets: &[f64],
    durations: &[f64],
    amplitudes: &[f64],
    start: f64,
    end: f64,
    resolution: f64,
) -> Result<(Array1<f64>, Array1<f64>)> {
    use crate::error::HrfError::InvalidInput;
    if !(resolution.is_finite()
        && resolution > 0.
        && start.is_finite()
        && end.is_finite()
        && end >= start)
    {
        return Err(InvalidInput(
            "need a finite ordered time window and positive finite resolution".into(),
        ));
    }
    if onsets.len() != durations.len() || onsets.len() != amplitudes.len() {
        return Err(InvalidInput(
            "onsets, durations and amplitudes must have the same length".into(),
        ));
    }
    // A decimal grid endpoint such as 0.3 / 0.1 can round just below 3.
    let bin = |t: f64| {
        let q = (t - start) / resolution;
        let close = (q - q.round()).abs() <= 4. * f64::EPSILON * q.abs().max(1.);
        (if close { q.round() } else { q.floor() }) as usize
    };
    let too_large = || InvalidInput("time grid too large".into());
    let n = bin(end).checked_add(1).ok_or_else(too_large)?;
    let mut diff = Vec::<f64>::new();
    diff.try_reserve_exact(n).map_err(|_| too_large())?;
    diff.resize(n, 0.);
    for ((&onset, &duration), &amplitude) in onsets.iter().zip(durations).zip(amplitudes) {
        let stop = onset + duration;
        if !onset.is_finite() || !stop.is_finite() || duration < 0. || !amplitude.is_finite() {
            return Err(InvalidInput(
                "events need finite times and amplitudes and nonnegative durations".into(),
            ));
        }
        if stop < start || onset > end {
            continue;
        }
        let first = bin(onset.max(start));
        let last = bin(stop.min(end));
        diff[first] += amplitude;
        if last + 1 < n {
            diff[last + 1] -= amplitude;
        }
    }
    let mut total = 0.;
    for value in &mut diff {
        total += *value;
        if !total.is_finite() {
            return Err(InvalidInput("neural input overflow".into()));
        }
        *value = total;
    }
    let times = Array1::from_shape_fn(n, |i| start + i as f64 * resolution);
    Ok((times, Array1::from_vec(diff)))
}

/// Generate neural input time series from a Regressor.
///
/// # Arguments
/// * `regressor` - Regressor object
/// * `start` - Start time in seconds
/// * `end` - End time in seconds (if None, auto-determined)
/// * `resolution` - Time resolution in seconds
///
/// # Returns
/// HashMap with 'time' and 'neural_input' arrays
pub fn neural_input(
    regressor: &crate::regressor::core::Regressor,
    start: Option<f64>,
    end: Option<f64>,
    resolution: Option<f64>,
) -> Result<HashMap<String, Array1<f64>>> {
    let start = start.unwrap_or(0.0);
    let resolution = resolution.unwrap_or(0.33);

    let end = end.unwrap_or_else(|| {
        if regressor.onsets.is_empty() {
            start + regressor.span
        } else {
            let max_end: f64 = regressor
                .onsets
                .iter()
                .zip(regressor.durations.iter())
                .map(|(onset, duration)| onset + duration)
                .fold(f64::NEG_INFINITY, f64::max);
            (max_end + 10.0).max(start)
        }
    });

    let (time, neural) = neural_input_core(
        &regressor.onsets,
        &regressor.durations,
        &regressor.amplitudes,
        start,
        end,
        resolution,
    )?;

    let mut result = HashMap::new();
    result.insert("time".to_string(), time);
    result.insert("neural_input".to_string(), neural);

    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn neural_input_clips_signed_events_to_the_requested_window() {
        let (_, signal) = neural_input_core(
            &[-2., -1., -1., 2.5],
            &[0., 0.5, 2., 0.],
            &[3., 4., 1., 5.],
            0.,
            2.,
            1.,
        )
        .unwrap();
        assert_eq!(signal.to_vec(), vec![1., 1., 0.]);
    }

    #[test]
    fn test_neural_input_impulse() {
        let onsets = vec![1.0, 2.0, 3.0];
        let durations = vec![0.0, 0.0, 0.0];
        let amplitudes = vec![1.0, 1.0, 1.0];

        let (_time, neural) =
            neural_input_core(&onsets, &durations, &amplitudes, 0.0, 5.0, 0.1).unwrap();

        // Check that we have spikes at the right times
        let spike_indices: Vec<usize> = neural
            .iter()
            .enumerate()
            .filter(|(_, &val)| val > 0.0)
            .map(|(idx, _)| idx)
            .collect();

        // Should have 3 spikes
        assert!(spike_indices.len() >= 3);
    }

    #[test]
    fn test_neural_input_blocks() {
        let onsets = vec![1.0, 3.0];
        let durations = vec![1.0, 1.0];
        let amplitudes = vec![1.0, 2.0];

        let (_time, neural) =
            neural_input_core(&onsets, &durations, &amplitudes, 0.0, 6.0, 0.1).unwrap();

        // Check values during blocks
        // First block (t=1 to t=2, amplitude=1)
        let idx_1_5 = ((1.5 / 0.1) as usize).min(neural.len() - 1);
        assert_relative_eq!(neural[idx_1_5], 1.0, epsilon = 0.1);

        // Second block (t=3 to t=4, amplitude=2)
        let idx_3_5 = ((3.5 / 0.1) as usize).min(neural.len() - 1);
        assert_relative_eq!(neural[idx_3_5], 2.0, epsilon = 0.1);

        // Outside blocks
        assert_eq!(neural[0], 0.0);
        assert_eq!(neural[neural.len() - 1], 0.0);
    }

    #[test]
    fn test_neural_input_overlapping() {
        let onsets = vec![1.0, 1.5];
        let durations = vec![1.0, 1.0];
        let amplitudes = vec![1.0, 1.0];

        let (_time, neural) =
            neural_input_core(&onsets, &durations, &amplitudes, 0.0, 4.0, 0.1).unwrap();

        // During overlap (t=1.5 to t=2), should sum to 2
        let idx_1_7 = ((1.7 / 0.1) as usize).min(neural.len() - 1);
        assert_relative_eq!(neural[idx_1_7], 2.0, epsilon = 0.1);
    }
}
