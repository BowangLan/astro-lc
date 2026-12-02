//! Equal-duration binning shared with the production TypeScript contract.
//! Boundary construction follows Astropy 8.0.3 (BSD-3-Clause; LICENSE-ASTROPY):
//! https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/timeseries/binned.py
//! https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/timeseries/downsample.py
//! Lightkurve behavior reference (MIT; see LICENSE-LIGHTKURVE):
//! https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/lightcurve.py

#[derive(Debug, Clone)]
pub struct BinnedLightCurve {
    pub time: Vec<f64>,
    pub flux: Vec<f64>,
    pub flux_error: Vec<f64>,
    pub counts: Vec<u32>,
    pub member_offsets: Vec<u32>,
    pub member_source_indices: Vec<u32>,
    pub bin_start: f64,
    pub bin_size: f64,
}

pub fn validate_columns(
    time: &[f64],
    flux: &[f64],
    errors: Option<&[f64]>,
    indices: &[u32],
) -> Result<(), String> {
    if flux.len() != time.len()
        || indices.len() != time.len()
        || errors.is_some_and(|e| e.len() != time.len())
    {
        return Err("Light-curve columns must have aligned lengths.".into());
    }
    if time.len() > u32::MAX as usize {
        return Err("Cadence membership exceeds uint32 capacity.".into());
    }
    if time.iter().any(|t| !t.is_finite()) {
        return Err("Light-curve times must be finite.".into());
    }
    Ok(())
}

/// Astropy-compatible cumulative bins and start precedence when non-overlapping.
/// NaN-aware mean flux, RMS errors, and population flux
/// scatter when no error is finite. Every cadence retains its source identity.
/// Use separate multiply/add operations to preserve the TypeScript reduction order.
pub fn bin_light_curve(
    time: &[f64],
    flux: &[f64],
    errors: Option<&[f64]>,
    indices: &[u32],
    bin_size: f64,
) -> Result<BinnedLightCurve, String> {
    bin_light_curve_with_parts(time, None, flux, errors, indices, bin_size)
}

/// Bin a prepared fold while retaining its validated native TimeDelta precision.
/// The compensated parts are owned privately by `FoldedBinInput`; callers cannot
/// forge them, and the internal route still validates alignment before use.
pub fn bin_folded_input(
    folded: &crate::fold_input::FoldedBinInput,
    bin_size: f64,
) -> Result<BinnedLightCurve, String> {
    bin_light_curve_with_parts(
        &folded.time,
        Some(&folded.time_parts),
        &folded.flux,
        folded.flux_error.as_deref(),
        &folded.source_indices,
        bin_size,
    )
}

/// Internal composition route: a native folded TimeDelta retains more precision
/// than its exported float64 day value. Raw scalar callers retain their existing
/// float64 input contract via `bin_light_curve` above.
pub(crate) fn bin_light_curve_with_parts(
    time: &[f64],
    time_parts: Option<&[(f64, f64)]>,
    flux: &[f64],
    errors: Option<&[f64]>,
    indices: &[u32],
    bin_size: f64,
) -> Result<BinnedLightCurve, String> {
    let bin_seconds = bin_size * 86400.0;
    if !bin_seconds.is_finite() || bin_size <= 0.0 {
        return Err("Bin size must be finite and positive, in days.".into());
    }
    validate_columns(time, flux, errors, indices)?;
    if let Some(parts) = time_parts {
        if parts.len() != time.len()
            || parts.iter().zip(time).any(|(&(day, fraction), &value)| {
                !day.is_finite() || !fraction.is_finite() || day + fraction != value
            })
        {
            return Err("Compensated bin times must be finite and aligned with day values.".into());
        }
        if parts
            .windows(2)
            .any(|pair| pair[1].0 < pair[0].0 || (pair[1].0 == pair[0].0 && pair[1].1 < pair[0].1))
        {
            return Err("Binning requires sorted compensated times.".into());
        }
    }
    if time.windows(2).any(|pair| pair[1] < pair[0]) {
        return Err("Binning requires sorted times.".into());
    }
    let n = time.len();
    let bin_start = time.first().copied().unwrap_or(0.0);
    let parts = |value| crate::fold_input::day_parts(value, 0.0, None);
    let row_parts = |row: usize| time_parts.map_or_else(|| parts(time[row]), |values| values[row]);
    let origin = if n == 0 { parts(0.0) } else { row_parts(0) };
    let add =
        |a: (f64, f64), b: (f64, f64)| crate::fold_input::day_parts(a.0 + b.0, a.1 + b.1, None);
    let relative = |a: (f64, f64)| {
        let d = crate::fold_input::day_parts(a.0 - origin.0, a.1 - origin.1, None);
        d.0 * 86400.0 + d.1 * 86400.0
    };
    let span = if n == 0 {
        0.0
    } else {
        relative(row_parts(n - 1)) / bin_seconds
    };
    // Check before max: f64::max would turn a NaN span into a valid singleton.
    if !span.is_finite() || span > 100_000.0 {
        return Err("Choose a larger bin size (maximum 100,000 bins).".into());
    }
    let size = if n == 0 {
        0
    } else {
        span.ceil().max(1.0) as usize
    };
    let width = parts(bin_size);
    let half_width = parts(bin_size * 0.5);
    let mut cumulative = 0.0;
    let mut starts = Vec::with_capacity(size);
    let mut ends = Vec::with_capacity(size);
    let mut midpoints = Vec::with_capacity(size);
    for _ in 0..size {
        let start = add(origin, parts(cumulative));
        let start_seconds = relative(start);
        let end_seconds = relative(add(start, width));
        let midpoint = add(start, half_width);
        let midpoint_days = midpoint.0 + midpoint.1;
        if !start_seconds.is_finite() || !end_seconds.is_finite() || !midpoint_days.is_finite() {
            return Err("Bin boundaries and midpoints must be finite.".into());
        }
        starts.push(start_seconds);
        ends.push(end_seconds);
        midpoints.push(midpoint_days);
        cumulative += bin_size;
    }
    // Astropy's global test intentionally falls back to right-closed edges if
    // two-part reconstruction makes any adjacent pair overlap slightly.
    let start_precedence = starts.iter().skip(1).zip(ends.iter()).all(|(s, e)| s >= e);
    let mut members = Vec::with_capacity(n);
    let mut membership = Vec::with_capacity(n);
    let mut end_index = 0;
    let mut start_index = 0;
    for row in 0..n {
        let t = relative(row_parts(row));
        if size == 0 || t < starts[0] || t > ends[size - 1] {
            continue;
        }
        while end_index + 1 < size && ends[end_index] < t {
            end_index += 1;
        }
        while start_index + 1 < size && starts[start_index + 1] <= t {
            start_index += 1;
        }
        let bin = if start_precedence {
            end_index.max(start_index)
        } else {
            end_index
        };
        if t < starts[bin] {
            continue;
        }
        members.push(row);
        membership.push(bin);
    }
    let mut output = BinnedLightCurve {
        time: midpoints,
        flux: vec![f64::NAN; size],
        flux_error: vec![f64::NAN; size],
        counts: vec![0; size],
        member_offsets: vec![0; size + 1],
        member_source_indices: members.iter().map(|&row| indices[row]).collect(),
        bin_start,
        bin_size,
    };
    let use_errors = errors.is_some_and(|values| values.iter().any(|v| v.is_finite()));
    let mut row = 0;
    for bin in 0..size {
        output.member_offsets[bin] = row as u32;
        let start = row;
        let (mut total, mut error_squares) = (0.0, 0.0);
        let (mut finite, mut finite_errors) = (0usize, 0usize);
        while row < members.len() && membership[row] == bin {
            let input_row = members[row];
            if !flux[input_row].is_nan() {
                total += flux[input_row];
                finite += 1;
            }
            if let Some(values) = errors {
                let error = values[input_row];
                if !error.is_nan() {
                    error_squares += error * error;
                    finite_errors += 1;
                }
            }
            row += 1;
        }
        output.counts[bin] = (row - start) as u32;
        if finite > 0 {
            output.flux[bin] = total / finite as f64;
        }
        if use_errors {
            if finite_errors > 0 {
                output.flux_error[bin] = (error_squares / finite_errors as f64).sqrt();
            }
        } else if finite > 0 {
            let mut variance = 0.0;
            for &input_row in &members[start..row] {
                let value = flux[input_row];
                if !value.is_nan() {
                    let delta = value - output.flux[bin];
                    variance += delta * delta;
                }
            }
            output.flux_error[bin] = (variance / finite as f64).sqrt();
        }
    }
    output.member_offsets[size] = row as u32;
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compensated_composition_parts_require_finite_aligned_sorted_columns() {
        for parts in [
            vec![(0.0, 0.0)],
            vec![(0.0, f64::NAN), (1.0, 0.0)],
            vec![(0.0, 0.1), (1.0, 0.0)],
            vec![(1.0, -1.0), (0.0, 1.0)],
        ] {
            assert!(bin_light_curve_with_parts(
                &[0.0, 1.0],
                Some(&parts),
                &[1.0, 2.0],
                None,
                &[7, 8],
                0.5
            )
            .is_err());
        }
    }

    #[test]
    fn bin_start_precedence_and_many_to_one_lineage() {
        let b = bin_light_curve(
            &[0.0, 1.0, 1.25, 3.25],
            &[1.0, 3.0, 5.0, 7.0],
            Some(&[3.0, 4.0, 2.0, 1.0]),
            &[5, 8, 10, 12],
            1.0,
        )
        .unwrap();
        assert_eq!(b.time, [0.5, 1.5, 2.5, 3.5]);
        assert_eq!(&b.flux[..2], &[1.0, 4.0]);
        assert!(b.flux[2].is_nan());
        assert_eq!(b.flux[3], 7.0);
        assert_eq!(b.flux_error[0], 3.0);
        assert!(b.flux_error[2].is_nan());
        assert_eq!(b.counts, [1, 2, 0, 1]);
        assert_eq!(b.member_offsets, [0, 1, 3, 3, 4]);
        assert_eq!(b.member_source_indices, [5, 8, 10, 12]);
    }

    #[test]
    fn missing_errors_use_population_scatter_and_missing_values_are_not_zero() {
        let b = bin_light_curve(
            &[0.0, 1.0, 2.0],
            &[1.0, 3.0, f64::NAN],
            None,
            &[0, 1, 2],
            1.0,
        )
        .unwrap();
        assert_eq!(b.flux_error[0], 0.0);
        assert_eq!(b.flux[1], 3.0);
        let b = bin_light_curve(
            &[0.0, 1.0, 2.0],
            &[1.0, 3.0, 5.0],
            Some(&[f64::NAN, 4.0, f64::NAN]),
            &[0, 1, 2],
            1.0,
        )
        .unwrap();
        assert!(b.flux_error[0].is_nan());
        assert_eq!(b.flux_error[1], 4.0);
        let b = bin_light_curve(
            &[0.0, 1.0],
            &[1.0, 3.0],
            Some(&[f64::NAN, f64::NAN]),
            &[0, 1],
            1.0,
        )
        .unwrap();
        assert_eq!(b.flux_error[0], 1.0);
    }

    #[test]
    fn empty_singleton_duplicates_and_negative_times() {
        let b = bin_light_curve(&[], &[], None, &[], 1.0).unwrap();
        assert!(b.time.is_empty());
        assert_eq!(b.member_offsets, [0]);
        let b = bin_light_curve(&[-1.0, -1.0], &[2.0, 4.0], None, &[7, 9], 1.0).unwrap();
        assert_eq!(b.time, [-0.5]);
        assert_eq!(b.counts, [2]);
        assert_eq!(b.flux, [3.0]);
    }

    #[test]
    fn finite_inputs_with_unrepresentable_bin_arithmetic_are_rejected() {
        for (time, width) in [
            ([-1e308, 1e308], 1.0),
            ([0.0, 1.0], 1e308),
            ([f64::MAX, f64::MAX], 1e303),
        ] {
            assert!(
                bin_light_curve(&time, &[1.0, 2.0], None, &[7, 8], width).is_err(),
                "accepted overflowing bin arithmetic: time={time:?}, width={width}"
            );
        }
    }

    #[test]
    fn invalid_inputs_fail_before_allocation() {
        for size in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e-100] {
            assert!(bin_light_curve(&[0.0, 2.0], &[1.0, 2.0], None, &[0, 1], size).is_err());
        }
        assert!(bin_light_curve(&[1.0, 0.0], &[1.0, 2.0], None, &[0, 1], 1.0).is_err());
        assert!(bin_light_curve(&[f64::NAN], &[1.0], None, &[0], 1.0).is_err());
        assert!(bin_light_curve(&[0.0], &[], None, &[0], 1.0).is_err());
        assert!(bin_light_curve(&[0.0], &[1.0], Some(&[]), &[0], 1.0).is_err());
    }
}
