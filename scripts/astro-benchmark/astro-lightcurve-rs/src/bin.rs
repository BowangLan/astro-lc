//! Independent equal-duration binning matching the production TypeScript contract.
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

/// Right-closed bins, mean finite flux, RMS finite errors, and population flux
/// scatter when no error is finite. Every cadence retains its source identity.
/// Use separate multiply/add operations to preserve the TypeScript reduction order.
pub fn bin_light_curve(
    time: &[f64],
    flux: &[f64],
    errors: Option<&[f64]>,
    indices: &[u32],
    bin_size: f64,
) -> Result<BinnedLightCurve, String> {
    if !bin_size.is_finite() || bin_size <= 0.0 {
        return Err("Bin size must be finite and positive, in days.".into());
    }
    validate_columns(time, flux, errors, indices)?;
    if time.windows(2).any(|pair| pair[1] < pair[0]) {
        return Err("Binning requires sorted times.".into());
    }
    let n = time.len();
    let bin_start = time.first().copied().unwrap_or(0.0);
    let size = if n == 0 {
        0.0
    } else {
        ((time[n - 1] - bin_start) / bin_size).ceil().max(1.0)
    };
    if !size.is_finite() || size > 100_000.0 {
        return Err("Choose a larger bin size (maximum 100,000 bins).".into());
    }
    let size = size as usize;
    let mut output = BinnedLightCurve {
        time: (0..size)
            .map(|i| bin_start + (i as f64 + 0.5) * bin_size)
            .collect(),
        flux: vec![f64::NAN; size],
        flux_error: vec![f64::NAN; size],
        counts: vec![0; size],
        member_offsets: vec![0; size + 1],
        member_source_indices: indices.to_vec(),
        bin_start,
        bin_size,
    };
    let use_errors = errors.is_some_and(|values| values.iter().any(|v| v.is_finite()));
    let mut row = 0;
    for bin in 0..size {
        output.member_offsets[bin] = row as u32;
        let end = bin_start + (bin as f64 + 1.0) * bin_size;
        let start = row;
        let (mut total, mut error_squares) = (0.0, 0.0);
        let (mut finite, mut finite_errors) = (0usize, 0usize);
        while row < n && (time[row] <= end || bin == size - 1) {
            if flux[row].is_finite() {
                total += flux[row];
                finite += 1;
            }
            if let Some(values) = errors {
                let error = values[row];
                if error.is_finite() {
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
            for &value in &flux[start..row] {
                if value.is_finite() {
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
    fn right_closed_bins_and_many_to_one_lineage() {
        let b = bin_light_curve(
            &[0.0, 1.0, 1.25, 3.25],
            &[1.0, 3.0, 5.0, 7.0],
            Some(&[3.0, 4.0, 2.0, 1.0]),
            &[5, 8, 10, 12],
            1.0,
        )
        .unwrap();
        assert_eq!(b.time, [0.5, 1.5, 2.5, 3.5]);
        assert_eq!(&b.flux[..2], &[2.0, 5.0]);
        assert!(b.flux[2].is_nan());
        assert_eq!(b.flux[3], 7.0);
        assert_eq!(b.flux_error[0], 12.5f64.sqrt());
        assert!(b.flux_error[2].is_nan());
        assert_eq!(b.counts, [2, 1, 0, 1]);
        assert_eq!(b.member_offsets, [0, 2, 3, 3, 4]);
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
        assert_eq!(b.flux_error[0], 1.0);
        assert!(b.flux[1].is_nan());
        let b = bin_light_curve(
            &[0.0, 1.0, 2.0],
            &[1.0, 3.0, 5.0],
            Some(&[f64::NAN, 4.0, f64::NAN]),
            &[0, 1, 2],
            1.0,
        )
        .unwrap();
        assert_eq!(b.flux_error[0], 4.0);
        assert!(b.flux_error[1].is_nan());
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
