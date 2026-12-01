//! Known-period tutorial orchestration after the provider's existing flatten API.
//! Clipping follows the production median-centered, five-iteration contract.
//! Lightkurve/Astropy behavior references (licenses retained beside this crate):
//! https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/lightcurve.py
//! https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/stats/sigma_clipping.py

use crate::bin::{bin_light_curve, validate_columns, BinnedLightCurve};
use crate::fold_input::prepare_folded_input;

#[derive(Debug)]
pub struct CurveColumns {
    pub time: Vec<f64>,
    pub flux: Vec<f64>,
    pub flux_error: Vec<f64>,
    pub source_indices: Vec<u32>,
}

pub struct TransitOptions {
    pub exclude_time_ranges: Vec<[f64; 2]>,
    pub outlier_sigma: f64,
    pub period: f64,
    pub epoch: f64,
    pub bin_size: f64,
}

pub struct TransitOutput {
    pub flattened: CurveColumns,
    pub masked: CurveColumns,
    pub clipped: CurveColumns,
    pub folded: CurveColumns,
    pub original_time: Vec<f64>,
    pub period: f64,
    pub epoch: f64,
    pub binned: BinnedLightCurve,
}

fn select(curve: &CurveColumns, rows: impl Iterator<Item = usize>) -> CurveColumns {
    let mut result = CurveColumns {
        time: Vec::new(),
        flux: Vec::new(),
        flux_error: Vec::new(),
        source_indices: Vec::new(),
    };
    for row in rows {
        result.time.push(curve.time[row]);
        result.flux.push(curve.flux[row]);
        result.flux_error.push(curve.flux_error[row]);
        result.source_indices.push(curve.source_indices[row]);
    }
    result
}

pub fn outlier_mask(flux: &[f64], sigma: f64) -> Result<Vec<bool>, String> {
    if !sigma.is_finite() || sigma <= 0.0 {
        return Err("Outlier sigma must be finite and positive.".into());
    }
    let mut rejected: Vec<bool> = flux.iter().map(|value| !value.is_finite()).collect();
    for _ in 0..5 {
        let mut samples: Vec<f64> = flux
            .iter()
            .zip(&rejected)
            .filter_map(|(&value, &reject)| (!reject).then_some(value))
            .collect();
        if samples.is_empty() {
            break;
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let middle = samples.len() / 2;
        let center = if samples.len() % 2 == 1 {
            samples[middle]
        } else {
            samples[middle - 1] / 2.0 + samples[middle] / 2.0
        };
        let count = samples.len() as f64;
        let mut mean_offset = 0.0;
        for &value in &samples {
            mean_offset += (value - center) / count;
        }
        let mut variance = 0.0;
        for &value in &samples {
            let delta = value - center - mean_offset;
            variance += delta * delta / count;
        }
        let limit = sigma * variance.sqrt();
        let mut changed = false;
        for (value, reject) in flux.iter().zip(&mut rejected) {
            if !*reject && (value - center).abs() > limit {
                *reject = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    Ok(rejected)
}

/// All selections, folding, binning, and owned stage construction are timed by
/// callers. Flattening must happen in the same timed invocation before this call.
pub fn complete_transit_workflow(
    flattened: CurveColumns,
    options: &TransitOptions,
) -> Result<TransitOutput, String> {
    validate_columns(
        &flattened.time,
        &flattened.flux,
        Some(&flattened.flux_error),
        &flattened.source_indices,
    )?;
    if flattened.time.windows(2).any(|pair| pair[1] < pair[0]) {
        return Err("Transit workflow requires sorted input times.".into());
    }
    for &[start, end] in &options.exclude_time_ranges {
        if !(start + end).is_finite() || end < start {
            return Err("Excluded time ranges need finite, ordered bounds.".into());
        }
    }
    let masked = select(
        &flattened,
        (0..flattened.time.len()).filter(|&row| {
            !options
                .exclude_time_ranges
                .iter()
                .any(|&[start, end]| flattened.time[row] >= start && flattened.time[row] <= end)
        }),
    );
    let rejected = outlier_mask(&masked.flux, options.outlier_sigma)?;
    let clipped = select(
        &masked,
        (0..masked.time.len()).filter(|&row| !rejected[row]),
    );
    let prepared = prepare_folded_input(
        &clipped.time,
        &clipped.flux,
        Some(&clipped.flux_error),
        &clipped.source_indices,
        options.period,
        options.epoch,
    )?;
    let folded = CurveColumns {
        time: prepared.time,
        flux: prepared.flux,
        flux_error: prepared.flux_error.unwrap(),
        source_indices: prepared.source_indices,
    };
    let binned = bin_light_curve(
        &folded.time,
        &folded.flux,
        Some(&folded.flux_error),
        &folded.source_indices,
        options.bin_size,
    )?;
    Ok(TransitOutput {
        flattened,
        masked,
        clipped,
        folded,
        original_time: prepared.original_time,
        period: options.period,
        epoch: options.epoch,
        binned,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clipping_is_iterative_and_rejects_missing_flux() {
        let mut values = vec![1.0; 100];
        values.extend([1.1, 10.0, f64::NAN, f64::INFINITY]);
        let mask = outlier_mask(&values, 6.0).unwrap();
        assert!(mask[..100].iter().all(|reject| !reject));
        assert_eq!(&mask[100..], &[true; 4]);
        assert!(outlier_mask(&values, 0.0).is_err());
    }
    #[test]
    fn exclusions_are_inclusive_and_folded_membership_tracks_original_time() {
        let output = complete_transit_workflow(
            CurveColumns {
                time: vec![0., 1., 2., 3., 4.],
                flux: vec![1.; 5],
                flux_error: vec![0.1; 5],
                source_indices: vec![10, 20, 30, 40, 50],
            },
            &TransitOptions {
                exclude_time_ranges: vec![[1., 2.]],
                outlier_sigma: 6.,
                period: 2.,
                epoch: 0.,
                bin_size: 0.5,
            },
        )
        .unwrap();
        assert_eq!(output.masked.source_indices, [10, 40, 50]);
        assert_eq!(output.folded.source_indices, [40, 10, 50]);
        assert_eq!(output.original_time, [3., 0., 4.]);
        assert_eq!(
            output.binned.member_source_indices,
            output.folded.source_indices
        );
        assert_eq!(output.binned.counts, [1, 2]);
    }
    #[test]
    fn all_excluded_empty_output_and_invalid_ranges() {
        for ranges in [vec![[0., 1.]], vec![[1., 0.]], vec![[0., f64::INFINITY]]] {
            let result = complete_transit_workflow(
                CurveColumns {
                    time: vec![0.],
                    flux: vec![1.],
                    flux_error: vec![0.1],
                    source_indices: vec![7],
                },
                &TransitOptions {
                    exclude_time_ranges: ranges.clone(),
                    outlier_sigma: 6.,
                    period: 2.,
                    epoch: 0.,
                    bin_size: 0.5,
                },
            );
            if ranges == vec![[0., 1.]] {
                let result = result.unwrap();
                assert!(result.folded.time.is_empty());
                assert_eq!(result.binned.member_offsets, [0]);
            } else {
                assert!(result.is_err());
            }
        }
    }
}
