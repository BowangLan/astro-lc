//! Centered folding arithmetic for native benchmark inputs and timed workflows.
//! Copyright (c) 2011-2026, Astropy Developers.
//! Adapted from Astropy 8.0.3 (BSD-3-Clause; see LICENSE-ASTROPY):
//! https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/time/utils.py
//! https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/time/core.py
//! https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/time/formats.py
//! https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/timeseries/sampled.py

use crate::bin::validate_columns;
const SECONDS_PER_DAY: f64 = 86400.0;

#[derive(Debug, Clone)]
pub struct FoldedBinInput {
    pub time: Vec<f64>,
    // Astropy keeps the uncollapsed TimeDelta jd1/jd2 after folding. Preserve
    // them for native composition; exporting .value alone loses low day bits.
    pub(crate) time_parts: Vec<(f64, f64)>,
    pub original_time: Vec<f64>,
    pub flux: Vec<f64>,
    pub flux_error: Option<Vec<f64>>,
    pub source_indices: Vec<u32>,
}

fn round_even(value: f64) -> f64 {
    let lower = value.floor();
    if value - lower == 0.5 {
        lower + if lower % 2.0 == 0.0 { 0.0 } else { 1.0 }
    } else {
        value.round()
    }
}

fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let b_virtual = sum - a;
    let a_virtual = sum - b_virtual;
    (sum, (a - a_virtual) + (b - b_virtual))
}
fn split(value: f64) -> (f64, f64) {
    let c = 134217729.0 * value;
    let big = c - value;
    let high = c - big;
    (high, value - high)
}
fn two_product(a: f64, b: f64) -> (f64, f64) {
    let product = a * b;
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    let mut error = product - ah * bh;
    error -= al * bh;
    error -= ah * bl;
    (product, al * bl - error)
}
pub(crate) fn day_parts(a: f64, b: f64, divisor: Option<f64>) -> (f64, f64) {
    let (mut sum, mut error) = two_sum(a, b);
    if let Some(divisor) = divisor {
        let quotient = sum / divisor;
        let (product, product_error) = two_product(quotient, divisor);
        let (difference, mut difference_error) = two_sum(sum, -product);
        difference_error += error;
        difference_error -= product_error;
        let correction = (difference + difference_error) / divisor;
        (sum, error) = two_sum(quotient, correction);
    }
    let mut day = round_even(sum);
    let (fraction, check) = two_sum(sum - day, error);
    let sign = if check == 0.0 { check } else { check.signum() };
    let excess = if fraction * sign != 0.5 {
        round_even(fraction)
    } else {
        round_even(fraction + 2.0 * check)
    };
    day += excess;
    (day, sum - day + error)
}

pub fn prepare_folded_input(
    time: &[f64],
    flux: &[f64],
    errors: Option<&[f64]>,
    indices: &[u32],
    period: f64,
    epoch: f64,
) -> Result<FoldedBinInput, String> {
    validate_columns(time, flux, errors, indices)?;
    let seconds = period * SECONDS_PER_DAY;
    if !period.is_finite() || period <= 0.0 || !seconds.is_finite() || !epoch.is_finite() {
        return Err("Folding requires a finite positive period and finite epoch.".into());
    }
    let epoch_parts = day_parts(epoch, 0.0, None);
    let half = seconds / 2.0;
    let mut phases = Vec::with_capacity(time.len());
    let mut phase_parts = Vec::with_capacity(time.len());
    for &time in time {
        let (td, tf) = day_parts(time, 0.0, None);
        let (day, fraction) = day_parts(td - epoch_parts.0, tf - epoch_parts.1, None);
        let elapsed = day * SECONDS_PER_DAY + fraction * SECONDS_PER_DAY;
        let mut remainder = (elapsed + 0.0 + half) % seconds;
        if remainder < 0.0 {
            remainder += seconds;
        }
        let (day, fraction) = day_parts(remainder - half, 0.0, Some(SECONDS_PER_DAY));
        let phase = day + fraction;
        if !phase.is_finite() {
            return Err("Folding produced a nonfinite phase.".into());
        }
        phases.push(phase);
        phase_parts.push((day, fraction));
    }
    let mut order: Vec<usize> = (0..time.len()).collect();
    order.sort_by(|&a, &b| {
        phase_parts[a]
            .0
            .partial_cmp(&phase_parts[b].0)
            .unwrap()
            .then(phase_parts[a].1.partial_cmp(&phase_parts[b].1).unwrap())
            .then(a.cmp(&b))
    });
    Ok(FoldedBinInput {
        time: order.iter().map(|&i| phases[i]).collect(),
        time_parts: order.iter().map(|&i| phase_parts[i]).collect(),
        original_time: order.iter().map(|&i| time[i]).collect(),
        flux: order.iter().map(|&i| flux[i]).collect(),
        flux_error: errors.map(|values| order.iter().map(|&i| values[i]).collect()),
        source_indices: order.iter().map(|&i| indices[i]).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_columns_and_seconds_overflow_fail() {
        for period in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e308] {
            assert!(prepare_folded_input(&[0.0], &[1.0], None, &[7], period, 0.0).is_err());
        }
        assert!(prepare_folded_input(&[f64::NAN], &[1.0], None, &[7], 2.0, 0.0).is_err());
        assert!(prepare_folded_input(&[0.0], &[], None, &[7], 2.0, 0.0).is_err());
        assert!(prepare_folded_input(&[0.0], &[1.0], Some(&[]), &[7], 2.0, 0.0).is_err());
        assert!(prepare_folded_input(&[0.0], &[1.0], None, &[], 2.0, 0.0).is_err());
        let empty = prepare_folded_input(&[], &[], None, &[], 2.0, 0.0).unwrap();
        assert!(empty.time.is_empty());
        assert!(empty.flux_error.is_none());
    }

    #[test]
    fn aligned_stable_phases_and_negative_cycles() {
        let f = prepare_folded_input(
            &[-2.0, -1.0, 0.0, 1.0, 2.0],
            &[1.0, 2.0, 3.0, 4.0, 5.0],
            Some(&[0.1; 5]),
            &[7, 8, 9, 10, 11],
            2.0,
            0.0,
        )
        .unwrap();
        assert_eq!(f.time, [-1.0, -1.0, 0.0, 0.0, 0.0]);
        assert_eq!(f.source_indices, [8, 10, 7, 9, 11]);
        assert_eq!(f.flux, [2.0, 4.0, 1.0, 3.0, 5.0]);
        assert_eq!(f.flux_error.unwrap(), [0.1; 5]);
    }

    #[test]
    fn equal_exported_phases_still_sort_by_native_timedelta_precision() {
        // Actual Lightkurve 2.6.0/Astropy 8.0.3 returns flux=[2,1]. Both
        // exported phases round to the same f64, but their jd2 values differ.
        let f = prepare_folded_input(
            &[-0.25638267591096436, -0.2563826759109644],
            &[1.0, 2.0],
            None,
            &[7, 8],
            2.713,
            1.1,
        )
        .unwrap();
        assert_eq!(f.time, [-1.3563826759109645; 2]);
        assert_eq!(f.flux, [2.0, 1.0]);
        assert_eq!(f.source_indices, [8, 7]);
        assert_eq!(f.original_time, [-0.2563826759109644, -0.25638267591096436]);
        assert_eq!(
            f.time_parts,
            [(-1.0, -0.35638267591096456), (-1.0, -0.3563826759109644)]
        );
    }
}
