// Adapted from Astropy fast LS/NUFFT (BSD-3-Clause); Lightkurve amplitude normalization (MIT).
// https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/timeseries/periodograms/lombscargle/implementations/fast_impl.py
// https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/timeseries/periodograms/lombscargle/implementations/utils.py
// https://github.com/lightkurve/lightkurve/blob/3d79898eff31b261189bd936d4fad8d2f2e4610a/src/lightkurve/periodogram.py
// Upstream license texts: ../../licenses/lomb_scargle.
use crate::ops::OpOutput;
use crate::protocol::{BenchmarkDataset, FloatArray};
use serde_json::{Map, Value};
use std::f64::consts::{PI, TAU};

const MAXIMUM_TRIAL_COUNT: usize = 75_000;
const MAXIMUM_SAMPLE_TRIALS: usize = 250_000_000;
const EPS_RANK1: f64 = 5e-13;

// Match Astropy 8.0.3 LRA NUFFT rank = 14 (eps = 5e-13) and FFT size = next_fast_length(max(count, n)).
const RANK: usize = 14;
const N_EVEN: usize = (RANK + 1) / 2; // 7: q = 0, 2, 4, 6, 8, 10, 12
const N_ODD: usize = RANK / 2; // 7: q = 1, 3, 5, 7, 9, 11, 13

pub fn run(dataset: &BenchmarkDataset, options: &Map<String, Value>) -> Result<OpOutput, String> {
    for key in options.keys() {
        if !matches!(
            key.as_str(),
            "minimumPeriod"
                | "maximumPeriod"
                | "frequencyFactor"
                | "flatten"
                | "windowLength"
                | "durations"
                | "random_seed"
        ) {
            return Err(format!("Unsupported Lomb-Scargle option: {key}."));
        }
    }
    for key in ["minimumPeriod", "maximumPeriod"] {
        if let Some(value) = options.get(key) {
            if !value.as_f64().is_some_and(|v| v.is_finite() && v > 0.0) {
                return Err(format!("Lomb-Scargle {key} must be finite and positive."));
            }
        }
    }
    let flatten = match options.get("flatten") {
        None => false,
        Some(value) => value
            .as_bool()
            .ok_or("Lomb-Scargle flatten must be a boolean.")?,
    };
    if let Some(value) = options.get("windowLength") {
        if !value
            .as_u64()
            .is_some_and(|v| (3..=1001).contains(&v) && v % 2 == 1)
        {
            return Err(
                "Lomb-Scargle flatten window must be an odd integer between 3 and 1001 cadences."
                    .into(),
            );
        }
    }
    let time = &dataset.time;
    let flux_arr = dataset
        .flux
        .as_ref()
        .ok_or_else(|| "This operation requires dataset.flux.".to_string())?;

    let flux_owned: Vec<f64>;
    let flux_slice: &[f64] = match flux_arr {
        FloatArray::F64(v) => v.as_slice(),
        FloatArray::F32(v) => {
            flux_owned = v.iter().map(|&x| x as f64).collect();
            &flux_owned
        }
    };

    validate_period_search_input(
        time,
        flux_slice,
        &dataset.source_indices,
        dataset.flux_error.as_ref(),
    )?;

    let flattened_flux: Vec<f64>;
    let active_flux: &[f64] = if flatten {
        let mut flatten_opts = Map::new();
        if let Some(wl) = options.get("windowLength") {
            flatten_opts.insert("windowLength".to_string(), wl.clone());
        }
        match crate::ops::flatten::run(dataset, &flatten_opts)? {
            OpOutput::LightCurve { flux, .. } => {
                flattened_flux = flux;
                &flattened_flux
            }
            _ => return Err("Flatten did not return a light curve.".to_string()),
        }
    } else {
        flux_slice
    };

    let period = period_grid(time, options)?;
    let power = lomb_scargle_amplitude(time, active_flux, &period)?;

    let mut best_index = 0usize;
    for i in 0..power.len() {
        let p = power[i];
        if !p.is_finite() {
            return Err(
                "No finite positive-power period was found for this flux layer.".to_string(),
            );
        }
        if p > power[best_index] {
            best_index = i;
        }
    }
    if !(power[best_index] > 0.0) {
        return Err("No finite positive-power period was found for this flux layer.".to_string());
    }

    Ok(OpOutput::LombScargle { period, power })
}

fn validate_period_search_input(
    time: &[f64],
    flux: &[f64],
    source_indices: &[u32],
    flux_error: Option<&FloatArray>,
) -> Result<(), String> {
    if time.len() < 5 {
        return Err("Period search needs at least five usable observations.".to_string());
    }
    if flux.len() != time.len()
        || source_indices.len() != time.len()
        || flux_error.is_some_and(|e| e.len() != time.len())
    {
        return Err("Flux input columns must have matching lengths.".to_string());
    }
    let first_flux = flux[0];
    let mut all_equal = true;
    for i in 0..time.len() {
        let t = time[i];
        let f = flux[i];
        if !t.is_finite() || !f.is_finite() {
            return Err("Period search requires finite time and flux values.".to_string());
        }
        if i > 0 && t < time[i - 1] {
            return Err("Period search requires timestamps sorted in ascending order.".to_string());
        }
        if f != first_flux {
            all_equal = false;
        }
    }
    if all_equal {
        return Err(
            "This flux layer is constant; there is no periodic signal to search.".to_string(),
        );
    }
    Ok(())
}

fn median_f64(values: &mut [f64]) -> f64 {
    values.sort_unstable_by(|a, b| a.total_cmp(b));
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        (values[mid - 1] + values[mid]) * 0.5
    }
}

fn period_grid(time: &[f64], options: &Map<String, Value>) -> Result<Vec<f64>, String> {
    let span = time[time.len() - 1] - time[0];
    if !(span > 0.0) {
        return Err("Period search needs observations at different times.".to_string());
    }

    if let Some(durations_val) = options.get("durations") {
        let arr = durations_val.as_array().ok_or_else(|| {
            "Transit durations must be finite positive values in days.".to_string()
        })?;
        if arr.is_empty() {
            return Err("Transit durations must be finite positive values in days.".to_string());
        }
        for item in arr {
            let v = item.as_f64().unwrap_or(f64::NAN);
            if !(v > 0.0) || !v.is_finite() {
                return Err("Transit durations must be finite positive values in days.".to_string());
            }
        }
    }

    let minimum = match options.get("minimumPeriod").and_then(|v| v.as_f64()) {
        Some(m) => m,
        None => {
            let mut gaps = Vec::with_capacity(time.len().saturating_sub(1));
            for i in 1..time.len() {
                let d = time[i] - time[i - 1];
                if d > 0.0 {
                    gaps.push(d);
                }
            }
            2.0 * median_f64(&mut gaps)
        }
    };

    let maximum = options
        .get("maximumPeriod")
        .and_then(|v| v.as_f64())
        .unwrap_or(span / 3.0);

    if !(minimum > 0.0) || !(maximum > minimum) || !(minimum + maximum).is_finite() {
        return Err(
            "Maximum period must exceed the positive minimum period. Set a wider range or load a longer observation."
                .to_string(),
        );
    }

    let frequency_factor = options
        .get("frequencyFactor")
        .and_then(|v| v.as_f64())
        .ok_or_else(|| "Frequency factor must be finite and positive.".to_string())?;
    if !(frequency_factor > 0.0) || !frequency_factor.is_finite() {
        return Err("Frequency factor must be finite and positive.".to_string());
    }

    let step = frequency_factor / (5.0 * span);
    let count_f = 1.0 + ((1.0 / minimum - 1.0 / maximum) / step).floor();
    if !count_f.is_finite() || count_f < 2.0 {
        return Err(
            "This grid has fewer than two trial periods. Reduce the frequency factor or widen the period range."
                .to_string(),
        );
    }
    let count = count_f as usize;
    if count > MAXIMUM_TRIAL_COUNT || count.saturating_mul(time.len()) > MAXIMUM_SAMPLE_TRIALS {
        return Err(format!(
            "Search is too large ({count} trials × {} samples). Increase the frequency factor or narrow the period range; no trials have been silently removed.",
            time.len()
        ));
    }

    // Match Lightkurve/NumPy & TypeScript bit-for-bit (0 ULP):
    // 1.0 / (1.0 / minimum - step * i) without FMA contraction.
    let inv_min = 1.0 / minimum;
    let mut period = Vec::with_capacity(count);
    for i in 0..count {
        period.push(1.0 / (inv_min - step * (i as f64)));
    }
    Ok(period)
}

#[inline]
fn next_fast_length(n: usize) -> usize {
    if n <= 1 {
        return 1;
    }
    let mut size = n.next_power_of_two();
    if (size / 16) * 9 > n {
        size = (size / 16) * 9;
    } else if (size / 128) * 81 > n {
        size = (size / 128) * 81;
    } else if (size / 4) * 3 > n {
        size = (size / 4) * 3;
    } else if (size / 32) * 27 > n {
        size = (size / 32) * 27;
    }
    size
}

fn bessel_j(order: i32, x: f64, factorial: &[f64]) -> f64 {
    let m = order.unsigned_abs() as usize;
    let half = 0.5 * x;
    let neg_half_sq = -(half * half);
    let mut numerator = half.powi(m as i32);
    let mut result = 0.0;
    for k in 0..8 {
        result += numerator / (factorial[k] * factorial[m + k]);
        numerator *= neg_half_sq;
    }
    if order < 0 && (m & 1) == 1 {
        -result
    } else {
        result
    }
}

struct CoeffTables {
    c_even: [[f64; N_EVEN]; N_EVEN],
    c_odd: [[f64; N_ODD]; N_ODD],
}

fn build_coeff_tables(gamma: f64) -> CoeffTables {
    let mut factorial = [0.0f64; 2 * RANK + 10];
    factorial[0] = 1.0;
    for i in 1..factorial.len() {
        factorial[i] = factorial[i - 1] * (i as f64);
    }

    let arg = -gamma * PI * 0.5;
    let mut j_pos = [0.0f64; RANK + 1];
    for m in 0..=RANK {
        j_pos[m] = bessel_j(m as i32, arg, &factorial);
    }
    let j_signed = |order: i32| -> f64 {
        let m = order.unsigned_abs() as usize;
        let v = j_pos[m];
        if order < 0 && (m & 1) == 1 {
            -v
        } else {
            v
        }
    };

    let mut c_even = [[0.0f64; N_EVEN]; N_EVEN];
    let mut c_odd = [[0.0f64; N_ODD]; N_ODD];

    for pe in 0..N_EVEN {
        let p = 2 * pe;
        for qe in 0..N_EVEN {
            let q = 2 * qe;
            let mut value =
                4.0 * j_signed(((p + q) / 2) as i32) * j_signed((q as i32 - p as i32) / 2);
            if p == 0 {
                value *= 0.5;
            }
            if q == 0 {
                value *= 0.5;
            }
            let sign = if (q & 3) < 2 { 1.0 } else { -1.0 };
            c_even[pe][qe] = sign * value;
        }
    }

    for po in 0..N_ODD {
        let p = 2 * po + 1;
        for qo in 0..N_ODD {
            let q = 2 * qo + 1;
            let value = 4.0 * j_signed(((p + q) / 2) as i32) * j_signed((q as i32 - p as i32) / 2);
            let sign = if (q & 3) < 2 { 1.0 } else { -1.0 };
            c_odd[po][qo] = sign * value;
        }
    }

    CoeffTables { c_even, c_odd }
}

// ============================================================================
// Stockham Auto-Sort Mixed-Radix (Radix-4 / Radix-2 / Radix-3) Unnormalized IFFT
// Supports exact input-prefix zero pruning and exact output-prefix final-stage fusion.
// ============================================================================

enum FftStage {
    Radix4 {
        m: usize,
        w1_re: Vec<f64>,
        w1_im: Vec<f64>,
        w2_re: Vec<f64>,
        w2_im: Vec<f64>,
        w3_re: Vec<f64>,
        w3_im: Vec<f64>,
    },
    Radix2 {
        m: usize,
        w1_re: Vec<f64>,
        w1_im: Vec<f64>,
    },
    Radix3 {
        m: usize,
        w1_re: Vec<f64>,
        w1_im: Vec<f64>,
        w2_re: Vec<f64>,
        w2_im: Vec<f64>,
    },
}

impl FftStage {
    #[inline]
    fn radix(&self) -> usize {
        match self {
            FftStage::Radix4 { .. } => 4,
            FftStage::Radix2 { .. } => 2,
            FftStage::Radix3 { .. } => 3,
        }
    }

    #[inline]
    fn sub_len(&self) -> usize {
        match self {
            FftStage::Radix4 { m, .. }
            | FftStage::Radix2 { m, .. }
            | FftStage::Radix3 { m, .. } => *m,
        }
    }
}

struct StockhamIfftPlan {
    n: usize,
    stages: Vec<FftStage>,
}

impl StockhamIfftPlan {
    fn new(n: usize) -> Result<Self, String> {
        let mut stages = Vec::new();
        let mut rem = n;
        let mut m = 1usize;

        while rem % 4 == 0 {
            let rm = 4 * m;
            let mut w1_re = Vec::with_capacity(m);
            let mut w1_im = Vec::with_capacity(m);
            let mut w2_re = Vec::with_capacity(m);
            let mut w2_im = Vec::with_capacity(m);
            let mut w3_re = Vec::with_capacity(m);
            let mut w3_im = Vec::with_capacity(m);
            if m > 1 {
                w1_re.resize(m, 0.0);
                w1_im.resize(m, 0.0);
                let half = m / 2;
                let base_angle = TAU / (rm as f64);
                w1_re[0] = 1.0;
                w1_im[0] = 0.0;
                for j in 1..half {
                    let (s1, c1) = (base_angle * (j as f64)).sin_cos();
                    w1_re[j] = c1;
                    w1_im[j] = s1;
                    w1_re[m - j] = s1;
                    w1_im[m - j] = c1;
                }
                if half > 0 {
                    if m % 2 == 0 {
                        w1_re[half] = std::f64::consts::FRAC_1_SQRT_2;
                        w1_im[half] = std::f64::consts::FRAC_1_SQRT_2;
                    } else {
                        let (s1, c1) = (base_angle * (half as f64)).sin_cos();
                        w1_re[half] = c1;
                        w1_im[half] = s1;
                        w1_re[m - half] = s1;
                        w1_im[m - half] = c1;
                    }
                }
                for j in 0..m {
                    let c1 = w1_re[j];
                    let s1 = w1_im[j];
                    let c2 = c1.mul_add(c1, -(s1 * s1));
                    let s2 = 2.0 * s1 * c1;
                    let c3 = c1.mul_add(c2, -(s1 * s2));
                    let s3 = c1.mul_add(s2, s1 * c2);
                    w2_re.push(c2);
                    w2_im.push(s2);
                    w3_re.push(c3);
                    w3_im.push(s3);
                }
            }
            stages.push(FftStage::Radix4 {
                m,
                w1_re,
                w1_im,
                w2_re,
                w2_im,
                w3_re,
                w3_im,
            });
            m = rm;
            rem /= 4;
        }

        while rem % 2 == 0 {
            let rm = 2 * m;
            let mut w1_re = Vec::with_capacity(m);
            let mut w1_im = Vec::with_capacity(m);
            if m > 1 {
                let base_angle = TAU / (rm as f64);
                for j in 0..m {
                    let (s1, c1) = (base_angle * (j as f64)).sin_cos();
                    w1_re.push(c1);
                    w1_im.push(s1);
                }
            }
            stages.push(FftStage::Radix2 { m, w1_re, w1_im });
            m = rm;
            rem /= 2;
        }

        while rem % 3 == 0 {
            let rm = 3 * m;
            let mut w1_re = Vec::with_capacity(m);
            let mut w1_im = Vec::with_capacity(m);
            let mut w2_re = Vec::with_capacity(m);
            let mut w2_im = Vec::with_capacity(m);
            if m > 1 {
                let base_angle = TAU / (rm as f64);
                for j in 0..m {
                    let a1 = base_angle * (j as f64);
                    let (s1, c1) = a1.sin_cos();
                    let (s2, c2) = (2.0 * a1).sin_cos();
                    w1_re.push(c1);
                    w1_im.push(s1);
                    w2_re.push(c2);
                    w2_im.push(s2);
                }
            }
            stages.push(FftStage::Radix3 {
                m,
                w1_re,
                w1_im,
                w2_re,
                w2_im,
            });
            m = rm;
            rem /= 3;
        }

        if rem != 1 {
            return Err("LS Fourier grid must have only factors 2 and 3.".to_string());
        }

        Ok(Self { n, stages })
    }

    /// Computes how many leading stages can be skipped exactly when input[nnz..] == 0.
    /// Returns `(skip_stages, repeat_factor)` where `repeat_factor` is the product of skipped radices.
    #[inline]
    fn prefix_skip(&self, nnz: usize) -> (usize, usize) {
        let mut skip = 0usize;
        let mut rep = 1usize;
        for stage in &self.stages {
            let next_rep = rep * stage.radix();
            let q = self.n / next_rep;
            if nnz <= q {
                rep = next_rep;
                skip += 1;
            } else {
                break;
            }
        }
        (skip, rep)
    }

    #[inline]
    fn run_stage(
        &self,
        stage: &FftStage,
        in_re: &[f64],
        in_im: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
    ) {
        let n = self.n;
        match stage {
            FftStage::Radix4 {
                m,
                w1_re,
                w1_im,
                w2_re,
                w2_im,
                w3_re,
                w3_im,
            } => {
                let m = *m;
                let stride = n / 4;
                let q = stride / m;
                if m == 1 {
                    let (in0_r, rest_r) = in_re.split_at(stride);
                    let (in1_r, rest_r) = rest_r.split_at(stride);
                    let (in2_r, in3_r) = rest_r.split_at(stride);
                    let (in0_i, rest_i) = in_im.split_at(stride);
                    let (in1_i, rest_i) = rest_i.split_at(stride);
                    let (in2_i, in3_i) = rest_i.split_at(stride);
                    for a in 0..q {
                        let x0_r = in0_r[a];
                        let x0_i = in0_i[a];
                        let x1_r = in1_r[a];
                        let x1_i = in1_i[a];
                        let x2_r = in2_r[a];
                        let x2_i = in2_i[a];
                        let x3_r = in3_r[a];
                        let x3_i = in3_i[a];

                        let a0_r = x0_r + x2_r;
                        let a0_i = x0_i + x2_i;
                        let a1_r = x0_r - x2_r;
                        let a1_i = x0_i - x2_i;
                        let a2_r = x1_r + x3_r;
                        let a2_i = x1_i + x3_i;
                        let a3_r = x1_r - x3_r;
                        let a3_i = x1_i - x3_i;

                        let base = a * 4;
                        out_re[base] = a0_r + a2_r;
                        out_im[base] = a0_i + a2_i;
                        out_re[base + 1] = a1_r - a3_i;
                        out_im[base + 1] = a1_i + a3_r;
                        out_re[base + 2] = a0_r - a2_r;
                        out_im[base + 2] = a0_i - a2_i;
                        out_re[base + 3] = a1_r + a3_i;
                        out_im[base + 3] = a1_i - a3_r;
                    }
                } else {
                    let w1r = w1_re.as_slice();
                    let w1i = w1_im.as_slice();
                    let w2r = w2_re.as_slice();
                    let w2i = w2_im.as_slice();
                    let w3r = w3_re.as_slice();
                    let w3i = w3_im.as_slice();
                    let rm = 4 * m;
                    for a in 0..q {
                        let in_base = a * m;
                        let out_base = a * rm;

                        let x0_r_s = &in_re[in_base..in_base + m];
                        let x0_i_s = &in_im[in_base..in_base + m];
                        let x1_r_s = &in_re[in_base + stride..in_base + stride + m];
                        let x1_i_s = &in_im[in_base + stride..in_base + stride + m];
                        let x2_r_s = &in_re[in_base + 2 * stride..in_base + 2 * stride + m];
                        let x2_i_s = &in_im[in_base + 2 * stride..in_base + 2 * stride + m];
                        let x3_r_s = &in_re[in_base + 3 * stride..in_base + 3 * stride + m];
                        let x3_i_s = &in_im[in_base + 3 * stride..in_base + 3 * stride + m];

                        let (y0_r_s, rest_r) = out_re[out_base..out_base + rm].split_at_mut(m);
                        let (y1_r_s, rest_r) = rest_r.split_at_mut(m);
                        let (y2_r_s, y3_r_s) = rest_r.split_at_mut(m);

                        let (y0_i_s, rest_i) = out_im[out_base..out_base + rm].split_at_mut(m);
                        let (y1_i_s, rest_i) = rest_i.split_at_mut(m);
                        let (y2_i_s, y3_i_s) = rest_i.split_at_mut(m);

                        for j in 0..m {
                            let t0_r = x0_r_s[j];
                            let t0_i = x0_i_s[j];

                            let x1r = x1_r_s[j];
                            let x1i = x1_i_s[j];
                            let t1_r = x1r.mul_add(w1r[j], -(x1i * w1i[j]));
                            let t1_i = x1r.mul_add(w1i[j], x1i * w1r[j]);

                            let x2r = x2_r_s[j];
                            let x2i = x2_i_s[j];
                            let t2_r = x2r.mul_add(w2r[j], -(x2i * w2i[j]));
                            let t2_i = x2r.mul_add(w2i[j], x2i * w2r[j]);

                            let x3r = x3_r_s[j];
                            let x3i = x3_i_s[j];
                            let t3_r = x3r.mul_add(w3r[j], -(x3i * w3i[j]));
                            let t3_i = x3r.mul_add(w3i[j], x3i * w3r[j]);

                            let a0_r = t0_r + t2_r;
                            let a0_i = t0_i + t2_i;
                            let a1_r = t0_r - t2_r;
                            let a1_i = t0_i - t2_i;
                            let a2_r = t1_r + t3_r;
                            let a2_i = t1_i + t3_i;
                            let a3_r = t1_r - t3_r;
                            let a3_i = t1_i - t3_i;

                            y0_r_s[j] = a0_r + a2_r;
                            y0_i_s[j] = a0_i + a2_i;
                            y1_r_s[j] = a1_r - a3_i;
                            y1_i_s[j] = a1_i + a3_r;
                            y2_r_s[j] = a0_r - a2_r;
                            y2_i_s[j] = a0_i - a2_i;
                            y3_r_s[j] = a1_r + a3_i;
                            y3_i_s[j] = a1_i - a3_r;
                        }
                    }
                }
            }
            FftStage::Radix2 { m, w1_re, w1_im } => {
                let m = *m;
                let stride = n / 2;
                let q = stride / m;
                if m == 1 {
                    for a in 0..q {
                        let x0_r = in_re[a];
                        let x0_i = in_im[a];
                        let x1_r = in_re[a + stride];
                        let x1_i = in_im[a + stride];
                        let base = a * 2;
                        out_re[base] = x0_r + x1_r;
                        out_im[base] = x0_i + x1_i;
                        out_re[base + 1] = x0_r - x1_r;
                        out_im[base + 1] = x0_i - x1_i;
                    }
                } else {
                    let w1r = w1_re.as_slice();
                    let w1i = w1_im.as_slice();
                    let rm = 2 * m;
                    for a in 0..q {
                        let in_base = a * m;
                        let out_base = a * rm;
                        let x0_r_s = &in_re[in_base..in_base + m];
                        let x0_i_s = &in_im[in_base..in_base + m];
                        let x1_r_s = &in_re[in_base + stride..in_base + stride + m];
                        let x1_i_s = &in_im[in_base + stride..in_base + stride + m];
                        let (y0_r_s, y1_r_s) = out_re[out_base..out_base + rm].split_at_mut(m);
                        let (y0_i_s, y1_i_s) = out_im[out_base..out_base + rm].split_at_mut(m);
                        for j in 0..m {
                            let t0_r = x0_r_s[j];
                            let t0_i = x0_i_s[j];
                            let x1r = x1_r_s[j];
                            let x1i = x1_i_s[j];
                            let t1_r = x1r.mul_add(w1r[j], -(x1i * w1i[j]));
                            let t1_i = x1r.mul_add(w1i[j], x1i * w1r[j]);
                            y0_r_s[j] = t0_r + t1_r;
                            y0_i_s[j] = t0_i + t1_i;
                            y1_r_s[j] = t0_r - t1_r;
                            y1_i_s[j] = t0_i - t1_i;
                        }
                    }
                }
            }
            FftStage::Radix3 {
                m,
                w1_re,
                w1_im,
                w2_re,
                w2_im,
            } => {
                const S3: f64 = 0.86602540378443864676372317075294_f64; // sqrt(3)/2
                let m = *m;
                let stride = n / 3;
                let q = stride / m;
                if m == 1 {
                    for a in 0..q {
                        let x0_r = in_re[a];
                        let x0_i = in_im[a];
                        let x1_r = in_re[a + stride];
                        let x1_i = in_im[a + stride];
                        let x2_r = in_re[a + 2 * stride];
                        let x2_i = in_im[a + 2 * stride];

                        let s_r = x1_r + x2_r;
                        let s_i = x1_i + x2_i;
                        let d_r = x1_r - x2_r;
                        let d_i = x1_i - x2_i;

                        let m1_r = (-0.5f64).mul_add(s_r, x0_r);
                        let m1_i = (-0.5f64).mul_add(s_i, x0_i);
                        let sd_r = S3 * d_r;
                        let sd_i = S3 * d_i;

                        let base = a * 3;
                        out_re[base] = x0_r + s_r;
                        out_im[base] = x0_i + s_i;
                        out_re[base + 1] = m1_r - sd_i;
                        out_im[base + 1] = m1_i + sd_r;
                        out_re[base + 2] = m1_r + sd_i;
                        out_im[base + 2] = m1_i - sd_r;
                    }
                } else {
                    let w1r = w1_re.as_slice();
                    let w1i = w1_im.as_slice();
                    let w2r = w2_re.as_slice();
                    let w2i = w2_im.as_slice();
                    let rm = 3 * m;
                    for a in 0..q {
                        let in_base = a * m;
                        let out_base = a * rm;
                        let x0_r_s = &in_re[in_base..in_base + m];
                        let x0_i_s = &in_im[in_base..in_base + m];
                        let x1_r_s = &in_re[in_base + stride..in_base + stride + m];
                        let x1_i_s = &in_im[in_base + stride..in_base + stride + m];
                        let x2_r_s = &in_re[in_base + 2 * stride..in_base + 2 * stride + m];
                        let x2_i_s = &in_im[in_base + 2 * stride..in_base + 2 * stride + m];

                        let (y0_r_s, rest_r) = out_re[out_base..out_base + rm].split_at_mut(m);
                        let (y1_r_s, y2_r_s) = rest_r.split_at_mut(m);
                        let (y0_i_s, rest_i) = out_im[out_base..out_base + rm].split_at_mut(m);
                        let (y1_i_s, y2_i_s) = rest_i.split_at_mut(m);

                        for j in 0..m {
                            let t0_r = x0_r_s[j];
                            let t0_i = x0_i_s[j];

                            let x1r = x1_r_s[j];
                            let x1i = x1_i_s[j];
                            let t1_r = x1r.mul_add(w1r[j], -(x1i * w1i[j]));
                            let t1_i = x1r.mul_add(w1i[j], x1i * w1r[j]);

                            let x2r = x2_r_s[j];
                            let x2i = x2_i_s[j];
                            let t2_r = x2r.mul_add(w2r[j], -(x2i * w2i[j]));
                            let t2_i = x2r.mul_add(w2i[j], x2i * w2r[j]);

                            let s_r = t1_r + t2_r;
                            let s_i = t1_i + t2_i;
                            let d_r = t1_r - t2_r;
                            let d_i = t1_i - t2_i;

                            let m1_r = (-0.5f64).mul_add(s_r, t0_r);
                            let m1_i = (-0.5f64).mul_add(s_i, t0_i);
                            let sd_r = S3 * d_r;
                            let sd_i = S3 * d_i;

                            y0_r_s[j] = t0_r + s_r;
                            y0_i_s[j] = t0_i + s_i;
                            y1_r_s[j] = m1_r - sd_i;
                            y1_i_s[j] = m1_i + sd_r;
                            y2_r_s[j] = m1_r + sd_i;
                            y2_i_s[j] = m1_i - sd_r;
                        }
                    }
                }
            }
        }
    }

    /// Runs the unnormalized IFFT directly from a compact column `src_re[0..nnz][col]` /
    /// `src_im[0..nnz][col]` (with `src[nnz..] == 0`), skipping `skip_stages` leading stages,
    /// fusing the first executed Radix-4 stage with zero-branch pruning, and fusing the final
    /// output-prefix stage into the weighted accumulation `acc += weights * out`.
    #[inline]
    fn execute_column_and_accumulate<const K: usize>(
        &self,
        src_re: &[[f64; K]],
        src_im: &[[f64; K]],
        col: usize,
        skip_stages: usize,
        rep: usize,
        a_re: &mut [f64],
        a_im: &mut [f64],
        b_re: &mut [f64],
        b_im: &mut [f64],
        weights: &[f64],
        acc_re: &mut [f64],
        acc_im: &mut [f64],
    ) {
        let nnz = src_re.len();
        let count = acc_re.len();
        let num_stages = self.stages.len();

        if nnz == 0 {
            return;
        }
        if skip_stages >= num_stages {
            // Single impulse at bin 0: constant output src[0] across all k.
            let r0 = src_re[0][col];
            let i0 = src_im[0][col];
            for k in 0..count {
                let w = weights[k];
                acc_re[k] = w.mul_add(r0, acc_re[k]);
                acc_im[k] = w.mul_add(i0, acc_im[k]);
            }
            return;
        }

        let last_idx = num_stages - 1;
        let can_prune_last =
            self.stages[last_idx].sub_len() >= count && self.stages[last_idx].sub_len() > 1;
        let full_end = if can_prune_last { last_idx } else { num_stages };

        let (start_stage, mut src_is_a) = if skip_stages < full_end {
            match &self.stages[skip_stages] {
                FftStage::Radix4 {
                    m,
                    w1_re,
                    w1_im,
                    w2_re,
                    w2_im,
                    w3_re,
                    w3_im,
                } if *m > 1 => {
                    let m = *m;
                    let q = (self.n / 4) / m;
                    let rm = 4 * m;
                    let w1r = w1_re.as_slice();
                    let w1i = w1_im.as_slice();
                    let w2r = w2_re.as_slice();
                    let w2i = w2_im.as_slice();
                    let w3r = w3_re.as_slice();
                    let w3i = w3_im.as_slice();
                    for a in 0..q {
                        let out_base = a * rm;
                        let out_r = &mut b_re[out_base..out_base + rm];
                        let out_i = &mut b_im[out_base..out_base + rm];
                        if a >= nnz {
                            out_r.fill(0.0);
                            out_i.fill(0.0);
                            continue;
                        }
                        let x0r = src_re[a][col];
                        let x0i = src_im[a][col];
                        let a1 = a + q;
                        if a1 >= nnz {
                            out_r.fill(x0r);
                            out_i.fill(x0i);
                            continue;
                        }
                        let x1r = src_re[a1][col];
                        let x1i = src_im[a1][col];
                        let (y0_r_s, rest_r) = out_r.split_at_mut(m);
                        let (y1_r_s, rest_r) = rest_r.split_at_mut(m);
                        let (y2_r_s, y3_r_s) = rest_r.split_at_mut(m);
                        let (y0_i_s, rest_i) = out_i.split_at_mut(m);
                        let (y1_i_s, rest_i) = rest_i.split_at_mut(m);
                        let (y2_i_s, y3_i_s) = rest_i.split_at_mut(m);

                        let a2 = a1 + q;
                        if a2 >= nnz {
                            // Only x0 and x1 are nonzero (x2 = x3 = 0)
                            for j in 0..m {
                                let t1_r = x1r.mul_add(w1r[j], -(x1i * w1i[j]));
                                let t1_i = x1r.mul_add(w1i[j], x1i * w1r[j]);
                                y0_r_s[j] = x0r + t1_r;
                                y0_i_s[j] = x0i + t1_i;
                                y1_r_s[j] = x0r - t1_i;
                                y1_i_s[j] = x0i + t1_r;
                                y2_r_s[j] = x0r - t1_r;
                                y2_i_s[j] = x0i - t1_i;
                                y3_r_s[j] = x0r + t1_i;
                                y3_i_s[j] = x0i - t1_r;
                            }
                        } else {
                            let x2r = src_re[a2][col];
                            let x2i = src_im[a2][col];
                            let a3 = a2 + q;
                            if a3 >= nnz {
                                // Only x0, x1, x2 are nonzero (x3 = 0)
                                for j in 0..m {
                                    let t1_r = x1r.mul_add(w1r[j], -(x1i * w1i[j]));
                                    let t1_i = x1r.mul_add(w1i[j], x1i * w1r[j]);
                                    let t2_r = x2r.mul_add(w2r[j], -(x2i * w2i[j]));
                                    let t2_i = x2r.mul_add(w2i[j], x2i * w2r[j]);
                                    let a0_r = x0r + t2_r;
                                    let a0_i = x0i + t2_i;
                                    let a1_r = x0r - t2_r;
                                    let a1_i = x0i - t2_i;
                                    y0_r_s[j] = a0_r + t1_r;
                                    y0_i_s[j] = a0_i + t1_i;
                                    y1_r_s[j] = a1_r - t1_i;
                                    y1_i_s[j] = a1_i + t1_r;
                                    y2_r_s[j] = a0_r - t1_r;
                                    y2_i_s[j] = a0_i - t1_i;
                                    y3_r_s[j] = a1_r + t1_i;
                                    y3_i_s[j] = a1_i - t1_r;
                                }
                            } else {
                                let x3r = src_re[a3][col];
                                let x3i = src_im[a3][col];
                                for j in 0..m {
                                    let t1_r = x1r.mul_add(w1r[j], -(x1i * w1i[j]));
                                    let t1_i = x1r.mul_add(w1i[j], x1i * w1r[j]);
                                    let t2_r = x2r.mul_add(w2r[j], -(x2i * w2i[j]));
                                    let t2_i = x2r.mul_add(w2i[j], x2i * w2r[j]);
                                    let t3_r = x3r.mul_add(w3r[j], -(x3i * w3i[j]));
                                    let t3_i = x3r.mul_add(w3i[j], x3i * w3r[j]);
                                    let a0_r = x0r + t2_r;
                                    let a0_i = x0i + t2_i;
                                    let a1_r = x0r - t2_r;
                                    let a1_i = x0i - t2_i;
                                    let a2_r = t1_r + t3_r;
                                    let a2_i = t1_i + t3_i;
                                    let a3_r = t1_r - t3_r;
                                    let a3_i = t1_i - t3_i;
                                    y0_r_s[j] = a0_r + a2_r;
                                    y0_i_s[j] = a0_i + a2_i;
                                    y1_r_s[j] = a1_r - a3_i;
                                    y1_i_s[j] = a1_i + a3_r;
                                    y2_r_s[j] = a0_r - a2_r;
                                    y2_i_s[j] = a0_i - a2_i;
                                    y3_r_s[j] = a1_r + a3_i;
                                    y3_i_s[j] = a1_i - a3_r;
                                }
                            }
                        }
                    }
                    (skip_stages + 1, false)
                }
                _ => {
                    load_expanded_column(src_re, src_im, col, rep, a_re, a_im);
                    (skip_stages, true)
                }
            }
        } else {
            load_expanded_column(src_re, src_im, col, rep, a_re, a_im);
            (skip_stages, true)
        };

        for stage in &self.stages[start_stage..full_end] {
            if src_is_a {
                self.run_stage(stage, a_re, a_im, b_re, b_im);
            } else {
                self.run_stage(stage, b_re, b_im, a_re, a_im);
            }
            src_is_a = !src_is_a;
        }

        let (in_re, in_im) = if src_is_a {
            (&*a_re, &*a_im)
        } else {
            (&*b_re, &*b_im)
        };

        if !can_prune_last {
            for k in 0..count {
                let w = weights[k];
                acc_re[k] = w.mul_add(in_re[k], acc_re[k]);
                acc_im[k] = w.mul_add(in_im[k], acc_im[k]);
            }
            return;
        }

        // Exact fused final stage (q == 1, u == 0 only, j in 0..count <= m):
        match &self.stages[last_idx] {
            FftStage::Radix4 {
                m,
                w1_re,
                w1_im,
                w2_re,
                w2_im,
                w3_re,
                w3_im,
            } => {
                let stride = *m; // n / 4 == m when q == 1
                let x0_r = &in_re[0..count];
                let x0_i = &in_im[0..count];
                let x1_r = &in_re[stride..stride + count];
                let x1_i = &in_im[stride..stride + count];
                let x2_r = &in_re[2 * stride..2 * stride + count];
                let x2_i = &in_im[2 * stride..2 * stride + count];
                let x3_r = &in_re[3 * stride..3 * stride + count];
                let x3_i = &in_im[3 * stride..3 * stride + count];
                let w1r = &w1_re[0..count];
                let w1i = &w1_im[0..count];
                let w2r = &w2_re[0..count];
                let w2i = &w2_im[0..count];
                let w3r = &w3_re[0..count];
                let w3i = &w3_im[0..count];
                for j in 0..count {
                    let t1_r = x1_r[j].mul_add(w1r[j], -(x1_i[j] * w1i[j]));
                    let t1_i = x1_r[j].mul_add(w1i[j], x1_i[j] * w1r[j]);
                    let t2_r = x2_r[j].mul_add(w2r[j], -(x2_i[j] * w2i[j]));
                    let t2_i = x2_r[j].mul_add(w2i[j], x2_i[j] * w2r[j]);
                    let t3_r = x3_r[j].mul_add(w3r[j], -(x3_i[j] * w3i[j]));
                    let t3_i = x3_r[j].mul_add(w3i[j], x3_i[j] * w3r[j]);
                    let y0_r = (x0_r[j] + t2_r) + (t1_r + t3_r);
                    let y0_i = (x0_i[j] + t2_i) + (t1_i + t3_i);
                    let w = weights[j];
                    acc_re[j] = w.mul_add(y0_r, acc_re[j]);
                    acc_im[j] = w.mul_add(y0_i, acc_im[j]);
                }
            }
            FftStage::Radix2 { m, w1_re, w1_im } => {
                let stride = *m;
                let x0_r = &in_re[0..count];
                let x0_i = &in_im[0..count];
                let x1_r = &in_re[stride..stride + count];
                let x1_i = &in_im[stride..stride + count];
                let w1r = &w1_re[0..count];
                let w1i = &w1_im[0..count];
                for j in 0..count {
                    let t1_r = x1_r[j].mul_add(w1r[j], -(x1_i[j] * w1i[j]));
                    let t1_i = x1_r[j].mul_add(w1i[j], x1_i[j] * w1r[j]);
                    let y0_r = x0_r[j] + t1_r;
                    let y0_i = x0_i[j] + t1_i;
                    let w = weights[j];
                    acc_re[j] = w.mul_add(y0_r, acc_re[j]);
                    acc_im[j] = w.mul_add(y0_i, acc_im[j]);
                }
            }
            FftStage::Radix3 {
                m,
                w1_re,
                w1_im,
                w2_re,
                w2_im,
            } => {
                let stride = *m;
                let x0_r = &in_re[0..count];
                let x0_i = &in_im[0..count];
                let x1_r = &in_re[stride..stride + count];
                let x1_i = &in_im[stride..stride + count];
                let x2_r = &in_re[2 * stride..2 * stride + count];
                let x2_i = &in_im[2 * stride..2 * stride + count];
                let w1r = &w1_re[0..count];
                let w1i = &w1_im[0..count];
                let w2r = &w2_re[0..count];
                let w2i = &w2_im[0..count];
                for j in 0..count {
                    let t1_r = x1_r[j].mul_add(w1r[j], -(x1_i[j] * w1i[j]));
                    let t1_i = x1_r[j].mul_add(w1i[j], x1_i[j] * w1r[j]);
                    let t2_r = x2_r[j].mul_add(w2r[j], -(x2_i[j] * w2i[j]));
                    let t2_i = x2_r[j].mul_add(w2i[j], x2_i[j] * w2r[j]);
                    let y0_r = x0_r[j] + (t1_r + t2_r);
                    let y0_i = x0_i[j] + (t1_i + t2_i);
                    let w = weights[j];
                    acc_re[j] = w.mul_add(y0_r, acc_re[j]);
                    acc_im[j] = w.mul_add(y0_i, acc_im[j]);
                }
            }
        }
    }

    #[inline]
    fn execute(
        &self,
        a_re: &mut [f64],
        a_im: &mut [f64],
        b_re: &mut [f64],
        b_im: &mut [f64],
    ) -> bool {
        let mut src_is_a = true;
        for stage in &self.stages {
            if src_is_a {
                self.run_stage(stage, a_re, a_im, b_re, b_im);
            } else {
                self.run_stage(stage, b_re, b_im, a_re, a_im);
            }
            src_is_a = !src_is_a;
        }
        src_is_a
    }
}

/// Expands a column of `src_re[0..nnz][col]` / `src_im[0..nnz][col]` into `dst_re[0..size]` /
/// `dst_im[0..size]` with repeat factor `rep` (corresponding to `skip_stages` skipped leading
/// Stockham stages) and zero-fills the tail.
#[inline]
fn load_expanded_column<const K: usize>(
    src_re: &[[f64; K]],
    src_im: &[[f64; K]],
    col: usize,
    rep: usize,
    dst_re: &mut [f64],
    dst_im: &mut [f64],
) {
    let nnz = src_re.len();
    if rep == 1 {
        for a in 0..nnz {
            dst_re[a] = src_re[a][col];
            dst_im[a] = src_im[a][col];
        }
        dst_re[nnz..].fill(0.0);
        dst_im[nnz..].fill(0.0);
    } else {
        for a in 0..nnz {
            let r = src_re[a][col];
            let im = src_im[a][col];
            let start = a * rep;
            dst_re[start..start + rep].fill(r);
            dst_im[start..start + rep].fill(im);
        }
        let used = nnz * rep;
        if used < dst_re.len() {
            dst_re[used..].fill(0.0);
            dst_im[used..].fill(0.0);
        }
    }
}

#[inline(always)]
fn eval_chebyshev_split(u: f64) -> ([f64; N_EVEN], [f64; N_ODD]) {
    let two_u = 2.0 * u;
    let mut even = [0.0f64; N_EVEN];
    let mut odd = [0.0f64; N_ODD];
    even[0] = 1.0;
    odd[0] = u;
    let mut prev = 1.0;
    let mut curr = u;
    let mut k = 2usize;
    while k < RANK {
        let next = two_u * curr - prev;
        even[k >> 1] = next;
        prev = curr;
        curr = next;
        k += 1;
        if k < RANK {
            let next2 = two_u * curr - prev;
            odd[k >> 1] = next2;
            prev = curr;
            curr = next2;
            k += 1;
        }
    }
    (even, odd)
}

#[inline(always)]
fn matvec_even(p_even: &[f64; N_EVEN], c_even: &[[f64; N_EVEN]; N_EVEN]) -> [f64; N_EVEN] {
    let mut out = [0.0f64; N_EVEN];
    for pe in 0..N_EVEN {
        let tp = p_even[pe];
        let row = &c_even[pe];
        for qe in 0..N_EVEN {
            out[qe] = tp.mul_add(row[qe], out[qe]);
        }
    }
    out
}

#[inline(always)]
fn matvec_odd(p_odd: &[f64; N_ODD], c_odd: &[[f64; N_ODD]; N_ODD]) -> [f64; N_ODD] {
    let mut out = [0.0f64; N_ODD];
    for po in 0..N_ODD {
        let tp = p_odd[po];
        let row = &c_odd[po];
        for qo in 0..N_ODD {
            out[qo] = tp.mul_add(row[qo], out[qo]);
        }
    }
    out
}

/// Computes Lightkurve's equal-weight amplitude spectrum on ascending periods uniform in frequency.
fn lomb_scargle_amplitude(time: &[f64], flux: &[f64], period: &[f64]) -> Result<Vec<f64>, String> {
    let count = period.len();
    let f0 = 1.0 / period[count - 1];
    let df = 1.0 / period[count - 2] - f0;
    amplitude_uniform_frequency_core(time, flux, f0, df, count)
}

/// Evaluate the same fast kernel on an explicit ascending frequency grid without
/// reciprocal roundtrips. Shared with CBV's upstream default-periodogram metric.
/// Returned amplitudes retain ascending frequency order.
pub(crate) fn amplitude_on_frequency_grid(
    time: &[f64],
    flux: &[f64],
    frequencies: &[f64],
) -> Result<Vec<f64>, String> {
    if time.len() < 2
        || time.len() != flux.len()
        || frequencies.len() < 2
        || time
            .iter()
            .chain(flux)
            .chain(frequencies)
            .any(|x| !x.is_finite())
    {
        return Err(
            "Explicit LS grid requires aligned finite samples and at least two frequencies.".into(),
        );
    }
    let f0 = frequencies[0];
    let df = frequencies[1] - f0;
    if f0 <= 0.0
        || df <= 0.0
        || !df.is_finite()
        || time.windows(2).any(|pair| pair[1] < pair[0])
        || !(time[time.len() - 1] > time[0])
        || frequencies.len() > MAXIMUM_TRIAL_COUNT
        || frequencies.len().saturating_mul(time.len()) > MAXIMUM_SAMPLE_TRIALS
        || frequencies
            .iter()
            .enumerate()
            .any(|(i, &f)| (f - (f0 + i as f64 * df)).abs() > 16.0 * f64::EPSILON * f.abs())
    {
        return Err("Explicit LS frequencies must form an ascending regular grid.".into());
    }
    let mut amplitudes = amplitude_uniform_frequency_core(time, flux, f0, df, frequencies.len())?;
    if amplitudes.iter().any(|value| !value.is_finite()) {
        return Err("Explicit LS grid has a singular or nonfinite fit.".into());
    }
    amplitudes.reverse();
    Ok(amplitudes)
}

// NumPy forms two complex exponentials and multiplies them. Combining their
// arguments with FMA changes the low-rank scatter before the FFT.
fn phased_low_rank_rotation(base_phase: f64, grid_phase: f64) -> (f64, f64) {
    let (base_sin, base_cos) = base_phase.sin_cos();
    let (grid_sin, grid_cos) = grid_phase.sin_cos();
    (
        base_sin * grid_cos + base_cos * grid_sin,
        base_cos * grid_cos - base_sin * grid_sin,
    )
}

fn amplitude_uniform_frequency_core(
    time: &[f64],
    flux: &[f64],
    f0: f64,
    df: f64,
    count: usize,
) -> Result<Vec<f64>, String> {
    #[cfg(feature = "native-accelerate")]
    {
        literal_uniform_frequency_core(time, flux, f0, df, count)
    }
    #[cfg(not(feature = "native-accelerate"))]
    {
        portable_uniform_frequency_core(time, flux, f0, df, count)
    }
}

// Follow the upstream complex-array order literally for sensitive fits.
// Near a rank-deficient sinusoid Gram matrix, changing a scatter or reduction
// by one ULP can alter the tiny orthogonal component above the strict budget.
fn literal_trig_sum(
    time: &[f64],
    h: &[f64],
    f0: f64,
    df: f64,
    count: usize,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let size = next_fast_length(count.max(time.len()));
    let t0 = time[0];
    let mut indices = Vec::with_capacity(time.len());
    let mut errors = Vec::with_capacity(time.len());
    let mut gamma = 0.0_f64;
    for &t in time {
        let x = ((t - t0) * df) * size as f64;
        let nearest = x.round_ties_even();
        let error = (x - nearest + 0.5).rem_euclid(1.0) - 0.5;
        indices.push((nearest as i64).rem_euclid(size as i64) as usize);
        errors.push(error);
        gamma = gamma.max(error.abs());
    }
    let rank = if gamma <= EPS_RANK1 { 1 } else { RANK };
    let coefficients = build_coeff_tables(gamma);
    let mut scatter_re = vec![vec![0.; size]; rank];
    let mut scatter_im = vec![vec![0.; size]; rank];
    for i in 0..time.len() {
        let (pe, po) = eval_chebyshev_split(if gamma == 0.0 { 1.0 } else { errors[i] / gamma });
        let ve = matvec_even(&pe, &coefficients.c_even);
        let vo = matvec_odd(&po, &coefficients.c_odd);
        let (s, c) = ((TAU * f0) * (time[i] - t0)).sin_cos();
        let hr = h[i] * c;
        let hi = h[i] * s;
        let (se, ce) = (PI * errors[i]).sin_cos();
        for q in 0..rank {
            let (ur, ui) = if q % 2 == 0 {
                (ce * ve[q / 2], -se * ve[q / 2])
            } else {
                (se * vo[q / 2], ce * vo[q / 2])
            };
            // conjugate(U) * h, then bincount's nonfused ordered addition.
            let real = ur * hr + ui * hi;
            let imag = ur * hi - ui * hr;
            scatter_re[q][indices[i]] += real;
            scatter_im[q][indices[i]] += imag;
        }
    }
    let plan = StockhamIfftPlan::new(size)?;
    let mut br = vec![0.; size];
    let mut bi = vec![0.; size];
    for q in 0..rank {
        let in_a = plan.execute(&mut scatter_re[q], &mut scatter_im[q], &mut br, &mut bi);
        if !in_a {
            scatter_re[q].copy_from_slice(&br);
            scatter_im[q].copy_from_slice(&bi);
        }
    }
    let mut real = vec![0.; count];
    let mut imag = vec![0.; count];
    for k in 0..count {
        let x = (2.0 * k as f64) / size as f64 - 1.0;
        let mut v = [1.; RANK];
        if rank > 1 {
            v[1] = x;
        }
        for q in 2..rank {
            v[q] = 2.0 * x * v[q - 1] - v[q - 2];
        }
        let mut zr = [0.; RANK];
        let mut zi = [0.; RANK];
        for q in 0..rank {
            zr[q] = v[q] * scatter_re[q][k];
            zi[q] = v[q] * scatter_im[q][k];
        }
        let sum = |values: &[f64]| {
            if values.len() == 1 {
                return values[0];
            }
            // NumPy complex pairwise_sum has four independent complex lanes.
            let mut lanes = [values[0], values[1], values[2], values[3]];
            for q in 4..12 {
                lanes[q % 4] += values[q];
            }
            let mut result = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
            for value in &values[12..] {
                result += value;
            }
            result
        };
        real[k] = sum(&zr[..rank]);
        imag[k] = sum(&zi[..rank]);
        if t0 != 0.0 {
            let (s, c) = ((TAU * t0) * (f0 + df * k as f64)).sin_cos();
            let r = real[k];
            let im = imag[k];
            real[k] = r * c - im * s;
            imag[k] = r * s + im * c;
        }
    }
    Ok((imag, real))
}

fn literal_uniform_frequency_core(
    time: &[f64],
    flux: &[f64],
    f0: f64,
    df: f64,
    count: usize,
) -> Result<Vec<f64>, String> {
    let n = time.len() as f64;
    let weights = vec![1.0 / n; time.len()];
    #[cfg(feature = "native-accelerate")]
    let mean = astro_numerics::native_accelerate::dot(&weights, flux)?;
    #[cfg(not(feature = "native-accelerate"))]
    let mean = astro_numerics::pairwise_sum(
        &flux
            .iter()
            .zip(&weights)
            .map(|(&y, &w)| y * w)
            .collect::<Vec<_>>(),
    );
    let centered: Vec<f64> = flux
        .iter()
        .zip(&weights)
        .map(|(&y, &w)| w * (y - mean))
        .collect();
    let (sh, ch) = literal_trig_sum(time, &centered, f0, df, count)?;
    let (s2, c2) = literal_trig_sum(time, &weights, 2.0 * f0, 2.0 * df, count)?;
    let (s, c) = literal_trig_sum(time, &weights, f0, df, count)?;
    let mut out = vec![0.; count];
    for k in 0..count {
        let tangent = (s2[k] - 2.0 * s[k] * c[k]) / (c2[k] - (c[k] * c[k] - s[k] * s[k]));
        let s2w = tangent / (1.0 + tangent * tangent).sqrt();
        let c2w = 1.0 / (1.0 + tangent * tangent).sqrt();
        let cw = 0.5_f64.sqrt() * (1.0 + c2w).sqrt();
        let sign = if s2w == 0.0 { 0.0 } else { s2w.signum() };
        let sw = 0.5_f64.sqrt() * sign * (1.0 - c2w).sqrt();
        let yc = ch[k] * cw + sh[k] * sw;
        let ys = sh[k] * cw - ch[k] * sw;
        let cc = 0.5 * (1.0 + c2[k] * c2w + s2[k] * s2w) - (c[k] * cw + s[k] * sw).powi(2);
        let ss = 0.5 * (1.0 - c2[k] * c2w - s2[k] * s2w) - (s[k] * cw - c[k] * sw).powi(2);
        out[count - 1 - k] = ((yc * yc / cc + ys * ys / ss) * (0.5 * n)).sqrt() * (4.0 / n).sqrt();
    }
    Ok(out)
}

fn portable_uniform_frequency_core(
    time: &[f64],
    flux: &[f64],
    f0: f64,
    df: f64,
    count: usize,
) -> Result<Vec<f64>, String> {
    let n = time.len();
    let n_f64 = n as f64;
    let inv_n = 1.0 / n_f64;

    // Match Astropy's exact FFT grid size next_fast_length(max(count, n)).
    let size = next_fast_length(count.max(n));
    let size_f64 = size as f64;
    let size_i64 = size as i64;
    let t0 = time[0];

    let mut shifted = Vec::with_capacity(n);
    let mut idx1 = Vec::with_capacity(n);
    let mut err1 = Vec::with_capacity(n);
    let mut idx2 = Vec::with_capacity(n);
    let mut err2 = Vec::with_capacity(n);

    let df2 = 2.0 * df;

    let mut gamma1 = 0.0f64;
    let mut gamma2 = 0.0f64;
    let mut max_idx1 = 0usize;
    let mut max_idx2 = 0usize;

    // Astropy centers with dot(normalized unit weights, flux), rather than
    // multiplying a raw flux sum afterward. These differ under large DC offsets.
    #[cfg(feature = "native-accelerate")]
    let mean = astro_numerics::native_accelerate::dot(&vec![inv_n; n], flux)?;
    #[cfg(not(feature = "native-accelerate"))]
    let mean = {
        let mut sum0 = 0.0f64;
        let mut sum1 = 0.0f64;
        let mut i = 0usize;
        while i + 1 < n {
            sum0 = flux[i].mul_add(inv_n, sum0);
            sum1 = flux[i + 1].mul_add(inv_n, sum1);
            i += 2;
        }
        if i < n {
            sum0 = flux[i].mul_add(inv_n, sum0);
        }
        sum0 + sum1
    };

    for &t in time {
        let dt = t - t0;
        shifted.push(dt);

        let x1 = (dt * df) * size_f64;
        let near1 = x1.round_ties_even();
        let i1 = (near1 as i64).rem_euclid(size_i64) as usize;
        let e1 = (x1 - near1 + 0.5).rem_euclid(1.0) - 0.5;
        idx1.push(i1);
        err1.push(e1);
        if i1 > max_idx1 {
            max_idx1 = i1;
        }
        let ae1 = e1.abs();
        if ae1 > gamma1 {
            gamma1 = ae1;
        }

        let x2 = (dt * df2) * size_f64;
        let near2 = x2.round_ties_even();
        let i2 = (near2 as i64).rem_euclid(size_i64) as usize;
        let e2 = (x2 - near2 + 0.5).rem_euclid(1.0) - 0.5;
        idx2.push(i2);
        err2.push(e2);
        if i2 > max_idx2 {
            max_idx2 = i2;
        }
        let ae2 = e2.abs();
        if ae2 > gamma2 {
            gamma2 = ae2;
        }
    }

    let nnz1 = max_idx1 + 1;
    let nnz2 = max_idx2 + 1;

    let plan = StockhamIfftPlan::new(size)?;
    let (skip1, rep1) = plan.prefix_skip(nnz1);
    let (skip2, rep2) = plan.prefix_skip(nnz2);

    let mut a_re = vec![0.0f64; size];
    let mut a_im = vec![0.0f64; size];
    let mut b_re = vec![0.0f64; size];
    let mut b_im = vec![0.0f64; size];

    let mut yh_re = vec![0.0f64; count];
    let mut yh_im = vec![0.0f64; count];
    let mut w1_re = vec![0.0f64; count];
    let mut w1_im = vec![0.0f64; count];
    let mut w2_re = vec![0.0f64; count];
    let mut w2_im = vec![0.0f64; count];

    let need_cheb_k = gamma1 > EPS_RANK1 || gamma2 > EPS_RANK1;
    let mut u_k = Vec::new();
    let mut t_prev = Vec::new();
    let mut t_curr = Vec::new();
    let mut t_next = Vec::new();
    if need_cheb_k {
        u_k = Vec::with_capacity(count);
        for k in 0..count {
            u_k.push((2.0 * k as f64) / size_f64 - 1.0);
        }
        t_prev = vec![1.0f64; count];
        t_curr = u_k.clone();
        t_next = vec![0.0f64; count];
    }

    let two_pi_f0 = TAU * f0;
    let two_pi_f0_2 = TAU * (2.0 * f0);

    // ------------------------------------------------------------------------
    // Fused NUFFT for yh (centered flux) and w1 (unit weights) at (f0, df)
    // ------------------------------------------------------------------------
    if gamma1 <= EPS_RANK1 {
        let mut grid_yh_re = vec![0.0f64; size];
        let mut grid_yh_im = vec![0.0f64; size];
        let mut grid_w1_re = vec![0.0f64; size];
        let mut grid_w1_im = vec![0.0f64; size];
        for i in 0..n {
            let (s_th, c_th) = phased_low_rank_rotation(two_pi_f0 * shifted[i], PI * err1[i]);
            let h = flux[i] - mean;
            let bin = idx1[i];
            grid_yh_re[bin] += h * c_th;
            grid_yh_im[bin] += h * s_th;
            grid_w1_re[bin] += c_th;
            grid_w1_im[bin] += s_th;
        }
        a_re.copy_from_slice(&grid_yh_re);
        a_im.copy_from_slice(&grid_yh_im);
        let in_a = plan.execute(&mut a_re, &mut a_im, &mut b_re, &mut b_im);
        let (r, im) = if in_a { (&a_re, &a_im) } else { (&b_re, &b_im) };
        for k in 0..count {
            yh_re[k] = r[k] * inv_n;
            yh_im[k] = im[k] * inv_n;
        }

        a_re.copy_from_slice(&grid_w1_re);
        a_im.copy_from_slice(&grid_w1_im);
        let in_a = plan.execute(&mut a_re, &mut a_im, &mut b_re, &mut b_im);
        let (r, im) = if in_a { (&a_re, &a_im) } else { (&b_re, &b_im) };
        for k in 0..count {
            w1_re[k] = r[k] * inv_n;
            w1_im[k] = im[k] * inv_n;
        }
    } else {
        let coeffs1 = build_coeff_tables(gamma1);
        let inv_gamma1 = 1.0 / gamma1;

        // Compact scatter buffers of length nnz1 (only active prefix bins).
        let mut yh_e_re = vec![[0.0f64; N_EVEN]; nnz1];
        let mut yh_e_im = vec![[0.0f64; N_EVEN]; nnz1];
        let mut yh_o_re = vec![[0.0f64; N_ODD]; nnz1];
        let mut yh_o_im = vec![[0.0f64; N_ODD]; nnz1];

        let mut w1_e_re = vec![[0.0f64; N_EVEN]; nnz1];
        let mut w1_e_im = vec![[0.0f64; N_EVEN]; nnz1];
        let mut w1_o_re = vec![[0.0f64; N_ODD]; nnz1];
        let mut w1_o_im = vec![[0.0f64; N_ODD]; nnz1];

        let mut cur_bin = idx1[0];
        let mut acc_yh_e_re = [0.0f64; N_EVEN];
        let mut acc_yh_e_im = [0.0f64; N_EVEN];
        let mut acc_yh_o_re = [0.0f64; N_ODD];
        let mut acc_yh_o_im = [0.0f64; N_ODD];
        let mut acc_w1_e_re = [0.0f64; N_EVEN];
        let mut acc_w1_e_im = [0.0f64; N_EVEN];
        let mut acc_w1_o_re = [0.0f64; N_ODD];
        let mut acc_w1_o_im = [0.0f64; N_ODD];

        for i in 0..n {
            let bin = idx1[i];
            if bin != cur_bin {
                for qe in 0..N_EVEN {
                    yh_e_re[cur_bin][qe] += acc_yh_e_re[qe];
                    yh_e_im[cur_bin][qe] += acc_yh_e_im[qe];
                    w1_e_re[cur_bin][qe] += acc_w1_e_re[qe];
                    w1_e_im[cur_bin][qe] += acc_w1_e_im[qe];
                }
                for qo in 0..N_ODD {
                    yh_o_re[cur_bin][qo] += acc_yh_o_re[qo];
                    yh_o_im[cur_bin][qo] += acc_yh_o_im[qo];
                    w1_o_re[cur_bin][qo] += acc_w1_o_re[qo];
                    w1_o_im[cur_bin][qo] += acc_w1_o_im[qo];
                }
                acc_yh_e_re = [0.0; N_EVEN];
                acc_yh_e_im = [0.0; N_EVEN];
                acc_yh_o_re = [0.0; N_ODD];
                acc_yh_o_im = [0.0; N_ODD];
                acc_w1_e_re = [0.0; N_EVEN];
                acc_w1_e_im = [0.0; N_EVEN];
                acc_w1_o_re = [0.0; N_ODD];
                acc_w1_o_im = [0.0; N_ODD];
                cur_bin = bin;
            }

            let e = err1[i];
            let (p_even, p_odd) = eval_chebyshev_split(e * inv_gamma1);
            let v_even = matvec_even(&p_even, &coeffs1.c_even);
            let v_odd = matvec_odd(&p_odd, &coeffs1.c_odd);

            let (s_th, c_th) = phased_low_rank_rotation(two_pi_f0 * shifted[i], PI * e);
            let h = flux[i] - mean;
            let zh_re = h * c_th;
            let zh_im = h * s_th;
            let neg_zh_re = -zh_re;
            let neg_c_th = -c_th;

            for qe in 0..N_EVEN {
                let v = v_even[qe];
                acc_yh_e_re[qe] = v.mul_add(zh_re, acc_yh_e_re[qe]);
                acc_yh_e_im[qe] = v.mul_add(zh_im, acc_yh_e_im[qe]);
                acc_w1_e_re[qe] = v.mul_add(c_th, acc_w1_e_re[qe]);
                acc_w1_e_im[qe] = v.mul_add(s_th, acc_w1_e_im[qe]);
            }
            for qo in 0..N_ODD {
                let v = v_odd[qo];
                acc_yh_o_re[qo] = v.mul_add(zh_im, acc_yh_o_re[qo]);
                acc_yh_o_im[qo] = v.mul_add(neg_zh_re, acc_yh_o_im[qo]);
                acc_w1_o_re[qo] = v.mul_add(s_th, acc_w1_o_re[qo]);
                acc_w1_o_im[qo] = v.mul_add(neg_c_th, acc_w1_o_im[qo]);
            }
        }
        for qe in 0..N_EVEN {
            yh_e_re[cur_bin][qe] += acc_yh_e_re[qe];
            yh_e_im[cur_bin][qe] += acc_yh_e_im[qe];
            w1_e_re[cur_bin][qe] += acc_w1_e_re[qe];
            w1_e_im[cur_bin][qe] += acc_w1_e_im[qe];
        }
        for qo in 0..N_ODD {
            yh_o_re[cur_bin][qo] += acc_yh_o_re[qo];
            yh_o_im[cur_bin][qo] += acc_yh_o_im[qo];
            w1_o_re[cur_bin][qo] += acc_w1_o_re[qo];
            w1_o_im[cur_bin][qo] += acc_w1_o_im[qo];
        }

        if gamma2 > EPS_RANK1 {
            let coeffs2 = build_coeff_tables(gamma2);
            let inv_gamma2 = 1.0 / gamma2;

            let mut w2_e_re = vec![[0.0f64; N_EVEN]; nnz2];
            let mut w2_e_im = vec![[0.0f64; N_EVEN]; nnz2];
            let mut w2_o_re = vec![[0.0f64; N_ODD]; nnz2];
            let mut w2_o_im = vec![[0.0f64; N_ODD]; nnz2];

            let mut cur_bin2 = idx2[0];
            let mut acc_w2_e_re = [0.0f64; N_EVEN];
            let mut acc_w2_e_im = [0.0f64; N_EVEN];
            let mut acc_w2_o_re = [0.0f64; N_ODD];
            let mut acc_w2_o_im = [0.0f64; N_ODD];

            for i in 0..n {
                let bin = idx2[i];
                if bin != cur_bin2 {
                    for qe in 0..N_EVEN {
                        w2_e_re[cur_bin2][qe] += acc_w2_e_re[qe];
                        w2_e_im[cur_bin2][qe] += acc_w2_e_im[qe];
                    }
                    for qo in 0..N_ODD {
                        w2_o_re[cur_bin2][qo] += acc_w2_o_re[qo];
                        w2_o_im[cur_bin2][qo] += acc_w2_o_im[qo];
                    }
                    acc_w2_e_re = [0.0; N_EVEN];
                    acc_w2_e_im = [0.0; N_EVEN];
                    acc_w2_o_re = [0.0; N_ODD];
                    acc_w2_o_im = [0.0; N_ODD];
                    cur_bin2 = bin;
                }

                let e = err2[i];
                let (p_even, p_odd) = eval_chebyshev_split(e * inv_gamma2);
                let v_even = matvec_even(&p_even, &coeffs2.c_even);
                let v_odd = matvec_odd(&p_odd, &coeffs2.c_odd);

                let (s_th, c_th) = phased_low_rank_rotation(two_pi_f0_2 * shifted[i], PI * e);
                let neg_c_th = -c_th;

                for qe in 0..N_EVEN {
                    let v = v_even[qe];
                    acc_w2_e_re[qe] = v.mul_add(c_th, acc_w2_e_re[qe]);
                    acc_w2_e_im[qe] = v.mul_add(s_th, acc_w2_e_im[qe]);
                }
                for qo in 0..N_ODD {
                    let v = v_odd[qo];
                    acc_w2_o_re[qo] = v.mul_add(s_th, acc_w2_o_re[qo]);
                    acc_w2_o_im[qo] = v.mul_add(neg_c_th, acc_w2_o_im[qo]);
                }
            }
            for qe in 0..N_EVEN {
                w2_e_re[cur_bin2][qe] += acc_w2_e_re[qe];
                w2_e_im[cur_bin2][qe] += acc_w2_e_im[qe];
            }
            for qo in 0..N_ODD {
                w2_o_re[cur_bin2][qo] += acc_w2_o_re[qo];
                w2_o_im[cur_bin2][qo] += acc_w2_o_im[qo];
            }

            // Shared outer-q pruned FFT + fused Chebyshev accumulation for yh, w1, and w2
            for q in 0..RANK {
                let tq: &[f64] = if q == 0 {
                    &t_prev
                } else if q == 1 {
                    &t_curr
                } else {
                    for k in 0..count {
                        t_next[k] = (2.0 * u_k[k]) * t_curr[k] - t_prev[k];
                    }
                    std::mem::swap(&mut t_prev, &mut t_curr);
                    std::mem::swap(&mut t_curr, &mut t_next);
                    &t_curr
                };

                if (q & 1) == 0 {
                    let qe = q >> 1;
                    plan.execute_column_and_accumulate(
                        &yh_e_re, &yh_e_im, qe, skip1, rep1, &mut a_re, &mut a_im, &mut b_re,
                        &mut b_im, tq, &mut yh_re, &mut yh_im,
                    );
                    plan.execute_column_and_accumulate(
                        &w1_e_re, &w1_e_im, qe, skip1, rep1, &mut a_re, &mut a_im, &mut b_re,
                        &mut b_im, tq, &mut w1_re, &mut w1_im,
                    );
                    plan.execute_column_and_accumulate(
                        &w2_e_re, &w2_e_im, qe, skip2, rep2, &mut a_re, &mut a_im, &mut b_re,
                        &mut b_im, tq, &mut w2_re, &mut w2_im,
                    );
                } else {
                    let qo = q >> 1;
                    plan.execute_column_and_accumulate(
                        &yh_o_re, &yh_o_im, qo, skip1, rep1, &mut a_re, &mut a_im, &mut b_re,
                        &mut b_im, tq, &mut yh_re, &mut yh_im,
                    );
                    plan.execute_column_and_accumulate(
                        &w1_o_re, &w1_o_im, qo, skip1, rep1, &mut a_re, &mut a_im, &mut b_re,
                        &mut b_im, tq, &mut w1_re, &mut w1_im,
                    );
                    plan.execute_column_and_accumulate(
                        &w2_o_re, &w2_o_im, qo, skip2, rep2, &mut a_re, &mut a_im, &mut b_re,
                        &mut b_im, tq, &mut w2_re, &mut w2_im,
                    );
                }
            }

            for k in 0..count {
                yh_re[k] *= inv_n;
                yh_im[k] *= inv_n;
                w1_re[k] *= inv_n;
                w1_im[k] *= inv_n;
                w2_re[k] *= inv_n;
                w2_im[k] *= inv_n;
            }
        } else {
            for q in 0..RANK {
                let tq: &[f64] = if q == 0 {
                    &t_prev
                } else if q == 1 {
                    &t_curr
                } else {
                    for k in 0..count {
                        t_next[k] = (2.0 * u_k[k]) * t_curr[k] - t_prev[k];
                    }
                    std::mem::swap(&mut t_prev, &mut t_curr);
                    std::mem::swap(&mut t_curr, &mut t_next);
                    &t_curr
                };

                if (q & 1) == 0 {
                    let qe = q >> 1;
                    plan.execute_column_and_accumulate(
                        &yh_e_re, &yh_e_im, qe, skip1, rep1, &mut a_re, &mut a_im, &mut b_re,
                        &mut b_im, tq, &mut yh_re, &mut yh_im,
                    );
                    plan.execute_column_and_accumulate(
                        &w1_e_re, &w1_e_im, qe, skip1, rep1, &mut a_re, &mut a_im, &mut b_re,
                        &mut b_im, tq, &mut w1_re, &mut w1_im,
                    );
                } else {
                    let qo = q >> 1;
                    plan.execute_column_and_accumulate(
                        &yh_o_re, &yh_o_im, qo, skip1, rep1, &mut a_re, &mut a_im, &mut b_re,
                        &mut b_im, tq, &mut yh_re, &mut yh_im,
                    );
                    plan.execute_column_and_accumulate(
                        &w1_o_re, &w1_o_im, qo, skip1, rep1, &mut a_re, &mut a_im, &mut b_re,
                        &mut b_im, tq, &mut w1_re, &mut w1_im,
                    );
                }
            }
            for k in 0..count {
                yh_re[k] *= inv_n;
                yh_im[k] *= inv_n;
                w1_re[k] *= inv_n;
                w1_im[k] *= inv_n;
            }

            a_re.fill(0.0);
            a_im.fill(0.0);
            for i in 0..n {
                let (s_th, c_th) = phased_low_rank_rotation(two_pi_f0_2 * shifted[i], PI * err2[i]);
                let bin = idx2[i];
                a_re[bin] += c_th;
                a_im[bin] += s_th;
            }
            let in_a = plan.execute(&mut a_re, &mut a_im, &mut b_re, &mut b_im);
            let (r, im) = if in_a { (&a_re, &a_im) } else { (&b_re, &b_im) };
            for k in 0..count {
                w2_re[k] = r[k] * inv_n;
                w2_im[k] = im[k] * inv_n;
            }
        }
    }

    if gamma1 <= EPS_RANK1 {
        if gamma2 <= EPS_RANK1 {
            a_re.fill(0.0);
            a_im.fill(0.0);
            for i in 0..n {
                let (s_th, c_th) = phased_low_rank_rotation(two_pi_f0_2 * shifted[i], PI * err2[i]);
                let bin = idx2[i];
                a_re[bin] += c_th;
                a_im[bin] += s_th;
            }
            let in_a = plan.execute(&mut a_re, &mut a_im, &mut b_re, &mut b_im);
            let (r, im) = if in_a { (&a_re, &a_im) } else { (&b_re, &b_im) };
            for k in 0..count {
                w2_re[k] = r[k] * inv_n;
                w2_im[k] = im[k] * inv_n;
            }
        } else {
            let coeffs2 = build_coeff_tables(gamma2);
            let inv_gamma2 = 1.0 / gamma2;
            let mut w2_e_re = vec![[0.0f64; N_EVEN]; nnz2];
            let mut w2_e_im = vec![[0.0f64; N_EVEN]; nnz2];
            let mut w2_o_re = vec![[0.0f64; N_ODD]; nnz2];
            let mut w2_o_im = vec![[0.0f64; N_ODD]; nnz2];
            for i in 0..n {
                let bin = idx2[i];
                let e = err2[i];
                let (p_even, p_odd) = eval_chebyshev_split(e * inv_gamma2);
                let v_even = matvec_even(&p_even, &coeffs2.c_even);
                let v_odd = matvec_odd(&p_odd, &coeffs2.c_odd);
                let (s_th, c_th) = phased_low_rank_rotation(two_pi_f0_2 * shifted[i], PI * e);
                let neg_c_th = -c_th;
                for qe in 0..N_EVEN {
                    let v = v_even[qe];
                    w2_e_re[bin][qe] = v.mul_add(c_th, w2_e_re[bin][qe]);
                    w2_e_im[bin][qe] = v.mul_add(s_th, w2_e_im[bin][qe]);
                }
                for qo in 0..N_ODD {
                    let v = v_odd[qo];
                    w2_o_re[bin][qo] = v.mul_add(s_th, w2_o_re[bin][qo]);
                    w2_o_im[bin][qo] = v.mul_add(neg_c_th, w2_o_im[bin][qo]);
                }
            }
            for q in 0..RANK {
                let tq: &[f64] = if q == 0 {
                    &t_prev
                } else if q == 1 {
                    &t_curr
                } else {
                    for k in 0..count {
                        t_next[k] = (2.0 * u_k[k]) * t_curr[k] - t_prev[k];
                    }
                    std::mem::swap(&mut t_prev, &mut t_curr);
                    std::mem::swap(&mut t_curr, &mut t_next);
                    &t_curr
                };
                if (q & 1) == 0 {
                    let qe = q >> 1;
                    plan.execute_column_and_accumulate(
                        &w2_e_re, &w2_e_im, qe, skip2, rep2, &mut a_re, &mut a_im, &mut b_re,
                        &mut b_im, tq, &mut w2_re, &mut w2_im,
                    );
                } else {
                    let qo = q >> 1;
                    plan.execute_column_and_accumulate(
                        &w2_o_re, &w2_o_im, qo, skip2, rep2, &mut a_re, &mut a_im, &mut b_re,
                        &mut b_im, tq, &mut w2_re, &mut w2_im,
                    );
                }
            }
            for k in 0..count {
                w2_re[k] *= inv_n;
                w2_im[k] *= inv_n;
            }
        }
    }

    // Astropy trig_sum restores the absolute-time origin after the NUFFT.
    // Although the fit is phase invariant in exact arithmetic, omitting these
    // rotations changes floating-point cancellation near singular frequencies.
    if t0 != 0.0 {
        for k in 0..count {
            let frequency = f0 + df * k as f64;
            let (s, c) = ((TAU * t0) * frequency).sin_cos();
            let (s2, c2) = ((TAU * t0) * (2.0 * f0 + (2.0 * df) * k as f64)).sin_cos();
            let yr = yh_re[k];
            let yi = yh_im[k];
            yh_re[k] = yr * c - yi * s;
            yh_im[k] = yr * s + yi * c;
            let wr = w1_re[k];
            let wi = w1_im[k];
            w1_re[k] = wr * c - wi * s;
            w1_im[k] = wr * s + wi * c;
            let wr = w2_re[k];
            let wi = w2_im[k];
            w2_re[k] = wr * c2 - wi * s2;
            w2_im[k] = wr * s2 + wi * c2;
        }
    }

    // ------------------------------------------------------------------------
    // Floating-mean Lomb-Scargle amplitude normalization (Lightkurve / Astropy)
    // ------------------------------------------------------------------------
    let mut amplitude = vec![0.0f64; count];
    let half_n = 0.5 * n_f64;
    let sqrt_half = 0.5f64.sqrt();
    let amp_scale = (4.0 / n_f64).sqrt();

    for k in 0..count {
        let s = w1_im[k];
        let c = w1_re[k];
        let s2 = w2_im[k];
        let c2 = w2_re[k];

        let num = s2 - 2.0 * s * c;
        let den = c2 - (c * c - s * s);
        let tangent = num / den;
        let inv_denom = 1.0 / (1.0 + tangent * tangent).sqrt();
        let (s2w, c2w) = (tangent * inv_denom, inv_denom);

        let cw = sqrt_half * (1.0 + c2w).sqrt();
        let sw_sign = if s2w > 0.0 {
            1.0
        } else if s2w < 0.0 {
            -1.0
        } else {
            0.0
        };
        let sw = sqrt_half * sw_sign * (1.0 - c2w).sqrt();

        let yr = yh_re[k];
        let yi = yh_im[k];
        let yc = yr * cw + yi * sw;
        let ys = yi * cw - yr * sw;

        let c_rot = c * cw + s * sw;
        let s_rot = s * cw - c * sw;
        let cc = 0.5 * (1.0 + c2 * c2w + s2 * s2w) - c_rot * c_rot;
        let ss = 0.5 * (1.0 - c2 * c2w - s2 * s2w) - s_rot * s_rot;

        // Near rank loss, a small scatter perturbation is amplified by the
        // sinusoid Gram inverse. Losing half the f64 mantissa (condition number
        // >= 1/sqrt(epsilon)) triggers the literal upstream scatter/reduction.
        // This depends only on computed Gram conditioning, never reference data.
        if cc.min(ss) <= f64::EPSILON.sqrt() * cc.max(ss) {
            return literal_uniform_frequency_core(time, flux, f0, df, count);
        }
        let psd = ((yc * yc) / cc + (ys * ys) / ss) * half_n;
        amplitude[count - 1 - k] = psd.sqrt() * amp_scale;
    }

    Ok(amplitude)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::decode_dataset;
    use std::path::PathBuf;

    #[test]
    fn explicit_frequency_grid_matches_period_route_and_rejects_irregularity() {
        let time: Vec<f64> = (0..40).map(|i| i as f64 * 0.13).collect();
        let flux: Vec<f64> = time.iter().map(|t| (t * 3.0).sin()).collect();
        let frequencies = [0.125, 0.25, 0.375, 0.5];
        let periods: Vec<f64> = frequencies.iter().rev().map(|f| 1.0 / f).collect();
        let mut legacy = lomb_scargle_amplitude(&time, &flux, &periods).unwrap();
        legacy.reverse();
        let explicit = amplitude_on_frequency_grid(&time, &flux, &frequencies).unwrap();
        assert_eq!(explicit, legacy);
        assert!(amplitude_on_frequency_grid(&time, &flux, &[0.1, 0.2, 0.4]).is_err());
        assert!(amplitude_on_frequency_grid(&time, &flux, &[0.1]).is_err());
    }

    fn repo_root() -> PathBuf {
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        manifest
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    fn decode_validation_vec(val: &Value) -> Vec<f64> {
        val.as_array()
            .expect("validation array")
            .iter()
            .map(|item| {
                if let Some(s) = item.as_str() {
                    match s {
                        "NaN" => f64::NAN,
                        "+Infinity" => f64::INFINITY,
                        "-Infinity" => f64::NEG_INFINITY,
                        "-0" => -0.0,
                        other => panic!("unexpected validation string: {other}"),
                    }
                } else {
                    item.as_f64().expect("validation number")
                }
            })
            .collect()
    }

    #[test]
    fn test_stockham_ifft_matches_naive_dft() {
        for &n in &[
            1usize, 2, 3, 4, 6, 8, 9, 12, 16, 18, 24, 27, 36, 48, 54, 64, 81, 108, 128, 216, 256,
        ] {
            let mut in_re = Vec::with_capacity(n);
            let mut in_im = Vec::with_capacity(n);
            for j in 0..n {
                in_re.push(((j as f64) * 1.13 + 0.37).sin());
                in_im.push(((j as f64) * 0.79 - 0.51).cos());
            }

            let plan = StockhamIfftPlan::new(n).expect("plan");
            let mut a_re = in_re.clone();
            let mut a_im = in_im.clone();
            let mut b_re = vec![0.0; n];
            let mut b_im = vec![0.0; n];
            let in_a = plan.execute(&mut a_re, &mut a_im, &mut b_re, &mut b_im);
            let (out_re, out_im) = if in_a { (&a_re, &a_im) } else { (&b_re, &b_im) };

            let mut max_err = 0.0f64;
            for k in 0..n {
                let mut ref_re = 0.0;
                let mut ref_im = 0.0;
                for j in 0..n {
                    let angle = TAU * ((j * k) as f64) / (n as f64);
                    let (s, c) = angle.sin_cos();
                    ref_re += in_re[j] * c - in_im[j] * s;
                    ref_im += in_re[j] * s + in_im[j] * c;
                }
                let err = (out_re[k] - ref_re).hypot(out_im[k] - ref_im);
                if err > max_err {
                    max_err = err;
                }
            }
            assert!(
                max_err < 1e-11,
                "Stockham IFFT mismatch for n={n}: max_err={max_err:.3e}"
            );
        }
    }

    #[test]
    fn test_stockham_pruned_ifft_matches_full_ifft() {
        for &(n, nnz, count) in &[
            (64usize, 1usize, 16usize),
            (64, 4, 16),
            (64, 15, 16),
            (64, 16, 16),
            (64, 17, 64),
            (108, 9, 36),
            (108, 20, 36),
            (256, 13, 64),
            (256, 60, 64),
            (256, 200, 100),
            (4096, 209, 1024),
            (4096, 417, 1024),
        ] {
            let plan = StockhamIfftPlan::new(n).expect("plan");
            let mut src_re = vec![[0.0f64; 1]; nnz];
            let mut src_im = vec![[0.0f64; 1]; nnz];
            for j in 0..nnz {
                src_re[j][0] = ((j as f64) * 0.67 + 0.19).sin();
                src_im[j][0] = ((j as f64) * 1.29 - 0.43).cos();
            }
            let weights: Vec<f64> = (0..count).map(|k| ((k as f64) * 0.31).cos()).collect();

            // Full reference
            let mut full_a_re = vec![0.0; n];
            let mut full_a_im = vec![0.0; n];
            for j in 0..nnz {
                full_a_re[j] = src_re[j][0];
                full_a_im[j] = src_im[j][0];
            }
            let mut full_b_re = vec![0.0; n];
            let mut full_b_im = vec![0.0; n];
            let in_a = plan.execute(
                &mut full_a_re,
                &mut full_a_im,
                &mut full_b_re,
                &mut full_b_im,
            );
            let (ref_r, ref_i) = if in_a {
                (&full_a_re, &full_a_im)
            } else {
                (&full_b_re, &full_b_im)
            };

            // Pruned
            let (skip, rep) = plan.prefix_skip(nnz);
            let mut a_re = vec![0.0; n];
            let mut a_im = vec![0.0; n];
            let mut b_re = vec![0.0; n];
            let mut b_im = vec![0.0; n];
            let mut acc_re = vec![0.0; count];
            let mut acc_im = vec![0.0; count];
            plan.execute_column_and_accumulate(
                &src_re,
                &src_im,
                0,
                skip,
                rep,
                &mut a_re,
                &mut a_im,
                &mut b_re,
                &mut b_im,
                &weights,
                &mut acc_re,
                &mut acc_im,
            );

            let mut max_err = 0.0f64;
            for k in 0..count {
                let er = (acc_re[k] - weights[k] * ref_r[k]).abs();
                let ei = (acc_im[k] - weights[k] * ref_i[k]).abs();
                max_err = max_err.max(er).max(ei);
            }
            assert!(
                max_err < 1e-12,
                "pruned mismatch for n={n}, nnz={nnz}, count={count}: max_err={max_err:.3e}"
            );
        }
    }

    #[test]
    #[ignore = "requires prepared .cache datasets and policy-verified.json; use benchmark.py for fresh parity"]
    fn test_lomb_scargle_tess_grid1024_parity() {
        let root = repo_root();
        let ds_path = root.join(".cache/astro-benchmark/datasets/tess-curve-4096.json");
        let pv_path = root.join(".cache/astro-benchmark/runs/policy-verified.json");

        let ds_json: Value =
            serde_json::from_str(&std::fs::read_to_string(&ds_path).expect("read dataset"))
                .expect("parse dataset");
        let dataset = decode_dataset(&ds_json).expect("decode dataset");

        let pv_json: Value =
            serde_json::from_str(&std::fs::read_to_string(&pv_path).expect("read policy-verified"))
                .expect("parse policy-verified");

        let case_obj = pv_json["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["id"].as_str() == Some("lomb-scargle-tess-grid1024"))
            .expect("find case");
        let options = case_obj["options"].as_object().unwrap().clone();

        let lk_result = pv_json["results"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| {
                r["caseId"].as_str() == Some("lomb-scargle-tess-grid1024")
                    && r["provider"]["id"].as_str() == Some("lightkurve")
            })
            .expect("find lightkurve result");

        let ref_fields = &lk_result["validationOutput"]["fields"];
        let ref_period = decode_validation_vec(&ref_fields["period"]);
        let ref_power = decode_validation_vec(&ref_fields["power"]);

        let output = run(&dataset, &options).expect("run lomb_scargle");
        let (period, power) = match output {
            OpOutput::LombScargle { period, power } => (period, power),
            _ => panic!("unexpected OpOutput variant"),
        };

        assert_eq!(period.len(), ref_period.len());
        assert_eq!(power.len(), ref_power.len());

        let mut order: Vec<usize> = (0..period.len()).collect();
        order.sort_by(|&a, &b| period[a].total_cmp(&period[b]));

        let mut period_ulp_diffs = 0usize;
        let mut max_abs_diff = 0.0f64;
        let mut max_rel_diff = 0.0f64;
        let mut power_out_of_tol = 0usize;
        let rtol = 1e-12;
        let atol = 1e-13;

        for (out_idx, &src_idx) in order.iter().enumerate() {
            let p = period[src_idx];
            let rp = ref_period[out_idx];
            if p.to_bits() != rp.to_bits() {
                period_ulp_diffs += 1;
            }

            let pw = power[src_idx];
            let rpw = ref_power[out_idx];
            if !pw.is_finite() || !rpw.is_finite() {
                assert!(
                    (pw.is_nan() && rpw.is_nan()) || pw.to_bits() == rpw.to_bits(),
                    "nonfinite mismatch at index {out_idx}: actual={pw}, expected={rpw}"
                );
                continue;
            }
            if pw == 0.0 && rpw == 0.0 {
                assert_eq!(
                    pw.to_bits(),
                    rpw.to_bits(),
                    "signed zero mismatch at {out_idx}"
                );
            }
            if pw.is_finite() {
                let abs_diff = (pw - rpw).abs();
                let rel_diff = abs_diff / rpw.abs().max(1e-300);
                if abs_diff > max_abs_diff {
                    max_abs_diff = abs_diff;
                }
                if rel_diff > max_rel_diff {
                    max_rel_diff = rel_diff;
                }
                if abs_diff > atol + rtol * rpw.abs() {
                    power_out_of_tol += 1;
                }
            }
        }

        assert_eq!(
            period_ulp_diffs, 0,
            "period must match lightkurve 0-ULP exactly"
        );
        assert_eq!(
            power_out_of_tol, 0,
            "power exceeded tolerance rtol={rtol}, atol={atol} (max_abs={max_abs_diff:.3e}, max_rel={max_rel_diff:.3e})"
        );
    }
}
