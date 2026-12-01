// Adapted from Lightkurve CBV/RegressionCorrector (MIT), Copyright (c) 2018-2021 The Authors.
// https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/cbvcorrector.py
// https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/regressioncorrector.py
// Upstream license texts: ../../licenses/cbv.
use crate::ops::OpOutput;
use crate::protocol::{BenchmarkDataset, CbvSet, FloatArray};
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::f64::consts::PI;

const DEFAULT_ALPHA_BOUNDS: [f64; 2] = [1e-4, 1e4];

const COMPATIBLE_FLUX_UNITS: &[&str] = &[
    "e-/s",
    "e- / s",
    "e- s-1",
    "e- s^-1",
    "e-/sec",
    "e- / sec",
    "e-/second",
    "e- / second",
    "electron/s",
    "electron / s",
    "electron/sec",
    "electron / sec",
    "electron/second",
    "electron / second",
    "electrons/s",
    "electrons / s",
    "electrons/sec",
    "electrons / sec",
    "electrons/second",
    "electrons / second",
    "electron s-1",
    "electron s^-1",
    "electrons s-1",
    "electrons s^-1",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SolverMode {
    Correct,
    GaussianPrior,
    ElasticNet,
}

#[derive(Debug, Clone)]
enum CbvIndicesSpec {
    All,
    List(Vec<usize>),
}

fn validate_flux_unit(unit: Option<&str>) -> Result<(), String> {
    let Some(unit) = unit else {
        return Ok(());
    };
    if COMPATIBLE_FLUX_UNITS.contains(&unit) {
        return Ok(());
    }
    let normalized: String = unit
        .trim()
        .split_whitespace()
        .map(|s| s.to_ascii_lowercase())
        .collect::<Vec<_>>()
        .join(" ");
    if !COMPATIBLE_FLUX_UNITS.contains(&normalized.as_str()) {
        return Err(format!(
            "CBVCorrector expects light curve to be passed in e-/s units (received \"{unit}\")."
        ));
    }
    Ok(())
}

fn opt_bool(options: &Map<String, Value>, key: &str, default: bool) -> Result<bool, String> {
    match options.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(other) => Err(format!("Option `{key}` must be a boolean, got {other}")),
    }
}

fn opt_f64(options: &Map<String, Value>, key: &str) -> Result<Option<f64>, String> {
    match options.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => n
            .as_f64()
            .map(Some)
            .ok_or_else(|| format!("Option `{key}` must be a finite number.")),
        Some(other) => Err(format!("Option `{key}` must be a number, got {other}")),
    }
}

fn opt_usize_int(options: &Map<String, Value>, key: &str) -> Result<Option<usize>, String> {
    match options.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => {
            if let Some(u) = n.as_u64() {
                Ok(Some(u as usize))
            } else if let Some(f) = n.as_f64() {
                if f.is_finite() && f >= 0.0 && f.fract() == 0.0 {
                    Ok(Some(f as usize))
                } else {
                    Err(format!("Option `{key}` must be a non-negative integer, got {f}."))
                }
            } else {
                Err(format!("Option `{key}` must be an integer."))
            }
        }
        Some(other) => Err(format!("Option `{key}` must be an integer, got {other}")),
    }
}

fn parse_cbv_type(options: &Map<String, Value>) -> Result<Option<Vec<String>>, String> {
    match options.get("cbv_type") {
        None => Ok(Some(vec!["SingleScale".to_string()])),
        Some(Value::Null) => Ok(None),
        Some(Value::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item
                    .as_str()
                    .ok_or_else(|| format!("cbv_type entries must be strings, got {item}"))?;
                out.push(s.to_string());
            }
            Ok(Some(out))
        }
        Some(_) => Err("cbv_type and cbv_indices must be arrays.".to_string()),
    }
}

fn parse_cbv_indices(options: &Map<String, Value>) -> Result<Option<Vec<CbvIndicesSpec>>, String> {
    match options.get("cbv_indices") {
        None => Ok(Some(vec![CbvIndicesSpec::List(vec![1, 2, 3, 4, 5, 6, 7, 8])])),
        Some(Value::Null) => Ok(None),
        Some(Value::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for spec in arr {
                if let Some(s) = spec.as_str() {
                    if s == "ALL" {
                        out.push(CbvIndicesSpec::All);
                        continue;
                    }
                    return Err(
                        "cbv_indices entries must be an array of 1-based integers or \"ALL\"."
                            .to_string(),
                    );
                }
                let list = spec.as_array().ok_or_else(|| {
                    "cbv_indices entries must be an array of 1-based integers or \"ALL\"."
                        .to_string()
                })?;
                let mut indices = Vec::with_capacity(list.len());
                for item in list {
                    let v = item.as_i64().or_else(|| {
                        item.as_f64()
                            .filter(|f| f.is_finite() && f.fract() == 0.0)
                            .map(|f| f as i64)
                    });
                    match v {
                        Some(0) => {
                            return Err(
                                "CBVs use 1-based indexing. Do not request CBV index '0'."
                                    .to_string(),
                            );
                        }
                        Some(idx) if idx >= 1 => indices.push(idx as usize),
                        _ => {
                            return Err(format!(
                                "Invalid CBV vector index {item}; indices must be 1-based positive integers."
                            ));
                        }
                    }
                }
                out.push(CbvIndicesSpec::List(indices));
            }
            Ok(Some(out))
        }
        Some(_) => Err("cbv_type and cbv_indices must be arrays.".to_string()),
    }
}

fn parse_cadence_mask(
    options: &Map<String, Value>,
    total_cadences: usize,
) -> Result<Option<Vec<bool>>, String> {
    match options.get("cadence_mask") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(arr)) => {
            if arr.len() != total_cadences {
                return Err("CBV cadence_mask must match input.time length.".to_string());
            }
            let mut mask = Vec::with_capacity(arr.len());
            for item in arr {
                let on = match item {
                    Value::Bool(b) => *b,
                    Value::Number(n) => n.as_f64().map(|v| v != 0.0 && !v.is_nan()).unwrap_or(false),
                    _ => false,
                };
                mask.push(on);
            }
            Ok(Some(mask))
        }
        Some(_) => Err("CBV cadence_mask must be an array.".to_string()),
    }
}

fn parse_ext_dm(options: &Map<String, Value>) -> Result<Option<Vec<Vec<f64>>>, String> {
    match options.get("ext_dm") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(rows)) => {
            let mut out = Vec::with_capacity(rows.len());
            for row in rows {
                let cols = row
                    .as_array()
                    .ok_or_else(|| "ext_dm must be a 2D array of numbers.".to_string())?;
                let mut rvec = Vec::with_capacity(cols.len());
                for item in cols {
                    if item.is_null() {
                        rvec.push(f64::NAN);
                    } else if let Some(v) = item.as_f64() {
                        rvec.push(v);
                    } else {
                        return Err("ext_dm entries must be numeric.".to_string());
                    }
                }
                out.push(rvec);
            }
            Ok(Some(out))
        }
        Some(_) => Err("ext_dm must be a 2D array.".to_string()),
    }
}

#[inline]
fn median_in_place(buf: &mut [f64]) -> f64 {
    let n = buf.len();
    if n == 0 {
        return f64::NAN;
    }
    let mid = n / 2;
    let (left, &mut hi, _) = buf.select_nth_unstable_by(mid, f64::total_cmp);
    if n % 2 == 1 {
        hi
    } else {
        let lo = left
            .iter()
            .copied()
            .max_by(f64::total_cmp)
            .unwrap_or(f64::NAN);
        (lo + hi) / 2.0
    }
}

#[inline]
fn median_finite_with_scratch(values: &[f64], scratch: &mut Vec<f64>) -> f64 {
    scratch.clear();
    for &v in values {
        if v.is_finite() {
            scratch.push(v);
        }
    }
    median_in_place(scratch)
}

fn quantile_sorted(sorted: &[f64], probability: f64) -> f64 {
    let position = ((sorted.len() - 1) as f64) * probability;
    let low = position.floor() as usize;
    let high = position.ceil() as usize;
    sorted[low] + (sorted[high] - sorted[low]) * (position - (low as f64))
}

/// Mulberry32 deterministic PRNG matching `createPrng` in `cbv-numerics.ts`.
struct Mulberry32 {
    state: u32,
}

impl Mulberry32 {
    fn new(seed: u32) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x6d2b_79f5);
        let mut value = (self.state ^ (self.state >> 15)).wrapping_mul(1 | self.state);
        value = value.wrapping_add((value ^ (value >> 7)).wrapping_mul(61 | value)) ^ value;
        ((value ^ (value >> 14)) as f64) / 4_294_967_296.0
    }
}

struct NormalRng {
    rng: Mulberry32,
    spare: Option<f64>,
}

impl NormalRng {
    fn new(seed: u32) -> Self {
        Self {
            rng: Mulberry32::new(seed),
            spare: None,
        }
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        if let Some(value) = self.spare.take() {
            return value;
        }
        let u1 = self.rng.next_f64().max(f64::from_bits(1)); // JS Number.MIN_VALUE = 5e-324
        let u2 = self.rng.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        self.spare = Some(r * theta.sin());
        r * theta.cos()
    }
}

/// Astropy `sigma_clip` defaults: median center, population std (Welford), maxiters=5.
fn sigma_clip_into(
    residuals: &[f64],
    mask: &[bool],
    sigma: f64,
    clipped: &mut [bool],
    sample: &mut Vec<f64>,
) {
    let n = residuals.len();
    for r in 0..n {
        clipped[r] = !mask[r];
    }

    for _ in 0..5 {
        sample.clear();
        let mut mean = 0.0_f64;
        let mut square = 0.0_f64;
        let mut count = 0usize;
        for r in 0..n {
            if !clipped[r] {
                let value = residuals[r];
                if value.is_finite() {
                    sample.push(value);
                    count += 1;
                    let delta = value - mean;
                    mean += delta / (count as f64);
                    square += delta * (value - mean);
                }
            }
        }
        if count == 0 {
            break;
        }
        let pop_std = (square / (count as f64)).sqrt();
        let center = median_in_place(sample);
        let limit = sigma * pop_std;
        let lo = center - limit;
        let hi = center + limit;
        let mut changed = false;
        for r in 0..n {
            if clipped[r] {
                continue;
            }
            let value = residuals[r];
            if !value.is_finite() || value < lo || value > hi {
                clipped[r] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

#[inline]
fn js_sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else if x == 0.0 {
        0.0
    } else {
        f64::NAN
    }
}

fn pchip_edge_slope(h0: f64, h1: f64, m0: f64, m1: f64) -> f64 {
    let mut d = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
    if js_sign(d) != js_sign(m0) {
        d = 0.0;
    } else if js_sign(m0) != js_sign(m1) && d.abs() > 3.0 * m0.abs() {
        d = 3.0 * m0;
    }
    d
}

fn pchip_interpolate(x: &[f64], y: &[f64], x_new: &[f64], extrapolate: bool) -> Result<Vec<f64>, String> {
    let n = x.len();
    if n != y.len() {
        return Err("pchipInterpolate requires x and y to have equal length.".to_string());
    }
    if n < 2 {
        return Err("pchipInterpolate requires at least 2 finite sample points.".to_string());
    }
    for i in 0..n {
        if !x[i].is_finite() || !y[i].is_finite() {
            return Err("pchipInterpolate requires finite x and y values.".to_string());
        }
    }
    let mut hk = vec![0.0_f64; n - 1];
    let mut mk = vec![0.0_f64; n - 1];
    for i in 0..n - 1 {
        let h = x[i + 1] - x[i];
        if !(h > 0.0) {
            return Err("pchipInterpolate requires strictly increasing x values.".to_string());
        }
        hk[i] = h;
        mk[i] = (y[i + 1] - y[i]) / h;
    }

    let mut dk = vec![0.0_f64; n];
    if n == 2 {
        dk[0] = mk[0];
        dk[1] = mk[0];
    } else {
        for k in 1..n - 1 {
            let m_prev = mk[k - 1];
            let m_curr = mk[k];
            if m_prev == 0.0 || m_curr == 0.0 || js_sign(m_prev) != js_sign(m_curr) {
                dk[k] = 0.0;
            } else {
                let w1 = 2.0 * hk[k] + hk[k - 1];
                let w2 = hk[k] + 2.0 * hk[k - 1];
                dk[k] = (w1 + w2) / (w1 / m_prev + w2 / m_curr);
            }
        }
        dk[0] = pchip_edge_slope(hk[0], hk[1], mk[0], mk[1]);
        dk[n - 1] = pchip_edge_slope(hk[n - 2], hk[n - 3], mk[n - 2], mk[n - 3]);
    }

    let mut c0 = vec![0.0_f64; n - 1];
    let mut c1 = vec![0.0_f64; n - 1];
    let mut c2 = vec![0.0_f64; n - 1];
    let mut c3 = vec![0.0_f64; n - 1];
    for i in 0..n - 1 {
        let h = hk[i];
        let t = (dk[i] + dk[i + 1] - 2.0 * mk[i]) / h;
        c0[i] = t / h;
        c1[i] = (mk[i] - dk[i]) / h - t;
        c2[i] = dk[i];
        c3[i] = y[i];
    }

    let x_min = x[0];
    let x_max = x[n - 1];
    let mut out = vec![0.0_f64; x_new.len()];
    for (m, &xi) in x_new.iter().enumerate() {
        if !xi.is_finite() {
            out[m] = f64::NAN;
            continue;
        }
        if !extrapolate && (xi < x_min || xi > x_max) {
            out[m] = f64::NAN;
            continue;
        }
        let idx = if xi <= x_min {
            0
        } else if xi >= x_max {
            n - 2
        } else {
            let mut lo = 0usize;
            let mut hi = n - 1;
            while hi - lo > 1 {
                let mid = (lo + hi) >> 1;
                if x[mid] <= xi {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            lo
        };
        let s = xi - x[idx];
        out[m] = ((c0[idx] * s + c1[idx]) * s + c2[idx]) * s + c3[idx];
    }
    Ok(out)
}

fn interpolate_cbv_vector(
    cbv_time: &[f64],
    source_vec: &[f64],
    key: usize,
    target_time: &[f64],
    extrapolate: bool,
) -> Result<Vec<f64>, String> {
    let n = cbv_time.len().min(source_vec.len());
    let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(n);
    for i in 0..n {
        let t = cbv_time[i];
        let v = source_vec[i];
        if t.is_finite() && v.is_finite() {
            pairs.push((t, v));
        }
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut dedup_t = Vec::with_capacity(pairs.len());
    let mut dedup_v = Vec::with_capacity(pairs.len());
    for &(t, v) in &pairs {
        if let Some(&last_t) = dedup_t.last() {
            if t == last_t {
                continue;
            }
        }
        dedup_t.push(t);
        dedup_v.push(v);
    }

    if dedup_t.len() < 2 {
        return Err(format!(
            "CBV interpolation requires at least 2 finite non-gapped cadences in VECTOR_{key}."
        ));
    }

    let mut interp = pchip_interpolate(&dedup_t, &dedup_v, target_time, extrapolate)?;
    for v in &mut interp {
        if v.is_nan() {
            *v = 0.0;
        }
    }
    Ok(interp)
}

fn is_exact_aligned_strict_cadences(cbv_cad: &[i32], target_cad: &[i32]) -> bool {
    if cbv_cad.len() != target_cad.len() {
        return false;
    }
    if cbv_cad.is_empty() {
        return true;
    }
    if cbv_cad[0] != target_cad[0] {
        return false;
    }
    for i in 1..cbv_cad.len() {
        if cbv_cad[i] != target_cad[i] || cbv_cad[i] <= cbv_cad[i - 1] {
            return false;
        }
    }
    true
}

fn match_cbv_sets<'a>(cbv_sets: &'a [CbvSet], requested_type: &str) -> Result<Vec<&'a CbvSet>, String> {
    if let Some(band_str) = requested_type.strip_prefix("MultiScale") {
        let band: i64 = band_str
            .parse()
            .ok()
            .filter(|&b| b >= 1)
            .ok_or_else(|| format!("Invalid MultiScale CBV type \"{requested_type}\"."))?;
        Ok(cbv_sets
            .iter()
            .filter(|set| set.cbv_type == "MultiScale" && set.band == Some(band))
            .collect())
    } else {
        Ok(cbv_sets
            .iter()
            .filter(|set| set.cbv_type == requested_type)
            .collect())
    }
}

/// Cholesky lower-triangular factor `L` such that `A = L L^T` for flat row-major symmetric `A`.
fn cholesky_lower_flat(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !(sum > 0.0) || !sum.is_finite() {
                    return None;
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Some(l)
}

/// Symmetric Jacobi eigendecomposition `A = V diag(d) V^T` (fallback for semidefinite covariance).
fn symmetric_jacobi_sqrt_factor(a: &[f64], n: usize) -> Vec<f64> {
    let mut m = a.to_vec();
    let mut v = vec![0.0_f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let max_sweeps = 64 * n.max(1) * n.max(1);
    for _ in 0..max_sweeps {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = 0.0_f64;
        for i in 0..n {
            for j in (i + 1)..n {
                let val = m[i * n + j].abs();
                if val > max_off {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off <= 1e-15 {
            break;
        }
        let app = m[p * n + p];
        let aqq = m[q * n + q];
        let apq = m[p * n + q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        m[p * n + p] = app - t * apq;
        m[q * n + q] = aqq + t * apq;
        m[p * n + q] = 0.0;
        m[q * n + p] = 0.0;

        for k in 0..n {
            if k != p && k != q {
                let mkp = m[k * n + p];
                let mkq = m[k * n + q];
                let np = c * mkp - s * mkq;
                let nq = s * mkp + c * mkq;
                m[k * n + p] = np;
                m[p * n + k] = np;
                m[k * n + q] = nq;
                m[q * n + k] = nq;
            }
            let vkp = v[k * n + p];
            let vkq = v[k * n + q];
            v[k * n + p] = c * vkp - s * vkq;
            v[k * n + q] = s * vkp + c * vkq;
        }
    }

    let mut factor = vec![0.0_f64; n * n];
    for j in 0..n {
        let s = m[j * n + j].max(0.0).sqrt();
        for i in 0..n {
            factor[i * n + j] = v[i * n + j] * s;
        }
    }
    factor
}

fn propagate_model_uncertainty(
    x_row_major: &[f64],
    coefficients: &[f64],
    precision_flat: &[f64],
    rows: usize,
    valid_rows: &[bool],
    seed: u32,
) -> Result<Vec<f64>, String> {
    let cols = coefficients.len();
    let lu = astro_numerics::factor_lu_flat(precision_flat, cols)
        .map_err(|e| format!("Failed to factor precision matrix for uncertainty propagation: {e}"))?;

    let mut cov = vec![0.0_f64; cols * cols];
    let mut unit = vec![0.0_f64; cols];
    for col in 0..cols {
        unit.fill(0.0);
        unit[col] = 1.0;
        let sol = astro_numerics::solve_lu_factors(&lu, &unit)
            .map_err(|e| format!("Failed to invert precision matrix: {e}"))?;
        for row in 0..cols {
            cov[row * cols + col] = sol[row];
        }
    }

    for i in 0..cols {
        for j in 0..i {
            let sym = 0.5 * (cov[i * cols + j] + cov[j * cols + i]);
            cov[i * cols + j] = sym;
            cov[j * cols + i] = sym;
        }
    }

    let factor = cholesky_lower_flat(&cov, cols).unwrap_or_else(|| symmetric_jacobi_sqrt_factor(&cov, cols));

    const DRAWS: usize = 100;
    let mut normal = NormalRng::new(seed);
    let mut noise = vec![0.0_f64; cols];
    let mut weights = vec![0.0_f64; cols];
    let mut draw_model = vec![0.0_f64; rows];
    let mut samples = vec![0.0_f64; rows * DRAWS];

    for draw in 0..DRAWS {
        for j in 0..cols {
            noise[j] = normal.next_f64();
        }
        for i in 0..cols {
            let mut value = coefficients[i];
            let f_row = &factor[i * cols..(i + 1) * cols];
            for j in 0..cols {
                value += f_row[j] * noise[j];
            }
            weights[i] = value;
        }
        astro_numerics::multiply_dense_row_major_flat_rows_into(
            x_row_major,
            &weights,
            rows,
            &mut draw_model,
        );
        for row in 0..rows {
            if valid_rows[row] {
                samples[row * DRAWS + draw] = draw_model[row];
            }
        }
    }

    let mut model_error = vec![0.0_f64; rows];
    for row in 0..rows {
        if !valid_rows[row] {
            model_error[row] = f64::NAN;
            continue;
        }
        let row_slice = &mut samples[row * DRAWS..(row + 1) * DRAWS];
        row_slice.sort_by(f64::total_cmp);
        let center = quantile_sorted(row_slice, 0.5);
        model_error[row] = 0.5
            * ((quantile_sorted(row_slice, 0.16) - center).abs()
                + (quantile_sorted(row_slice, 0.84) - center).abs());
    }
    Ok(model_error)
}

struct GaussianPriorFit {
    model: Vec<f64>,
    model_error: Vec<f64>,
    valid_rows: Vec<bool>,
    all_valid: bool,
}

#[inline]
fn accumulate_precision_flat(
    x_sel: &[f64],
    sel_variances: &[f64],
    cols: usize,
    prior_inv_var: f64,
    precision: &mut [f64],
    x_div: &mut [f64],
) {
    let n_sel = sel_variances.len();
    precision.fill(0.0);

    if cols == 9 {
        let mut p = [0.0_f64; 81];
        for (k, &variance) in sel_variances.iter().enumerate() {
            let row = &x_sel[k * 9..(k + 1) * 9];
            let mut xd = [0.0_f64; 9];
            for j in 0..9 {
                xd[j] = row[j] / variance;
            }
            for i in 0..9 {
                let xi = row[i];
                let base = i * 9;
                for j in 0..9 {
                    p[base + j] = xi.mul_add(xd[j], p[base + j]);
                }
            }
        }
        for i in 0..9 {
            p[i * 9 + i] += prior_inv_var;
        }
        precision[..81].copy_from_slice(&p);
        return;
    }

    for k in 0..n_sel {
        let x_row = &x_sel[k * cols..(k + 1) * cols];
        let variance = sel_variances[k];
        for j in 0..cols {
            x_div[j] = x_row[j] / variance;
        }
        for i in 0..cols {
            let xi = x_row[i];
            let p_row = &mut precision[i * cols..(i + 1) * cols];
            for j in 0..cols {
                p_row[j] = xi.mul_add(x_div[j], p_row[j]);
            }
        }
    }
    for i in 0..cols {
        precision[i * cols + i] += prior_inv_var;
    }
}

/// Gaussian prior ridge regression with iterative sigma clipping, matching
/// `CBVCorrector.correct_gaussian_prior()` + `RegressionCorrector.correct()` bit-for-bit.
fn fit_gaussian_prior_regression(
    x_row_major: &[f64],
    cols: usize,
    flux: &[f64],
    flux_err: &[f64],
    cadence_mask: Option<&[bool]>,
    alpha: f64,
    sigma: f64,
    niters: usize,
    propagate_errors: bool,
    random_seed: u32,
) -> Result<GaussianPriorFit, String> {
    let rows = flux.len();
    if cols == 0 {
        return Err("CBV design matrix has no columns.".to_string());
    }

    let mut valid_rows = vec![true; rows];
    let mut all_valid = true;
    for r in 0..rows {
        let mut finite = flux[r].is_finite() && flux_err[r].is_finite() && flux_err[r] > 0.0;
        if finite {
            let x_row = &x_row_major[r * cols..(r + 1) * cols];
            for &v in x_row {
                if !v.is_finite() {
                    finite = false;
                    break;
                }
            }
        }
        valid_rows[r] = finite;
        if !finite {
            all_valid = false;
        }
    }

    let mut base_mask = vec![false; rows];
    let mut all_base_selected = all_valid;
    if let Some(cm) = cadence_mask {
        all_base_selected = true;
        for r in 0..rows {
            let on = valid_rows[r] && cm[r];
            base_mask[r] = on;
            if !on {
                all_base_selected = false;
            }
        }
    } else {
        base_mask.copy_from_slice(&valid_rows);
    }

    let mut scratch = Vec::with_capacity(rows);
    let median_err = median_finite_with_scratch(flux_err, &mut scratch);
    let prior_sigma = if alpha == 0.0 {
        f64::INFINITY
    } else {
        median_err / alpha.abs().sqrt()
    };
    let prior_inv_var = if prior_sigma.is_finite() && prior_sigma > 0.0 {
        1.0 / (prior_sigma * prior_sigma)
    } else {
        0.0
    };

    let mut outlier_mask = vec![false; rows];
    let mut any_outlier = false;
    let mut tmp_mask = vec![false; rows];
    let mut x_sel_buf: Vec<f64> = Vec::new();
    let mut weighted_flux = Vec::with_capacity(rows);
    let mut sel_variances = Vec::with_capacity(rows);
    let mut target = vec![0.0_f64; cols];
    let mut precision = vec![0.0_f64; cols * cols];
    let mut x_div = vec![0.0_f64; cols];
    let mut iter_model = vec![0.0_f64; rows];
    let mut residuals = vec![0.0_f64; rows];
    let mut clipped = vec![false; rows];
    let mut coefficients = vec![0.0_f64; cols];

    let iterations = niters.max(1);
    for iter in 0..iterations {
        weighted_flux.clear();
        sel_variances.clear();

        let x_active: &[f64] = if all_base_selected && !any_outlier {
            tmp_mask.fill(true);
            for r in 0..rows {
                let err = flux_err[r];
                let variance = err * err;
                sel_variances.push(variance);
                weighted_flux.push(flux[r] / variance);
            }
            x_row_major
        } else {
            if x_sel_buf.capacity() < rows * cols {
                x_sel_buf.reserve(rows * cols - x_sel_buf.len());
            }
            x_sel_buf.clear();
            for r in 0..rows {
                let on = base_mask[r] && !outlier_mask[r];
                tmp_mask[r] = on;
                if on {
                    let err = flux_err[r];
                    let variance = err * err;
                    sel_variances.push(variance);
                    weighted_flux.push(flux[r] / variance);
                    x_sel_buf.extend_from_slice(&x_row_major[r * cols..(r + 1) * cols]);
                }
            }
            &x_sel_buf
        };

        let n_sel = weighted_flux.len();
        if n_sel == 0 {
            return Err("No cadences remain in the CBV Gaussian prior fit.".to_string());
        }

        // B = X.T.dot(flux / flux_err**2) using F-contiguous column-major GEMV.
        // x_active stores selected rows contiguously: column k of X_sel^T is &x_active[k*cols..(k+1)*cols].
        astro_numerics::multiply_dense_column_major_flat_into(
            x_active,
            &weighted_flux,
            cols,
            &mut target,
        );

        // A = X.T.dot(X / flux_err[:, None]**2) + prior_inv_var * I
        // Compute both triangles with contracted FMA to match DGEMM bit-for-bit.
        accumulate_precision_flat(
            x_active,
            &sel_variances,
            cols,
            prior_inv_var,
            &mut precision,
            &mut x_div,
        );

        // Pivoted LU solve matching np.linalg.solve (DGESV) bit-for-bit.
        coefficients = astro_numerics::solve_dense_linear_system_flat(&precision, &target)
            .map_err(|e| format!("Failed to solve CBV normal equations: {e}"))?;

        // C-contiguous row-major GEMV: iter_model = X @ coefficients.
        astro_numerics::multiply_dense_row_major_flat_rows_into(
            x_row_major,
            &coefficients,
            rows,
            &mut iter_model,
        );
        if !all_valid {
            for r in 0..rows {
                if !valid_rows[r] {
                    iter_model[r] = f64::NAN;
                }
            }
        }

        if iter + 1 == iterations {
            break;
        }

        for r in 0..rows {
            residuals[r] = flux[r] - iter_model[r];
        }
        sigma_clip_into(&residuals, &tmp_mask, sigma, &mut clipped, &mut scratch);

        let mut any_new_outlier = false;
        for r in 0..rows {
            if clipped[r] {
                if tmp_mask[r] {
                    any_new_outlier = true;
                }
                outlier_mask[r] = true;
            }
        }
        if any_new_outlier {
            any_outlier = true;
        } else {
            // Fixed-point early exit: if no active cadence was clipped, subsequent
            // iterations would operate on the exact same mask and produce identical bits.
            break;
        }
    }

    // iter_model already holds X @ coefficients from the final iteration.
    let model_med = median_finite_with_scratch(&iter_model, &mut scratch);
    let mut model = vec![0.0_f64; rows];
    if all_valid {
        for r in 0..rows {
            model[r] = iter_model[r] - model_med;
        }
    } else {
        for r in 0..rows {
            model[r] = if valid_rows[r] {
                iter_model[r] - model_med
            } else {
                f64::NAN
            };
        }
    }

    let model_error = if propagate_errors {
        propagate_model_uncertainty(
            x_row_major,
            &coefficients,
            &precision,
            rows,
            &valid_rows,
            random_seed,
        )?
    } else if all_valid {
        Vec::new()
    } else {
        valid_rows
            .iter()
            .map(|&ok| if ok { 0.0 } else { f64::NAN })
            .collect()
    };

    Ok(GaussianPriorFit {
        model,
        model_error,
        valid_rows,
        all_valid,
    })
}

#[inline]
fn soft_threshold(value: f64, threshold: f64) -> f64 {
    if value > threshold {
        value - threshold
    } else if value < -threshold {
        value + threshold
    } else {
        0.0
    }
}

/// Cyclic coordinate descent ElasticNet matching `fitElasticNet` in `cbv-numerics.ts`.
fn fit_elastic_net(
    x_row_major: &[f64],
    cols: usize,
    y: &[f64],
    alpha: f64,
    l1_ratio: f64,
    max_iter: usize,
    tol: f64,
    mask: &[bool],
) -> Result<Vec<f64>, String> {
    if cols == 0 {
        return Err("ElasticNet design matrix has no columns.".to_string());
    }
    if !alpha.is_finite() || alpha < 0.0 {
        return Err("ElasticNet alpha must be a non-negative finite number.".to_string());
    }
    if !l1_ratio.is_finite() || !(0.0..=1.0).contains(&l1_ratio) {
        return Err("ElasticNet l1_ratio must be in [0, 1].".to_string());
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err("ElasticNet tol must be positive.".to_string());
    }

    let rows = y.len();
    let mut active_rows = Vec::with_capacity(rows);
    for r in 0..rows {
        if !mask[r] || !y[r].is_finite() {
            continue;
        }
        let x_row = &x_row_major[r * cols..(r + 1) * cols];
        if x_row.iter().all(|v| v.is_finite()) {
            active_rows.push(r);
        }
    }

    let n = active_rows.len();
    if n == 0 {
        return Err("No valid cadences remain for ElasticNet fitting.".to_string());
    }

    let mut y_masked = Vec::with_capacity(n);
    let mut y_norm_sq = 0.0_f64;
    for &r in &active_rows {
        let val = y[r];
        y_masked.push(val);
        y_norm_sq += val * val;
    }

    // Store column-major for cache-friendly coordinate updates.
    let mut x_cols = vec![0.0_f64; cols * n];
    for (i, &r) in active_rows.iter().enumerate() {
        let src = &x_row_major[r * cols..(r + 1) * cols];
        for j in 0..cols {
            x_cols[j * n + i] = src[j];
        }
    }

    let alpha_scaled = (n as f64) * alpha * l1_ratio;
    let beta_scaled = (n as f64) * alpha * (1.0 - l1_ratio);

    if alpha_scaled == 0.0 {
        let mut precision = vec![0.0_f64; cols * cols];
        let mut target = vec![0.0_f64; cols];
        for i in 0..cols {
            let xi = &x_cols[i * n..(i + 1) * n];
            let mut rhs = 0.0_f64;
            for r in 0..n {
                rhs += xi[r] * y_masked[r];
            }
            target[i] = rhs;
            for j in 0..=i {
                let xj = &x_cols[j * n..(j + 1) * n];
                let mut dot = 0.0_f64;
                for r in 0..n {
                    dot += xi[r] * xj[r];
                }
                precision[i * cols + j] = dot + if i == j { beta_scaled } else { 0.0 };
                if j < i {
                    precision[j * cols + i] = dot;
                }
            }
        }
        return astro_numerics::solve_dense_linear_system_flat(&precision, &target)
            .map_err(|e| format!("ElasticNet ridge solve failed: {e}"));
    }

    let mut col_norm_sq = vec![0.0_f64; cols];
    for j in 0..cols {
        let xj = &x_cols[j * n..(j + 1) * n];
        let mut sum = 0.0_f64;
        for &v in xj {
            sum += v * v;
        }
        col_norm_sq[j] = sum;
    }

    let mut w = vec![0.0_f64; cols];
    let mut residual = y_masked.clone();
    let dual_gap_tol = if y_norm_sq > 0.0 {
        tol * 0.5 * y_norm_sq
    } else {
        tol
    };
    let iterations = max_iter.max(1);

    for iter in 0..iterations {
        let mut w_max = 0.0_f64;
        let mut dw_max = 0.0_f64;

        for j in 0..cols {
            let denom = col_norm_sq[j] + beta_scaled;
            if denom == 0.0 {
                continue;
            }
            let xj = &x_cols[j * n..(j + 1) * n];
            let w_old = w[j];
            let mut dot = 0.0_f64;
            for i in 0..n {
                dot += xj[i] * residual[i];
            }
            let c = dot + w_old * col_norm_sq[j];
            let w_new = soft_threshold(c, alpha_scaled) / denom;
            let diff = w_new - w_old;

            if diff != 0.0 {
                w[j] = w_new;
                for i in 0..n {
                    residual[i] -= xj[i] * diff;
                }
            }

            let abs_w = w_new.abs();
            let abs_diff = diff.abs();
            if abs_w > w_max {
                w_max = abs_w;
            }
            if abs_diff > dw_max {
                dw_max = abs_diff;
            }
        }

        if w_max == 0.0 || dw_max / w_max < tol || iter + 1 == iterations {
            let mut dual_norm_xta = 0.0_f64;
            let mut w_l1 = 0.0_f64;
            let mut w_l2_sq = 0.0_f64;
            for j in 0..cols {
                let xj = &x_cols[j * n..(j + 1) * n];
                let mut dot = 0.0_f64;
                for i in 0..n {
                    dot += xj[i] * residual[i];
                }
                let grad = (dot - beta_scaled * w[j]).abs();
                if grad > dual_norm_xta {
                    dual_norm_xta = grad;
                }
                w_l1 += w[j].abs();
                w_l2_sq += w[j] * w[j];
            }

            let mut r_norm2 = 0.0_f64;
            let mut r_dot_y = 0.0_f64;
            for i in 0..n {
                r_norm2 += residual[i] * residual[i];
                r_dot_y += residual[i] * y_masked[i];
            }

            let (c_scale, mut gap) = if dual_norm_xta > alpha_scaled {
                let cs = alpha_scaled / dual_norm_xta;
                (cs, 0.5 * (r_norm2 + r_norm2 * cs * cs))
            } else {
                (1.0, r_norm2)
            };
            gap += alpha_scaled * w_l1 - c_scale * r_dot_y
                + 0.5 * beta_scaled * (1.0 + c_scale * c_scale) * w_l2_sq;
            if gap <= dual_gap_tol {
                break;
            }
        }
    }

    Ok(w)
}

// --- Goodness metrics & bounded Brent minimization for solver == "correct" ---

fn bit_ceil(n: usize) -> usize {
    let mut p = 1usize;
    while p < n {
        p <<= 1;
    }
    p
}

fn fft_radix2(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let sign = if inverse { 1.0 } else { -1.0 };
    let mut size = 2usize;
    while size <= n {
        let half = size >> 1;
        let angle = (sign * 2.0 * PI) / (size as f64);
        let (w_step_im, w_step_re) = angle.sin_cos();
        let mut start = 0usize;
        while start < n {
            let mut w_re = 1.0_f64;
            let mut w_im = 0.0_f64;
            for k in 0..half {
                let idx1 = start + k;
                let idx2 = idx1 + half;
                let v_re = re[idx2] * w_re - im[idx2] * w_im;
                let v_im = re[idx2] * w_im + im[idx2] * w_re;
                re[idx2] = re[idx1] - v_re;
                im[idx2] = im[idx1] - v_im;
                re[idx1] += v_re;
                im[idx1] += v_im;
                let next_w_re = w_re * w_step_re - w_im * w_step_im;
                w_im = w_re * w_step_im + w_im * w_step_re;
                w_re = next_w_re;
            }
            start += size;
        }
        size <<= 1;
    }
}

fn extirpolate_complex(x: &[f64], y_re: &[f64], y_im: &[f64], nfft: usize) -> (Vec<f64>, Vec<f64>) {
    const M: usize = 4;
    let mut out_re = vec![0.0_f64; nfft];
    let mut out_im = vec![0.0_f64; nfft];
    let max_ilo = (nfft - M) as isize;
    let nfft_i = nfft as isize;

    for i in 0..x.len() {
        let xi = x[i];
        let floored = xi.floor();
        if xi == floored {
            let idx = (((floored as isize) % nfft_i) + nfft_i) % nfft_i;
            let idx = idx as usize;
            out_re[idx] += y_re[i];
            out_im[idx] += y_im[i];
            continue;
        }
        let mut ilo = (xi - 2.0).trunc() as isize;
        if ilo < 0 {
            ilo = 0;
        } else if ilo > max_ilo {
            ilo = max_ilo;
        }
        let ilo_u = ilo as usize;
        let ilo_f = ilo as f64;
        let d0 = xi - ilo_f;
        let d1 = xi - (ilo_f + 1.0);
        let d2 = xi - (ilo_f + 2.0);
        let d3 = xi - (ilo_f + 3.0);
        let prod = d0 * d1 * d2 * d3;
        let num_re = y_re[i] * prod;
        let num_im = y_im[i] * prod;

        let f3 = 1.0 / (6.0 * d3);
        let f2 = 1.0 / (-2.0 * d2);
        let f1 = 1.0 / (2.0 * d1);
        let f0 = 1.0 / (-6.0 * d0);

        out_re[ilo_u + 3] += num_re * f3;
        out_im[ilo_u + 3] += num_im * f3;
        out_re[ilo_u + 2] += num_re * f2;
        out_im[ilo_u + 2] += num_im * f2;
        out_re[ilo_u + 1] += num_re * f1;
        out_im[ilo_u + 1] += num_im * f1;
        out_re[ilo_u] += num_re * f0;
        out_im[ilo_u] += num_im * f0;
    }

    (out_re, out_im)
}

fn trig_sum_fasper(
    t_shifted: &[f64],
    h: &[f64],
    f0: f64,
    df: f64,
    nf: usize,
    freq_factor: f64,
) -> (Vec<f64>, Vec<f64>) {
    let f0_scaled = f0 * freq_factor;
    let df_scaled = df * freq_factor;
    let nfft = bit_ceil((nf * 8).max(16));
    let n = t_shifted.len();
    let mut h_re = vec![0.0_f64; n];
    let mut h_im = vec![0.0_f64; n];
    let mut tnorm = vec![0.0_f64; n];
    let nfft_f = nfft as f64;
    let scale = nfft_f * df_scaled;

    if f0_scaled > 0.0 {
        let two_pi_f0 = 2.0 * PI * f0_scaled;
        for i in 0..n {
            let ti = t_shifted[i];
            let (s, c) = (two_pi_f0 * ti).sin_cos();
            h_re[i] = h[i] * c;
            h_im[i] = h[i] * s;
            let mut tn = (ti * scale) % nfft_f;
            if tn < 0.0 {
                tn += nfft_f;
            }
            tnorm[i] = tn;
        }
    } else {
        for i in 0..n {
            h_re[i] = h[i];
            let mut tn = (t_shifted[i] * scale) % nfft_f;
            if tn < 0.0 {
                tn += nfft_f;
            }
            tnorm[i] = tn;
        }
    }

    let (mut grid_re, mut grid_im) = extirpolate_complex(&tnorm, &h_re, &h_im, nfft);
    fft_radix2(&mut grid_re, &mut grid_im, true);
    grid_re.truncate(nf);
    grid_im.truncate(nf);
    (grid_re, grid_im)
}

fn default_lomb_scargle_frequencies(time: &[f64]) -> Vec<f64> {
    let mut finite: Vec<f64> = time.iter().copied().filter(|t| t.is_finite()).collect();
    if finite.len() < 3 {
        return Vec::new();
    }
    finite.sort_by(f64::total_cmp);
    let baseline = finite[finite.len() - 1] - finite[0];
    if !(baseline > 0.0) {
        return Vec::new();
    }
    let mut diffs: Vec<f64> = finite.windows(2).map(|w| w[1] - w[0]).collect();
    let dt = median_in_place(&mut diffs);
    if !(dt > 0.0) {
        return Vec::new();
    }
    let nyquist = 0.5 / dt;
    let fs = 1.0 / (baseline * 5.0);
    if !(fs > 0.0) || !(nyquist > fs) {
        return Vec::new();
    }
    let count = ((nyquist - fs) / fs).ceil() as usize;
    if count == 0 {
        return Vec::new();
    }
    (0..count).map(|i| fs + (i as f64) * fs).collect()
}

fn lomb_scargle_amplitude(time: &[f64], flux: &[f64], frequencies: &[f64]) -> Vec<f64> {
    let n = time.len();
    let nf = frequencies.len();
    let mut power = vec![0.0_f64; nf];
    if n < 2 || nf == 0 {
        return power;
    }

    let mut t_min = f64::INFINITY;
    let mut y_mean = 0.0_f64;
    for i in 0..n {
        if time[i] < t_min {
            t_min = time[i];
        }
        y_mean += flux[i];
    }
    y_mean /= n as f64;

    let mut t_shifted = vec![0.0_f64; n];
    let mut y_centered = vec![0.0_f64; n];
    let mut yy = 0.0_f64;
    for i in 0..n {
        t_shifted[i] = time[i] - t_min;
        let yc = flux[i] - y_mean;
        y_centered[i] = yc;
        yy += yc * yc;
    }
    yy /= n as f64;
    if yy == 0.0 {
        return power;
    }

    let regular = if n >= 64 && nf >= 64 {
        let f0 = frequencies[0];
        let df = frequencies[1] - f0;
        if f0 >= 0.0 && df > 0.0 {
            let eps = 1e-6 * df;
            let ok = (2..nf).all(|i| ((frequencies[i] - frequencies[i - 1]) - df).abs() <= eps);
            if ok { Some((f0, df)) } else { None }
        } else {
            None
        }
    } else {
        None
    };

    if let Some((f0, df)) = regular {
        let inv_n = 1.0 / (n as f64);
        let w = vec![inv_n; n];
        let wy: Vec<f64> = y_centered.iter().map(|&v| v * inv_n).collect();
        let (yh_c, yh_s) = trig_sum_fasper(&t_shifted, &wy, f0, df, nf, 1.0);
        let (w2_c, w2_s) = trig_sum_fasper(&t_shifted, &w, f0, df, nf, 2.0);
        let (w1_c, w1_s) = trig_sum_fasper(&t_shifted, &w, f0, df, nf, 1.0);

        for k in 0..nf {
            let ck = w1_c[k];
            let sk = w1_s[k];
            let c2k = w2_c[k];
            let s2k = w2_s[k];
            let num = s2k - 2.0 * sk * ck;
            let den = c2k - (ck * ck - sk * sk);
            let hyp = num.hypot(den);

            let (s2w, c2w) = if hyp == 0.0 {
                (0.0, 1.0)
            } else if den < 0.0 {
                (-num / hyp, -den / hyp)
            } else {
                (num / hyp, den / hyp)
            };

            let cw = (0.5 * (1.0 + c2w)).sqrt();
            let sw = (0.5 * (1.0 - c2w).max(0.0)).sqrt() * js_sign(s2w);

            let yc = yh_c[k] * cw + yh_s[k] * sw;
            let ys = yh_s[k] * cw - yh_c[k] * sw;
            let c_tau = ck * cw + sk * sw;
            let s_tau = sk * cw - ck * sw;
            let cc = 0.5 * (1.0 + c2k * c2w + s2k * s2w) - c_tau * c_tau;
            let ss = 0.5 * (1.0 - c2k * c2w - s2k * s2w) - s_tau * s_tau;

            let p_raw = ((if cc > 1e-15 { (yc * yc) / cc } else { 0.0 })
                + (if ss > 1e-15 { (ys * ys) / ss } else { 0.0 }))
            .max(0.0);
            power[k] = (2.0 * p_raw).sqrt();
        }
        return power;
    }

    let inv_n = 1.0 / (n as f64);
    for k in 0..nf {
        let omega = 2.0 * PI * frequencies[k];
        let mut s = 0.0_f64;
        let mut c = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut c2 = 0.0_f64;
        for &ti in &t_shifted {
            let (si, ci) = (omega * ti).sin_cos();
            s += si;
            c += ci;
            s2 += 2.0 * si * ci;
            c2 += 1.0 - 2.0 * si * si;
        }
        s *= inv_n;
        c *= inv_n;
        s2 = s2 * inv_n - 2.0 * s * c;
        c2 = c2 * inv_n - (c * c - s * s);
        let omega_tau = 0.5 * s2.atan2(c2);

        let mut yc_tau = 0.0_f64;
        let mut ys_tau = 0.0_f64;
        let mut cc_tau = 0.0_f64;
        let mut ss_tau = 0.0_f64;
        let mut c_tau = 0.0_f64;
        let mut s_tau = 0.0_f64;
        for i in 0..n {
            let (si, ci) = (omega * t_shifted[i] - omega_tau).sin_cos();
            let yi = y_centered[i];
            yc_tau += yi * ci;
            ys_tau += yi * si;
            cc_tau += ci * ci;
            ss_tau += si * si;
            c_tau += ci;
            s_tau += si;
        }
        yc_tau *= inv_n;
        ys_tau *= inv_n;
        c_tau *= inv_n;
        s_tau *= inv_n;
        cc_tau = cc_tau * inv_n - c_tau * c_tau;
        ss_tau = ss_tau * inv_n - s_tau * s_tau;

        let p_raw = ((if cc_tau > 1e-15 { (yc_tau * yc_tau) / cc_tau } else { 0.0 })
            + (if ss_tau > 1e-15 { (ys_tau * ys_tau) / ss_tau } else { 0.0 }))
        .max(0.0);
        power[k] = (2.0 * p_raw).sqrt();
    }
    power
}

#[inline]
fn sigmoid_inv(x: f64) -> f64 {
    2.0 / (1.0 + x.exp())
}

fn overfit_metric_lomb_scargle(
    orig_time: &[f64],
    orig_flux: &[f64],
    corr_flux: &[f64],
    corr_flux_err: &[f64],
    n_samples: usize,
    rng: &mut Mulberry32,
) -> f64 {
    let mut orig_t = Vec::with_capacity(orig_time.len());
    let mut orig_f = Vec::with_capacity(orig_time.len());
    let mut corr_t = Vec::with_capacity(orig_time.len());
    let mut corr_f = Vec::with_capacity(orig_time.len());
    let mut corr_e = Vec::with_capacity(orig_time.len());

    for i in 0..orig_time.len() {
        let t = orig_time[i];
        if !t.is_finite() {
            continue;
        }
        let f0 = orig_flux[i];
        if f0.is_finite() {
            orig_t.push(t);
            orig_f.push(f0);
        }
        let f1 = corr_flux[i];
        if f1.is_finite() {
            corr_t.push(t);
            corr_f.push(f1);
            corr_e.push(if corr_flux_err[i].is_finite() {
                corr_flux_err[i]
            } else {
                f64::NAN
            });
        }
    }

    if corr_f.len() < 3 || orig_f.len() < 3 {
        return 1.0;
    }

    let mut scratch = Vec::with_capacity(orig_f.len());
    let orig_med = median_finite_with_scratch(&orig_f, &mut scratch);
    let corr_med = median_finite_with_scratch(&corr_f, &mut scratch);
    let orig_scale = if orig_med != 0.0 && orig_med.is_finite() {
        orig_med
    } else {
        1.0
    };
    let corr_scale = if corr_med != 0.0 && corr_med.is_finite() {
        corr_med
    } else {
        1.0
    };

    let orig_flux_norm: Vec<f64> = orig_f
        .iter()
        .map(|&v| {
            if orig_med != 0.0 && orig_med.is_finite() {
                v / orig_scale - 1.0
            } else {
                v - orig_med
            }
        })
        .collect();
    let corr_flux_norm: Vec<f64> = corr_f
        .iter()
        .map(|&v| {
            if corr_med != 0.0 && corr_med.is_finite() {
                v / corr_scale - 1.0
            } else {
                v - corr_med
            }
        })
        .collect();

    let mut err_sum = 0.0_f64;
    let mut err_count = 0usize;
    let abs_corr_scale = corr_scale.abs();
    for &e in &corr_e {
        if e.is_finite() {
            err_sum += e / abs_corr_scale;
            err_count += 1;
        }
    }
    let mean_corrected_uncertainties = if err_count > 0 {
        err_sum / (err_count as f64)
    } else {
        0.0
    };

    let frequencies = default_lomb_scargle_frequencies(&orig_t);
    if frequencies.is_empty() {
        return 1.0;
    }

    let pg_orig = lomb_scargle_amplitude(&orig_t, &orig_flux_norm, &frequencies);
    let pg_corr = lomb_scargle_amplitude(&corr_t, &corr_flux_norm, &frequencies);

    let mut positive_sum = 0.0_f64;
    let mut positive_count = 0usize;
    for k in 0..frequencies.len() {
        let change = pg_corr[k] - pg_orig[k];
        if change.is_finite() && change > 0.0 {
            positive_sum += change;
            positive_count += 1;
        }
    }
    if positive_count == 0 {
        return sigmoid_inv(0.0);
    }

    let samples = n_samples.max(1);
    let mut spare: Option<f64> = None;
    let mut next_normal = || -> f64 {
        if let Some(v) = spare.take() {
            return v;
        }
        let u1 = rng.next_f64().max(f64::from_bits(1));
        let u2 = rng.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        spare = Some(r * theta.sin());
        r * theta.cos()
    };

    let mut wgn = vec![0.0_f64; orig_t.len()];
    let mut metric_sum = 0.0_f64;
    for _ in 0..samples {
        for v in &mut wgn {
            *v = next_normal() * mean_corrected_uncertainties;
        }
        let pg_noise = lomb_scargle_amplitude(&orig_t, &wgn, &frequencies);
        let mut noise_sum = 0.0_f64;
        let mut noise_count = 0usize;
        for &v in &pg_noise {
            if v.is_finite() {
                noise_sum += v;
                noise_count += 1;
            }
        }
        let mean_noise_power = if noise_count > 0 {
            noise_sum / (noise_count as f64)
        } else {
            0.0
        };
        let denominator = (positive_count as f64) * mean_noise_power;
        if denominator == 0.0 {
            metric_sum = f64::INFINITY;
            break;
        }
        metric_sum += positive_sum / denominator;
    }

    let metric = metric_sum / (samples as f64);
    sigmoid_inv(metric.max(0.0))
}

/// Bounded Brent's method matching `scipy.optimize.minimize_scalar(..., method="Bounded")`.
fn brent_minimize_bounded<F>(
    mut f: F,
    lower: f64,
    upper: f64,
    max_iter: usize,
    xatol: f64,
) -> Result<f64, String>
where
    F: FnMut(f64) -> Result<f64, String>,
{
    if !lower.is_finite() || !upper.is_finite() {
        return Err("Optimization bounds must be finite scalars.".to_string());
    }
    if lower > upper {
        return Err("The lower bound exceeds the upper bound.".to_string());
    }
    if lower == upper {
        let _ = f(lower)?;
        return Ok(lower);
    }

    let maxfun = max_iter.max(1);
    let sqrt_eps = 2.2e-16_f64.sqrt();
    let golden_mean = 0.5 * (3.0 - 5.0_f64.sqrt());

    let mut a = lower;
    let mut b = upper;
    let mut fulc = a + golden_mean * (b - a);
    let mut nfc = fulc;
    let mut xf = fulc;
    let mut rat = 0.0_f64;
    let mut e = 0.0_f64;
    let mut fx = f(xf)?;
    let mut num = 1usize;

    let mut ffulc = fx;
    let mut fnfc = fx;
    let mut xm = 0.5 * (a + b);
    let mut tol1 = sqrt_eps * xf.abs() + xatol / 3.0;
    let mut tol2 = 2.0 * tol1;

    while (xf - xm).abs() > tol2 - 0.5 * (b - a) {
        let mut golden = true;
        if e.abs() > tol1 {
            golden = false;
            let mut r = (xf - nfc) * (fx - ffulc);
            let mut q = (xf - fulc) * (fx - fnfc);
            let mut p = (xf - fulc) * q - (xf - nfc) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            }
            q = q.abs();
            r = e;
            e = rat;

            if p.abs() < (0.5 * q * r).abs() && p > q * (a - xf) && p < q * (b - xf) {
                rat = p / q;
                let x_try = xf + rat;
                if x_try - a < tol2 || b - x_try < tol2 {
                    let si = if xm - xf >= 0.0 { 1.0 } else { -1.0 };
                    rat = tol1 * si;
                }
            } else {
                golden = true;
            }
        }

        if golden {
            e = if xf >= xm { a - xf } else { b - xf };
            rat = golden_mean * e;
        }

        let si = if rat >= 0.0 { 1.0 } else { -1.0 };
        let x = xf + si * rat.abs().max(tol1);
        let fu = f(x)?;
        num += 1;

        if fu <= fx {
            if x >= xf {
                a = xf;
            } else {
                b = xf;
            }
            fulc = nfc;
            ffulc = fnfc;
            nfc = xf;
            fnfc = fx;
            xf = x;
            fx = fu;
        } else {
            if x < xf {
                a = x;
            } else {
                b = x;
            }
            if fu <= fnfc || nfc == xf {
                fulc = nfc;
                ffulc = fnfc;
                nfc = x;
                fnfc = fu;
            } else if fu <= ffulc || fulc == xf || fulc == nfc {
                fulc = x;
                ffulc = fu;
            }
        }

        xm = 0.5 * (a + b);
        tol1 = sqrt_eps * xf.abs() + xatol / 3.0;
        tol2 = 2.0 * tol1;

        if num >= maxfun {
            break;
        }
    }

    Ok(xf)
}

fn select_by_mask(values: &[f64], mask: Option<&[bool]>) -> Vec<f64> {
    match mask {
        None => values.to_vec(),
        Some(m) => {
            let mut out = Vec::with_capacity(values.len());
            for (i, &v) in values.iter().enumerate() {
                if m[i] {
                    out.push(v);
                }
            }
            out
        }
    }
}

pub fn run(dataset: &BenchmarkDataset, options: &Map<String, Value>) -> Result<OpOutput, String> {
    let total_cadences = dataset.time.len();
    if total_cadences == 0 {
        return Err("CBVCorrector requires a non-empty light curve.".to_string());
    }
    let flux_arr = dataset
        .flux
        .as_ref()
        .ok_or_else(|| "This operation requires dataset.flux.".to_string())?;
    if flux_arr.len() != total_cadences {
        return Err("CBVCorrector requires time and flux arrays to have the same length.".to_string());
    }
    if let Some(ref ferr) = dataset.flux_error {
        if ferr.len() != total_cadences {
            return Err("CBVCorrector requires fluxError to have the same length as flux.".to_string());
        }
    }
    if let Some(ref cad) = dataset.cadenceno {
        if cad.len() != total_cadences {
            return Err("CBVCorrector requires cadenceno to have the same length as time.".to_string());
        }
    }

    let cadence_mask_full = parse_cadence_mask(options, total_cadences)?;
    validate_flux_unit(dataset.unit.as_deref())?;

    let interpolate_cbvs = opt_bool(options, "interpolate_cbvs", false)?;
    let extrapolate_cbvs = opt_bool(options, "extrapolate_cbvs", false)?;
    if extrapolate_cbvs && !interpolate_cbvs {
        return Err("interpolate_cbvs must be True if extrapolate_cbvs is True.".to_string());
    }

    let solver = match options.get("solver").and_then(|v| v.as_str()) {
        None => SolverMode::Correct,
        Some("correct") => SolverMode::Correct,
        Some("gaussian_prior") => SolverMode::GaussianPrior,
        Some("elasticnet") => SolverMode::ElasticNet,
        Some(other) => return Err(format!("Unsupported CBV solver \"{other}\".")),
    };

    let cbv_type = parse_cbv_type(options)?;
    let cbv_indices = parse_cbv_indices(options)?;
    if cbv_type.is_none() != cbv_indices.is_none() {
        return Err("Both cbv_type and cbv_indices must be null, or neither.".to_string());
    }
    let ext_dm = parse_ext_dm(options)?;
    let use_cbvs = cbv_type.is_some() && cbv_indices.is_some();
    if !use_cbvs && ext_dm.is_none() {
        return Err("Either CBVs or ext_dm must be provided.".to_string());
    }

    let normalized_mission = dataset
        .mission
        .as_deref()
        .map(|m| m.trim().to_ascii_lowercase());

    if let (Some(ref types), Some(ref specs)) = (&cbv_type, &cbv_indices) {
        if types.is_empty() {
            return Err("cbv_type must contain at least one CBV type.".to_string());
        }
        if types.len() != specs.len() {
            return Err("cbv_type and cbv_indices must be the same length.".to_string());
        }
        if matches!(normalized_mission.as_deref(), Some("kepler") | Some("k2")) {
            if types.len() != 1 || types[0] != "SingleScale" {
                return Err("cbv_type must be only SingleScale for Kepler and K2 missions.".to_string());
            }
        }
        if types.len() > 1 && normalized_mission.as_deref() != Some("tess") {
            return Err("Multiple CBV types are only allowed for TESS.".to_string());
        }
    }

    let random_seed = match options.get("random_seed") {
        None | Some(Value::Null) => 0u32,
        Some(Value::Number(n)) => n.as_i64().map(|v| (v as i32) as u32).unwrap_or(0u32),
        _ => 0u32,
    };

    // Detect whether flux_error has any finite values (matching cbvcorrector.ts lines 243-251)
    let has_finite_errors = match dataset.flux_error {
        Some(FloatArray::F32(ref v)) => v.iter().any(|x| x.is_finite()),
        Some(FloatArray::F64(ref v)) => v.iter().any(|x| x.is_finite()),
        None => false,
    };

    let need_retained_time = interpolate_cbvs || solver == SolverMode::Correct;

    // Filter NaN / non-finite cadences while promoting Float32 -> Float64 (matching curveInput)
    let mut retained_indices = Vec::with_capacity(total_cadences);
    let mut retained_time = if need_retained_time {
        Vec::with_capacity(total_cadences)
    } else {
        Vec::new()
    };
    let mut retained_flux = Vec::with_capacity(total_cadences);
    let mut retained_flux_err = Vec::with_capacity(total_cadences);
    for i in 0..total_cadences {
        let t = dataset.time[i];
        let f = flux_arr.get_f64(i);
        if !t.is_finite() || !f.is_finite() {
            continue;
        }
        let err = if has_finite_errors {
            let e = dataset.flux_error.as_ref().unwrap().get_f64(i);
            if !e.is_finite() {
                continue;
            }
            if e <= 0.0 {
                return Err(
                    "Input light curve contains flux uncertainties smaller than or equal to zero."
                        .to_string(),
                );
            }
            e
        } else {
            1.0
        };
        retained_indices.push(i);
        if need_retained_time {
            retained_time.push(t);
        }
        retained_flux.push(f);
        retained_flux_err.push(err);
    }

    let retained_len = retained_indices.len();
    if retained_len == 0 {
        return Err("CBVCorrector has no cadences with finite time and flux.".to_string());
    }
    let all_retained = retained_len == total_cadences;

    let retained_cadenceno_owned: Option<Vec<i32>> = if all_retained {
        None
    } else {
        dataset
            .cadenceno
            .as_ref()
            .map(|cad| retained_indices.iter().map(|&i| cad[i]).collect())
    };
    let retained_cadenceno: Option<&[i32]> = if all_retained {
        dataset.cadenceno.as_deref()
    } else {
        retained_cadenceno_owned.as_deref()
    };

    let retained_cadence_mask: Option<Vec<bool>> = cadence_mask_full.as_ref().map(|cm| {
        if all_retained {
            cm.clone()
        } else {
            retained_indices.iter().map(|&i| cm[i]).collect()
        }
    });

    // Gather basis columns (borrowing directly when already aligned, owning when aligned/interpolated)
    enum ColData<'a> {
        Borrowed(&'a [f64]),
        Owned(Vec<f64>),
    }
    impl<'a> ColData<'a> {
        #[inline]
        fn as_slice(&self) -> &[f64] {
            match self {
                ColData::Borrowed(s) => s,
                ColData::Owned(v) => v.as_slice(),
            }
        }
    }

    let mut columns: Vec<ColData<'_>> = Vec::with_capacity(16);

    if let (Some(ref types), Some(ref specs)) = (&cbv_type, &cbv_indices) {
        let cbv_sets = dataset
            .cbvs
            .as_deref()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "CBV correction requires real calibration vectors.".to_string())?;
        if !interpolate_cbvs && retained_cadenceno.is_none() {
            return Err(
                "Aligning CBVs requires cadence numbers (cadenceno), or set interpolate_cbvs: true."
                    .to_string(),
            );
        }

        for (k, requested_type) in types.iter().enumerate() {
            let requested_spec = &specs[k];
            let matched_sets = match_cbv_sets(cbv_sets, requested_type)?;
            for matched_set in matched_sets {
                let selected_keys: Vec<usize> = match requested_spec {
                    CbvIndicesSpec::All => {
                        let mut available_keys: Vec<usize> = matched_set
                            .vectors
                            .keys()
                            .copied()
                            .filter(|&key| key >= 1)
                            .collect();
                        available_keys.sort_unstable();
                        available_keys
                    }
                    CbvIndicesSpec::List(list) => list
                        .iter()
                        .copied()
                        .filter(|idx| matched_set.vectors.contains_key(idx))
                        .collect(),
                };
                if selected_keys.is_empty() {
                    continue;
                }

                if interpolate_cbvs {
                    for key in selected_keys {
                        let src = &matched_set.vectors[&key];
                        let interp = interpolate_cbv_vector(
                            &matched_set.time,
                            src,
                            key,
                            &retained_time,
                            extrapolate_cbvs,
                        )?;
                        columns.push(ColData::Owned(interp));
                    }
                } else {
                    let target_cad = retained_cadenceno.unwrap();
                    if is_exact_aligned_strict_cadences(&matched_set.cadenceno, target_cad) {
                        for key in selected_keys {
                            columns.push(ColData::Borrowed(matched_set.vectors[&key].as_slice()));
                        }
                    } else {
                        let mut cbv_index_by_cadence =
                            HashMap::with_capacity(matched_set.cadenceno.len());
                        for (j, &c) in matched_set.cadenceno.iter().enumerate() {
                            cbv_index_by_cadence.entry(c).or_insert(j);
                        }
                        let source_map: Vec<Option<usize>> = target_cad
                            .iter()
                            .map(|c| cbv_index_by_cadence.get(c).copied())
                            .collect();
                        for key in selected_keys {
                            let src = &matched_set.vectors[&key];
                            let mut aligned = Vec::with_capacity(retained_len);
                            for &slot in &source_map {
                                aligned.push(match slot {
                                    Some(idx) => src[idx],
                                    None => f64::NAN,
                                });
                            }
                            columns.push(ColData::Owned(aligned));
                        }
                    }
                }
            }
        }
    }

    if let Some(ref dm) = ext_dm {
        let row_count = dm.len();
        if row_count != total_cadences && row_count != retained_len {
            return Err("ext_dm must contain the same number of cadences as flux.".to_string());
        }
        let col_count = dm.first().map(|r| r.len()).unwrap_or(0);
        if col_count == 0 {
            return Err("ext_dm must contain at least one regressor column.".to_string());
        }
        for row in dm {
            if row.len() != col_count {
                return Err("ext_dm rows must all have the same number of columns.".to_string());
            }
        }
        let use_retained_indexing = row_count == total_cadences;
        for c in 0..col_count {
            let mut col = Vec::with_capacity(retained_len);
            for r in 0..retained_len {
                let src_row = if use_retained_indexing {
                    retained_indices[r]
                } else {
                    r
                };
                col.push(dm[src_row][c]);
            }
            columns.push(ColData::Owned(col));
        }
    }

    let vector_count = columns.len();
    if vector_count == 0 {
        return Err("No matching CBV vectors or extra design matrix columns were found.".to_string());
    }

    // Build flat row-major design matrix X (retained_len x (vector_count + 1)) with trailing Constant=1.0
    let cols = vector_count + 1;
    let col_slices: Vec<&[f64]> = columns.iter().map(ColData::as_slice).collect();
    let mut x_row_major = vec![0.0_f64; retained_len * cols];
    if vector_count == 8 {
        let c0 = col_slices[0];
        let c1 = col_slices[1];
        let c2 = col_slices[2];
        let c3 = col_slices[3];
        let c4 = col_slices[4];
        let c5 = col_slices[5];
        let c6 = col_slices[6];
        let c7 = col_slices[7];
        for r in 0..retained_len {
            let dst = &mut x_row_major[r * 9..(r + 1) * 9];
            dst[0] = c0[r];
            dst[1] = c1[r];
            dst[2] = c2[r];
            dst[3] = c3[r];
            dst[4] = c4[r];
            dst[5] = c5[r];
            dst[6] = c6[r];
            dst[7] = c7[r];
            dst[8] = 1.0;
        }
    } else {
        for r in 0..retained_len {
            let dst = &mut x_row_major[r * cols..(r + 1) * cols];
            for c in 0..vector_count {
                dst[c] = col_slices[c][r];
            }
            dst[vector_count] = 1.0;
        }
    }

    // Execute selected solver
    let (final_model, final_model_error, valid_rows, all_valid, has_nonzero_model_err) = match solver
    {
        SolverMode::GaussianPrior => {
            let alpha = opt_f64(options, "alpha")?.unwrap_or(1e-20);
            let sigma = opt_f64(options, "sigma")?.unwrap_or(5.0);
            let niters = opt_usize_int(options, "niters")?.unwrap_or(5);
            let propagate_errors = opt_bool(options, "propagate_errors", false)?;
            if !alpha.is_finite() || alpha < 0.0 {
                return Err("alpha must be a non-negative finite number.".to_string());
            }
            if !sigma.is_finite() || sigma <= 0.0 {
                return Err("sigma must be a positive finite number.".to_string());
            }
            if niters < 1 {
                return Err("niters must be an integer >= 1.".to_string());
            }
            let fit = fit_gaussian_prior_regression(
                &x_row_major,
                cols,
                &retained_flux,
                &retained_flux_err,
                retained_cadence_mask.as_deref(),
                alpha,
                sigma,
                niters,
                propagate_errors,
                random_seed,
            )?;
            (
                fit.model,
                fit.model_error,
                fit.valid_rows,
                fit.all_valid,
                propagate_errors,
            )
        }
        SolverMode::ElasticNet => {
            let alpha = opt_f64(options, "alpha")?.unwrap_or(1e-20);
            let l1_ratio = opt_f64(options, "l1_ratio")?.unwrap_or(0.01);
            let max_iter = opt_usize_int(options, "max_iter")?.unwrap_or(1000);
            let tol = opt_f64(options, "tol")?.unwrap_or(1e-4);
            if max_iter < 1 {
                return Err("max_iter must be an integer >= 1.".to_string());
            }
            let mut valid_rows = vec![true; retained_len];
            let mut all_valid = true;
            for r in 0..retained_len {
                let ok = retained_flux[r].is_finite()
                    && x_row_major[r * cols..(r + 1) * cols]
                        .iter()
                        .all(|v| v.is_finite());
                valid_rows[r] = ok;
                if !ok {
                    all_valid = false;
                }
            }
            let fit_mask: Vec<bool> = match retained_cadence_mask.as_deref() {
                Some(cm) => (0..retained_len).map(|r| valid_rows[r] && cm[r]).collect(),
                None => valid_rows.clone(),
            };
            let coeffs = fit_elastic_net(
                &x_row_major,
                cols,
                &retained_flux,
                alpha,
                l1_ratio,
                max_iter,
                tol,
                &fit_mask,
            )?;

            // Exclude trailing Constant column when forming model_flux
            let mut x_non_const = vec![0.0_f64; retained_len * vector_count];
            for r in 0..retained_len {
                x_non_const[r * vector_count..(r + 1) * vector_count]
                    .copy_from_slice(&x_row_major[r * cols..r * cols + vector_count]);
            }
            let mut raw_model = astro_numerics::multiply_dense_row_major_flat_rows(
                &x_non_const,
                &coeffs[..vector_count],
                retained_len,
            );
            if !all_valid {
                for r in 0..retained_len {
                    if !valid_rows[r] {
                        raw_model[r] = f64::NAN;
                    }
                }
            }
            let mut scratch = Vec::with_capacity(retained_len);
            let model_med = median_finite_with_scratch(&raw_model, &mut scratch);
            let mut model = vec![0.0_f64; retained_len];
            for r in 0..retained_len {
                model[r] = if valid_rows[r] {
                    raw_model[r] - model_med
                } else {
                    f64::NAN
                };
            }
            let model_err = if all_valid {
                Vec::new()
            } else {
                valid_rows
                    .iter()
                    .map(|&ok| if ok { 0.0 } else { f64::NAN })
                    .collect()
            };
            (model, model_err, valid_rows, all_valid, false)
        }
        SolverMode::Correct => {
            let alpha_bounds = match options.get("alpha_bounds") {
                None | Some(Value::Null) => DEFAULT_ALPHA_BOUNDS,
                Some(Value::Array(arr)) if arr.len() == 2 => {
                    let lo = arr[0]
                        .as_f64()
                        .ok_or_else(|| "alpha_bounds must be numeric.".to_string())?;
                    let hi = arr[1]
                        .as_f64()
                        .ok_or_else(|| "alpha_bounds must be numeric.".to_string())?;
                    [lo, hi]
                }
                _ => return Err("alpha_bounds must be [lower, upper] with 0 <= lower <= upper.".to_string()),
            };
            let target_over_score = opt_f64(options, "target_over_score")?.unwrap_or(0.5);
            let max_iter = opt_usize_int(options, "max_iter")?.unwrap_or(100);
            let sigma = opt_f64(options, "sigma")?.unwrap_or(5.0);
            let niters = opt_usize_int(options, "niters")?.unwrap_or(5);
            let propagate_errors = opt_bool(options, "propagate_errors", false)?;

            if !alpha_bounds[0].is_finite()
                || !alpha_bounds[1].is_finite()
                || alpha_bounds[0] < 0.0
                || alpha_bounds[0] > alpha_bounds[1]
            {
                return Err(
                    "alpha_bounds must be [lower, upper] with 0 <= lower <= upper.".to_string(),
                );
            }
            if max_iter < 1 {
                return Err("max_iter must be an integer >= 1.".to_string());
            }
            if !sigma.is_finite() || sigma <= 0.0 {
                return Err("sigma must be a positive finite number.".to_string());
            }
            if niters < 1 {
                return Err("niters must be an integer >= 1.".to_string());
            }

            let masked_time = select_by_mask(&retained_time, retained_cadence_mask.as_deref());
            let masked_orig_flux = select_by_mask(&retained_flux, retained_cadence_mask.as_deref());
            let masked_err = select_by_mask(&retained_flux_err, retained_cadence_mask.as_deref());

            let mut over_rng = Mulberry32::new(random_seed);
            let leak_factor = 0.01_f64;

            let best_alpha = brent_minimize_bounded(
                |alpha| {
                    let fit = fit_gaussian_prior_regression(
                        &x_row_major,
                        cols,
                        &retained_flux,
                        &retained_flux_err,
                        retained_cadence_mask.as_deref(),
                        alpha,
                        sigma,
                        niters,
                        false,
                        random_seed,
                    )?;
                    let corr_flux: Vec<f64> = (0..retained_len)
                        .map(|r| retained_flux[r] - fit.model[r])
                        .collect();
                    let masked_corr_flux =
                        select_by_mask(&corr_flux, retained_cadence_mask.as_deref());
                    let mut over_metric = if target_over_score > 0.0 {
                        overfit_metric_lomb_scargle(
                            &masked_time,
                            &masked_orig_flux,
                            &masked_corr_flux,
                            &masked_err,
                            1,
                            &mut over_rng,
                        )
                    } else {
                        1.0
                    };
                    if target_over_score > 0.0 && over_metric >= target_over_score {
                        over_metric =
                            target_over_score + leak_factor * (over_metric - target_over_score);
                    }
                    let under_metric = 1.0;
                    Ok(-(over_metric + under_metric))
                },
                alpha_bounds[0],
                alpha_bounds[1],
                max_iter,
                1e-5,
            )?;

            let final_fit = fit_gaussian_prior_regression(
                &x_row_major,
                cols,
                &retained_flux,
                &retained_flux_err,
                retained_cadence_mask.as_deref(),
                best_alpha,
                sigma,
                niters,
                propagate_errors,
                random_seed,
            )?;
            (
                final_fit.model,
                final_fit.model_error,
                final_fit.valid_rows,
                final_fit.all_valid,
                propagate_errors,
            )
        }
    };

    // Form final corrected flux and fluxError
    let mut corrected_retained = vec![0.0_f64; retained_len];
    for r in 0..retained_len {
        corrected_retained[r] = retained_flux[r] - final_model[r];
    }

    let corrected_err_retained = if has_nonzero_model_err {
        let mut out = vec![0.0_f64; retained_len];
        for r in 0..retained_len {
            out[r] = retained_flux_err[r].hypot(final_model_error[r]);
        }
        out
    } else if all_valid {
        // When propagate_errors == false and all rows are valid, model_error == 0.0
        // and retained_flux_err[r] > 0 is finite, so hypot(err, 0.0) == err bit-for-bit.
        retained_flux_err
    } else {
        let mut out = vec![0.0_f64; retained_len];
        for r in 0..retained_len {
            out[r] = if valid_rows[r] {
                retained_flux_err[r]
            } else {
                f64::NAN
            };
        }
        out
    };

    if all_retained {
        Ok(OpOutput::LightCurve {
            flux: corrected_retained,
            flux_error: corrected_err_retained,
            trend: None,
        })
    } else {
        let mut full_flux = vec![f64::NAN; total_cadences];
        let mut full_err = vec![f64::NAN; total_cadences];
        for (r, &idx) in retained_indices.iter().enumerate() {
            full_flux[idx] = corrected_retained[r];
            full_err[idx] = corrected_err_retained[r];
        }
        Ok(OpOutput::LightCurve {
            flux: full_flux,
            flux_error: full_err,
            trend: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::decode_dataset;
    use std::fs;
    use std::path::PathBuf;

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../..")
            .canonicalize()
            .expect("failed to resolve repo root")
    }

    fn decode_validation_field(val: &Value) -> Vec<f64> {
        val.as_array()
            .expect("validation field must be array")
            .iter()
            .map(|item| {
                if let Some(f) = item.as_f64() {
                    f
                } else if let Some(s) = item.as_str() {
                    match s {
                        "NaN" => f64::NAN,
                        "+Infinity" | "Infinity" => f64::INFINITY,
                        "-Infinity" => f64::NEG_INFINITY,
                        "-0" => -0.0,
                        other => panic!("unexpected validation string: {other}"),
                    }
                } else {
                    panic!("unexpected validation item: {item}");
                }
            })
            .collect()
    }

    fn assert_bitwise_exact(name: &str, got: &[f64], expected: &[f64]) {
        assert_eq!(
            got.len(),
            expected.len(),
            "{name}: length mismatch ({} vs {})",
            got.len(),
            expected.len()
        );
        let mut mismatches = 0usize;
        let mut max_ulp = 0u64;
        let mut first_mismatch: Option<(usize, f64, f64, u64)> = None;
        for i in 0..got.len() {
            let a = got[i];
            let b = expected[i];
            let equal = if a.is_nan() && b.is_nan() {
                true
            } else {
                a.to_bits() == b.to_bits()
            };
            if !equal {
                mismatches += 1;
                let ulp = if a.is_finite() && b.is_finite() && a.is_sign_positive() == b.is_sign_positive() {
                    a.to_bits().abs_diff(b.to_bits())
                } else {
                    u64::MAX
                };
                if ulp > max_ulp {
                    max_ulp = ulp;
                }
                if first_mismatch.is_none() {
                    first_mismatch = Some((i, a, b, ulp));
                }
            }
        }
        assert_eq!(
            mismatches, 0,
            "{name}: {mismatches}/{} elements differ (max_ulp={max_ulp}, first={first_mismatch:?})",
            got.len()
        );
    }

    #[test]
    #[ignore = "requires prepared .cache datasets and policy-verified.json; use benchmark.py for fresh parity"]
    fn cbv_kepler_gaussian8_exact_zero_ulp() {
        let root = repo_root();
        let ds_path = root.join(".cache/astro-benchmark/datasets/kepler-cbv-469.json");
        let run_path = root.join(".cache/astro-benchmark/runs/policy-verified.json");

        let ds_json: Value =
            serde_json::from_str(&fs::read_to_string(&ds_path).expect("read kepler-cbv-469.json"))
                .expect("parse kepler-cbv-469.json");
        let dataset = decode_dataset(&ds_json).expect("decode dataset");

        let run_json: Value =
            serde_json::from_str(&fs::read_to_string(&run_path).expect("read policy-verified.json"))
                .expect("parse policy-verified.json");

        let case_entry = run_json["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["id"] == "cbv-kepler-gaussian8")
            .expect("missing case cbv-kepler-gaussian8");
        let options = case_entry["options"].as_object().unwrap();

        let lk_entry = run_json["results"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["caseId"] == "cbv-kepler-gaussian8" && r["provider"]["id"] == "lightkurve")
            .expect("missing lightkurve result for cbv-kepler-gaussian8");
        let lk_fields = &lk_entry["validationOutput"]["fields"];
        let ref_flux = decode_validation_field(&lk_fields["flux"]);
        let ref_err = decode_validation_field(&lk_fields["fluxError"]);

        let out = run(&dataset, options).expect("cbv::run failed");
        let OpOutput::LightCurve {
            flux,
            flux_error,
            trend,
        } = out
        else {
            panic!("expected LightCurve output");
        };
        assert!(trend.is_none());

        assert_bitwise_exact("flux", &flux, &ref_flux);
        assert_bitwise_exact("fluxError", &flux_error, &ref_err);


    }

    #[test]
    #[ignore = "requires prepared .cache datasets and policy-verified.json; use benchmark.py for fresh parity"]
    fn cbv_edge_cases_and_other_solvers() {
        let root = repo_root();
        let ds_path = root.join(".cache/astro-benchmark/datasets/kepler-cbv-469.json");
        let ds_json: Value =
            serde_json::from_str(&fs::read_to_string(&ds_path).unwrap()).unwrap();
        let mut dataset = decode_dataset(&ds_json).unwrap();

        // 1. Test interpolate_cbvs + propagate_errors
        let mut opts_interp = Map::new();
        opts_interp.insert("solver".to_string(), Value::from("gaussian_prior"));
        opts_interp.insert("interpolate_cbvs".to_string(), Value::from(true));
        opts_interp.insert("propagate_errors".to_string(), Value::from(true));
        opts_interp.insert("alpha".to_string(), Value::from(1e-4));
        opts_interp.insert("random_seed".to_string(), Value::from(42));
        let OpOutput::LightCurve { flux, flux_error, .. } = run(&dataset, &opts_interp).unwrap()
        else {
            panic!("expected LightCurve");
        };
        assert_eq!(flux.len(), 469);
        assert!(flux.iter().all(|v| v.is_finite()));
        assert!(flux_error.iter().all(|v| v.is_finite() && *v > 0.0));

        // 2. Test elasticnet solver
        let mut opts_en = Map::new();
        opts_en.insert("solver".to_string(), Value::from("elasticnet"));
        opts_en.insert("alpha".to_string(), Value::from(1e-3));
        opts_en.insert("l1_ratio".to_string(), Value::from(0.1));
        let OpOutput::LightCurve { flux: en_flux, .. } = run(&dataset, &opts_en).unwrap() else {
            panic!("expected LightCurve");
        };
        assert_eq!(en_flux.len(), 469);
        assert!(en_flux.iter().all(|v| v.is_finite()));

        // 3. Test NaN retention & expansion with non-aligned cadences
        if let Some(FloatArray::F32(ref mut f)) = dataset.flux {
            f[0] = f32::NAN;
            f[10] = f32::NAN;
        }
        let mut opts_gp = Map::new();
        opts_gp.insert("solver".to_string(), Value::from("gaussian_prior"));
        opts_gp.insert("alpha".to_string(), Value::from(1e-4));
        let OpOutput::LightCurve {
            flux: nan_flux,
            flux_error: nan_err,
            ..
        } = run(&dataset, &opts_gp).unwrap()
        else {
            panic!("expected LightCurve");
        };
        assert!(nan_flux[0].is_nan() && nan_flux[10].is_nan());
        assert!(nan_err[0].is_nan() && nan_err[10].is_nan());
        assert!(nan_flux[1].is_finite() && nan_err[1].is_finite());
    }
}
