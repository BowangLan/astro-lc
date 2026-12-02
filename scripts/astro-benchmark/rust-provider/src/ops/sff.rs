//! SFF adapted from Lightkurve, copyright (c) 2018-2021 The Authors.
//! MIT License; see sff-LICENSE. Sources pinned to the reference revisions:
//! https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/sffcorrector.py
//! https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/regressioncorrector.py
//! https://github.com/scipy/scipy/blob/e4e854eaa8f18d807cd3496028e257e36caa93cc/scipy/optimize/src/minpack.c
//! https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/modeling/functional_models.py

use crate::ops::OpOutput;
use crate::protocol::{BenchmarkDataset, FloatArray};
#[cfg(not(feature = "native-accelerate"))]
use astro_numerics::{factor_lu_flat, solve_lu_factors};
use astro_numerics::{
    fma, multiply_dense_column_major_flat_into, multiply_dense_row_major_flat_rows_into,
    pairwise_sum, pairwise_sum_f32, solve_dense_linear_system_flat,
};
use serde_json::{Map, Value};
use std::collections::HashSet;

const MAX_DESIGN_COLUMNS: usize = 2048;
const MAX_DESIGN_ELEMENTS: usize = 8_000_000;
const DWARF: f64 = 2.225_073_858_507_201_4e-308;
const GAUSSIAN_MIN_STDDEV: f64 = 1.175_494_350_822_287_5e-38;

#[inline(always)]
fn fround(v: f64) -> f64 {
    (v as f32) as f64
}

enum WorkingArray {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl WorkingArray {
    #[inline]
    fn len(&self) -> usize {
        match self {
            WorkingArray::F32(v) => v.len(),
            WorkingArray::F64(v) => v.len(),
        }
    }

    #[inline]
    fn is_f32(&self) -> bool {
        matches!(self, WorkingArray::F32(_))
    }

    #[inline]
    fn get_f64(&self, idx: usize) -> f64 {
        match self {
            WorkingArray::F32(v) => v[idx] as f64,
            WorkingArray::F64(v) => v[idx],
        }
    }

    fn mean_range(&self, start: usize, end: usize) -> f64 {
        match self {
            WorkingArray::F32(v) => mean_f32(&v[start..end]),
            WorkingArray::F64(v) => mean_f64(&v[start..end]),
        }
    }

    fn pop_std_range(&self, start: usize, end: usize) -> f64 {
        match self {
            WorkingArray::F32(v) => pop_std_f32(&v[start..end]),
            WorkingArray::F64(v) => pop_std_f64(&v[start..end]),
        }
    }
}

#[inline]
fn mean_f32(values: &[f32]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    fround(pairwise_sum_f32(values) / (values.len() as f64))
}

#[inline]
fn mean_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    pairwise_sum(values) / (values.len() as f64)
}

fn median_f32(values: &[f32]) -> f64 {
    let mut sorted: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return f64::NAN;
    }
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid] as f64
    } else {
        fround(fround((sorted[mid - 1] as f64) + (sorted[mid] as f64)) / 2.0)
    }
}

fn median_f64_with_buf(values: &[f64], buf: &mut Vec<f64>) -> f64 {
    buf.clear();
    buf.extend(values.iter().copied().filter(|v| v.is_finite()));
    if buf.is_empty() {
        return f64::NAN;
    }
    buf.sort_by(|a, b| a.total_cmp(b));
    let mid = buf.len() / 2;
    if buf.len() % 2 == 1 {
        buf[mid]
    } else {
        (buf[mid - 1] + buf[mid]) / 2.0
    }
}

fn median_f64(values: &[f64]) -> f64 {
    let mut buf = Vec::with_capacity(values.len());
    median_f64_with_buf(values, &mut buf)
}

fn pop_std_f32(values: &[f32]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let center = mean_f32(values);
    let mut square = Vec::with_capacity(values.len());
    for &v in values {
        let delta = fround((v as f64) - center);
        square.push((delta * delta) as f32);
    }
    fround(fround(pairwise_sum_f32(&square) / (values.len() as f64)).sqrt())
}

fn pop_std_f64_with_buf(values: &[f64], sq_buf: &mut Vec<f64>) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let center = mean_f64(values);
    sq_buf.clear();
    sq_buf.reserve(values.len().saturating_sub(sq_buf.capacity()));
    for &v in values {
        let delta = v - center;
        sq_buf.push(delta * delta);
    }
    (pairwise_sum(sq_buf) / (values.len() as f64)).sqrt()
}

fn pop_std_f64(values: &[f64]) -> f64 {
    let mut sq = Vec::with_capacity(values.len());
    pop_std_f64_with_buf(values, &mut sq)
}

#[inline]
fn quantile_from_sorted(sorted: &[f64], probability: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let clamped = probability.clamp(0.0, 1.0);
    let position = ((sorted.len() - 1) as f64) * clamped;
    let low = position.floor() as usize;
    let high = position.ceil() as usize;
    let fraction = position - (low as f64);
    let delta = sorted[high] - sorted[low];
    if fraction >= 0.5 {
        sorted[high] - delta * (1.0 - fraction)
    } else {
        sorted[low] + delta * fraction
    }
}

fn array_split_means(values: &WorkingArray, sections: usize) -> Vec<f64> {
    let n = values.len();
    let quotient = n / sections;
    let remainder = n % sections;
    let mut means = Vec::with_capacity(sections);
    let mut start = 0usize;
    for i in 0..sections {
        let size = quotient + usize::from(i < remainder);
        means.push(values.mean_range(start, start + size));
        start += size;
    }
    means
}

fn gradient1d(values: &[f64]) -> Vec<f64> {
    let n = values.len();
    let mut out = vec![0.0_f64; n];
    if n <= 1 {
        return out;
    }
    out[0] = values[1] - values[0];
    out[n - 1] = values[n - 1] - values[n - 2];
    for i in 1..n - 1 {
        out[i] = (values[i + 1] - values[i - 1]) / 2.0;
    }
    out
}

fn estimate_arclength(centroid_col: &[f64], centroid_row: &[f64]) -> Result<Vec<f64>, String> {
    let n = centroid_col.len();
    if n != centroid_row.len() {
        return Err("Centroid column and row arrays must have the same length.".to_string());
    }
    if n == 0 {
        return Err("Centroid arrays must not be empty.".to_string());
    }
    let mut min_col = f64::INFINITY;
    let mut min_row = f64::INFINITY;
    for i in 0..n {
        let c = centroid_col[i];
        let r = centroid_row[i];
        if c.is_finite() && c < min_col {
            min_col = c;
        }
        if r.is_finite() && r < min_row {
            min_row = r;
        }
    }
    if !min_col.is_finite() || !min_row.is_finite() {
        return Err("Centroids contain NaN values.".to_string());
    }

    let mut col = vec![0.0_f64; n];
    let mut row = vec![0.0_f64; n];
    let mut has_motion = false;
    let mut max_col = f64::NEG_INFINITY;
    let mut sum_c = 0.0_f64;
    let mut sum_r = 0.0_f64;
    let mut finite_count = 0usize;
    for i in 0..n {
        let c = centroid_col[i] - min_col;
        let r = centroid_row[i] - min_row;
        col[i] = c;
        row[i] = r;
        if c.is_finite() && r.is_finite() {
            if c != 0.0 || r != 0.0 {
                has_motion = true;
            }
            if c > max_col {
                max_col = c;
            }
            sum_c += c;
            sum_r += r;
            finite_count += 1;
        }
    }
    if !has_motion {
        return Err(
            "Arclength cannot be computed because there is no centroid motion. Make sure that the aperture has at least two pixels."
                .to_string(),
        );
    }

    if finite_count >= 2 {
        let mean_c = sum_c / (finite_count as f64);
        let mean_r = sum_r / (finite_count as f64);
        let mut cov_cr = 0.0_f64;
        let mut var_c = 0.0_f64;
        for i in 0..n {
            let c = col[i];
            let r = row[i];
            if !c.is_finite() || !r.is_finite() {
                continue;
            }
            let dc = c - mean_c;
            cov_cr += dc * (r - mean_r);
            var_c += dc * dc;
        }
        if var_c > 0.0 && cov_cr / var_c < 0.0 {
            for c in &mut col {
                *c = max_col - *c;
            }
        }
    }

    let mut arclength = Vec::with_capacity(n);
    for i in 0..n {
        arclength.push((col[i] * col[i] + row[i] * row[i]).sqrt());
    }
    Ok(arclength)
}

// --- MINPACK LMDER Gaussian 1D Fitter ---

#[inline]
fn minpack_enorm_with_len(values: &[f64], logical_len: usize) -> f64 {
    let giant = 2.0_f64.powf(63.5);
    let small = 0.5 / giant;
    let large = giant / (logical_len as f64);
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut max1 = 0.0_f64;
    let mut max3 = 0.0_f64;
    for &raw in values {
        let value = raw.abs();
        if value <= small || value >= large {
            if value > small {
                if value > max1 {
                    let r = max1 / value;
                    s1 = 1.0 + s1 * (r * r);
                    max1 = value;
                } else {
                    let r = value / max1;
                    s1 += r * r;
                }
            } else if value > max3 {
                let r = max3 / value;
                s3 = 1.0 + s3 * (r * r);
                max3 = value;
            } else if value != 0.0 {
                let r = value / max3;
                s3 += r * r;
            }
        } else {
            s2 += value * value;
        }
    }
    if s1 != 0.0 {
        return max1 * (s1 + s2 / max1 / max1).sqrt();
    }
    if s2 != 0.0 {
        if s2 >= max3 {
            return (s2 * (1.0 + (max3 / s2) * (max3 * s3))).sqrt();
        } else {
            return (max3 * (s2 / max3 + max3 * s3)).sqrt();
        }
    }
    max3 * s3.sqrt()
}

#[inline]
fn minpack_enorm(values: &[f64]) -> f64 {
    minpack_enorm_with_len(values, values.len())
}

#[allow(clippy::too_many_arguments)]
fn qr_factor(
    m: usize,
    logical_m: usize,
    n: usize,
    a: &mut [f64],
    permutation: &mut [usize],
    diagonal: &mut [f64],
    column_norms: &mut [f64],
    work: &mut [f64],
) {
    let eps = f64::EPSILON;
    for j in 0..n {
        let cn = minpack_enorm_with_len(&a[j * m..(j + 1) * m], logical_m);
        column_norms[j] = cn;
        diagonal[j] = cn;
        work[j] = cn;
        permutation[j] = j;
    }
    let min_mn = m.min(n);
    for j in 0..min_mn {
        let mut largest = j;
        for k in j..n {
            if diagonal[k] > diagonal[largest] {
                largest = k;
            }
        }
        if largest != j {
            let col_j = j * m;
            let col_l = largest * m;
            for i in 0..m {
                a.swap(i + col_j, i + col_l);
            }
            diagonal[largest] = diagonal[j];
            work[largest] = work[j];
            permutation.swap(j, largest);
        }
        let mut magnitude = minpack_enorm_with_len(&a[m * j + j..m * (j + 1)], logical_m - j);
        if magnitude == 0.0 {
            diagonal[j] = -magnitude;
            continue;
        }
        if a[j + m * j] < 0.0 {
            magnitude = -magnitude;
        }
        let col_j = m * j;
        for i in j..m {
            a[i + col_j] /= magnitude;
        }
        a[j + col_j] += 1.0;
        let ajj = a[j + col_j];
        for k in (j + 1)..n {
            let col_k = m * k;
            let mut sum = 0.0_f64;
            for i in j..m {
                sum += a[i + col_j] * a[i + col_k];
            }
            let scale = sum / ajj;
            for i in j..m {
                a[i + col_k] -= scale * a[i + col_j];
            }
            if diagonal[k] != 0.0 {
                let ratio = a[j + col_k] / diagonal[k];
                diagonal[k] *= (1.0 - ratio * ratio).max(0.0).sqrt();
                let r = diagonal[k] / work[k];
                if 0.05 * (r * r) <= eps {
                    diagonal[k] =
                        minpack_enorm_with_len(&a[j + 1 + col_k..m + col_k], logical_m - j - 1);
                    work[k] = diagonal[k];
                }
            }
        }
        diagonal[j] = -magnitude;
    }
}

#[allow(clippy::too_many_arguments)]
fn qr_solve(
    n: usize,
    r: &mut [f64],
    stride: usize,
    permutation: &[usize],
    diagonal: &[f64],
    qtb: &[f64],
    x: &mut [f64],
    sdiag: &mut [f64],
    work: &mut [f64],
) {
    for j in 0..n {
        for i in j..n {
            r[i + j * stride] = r[j + i * stride];
        }
        x[j] = r[j + j * stride];
        work[j] = qtb[j];
    }
    for j in 0..n {
        let p = permutation[j];
        if diagonal[p] != 0.0 {
            for item in &mut sdiag[j..n] {
                *item = 0.0;
            }
            sdiag[j] = diagonal[p];
            let mut qtbpj = 0.0_f64;
            for k in j..n {
                if sdiag[k] == 0.0 {
                    continue;
                }
                let rkk = r[stride * k + k];
                let (sine, cosine) = if rkk.abs() < sdiag[k].abs() {
                    let cotangent = rkk / sdiag[k];
                    let s = 0.5 / (0.25 + 0.25 * (cotangent * cotangent)).sqrt();
                    (s, s * cotangent)
                } else {
                    let tangent = sdiag[k] / rkk;
                    let c = 0.5 / (0.25 + 0.25 * (tangent * tangent)).sqrt();
                    (c * tangent, c)
                };
                r[stride * k + k] = rkk * cosine + sine * sdiag[k];
                let value = cosine * work[k] + sine * qtbpj;
                qtbpj = -sine * work[k] + cosine * qtbpj;
                work[k] = value;
                for i in (k + 1)..n {
                    let rik = r[i + stride * k];
                    let next = cosine * rik + sine * sdiag[i];
                    sdiag[i] = -sine * rik + cosine * sdiag[i];
                    r[i + stride * k] = next;
                }
            }
        }
        sdiag[j] = r[stride * j + j];
        r[stride * j + j] = x[j];
    }
    let mut singular = n;
    for j in 0..n {
        if sdiag[j] == 0.0 && singular == n {
            singular = j;
        }
        if singular < n {
            work[j] = 0.0;
        }
    }
    for j in (0..singular).rev() {
        let mut sum = 0.0_f64;
        for i in (j + 1)..singular {
            sum += r[i + j * stride] * work[i];
        }
        work[j] = (work[j] - sum) / sdiag[j];
    }
    for j in 0..n {
        x[permutation[j]] = work[j];
    }
}

#[allow(clippy::too_many_arguments)]
fn lm_parameter(
    n: usize,
    r: &mut [f64],
    stride: usize,
    permutation: &[usize],
    diagonal: &[f64],
    qtb: &[f64],
    delta: f64,
    mut par: f64,
    x: &mut [f64],
    sdiag: &mut [f64],
    wa1: &mut [f64],
    wa2: &mut [f64],
) -> f64 {
    let mut singular = n;
    for j in 0..n {
        wa1[j] = qtb[j];
        if r[j + j * stride] == 0.0 && singular == n {
            singular = j;
        }
        if singular < n {
            wa1[j] = 0.0;
        }
    }
    for j in (0..singular).rev() {
        wa1[j] /= r[j + j * stride];
        let tmp = wa1[j];
        for i in 0..j {
            wa1[i] -= r[i + j * stride] * tmp;
        }
    }
    for j in 0..n {
        x[permutation[j]] = wa1[j];
    }
    for j in 0..n {
        wa2[j] = diagonal[j] * x[j];
    }
    let mut dxnorm = minpack_enorm(&wa2[..n]);
    let mut fp = dxnorm - delta;
    if fp <= 0.1 * delta {
        return 0.0;
    }
    let mut lower = 0.0_f64;
    if singular == n {
        for j in 0..n {
            let p = permutation[j];
            wa1[j] = diagonal[p] * (wa2[p] / dxnorm);
        }
        for j in 0..n {
            let mut sum = 0.0_f64;
            for i in 0..j {
                sum += r[i + j * stride] * wa1[i];
            }
            wa1[j] = (wa1[j] - sum) / r[j + j * stride];
        }
        let magnitude = minpack_enorm(&wa1[..n]);
        lower = fp / delta / magnitude / magnitude;
    }
    for j in 0..n {
        let mut sum = 0.0_f64;
        for i in 0..=j {
            sum += r[i + j * stride] * qtb[i];
        }
        wa1[j] = sum / diagonal[permutation[j]];
    }
    let gradient_norm = minpack_enorm(&wa1[..n]);
    let mut upper = gradient_norm / delta;
    if upper == 0.0 {
        upper = DWARF / delta.min(0.1);
    }
    par = par.max(lower).min(upper);
    if par == 0.0 {
        par = gradient_norm / dxnorm;
    }
    for iteration in 1..=10 {
        if par == 0.0 {
            par = DWARF.max(upper * 0.001);
        }
        let root = par.sqrt();
        for j in 0..n {
            wa1[j] = root * diagonal[j];
        }
        qr_solve(n, r, stride, permutation, wa1, qtb, x, sdiag, wa2);
        for j in 0..n {
            wa2[j] = diagonal[j] * x[j];
        }
        dxnorm = minpack_enorm(&wa2[..n]);
        let previous = fp;
        fp = dxnorm - delta;
        if fp.abs() <= 0.1 * delta
            || (lower == 0.0 && fp <= previous && previous < 0.0)
            || iteration == 10
        {
            return par;
        }
        for j in 0..n {
            let p = permutation[j];
            wa1[j] = diagonal[p] * (wa2[p] / dxnorm);
        }
        for j in 0..n {
            wa1[j] /= sdiag[j];
            let tmp = wa1[j];
            for i in (j + 1)..n {
                wa1[i] -= r[i + j * stride] * tmp;
            }
        }
        let magnitude = minpack_enorm(&wa1[..n]);
        let correction = fp / delta / magnitude / magnitude;
        if fp > 0.0 {
            lower = lower.max(par);
        }
        if fp < 0.0 {
            upper = upper.min(par);
        }
        par = lower.max(par + correction);
    }
    par
}

/// MINPACK LMDER Gaussian 1D fitter on compacted rows (rows `0..3` plus all non-zero-weight rows),
/// preserving `logical_m` in `enorm` scaling for bit-for-bit parity with the full `logical_m`-row system.
fn fit_gaussian_minpack_compact(
    x: &[f64],
    y: &[f64],
    weights: &[f64],
    logical_m: usize,
    initial: [f64; 3],
) -> Result<[f64; 3], String> {
    const N: usize = 3;
    let m = x.len();
    let mut parameters = initial;
    if m < N || logical_m < N || y.len() != m || weights.len() != m {
        return Err("Gaussian fitting requires at least three aligned samples.".to_string());
    }
    if !parameters.iter().all(|v| v.is_finite()) {
        return Err("Gaussian initial parameters must be finite.".to_string());
    }

    let mut residual = vec![0.0_f64; m];
    let mut jacobian = vec![0.0_f64; m * N];
    let mut diag = [0.0_f64; N];
    let mut permutation = [0usize; N];
    let mut qtf = [0.0_f64; N];
    let mut wa1 = [0.0_f64; N];
    let mut wa2 = [0.0_f64; N];
    let mut wa3 = [0.0_f64; N];
    let mut wa4 = vec![0.0_f64; m];

    let evaluate = |p: &[f64; 3], values: &mut [f64]| -> Result<(), String> {
        let std = GAUSSIAN_MIN_STDDEV.max(p[2]);
        let std_sq = std * std;
        let amp = p[0];
        let mu = p[1];
        for i in 0..m {
            let w = weights[i];
            if w == 0.0 {
                values[i] = 0.0;
                continue;
            }
            let distance = x[i] - mu;
            let model = amp * ((-0.5 * (distance * distance)) / std_sq).exp();
            let val = w * (model - y[i]);
            if !val.is_finite() {
                return Err("Gaussian objective returned a nonfinite value.".to_string());
            }
            values[i] = val;
        }
        Ok(())
    };

    let derivative = |p: &[f64; 3], jac: &mut [f64]| {
        let amp = p[0];
        let mu = p[1];
        let std = p[2];
        let std2 = std * std;
        let std3 = std.powf(3.0);
        let neg_half_inv_std2 = -0.5 / std2;
        for i in 0..m {
            let w = weights[i];
            if w == 0.0 {
                jac[i] = 0.0;
                jac[i + m] = 0.0;
                jac[i + m * 2] = 0.0;
                continue;
            }
            let distance = x[i] - mu;
            let dist2 = distance * distance;
            let exponential = (neg_half_inv_std2 * dist2).exp();
            jac[i] = w * exponential;
            jac[i + m] = w * ((amp * exponential * distance) / std2);
            jac[i + m * 2] = w * ((amp * exponential * dist2) / std3);
        }
    };

    evaluate(&parameters, &mut residual)?;
    let mut fnorm = minpack_enorm_with_len(&residual, logical_m);
    let mut par = 0.0_f64;
    let mut iteration = 1usize;
    let mut evaluations = 1usize;
    let mut delta = 0.0_f64;
    let mut xnorm = 0.0_f64;
    let ftol = 1.49012e-8_f64;
    let xtol = 1e-7_f64;
    let eps = f64::EPSILON;

    loop {
        derivative(&parameters, &mut jacobian);
        qr_factor(
            m,
            logical_m,
            N,
            &mut jacobian,
            &mut permutation,
            &mut wa1,
            &mut wa2,
            &mut wa3,
        );
        if iteration == 1 {
            for j in 0..N {
                diag[j] = if wa2[j] != 0.0 { wa2[j] } else { 1.0 };
                wa3[j] = diag[j] * parameters[j];
            }
            xnorm = minpack_enorm(&wa3);
            delta = if xnorm != 0.0 { 100.0 * xnorm } else { 100.0 };
        }
        wa4.copy_from_slice(&residual);
        for j in 0..N {
            let col_j = m * j;
            if jacobian[j + col_j] != 0.0 {
                let mut sum = 0.0_f64;
                for i in j..m {
                    sum += jacobian[i + col_j] * wa4[i];
                }
                let scale = -sum / jacobian[j + col_j];
                for i in j..m {
                    wa4[i] += jacobian[i + col_j] * scale;
                }
            }
            jacobian[j + col_j] = wa1[j];
            qtf[j] = wa4[j];
        }
        let mut gradient_norm = 0.0_f64;
        if fnorm != 0.0 {
            for j in 0..N {
                let p = permutation[j];
                if wa2[p] != 0.0 {
                    let mut sum = 0.0_f64;
                    for i in 0..=j {
                        sum += jacobian[i + m * j] * (qtf[i] / fnorm);
                    }
                    gradient_norm = gradient_norm.max((sum / wa2[p]).abs());
                }
            }
        }
        if gradient_norm <= 0.0 {
            return Ok([
                parameters[0],
                parameters[1],
                GAUSSIAN_MIN_STDDEV.max(parameters[2]),
            ]);
        }
        for j in 0..N {
            diag[j] = diag[j].max(wa2[j]);
        }
        loop {
            par = lm_parameter(
                N,
                &mut jacobian,
                m,
                &permutation,
                &diag,
                &qtf,
                delta,
                par,
                &mut wa1,
                &mut wa2,
                &mut wa3,
                &mut wa4[..N],
            );
            for j in 0..N {
                wa1[j] = -wa1[j];
                wa2[j] = parameters[j] + wa1[j];
                wa3[j] = diag[j] * wa1[j];
            }
            let pnorm = minpack_enorm(&wa3);
            if iteration == 1 {
                delta = delta.min(pnorm);
            }
            evaluate(&wa2, &mut wa4)?;
            evaluations += 1;
            let fnorm1 = minpack_enorm_with_len(&wa4, logical_m);
            let actual_reduction = if 0.1 * fnorm1 < fnorm {
                let r = fnorm1 / fnorm;
                1.0 - r * r
            } else {
                -1.0
            };
            wa3.fill(0.0);
            for j in 0..N {
                let step = wa1[permutation[j]];
                for i in 0..=j {
                    wa3[i] += jacobian[i + m * j] * step;
                }
            }
            let temp1 = minpack_enorm(&wa3) / fnorm;
            let temp2 = (par.sqrt() * pnorm) / fnorm;
            let predicted_reduction = temp1 * temp1 + (temp2 * temp2) / 0.5;
            let directional_derivative = -(temp1 * temp1 + temp2 * temp2);
            let ratio = if predicted_reduction != 0.0 {
                actual_reduction / predicted_reduction
            } else {
                0.0
            };
            if ratio <= 0.25 {
                let mut scale = if actual_reduction < 0.0 {
                    (0.5 * directional_derivative)
                        / (directional_derivative + 0.5 * actual_reduction)
                } else {
                    0.5
                };
                if 0.1 * fnorm1 >= fnorm || scale < 0.1 {
                    scale = 0.1;
                }
                delta = scale * delta.min(pnorm / 0.1);
                par /= scale;
            } else if par == 0.0 || ratio >= 0.75 {
                delta = pnorm / 0.5;
                par *= 0.5;
            }
            if ratio >= 0.0001 {
                parameters = wa2;
                for j in 0..N {
                    wa2[j] = diag[j] * parameters[j];
                }
                residual.copy_from_slice(&wa4);
                xnorm = minpack_enorm(&wa2);
                fnorm = fnorm1;
                iteration += 1;
            }
            if (actual_reduction.abs() <= ftol && predicted_reduction <= ftol && 0.5 * ratio <= 1.0)
                || delta <= xtol * xnorm
                || evaluations >= 100
                || (actual_reduction.abs() <= eps
                    && predicted_reduction <= eps
                    && 0.5 * ratio <= 1.0)
                || delta <= eps * xnorm
                || gradient_norm <= eps
            {
                return Ok([
                    parameters[0],
                    parameters[1],
                    GAUSSIAN_MIN_STDDEV.max(parameters[2]),
                ]);
            }
            if ratio >= 0.0001 {
                break;
            }
        }
    }
}

fn find_thruster_firings(arclength: &[f64]) -> Result<Vec<bool>, String> {
    let n = arclength.len();
    if n < 3 {
        return Ok(vec![false; n]);
    }

    let dadt = gradient1d(arclength);
    let d2adt2 = gradient1d(&dadt);

    let min_edge = -0.5_f64;
    let requested_step = 0.0001_f64;
    let step = (min_edge + requested_step) - min_edge;
    const N_EDGES: usize = 10_000;
    const N_BINS: usize = N_EDGES - 1;
    let edge = |idx: usize| -> f64 { min_edge + (idx as f64) * step };
    let max_edge = edge(N_BINS);

    let mut hit_bins = Vec::with_capacity(n);
    for &v in &d2adt2 {
        if !v.is_finite() || v < min_edge || v > max_edge {
            continue;
        }
        let mut left = 0usize;
        let mut right = N_EDGES;
        while left < right {
            let middle = (left + right) >> 1;
            if edge(middle) <= v {
                left = middle + 1;
            } else {
                right = middle;
            }
        }
        hit_bins.push((left - 1).min(N_BINS - 1));
    }

    let in_range = hit_bins.len();
    let mut stddev = 0.01_f64;
    if in_range > 0 {
        hit_bins.sort_unstable();
        let in_range_f = in_range as f64;
        // Always include bins 0, 1, 2 (for the 3x3 top block of QR) plus all non-zero bins >= 3.
        let mut c_counts = [0.0_f64; 3];
        let mut xbins = Vec::with_capacity(in_range + 3);
        let mut density = Vec::with_capacity(in_range + 3);
        let mut weights = Vec::with_capacity(in_range + 3);

        // First count any hits in bins 0..3
        let mut pos = 0usize;
        while pos < hit_bins.len() && hit_bins[pos] < 3 {
            c_counts[hit_bins[pos]] += 1.0;
            pos += 1;
        }
        for i in 0..3 {
            xbins.push(edge(i + 1) - step);
            let c = c_counts[i];
            if c != 0.0 {
                let d = c / (edge(i + 1) - edge(i)) / in_range_f;
                density.push(d);
                weights.push(d.sqrt());
            } else {
                density.push(0.0);
                weights.push(0.0);
            }
        }
        // Run-length encode remaining non-zero bins >= 3 in ascending bin order
        while pos < hit_bins.len() {
            let b = hit_bins[pos];
            let start = pos;
            while pos < hit_bins.len() && hit_bins[pos] == b {
                pos += 1;
            }
            let c = (pos - start) as f64;
            let e0 = edge(b);
            let e1 = edge(b + 1);
            let d = c / (e1 - e0) / in_range_f;
            xbins.push(e1 - step);
            density.push(d);
            weights.push(d.sqrt());
        }

        let fitted =
            fit_gaussian_minpack_compact(&xbins, &density, &weights, N_BINS, [100.0, 0.0, 0.01])?;
        if fitted[2].is_finite() && fitted[2] > 0.0 {
            stddev = fitted[2];
        }
    }

    let start_or_end = |is_start: bool| -> Vec<bool> {
        let threshold = if is_start {
            -5.0 * stddev
        } else {
            5.0 * stddev
        };
        let mut raw = vec![false; n];
        let mut numeric = vec![0.0_f64; n];
        for i in 0..n {
            let v = d2adt2[i];
            let hit = v.is_finite()
                && if is_start {
                    v < threshold
                } else {
                    v > threshold
                };
            raw[i] = hit;
            if hit {
                numeric[i] = 1.0;
            }
        }
        let grad_raw = gradient1d(&numeric);
        let mut split_points = Vec::new();
        for (i, &g) in grad_raw.iter().enumerate() {
            if g == 0.0 {
                split_points.push(i);
            }
        }
        let mut out = vec![false; n];
        let mut start = 0usize;
        for s in 0..=split_points.len() {
            let end = if s < split_points.len() {
                split_points[s]
            } else {
                n
            };
            if end > start {
                let mut max_abs = -1.0_f64;
                for i in start..end {
                    if raw[i] {
                        let abs_val = dadt[i].abs();
                        if abs_val > max_abs {
                            max_abs = abs_val;
                        }
                    }
                }
                if max_abs >= 0.0 {
                    for i in start..end {
                        if raw[i] && dadt[i].abs() == max_abs {
                            out[i] = true;
                        }
                    }
                }
            }
            start = end;
        }
        out
    };

    let start_hits = start_or_end(true);
    let end_hits = start_or_end(false);
    let mut combined = vec![false; n];
    let mut combined_numeric = vec![0.0_f64; n];
    for i in 0..n {
        let hit = start_hits[i] || end_hits[i];
        combined[i] = hit;
        if hit {
            combined_numeric[i] = 1.0;
        }
    }
    let grad_combined = gradient1d(&combined_numeric);
    let mut result = vec![false; n];
    for i in 0..n {
        result[i] = combined[i] && grad_combined[i] >= 0.0;
    }
    Ok(result)
}

fn compute_window_points(
    n: usize,
    windows: usize,
    arc: &[f64],
    mapped_breaks: Option<&[usize]>,
) -> Result<Vec<usize>, String> {
    let mut breakindexes: Vec<usize> = Vec::new();
    if let Some(raw) = mapped_breaks {
        if !(raw.len() == 1 && raw[0] == 0) {
            breakindexes = raw.iter().copied().filter(|&b| b > 0 && b < n).collect();
            breakindexes.sort_unstable();
            breakindexes.dedup();
        }
    }

    if windows == 1 {
        return Ok(breakindexes);
    }

    let dt = (n as f64) / (windows as f64);
    let mut lower_idx = Vec::with_capacity(breakindexes.len() + 1);
    lower_idx.push(0);
    lower_idx.extend_from_slice(&breakindexes);
    let mut upper_idx = Vec::with_capacity(breakindexes.len() + 1);
    upper_idx.extend_from_slice(&breakindexes);
    upper_idx.push(n);

    let mut initial_points = Vec::new();
    for seg in 0..lower_idx.len() {
        let a = lower_idx[seg];
        let b = upper_idx[seg];
        if b <= a {
            continue;
        }
        let count = (((b - a) as f64) / dt).ceil() as usize;
        for k in 0..count {
            let value = (a as f64) + (k as f64) * dt;
            if value < (b as f64) {
                initial_points.push(value.trunc() as usize);
            }
        }
    }

    let mut thruster_mask = find_thruster_firings(arc)?;
    for &b in &breakindexes {
        thruster_mask[b] = true;
    }
    let mut thruster_indices = Vec::new();
    for (i, &is_thruster) in thruster_mask.iter().enumerate() {
        if is_thruster {
            thruster_indices.push(i);
        }
    }

    let break_set: HashSet<usize> = breakindexes.iter().copied().collect();
    let snapped: Vec<usize> = if !thruster_indices.is_empty() {
        let mut out = Vec::with_capacity(initial_points.len());
        for &wp in &initial_points {
            if break_set.contains(&wp) {
                continue;
            }
            let mut best_idx = 0usize;
            let mut best_dist = thruster_indices[0].abs_diff(wp);
            for (t, &ti) in thruster_indices.iter().enumerate().skip(1) {
                let dist = ti.abs_diff(wp);
                if dist < best_dist {
                    best_dist = dist;
                    best_idx = t;
                }
            }
            out.push(thruster_indices[best_idx] + 1);
        }
        out
    } else {
        initial_points
    };

    let mut merged = Vec::with_capacity(snapped.len() + breakindexes.len());
    merged.extend_from_slice(&snapped);
    merged.extend_from_slice(&breakindexes);
    merged.sort_unstable();
    merged.dedup();

    if merged.len() >= 2 {
        let mut diffs = Vec::with_capacity(merged.len() - 1);
        for i in 0..(merged.len() - 1) {
            diffs.push((merged[i + 1] - merged[i]) as f64);
        }
        let median_length = median_f64(&diffs);
        if median_length.is_finite() {
            if !merged.is_empty() && (merged[0] as f64) < 0.4 * median_length {
                merged.remove(0);
            }
            if !merged.is_empty()
                && (*merged.last().unwrap() as f64) > (n as f64) - 0.4 * median_length
            {
                merged.pop();
            }
        }
    }

    merged.retain(|&wp| wp > 0 && wp < n);
    Ok(merged)
}

// --- B-Spline Design Matrix Builders ---

/// Appends dense B-spline basis columns (column-major, each of length `x.len()`) into `out_cols`.
/// Returns the number of columns appended.
fn append_dense_spline_columns(
    x: &[f64],
    knots: Option<&[f64]>,
    n_knots: Option<usize>,
    degree: usize,
    out_cols: &mut Vec<f64>,
) -> Result<usize, String> {
    let n = x.len();
    if n == 0 {
        return Ok(0);
    }
    let terms_bound = n_knots.unwrap_or_else(|| {
        knots
            .map_or(0, |k| k.len())
            .saturating_add(degree)
            .saturating_add(1)
    });
    if terms_bound > MAX_DESIGN_COLUMNS
        || out_cols.len().saturating_add(terms_bound.saturating_mul(n)) > MAX_DESIGN_ELEMENTS
        || out_cols.len() / n + terms_bound > MAX_DESIGN_COLUMNS
    {
        return Err("SFF design matrix exceeds column or element limits.".to_string());
    }

    let (min, max, interior): (f64, f64, Vec<f64>) = if let Some(ks) = knots {
        let mut min_v = x[0];
        let mut max_v = x[0];
        for &v in &x[1..] {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
        if !(max_v > min_v) {
            let start = out_cols.len();
            out_cols.resize(start + n, 1.0);
            return Ok(1);
        }
        let mut v = ks.to_vec();
        v.sort_by(|a, b| a.total_cmp(b));
        (min_v, max_v, v)
    } else if let Some(terms) = n_knots {
        let mut sorted = x.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let min_v = sorted[0];
        let max_v = sorted[n - 1];
        if !(max_v > min_v) {
            let start = out_cols.len();
            out_cols.resize(start + n, 1.0);
            return Ok(1);
        }
        if terms < degree + 1 {
            return Err(format!(
                "Spline n_knots ({terms}) must be at least {} for degree {degree}.",
                degree + 1
            ));
        }
        let inside = terms - degree - 1;
        let mut v = Vec::with_capacity(inside);
        for i in 0..inside {
            let p = (100.0 * (((i + 1) as f64) * (1.0 / ((inside + 1) as f64)))) / 100.0;
            v.push(quantile_from_sorted(&sorted, p));
        }
        (min_v, max_v, v)
    } else {
        return Err("Pass either knots or nKnots to createSplineColumns.".to_string());
    };

    let terms = interior.len() + degree + 1;
    let mut full_knots = Vec::with_capacity(interior.len() + 2 * (degree + 1));
    full_knots.resize(degree + 1, min);
    full_knots.extend_from_slice(&interior);
    full_knots.resize(full_knots.len() + degree + 1, max);

    let base_offset = out_cols.len();
    out_cols.resize(base_offset + terms * n, 0.0);

    if degree <= 7 {
        let mut basis = [0.0_f64; 8];
        let mut previous = [0.0_f64; 8];
        for (row, &xi) in x.iter().enumerate() {
            let mut interval = degree;
            while interval < terms - 1 && xi >= full_knots[interval + 1] {
                interval += 1;
            }
            basis[0] = 1.0;
            for d in 1..=degree {
                previous[..d].copy_from_slice(&basis[..d]);
                basis[0] = 0.0;
                for j in 1..=d {
                    let upper = full_knots[interval + j];
                    let lower = full_knots[interval + j - d];
                    if upper == lower {
                        basis[j] = 0.0;
                        continue;
                    }
                    let weight = previous[j - 1] / (upper - lower);
                    basis[j - 1] = fma(weight, upper - xi, basis[j - 1]);
                    basis[j] = weight * (xi - lower);
                }
            }
            let col_base = interval - degree;
            for j in 0..=degree {
                out_cols[base_offset + (col_base + j) * n + row] = basis[j];
            }
        }
    } else {
        let mut basis = vec![0.0_f64; degree + 1];
        let mut previous = vec![0.0_f64; degree + 1];
        for (row, &xi) in x.iter().enumerate() {
            let mut interval = degree;
            while interval < terms - 1 && xi >= full_knots[interval + 1] {
                interval += 1;
            }
            basis[0] = 1.0;
            for d in 1..=degree {
                previous[..d].copy_from_slice(&basis[..d]);
                basis[0] = 0.0;
                for j in 1..=d {
                    let upper = full_knots[interval + j];
                    let lower = full_knots[interval + j - d];
                    if upper == lower {
                        basis[j] = 0.0;
                        continue;
                    }
                    let weight = previous[j - 1] / (upper - lower);
                    basis[j - 1] = fma(weight, upper - xi, basis[j - 1]);
                    basis[j] = weight * (xi - lower);
                }
            }
            let col_base = interval - degree;
            for j in 0..=degree {
                out_cols[base_offset + (col_base + j) * n + row] = basis[j];
            }
        }
    }

    Ok(terms)
}

fn append_sparse_spline_columns(
    x: &[f64],
    knots: Option<&[f64]>,
    n_knots: Option<usize>,
    degree: usize,
    out_cols: &mut Vec<f64>,
) -> Result<usize, String> {
    let n = x.len();
    if n == 0 {
        return Ok(0);
    }
    let terms_bound = n_knots.unwrap_or_else(|| {
        knots
            .map_or(0, |k| k.len())
            .saturating_add(degree)
            .saturating_add(1)
    });
    if terms_bound > MAX_DESIGN_COLUMNS
        || out_cols.len().saturating_add(terms_bound.saturating_mul(n)) > MAX_DESIGN_ELEMENTS
        || out_cols.len() / n + terms_bound > MAX_DESIGN_COLUMNS
    {
        return Err("SFF design matrix exceeds column or element limits.".to_string());
    }

    let mut sorted_indices: Vec<usize> = (0..n).collect();
    sorted_indices.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
    let min = x[sorted_indices[0]];
    let max = x[sorted_indices[n - 1]];
    if !(max > min) || (degree == 0 && knots.is_none() && n_knots == Some(1)) {
        let start = out_cols.len();
        out_cols.resize(start + n, 1.0);
        return Ok(1);
    }

    let internal: Vec<f64> = if let Some(ks) = knots {
        ks.to_vec()
    } else if let Some(terms) = n_knots {
        if terms <= degree {
            return Err("Sparse spline n_knots must be greater than degree.".to_string());
        }
        let groups = terms - degree;
        let quotient = n / groups;
        let remainder = n % groups;
        let mut v = Vec::with_capacity(groups.saturating_sub(1));
        let mut end = 0usize;
        for group in 0..(groups - 1) {
            end += quotient + usize::from(group < remainder);
            let index = sorted_indices[end - 1];
            let next = if index + 1 < n {
                x[index + 1]
            } else {
                x[index]
            };
            v.push((x[index] + next) / 2.0);
        }
        v
    } else {
        return Err("Pass either knots or nKnots to createSparseSplineColumns.".to_string());
    };

    let mut unique = Vec::with_capacity(internal.len() + 2);
    unique.push(min);
    unique.extend_from_slice(&internal);
    unique.push(max);
    unique.sort_by(|a, b| a.total_cmp(b));
    unique.dedup_by(|a, b| a.to_bits() == b.to_bits() || (*a == 0.0 && *b == 0.0));

    let mut full_knots = Vec::with_capacity(unique.len() + degree.saturating_sub(1) + degree);
    full_knots.resize(degree.saturating_sub(1), min);
    full_knots.extend_from_slice(&unique);
    full_knots.resize(full_knots.len() + degree, max);

    let knot = |i: isize| -> f64 {
        let idx = if i < 0 {
            (full_knots.len() as isize + i) as usize
        } else {
            i as usize
        };
        full_knots[idx]
    };

    fn basis_eval(xi: f64, order: usize, i: isize, knot: &dyn Fn(isize) -> f64) -> f64 {
        if order == 0 {
            return if xi >= knot(i) && xi <= knot(i + 1) {
                1.0
            } else {
                0.0
            };
        }
        let ord = order as isize;
        let left = knot(i + ord) - knot(i);
        let right = knot(i + ord + 1) - knot(i + 1);
        let lterm = if left != 0.0 {
            ((xi - knot(i)) / left) * basis_eval(xi, order - 1, i, knot)
        } else {
            0.0
        };
        let rterm = if right != 0.0 {
            ((knot(i + ord + 1) - xi) / right) * basis_eval(xi, order - 1, i + 1, knot)
        } else {
            0.0
        };
        lterm + rterm
    }

    let limit = (full_knots.len() as isize) - (degree as isize) - 1;
    let mut appended = 0usize;
    let mut col_buf = vec![0.0_f64; n];
    for i in -1..limit {
        let mut sum = 0.0_f64;
        for (row, &xi) in x.iter().enumerate() {
            let v = basis_eval(xi, degree, i, &knot);
            col_buf[row] = v;
            sum += v;
        }
        if sum != 0.0 {
            out_cols.extend_from_slice(&col_buf);
            appended += 1;
        }
    }
    if appended == 0 {
        let start = out_cols.len();
        out_cols.resize(start + n, 1.0);
        return Ok(1);
    }
    Ok(appended)
}

// --- Sparse CSR representation for fast exact regression ---

struct DesignMatrixCache {
    rows: usize,
    cols: usize,
    /// Flat row-major matrix (`rows * cols`), used for dense GEMV (`X @ w` and `X_sel^T @ wf`).
    row_major: Vec<f64>,
    /// Flat column-major matrix (`cols * rows`), only kept when `sparse` or `restore_trend` needs it.
    col_major: Vec<f64>,
    /// CSR row offsets (length `rows + 1`).
    row_ptr: Vec<usize>,
    /// CSR column indices of non-zero entries.
    col_idx: Vec<usize>,
    /// CSR non-zero values `X[row, col]`.
    col_val: Vec<f64>,
    /// CSR pre-weighted non-zero values: `val / var[row]` (dense) or `val * inv_var[row]` (sparse).
    col_wval: Vec<f64>,
    /// Precomputed `flux[row] / var[row]` rounded to `f32` if both flux & err are f32.
    weighted_flux: Vec<f64>,
}

impl DesignMatrixCache {
    fn build(
        col_major: Vec<f64>,
        rows: usize,
        cols: usize,
        working_flux: &WorkingArray,
        working_err: &WorkingArray,
        sparse: bool,
    ) -> Self {
        let err_is_f32 = working_err.is_f32();
        let wf_is_f32 = working_flux.is_f32() && err_is_f32;

        let mut variance = Vec::with_capacity(rows);
        let mut sparse_inv_var = if sparse {
            Vec::with_capacity(rows)
        } else {
            Vec::new()
        };
        let mut weighted_flux = Vec::with_capacity(rows);

        for r in 0..rows {
            let e = working_err.get_f64(r);
            let var = if err_is_f32 { fround(e * e) } else { e * e };
            variance.push(var);
            if sparse {
                let iv = 1.0 / var;
                sparse_inv_var.push(if err_is_f32 { fround(iv) } else { iv });
            }
            let wf = working_flux.get_f64(r) / var;
            weighted_flux.push(if wf_is_f32 { fround(wf) } else { wf });
        }

        let mut row_major = if !sparse {
            vec![0.0_f64; rows * cols]
        } else {
            Vec::new()
        };

        let mut row_ptr = Vec::with_capacity(rows + 1);
        let mut col_idx = Vec::with_capacity(rows * 32);
        let mut col_val = Vec::with_capacity(rows * 32);
        let mut col_wval = Vec::with_capacity(rows * 32);

        row_ptr.push(0);
        for r in 0..rows {
            let var = variance[r];
            let siv = if sparse { sparse_inv_var[r] } else { 0.0 };
            let rm_off = r * cols;
            for c in 0..cols {
                let v = col_major[c * rows + r];
                if !sparse {
                    row_major[rm_off + c] = v;
                }
                if v != 0.0 {
                    col_idx.push(c);
                    col_val.push(v);
                    col_wval.push(if sparse { v * siv } else { v / var });
                }
            }
            row_ptr.push(col_idx.len());
        }

        Self {
            rows,
            cols,
            row_major,
            col_major,
            row_ptr,
            col_idx,
            col_val,
            col_wval,
            weighted_flux,
        }
    }

    fn multiply(&self, coeffs: &[f64], sparse: bool, out: &mut [f64]) {
        if !sparse {
            multiply_dense_row_major_flat_rows_into(&self.row_major, coeffs, self.rows, out);
        } else {
            out[..self.rows].fill(0.0);
            for (c, &weight) in coeffs.iter().enumerate() {
                let col_slice = &self.col_major[c * self.rows..(c + 1) * self.rows];
                for r in 0..self.rows {
                    let v = col_slice[r];
                    if v != 0.0 {
                        out[r] = fma(v, weight, out[r]);
                    }
                }
            }
        }
    }

    fn multiply_col_slice(&self, col_start: usize, coeffs: &[f64], sparse: bool, out: &mut [f64]) {
        let width = coeffs.len();
        if !sparse {
            let flat_cols = &self.col_major[col_start * self.rows..(col_start + width) * self.rows];
            astro_numerics::multiply_dense_row_major_flat_cols_into(
                flat_cols, coeffs, self.rows, out,
            );
        } else {
            out[..self.rows].fill(0.0);
            for (k, &weight) in coeffs.iter().enumerate() {
                let c = col_start + k;
                let col_slice = &self.col_major[c * self.rows..(c + 1) * self.rows];
                for r in 0..self.rows {
                    let v = col_slice[r];
                    if v != 0.0 {
                        out[r] = fma(v, weight, out[r]);
                    }
                }
            }
        }
    }
}

struct RegressionWork {
    precision: Vec<f64>,
    target: Vec<f64>,
    selected_rows: Vec<usize>,
    selected_x_rows: Vec<f64>,
    selected_wf: Vec<f64>,
}

impl RegressionWork {
    fn new(rows: usize, cols: usize) -> Self {
        Self {
            precision: vec![0.0_f64; cols * cols],
            target: vec![0.0_f64; cols],
            selected_rows: Vec::with_capacity(rows),
            selected_x_rows: Vec::with_capacity(rows * cols),
            selected_wf: Vec::with_capacity(rows),
        }
    }
}

fn fit_regression_coefficients(
    cache: &DesignMatrixCache,
    mask: &[bool],
    prior_mu: &[f64],
    prior_sigma: &[f64],
    sparse: bool,
    work: &mut RegressionWork,
) -> Result<Vec<f64>, String> {
    let count = cache.cols;
    if count == 0 {
        return Err("SFF regression requires at least one design-matrix column.".to_string());
    }

    work.selected_rows.clear();
    for (r, &on) in mask.iter().enumerate() {
        if on {
            work.selected_rows.push(r);
        }
    }
    // With no selected cadences, finite Gaussian priors still define a valid
    // prior-only fit. An unconstrained extra column remains singular and the
    // ordinary solver reports that error, matching RegressionCorrector.

    work.precision.fill(0.0);
    work.target.fill(0.0);

    if !sparse {
        if work.selected_rows.len() == cache.rows {
            // Fast path: all rows selected -> row_major IS transpose_cols_flat directly!
            multiply_dense_column_major_flat_into(
                &cache.row_major,
                &cache.weighted_flux,
                count,
                &mut work.target,
            );
        } else {
            work.selected_x_rows.clear();
            work.selected_wf.clear();
            for &r in &work.selected_rows {
                work.selected_x_rows
                    .extend_from_slice(&cache.row_major[r * count..(r + 1) * count]);
                work.selected_wf.push(cache.weighted_flux[r]);
            }
            multiply_dense_column_major_flat_into(
                &work.selected_x_rows,
                &work.selected_wf,
                count,
                &mut work.target,
            );
        }
    }

    // Exact contracted FMA precision accumulation over CSR non-zeros (identical order to dense loop)
    for &r in &work.selected_rows {
        let start = cache.row_ptr[r];
        let end = cache.row_ptr[r + 1];
        let cols = &cache.col_idx[start..end];
        let vals = &cache.col_val[start..end];
        let wvals = &cache.col_wval[start..end];
        let wf = cache.weighted_flux[r];
        let nnz = cols.len();
        for ki in 0..nnz {
            let i = cols[ki];
            let ci = vals[ki];
            if sparse {
                work.target[i] = fma(ci, wf, work.target[i]);
            }
            let prec_row = &mut work.precision[i * count..(i + 1) * count];
            for kj in 0..nnz {
                let j = cols[kj];
                prec_row[j] = fma(ci, wvals[kj], prec_row[j]);
            }
        }
    }

    for i in 0..count {
        let sigma = prior_sigma[i];
        if sigma.is_finite() {
            let inv_prior_var = 1.0 / (sigma * sigma);
            work.precision[i * count + i] += inv_prior_var;
            work.target[i] += prior_mu[i] / (sigma * sigma);
        }
    }

    let coefficients = solve_dense_linear_system_flat(&work.precision, &work.target)
        .map_err(|e| format!("SFF linear solve failed: {e}"))?;
    if coefficients.iter().any(|v| !v.is_finite()) {
        return Err("SFF regression fit produced non-finite coefficients.".to_string());
    }
    Ok(coefficients)
}

fn sigma_clip(
    residuals: &[f64],
    sigma: f64,
    clipped: &mut [bool],
    sample: &mut Vec<f64>,
    sort_buf: &mut Vec<f64>,
    sq_buf: &mut Vec<f64>,
) {
    let m = residuals.len();
    clipped[..m].fill(false);
    for _ in 0..5 {
        sample.clear();
        for row in 0..m {
            if !clipped[row] && residuals[row].is_finite() {
                sample.push(residuals[row]);
            }
        }
        if sample.is_empty() {
            break;
        }
        let center = median_f64_with_buf(sample, sort_buf);
        let limit = sigma * pop_std_f64_with_buf(sample, sq_buf);
        let lo = center - limit;
        let hi = center + limit;
        let mut changed = false;
        for row in 0..m {
            if clipped[row] {
                continue;
            }
            let value = residuals[row];
            if !value.is_finite() || value < lo || value > hi {
                clipped[row] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

// --- Model Uncertainty Propagation (propagate_errors = true) ---

#[cfg(not(feature = "native-accelerate"))]
fn symmetric_jacobi_eigen(mat: &[f64], dim: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = mat.to_vec();
    let mut v = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        v[i * dim + i] = 1.0;
    }
    let max_sweeps = 64 * dim * dim;
    for _ in 0..max_sweeps {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = 0.0_f64;
        for i in 0..dim {
            for j in (i + 1)..dim {
                let val = a[i * dim + j].abs();
                if val > max_off {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }
        let scale = (0..dim).map(|i| a[i * dim + i].abs()).fold(0.0, f64::max);
        if max_off <= 4.0 * f64::EPSILON * scale {
            break;
        }
        let app = a[p * dim + p];
        let aqq = a[q * dim + q];
        let apq = a[p * dim + q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        for k in 0..dim {
            if k != p && k != q {
                let akp = a[k * dim + p];
                let akq = a[k * dim + q];
                let new_kp = c * akp - s * akq;
                let new_kq = s * akp + c * akq;
                a[k * dim + p] = new_kp;
                a[p * dim + k] = new_kp;
                a[k * dim + q] = new_kq;
                a[q * dim + k] = new_kq;
            }
        }
        a[p * dim + p] = app - t * apq;
        a[q * dim + q] = aqq + t * apq;
        a[p * dim + q] = 0.0;
        a[q * dim + p] = 0.0;
        for k in 0..dim {
            let vkp = v[k * dim + p];
            let vkq = v[k * dim + q];
            v[k * dim + p] = c * vkp - s * vkq;
            v[k * dim + q] = s * vkp + c * vkq;
        }
    }
    let evals: Vec<f64> = (0..dim).map(|i| a[i * dim + i]).collect();
    (evals, v)
}

fn model_uncertainty(
    cache: &DesignMatrixCache,
    coefficients: &[f64],
    precision: &[f64],
    seed: Option<i32>,
    sparse: bool,
) -> Result<Vec<f64>, String> {
    let dim = coefficients.len();
    let rows = cache.rows;
    #[cfg(feature = "native-accelerate")]
    let sampler = {
        let covariance = astro_numerics::native_accelerate::inverse(precision, dim)?;
        astro_numerics::native_accelerate::MultivariateNormal::new(coefficients, &covariance)?
    };
    #[cfg(not(feature = "native-accelerate"))]
    let covariance = {
        let lu = factor_lu_flat(precision, dim)
            .map_err(|e| format!("SFF covariance factorization failed: {e}"))?;
        let mut covariance = vec![0.0_f64; dim * dim];
        let mut rhs = vec![0.0_f64; dim];
        for j in 0..dim {
            rhs.fill(0.0);
            rhs[j] = 1.0;
            let col = solve_lu_factors(&lu, &rhs)
                .map_err(|e| format!("SFF covariance solve failed: {e}"))?;
            for i in 0..dim {
                covariance[i * dim + j] = col[i];
            }
        }
        covariance
    };
    #[cfg(not(feature = "native-accelerate"))]
    let transform = {
        // A covariance is symmetric by definition. Its eigendecomposition is
        // an SVD up to singular-vector signs. NumPy's SVD sampler uses sqrt(s),
        // including absolute singular values for roundoff-indefinite matrices.
        // The Jacobi basis has the same distribution, but its signs/order are
        // not claimed to reproduce native DGESDD's individual seeded draws.
        let mut symmetric = covariance;
        for i in 0..dim {
            for j in 0..i {
                let value = (symmetric[i * dim + j] + symmetric[j * dim + i]) / 2.0;
                symmetric[i * dim + j] = value;
                symmetric[j * dim + i] = value;
            }
        }
        let (values, vectors) = symmetric_jacobi_eigen(&symmetric, dim);
        let mut order: Vec<usize> = (0..dim).collect();
        order.sort_by(|&i, &j| values[j].abs().total_cmp(&values[i].abs()));
        let mut transform = vec![0.; dim * dim];
        for (singular, &source) in order.iter().enumerate() {
            let scale = values[source].abs().sqrt();
            for coordinate in 0..dim {
                transform[singular * dim + coordinate] = scale * vectors[coordinate * dim + source];
            }
        }
        transform
    };

    // SFF performs no earlier randomized PCA: NumPy's legacy state starts at
    // the requested seed, then advances continuously across all 100 draws.
    let mut rng = astro_numerics::numpy_random::NumpyMt19937::new(seed.unwrap_or(0) as u32);

    let mut samples = vec![vec![0.0_f64; 100]; rows];
    #[cfg(not(feature = "native-accelerate"))]
    let mut noise = vec![0.0_f64; dim];
    let mut weights = vec![0.0_f64; dim];
    let mut draw_model = vec![0.0_f64; rows];

    for draw in 0..100 {
        #[cfg(feature = "native-accelerate")]
        {
            weights = sampler.sample(&mut rng)?;
        }
        #[cfg(not(feature = "native-accelerate"))]
        for z in &mut noise {
            *z = rng.next_normal();
        }
        #[cfg(not(feature = "native-accelerate"))]
        for coordinate in 0..dim {
            let mut value = 0.;
            for singular in 0..dim {
                value += noise[singular] * transform[singular * dim + coordinate];
            }
            weights[coordinate] = value + coefficients[coordinate];
        }
        cache.multiply(&weights, sparse, &mut draw_model);
        for r in 0..rows {
            samples[r][draw] = draw_model[r];
        }
    }

    let mut out = Vec::with_capacity(rows);
    for mut sample in samples {
        sample.sort_by(|a, b| a.total_cmp(b));
        let center = (sample[49] + sample[50]) / 2.0;
        let err = ((quantile_from_sorted(&sample, 0.16) - center).abs()
            + (quantile_from_sorted(&sample, 0.84) - center).abs())
            / 2.0;
        out.push(err);
    }
    Ok(out)
}

// --- Option parsing helpers ---

fn get_opt_usize(options: &Map<String, Value>, key: &str, default: usize) -> Result<usize, String> {
    match options.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => {
            if let Some(u) = v.as_u64() {
                Ok(u as usize)
            } else if let Some(f) = v.as_f64() {
                if f.is_finite() && f >= 0.0 && f.fract() == 0.0 {
                    Ok(f as usize)
                } else {
                    Err(format!(
                        "SFF option `{key}` must be a non-negative integer."
                    ))
                }
            } else {
                Err(format!(
                    "SFF option `{key}` must be a non-negative integer."
                ))
            }
        }
    }
}

fn get_opt_f64(options: &Map<String, Value>, key: &str, default: f64) -> Result<f64, String> {
    match options.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_f64()
            .ok_or_else(|| format!("SFF option `{key}` must be a number.")),
    }
}

fn get_opt_bool(options: &Map<String, Value>, key: &str, default: bool) -> Result<bool, String> {
    match options.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| format!("SFF option `{key}` must be a boolean.")),
    }
}

fn get_opt_f64_vec(options: &Map<String, Value>, key: &str) -> Result<Option<Vec<f64>>, String> {
    match options.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                if item.is_null() {
                    out.push(f64::NAN);
                } else if let Some(x) = item.as_f64() {
                    out.push(x);
                } else {
                    return Err(format!("SFF option `{key}` contains non-numeric entry."));
                }
            }
            Ok(Some(out))
        }
        _ => Err(format!("SFF option `{key}` must be an array.")),
    }
}

fn parse_breakindex(
    options: &Map<String, Value>,
    full_length: usize,
    retained_indices: &[usize],
) -> Result<Option<Vec<usize>>, String> {
    let val = match options.get("breakindex") {
        None | Some(Value::Null) => return Ok(None),
        Some(v) => v,
    };
    let raw: Vec<usize> = if let Some(u) = val.as_u64() {
        vec![u as usize]
    } else if let Some(f) = val.as_f64() {
        if !f.is_finite() || f < 0.0 || f.fract() != 0.0 || (f as usize) >= full_length {
            return Err(format!(
                "SFF `breakindex` value {f} is out of bounds for input length {full_length}."
            ));
        }
        vec![f as usize]
    } else if let Some(arr) = val.as_array() {
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let b = item
                .as_f64()
                .ok_or("SFF `breakindex` must contain integers.")?;
            if !b.is_finite() || b < 0.0 || b.fract() != 0.0 || (b as usize) >= full_length {
                return Err(format!(
                    "SFF `breakindex` value {b} is out of bounds for input length {full_length}."
                ));
            }
            out.push(b as usize);
        }
        out
    } else {
        return Err("SFF `breakindex` must be an integer or array of integers.".to_string());
    };

    for &b in &raw {
        if b >= full_length {
            return Err(format!(
                "SFF `breakindex` value {b} is out of bounds for input length {full_length}."
            ));
        }
    }
    if raw.is_empty() || (raw.len() == 1 && raw[0] == 0) {
        return Ok(Some(Vec::new()));
    }

    let mut mapped = Vec::new();
    for &b in &raw {
        if b == 0 {
            continue;
        }
        let lo = retained_indices.partition_point(|&idx| idx < b);
        if lo > 0 && lo < retained_indices.len() {
            mapped.push(lo);
        }
    }
    mapped.sort_unstable();
    mapped.dedup();
    Ok(Some(mapped))
}

fn parse_additional_design_matrix(
    options: &Map<String, Value>,
    full_length: usize,
    retained_indices: &[usize],
    out_cols: &mut Vec<f64>,
) -> Result<usize, String> {
    let matrix = match options.get("additional_design_matrix") {
        None | Some(Value::Null) => return Ok(0),
        Some(Value::Array(arr)) => arr,
        _ => return Err("SFF additional_design_matrix must be a 2D array.".to_string()),
    };
    if matrix.is_empty() {
        return Ok(0);
    }
    let rows = matrix.len();
    let m = retained_indices.len();
    if rows != full_length && rows != m {
        return Err(format!(
            "SFF additional_design_matrix row count ({rows}) must match input length ({full_length}) or retained cadence count ({m})."
        ));
    }
    let first_row = matrix[0]
        .as_array()
        .ok_or("SFF additional_design_matrix rows must be arrays.")?;
    let cols = first_row.len();
    if cols == 0 {
        return Ok(0);
    }
    for r in matrix {
        let row_arr = r
            .as_array()
            .ok_or("SFF additional_design_matrix rows must be arrays.")?;
        if row_arr.len() != cols {
            return Err(
                "SFF additional_design_matrix rows must all have the same column count."
                    .to_string(),
            );
        }
    }
    let use_full_index = rows == full_length;
    let base_offset = out_cols.len();
    out_cols.resize(base_offset + cols * m, 0.0);
    for row in 0..m {
        let src_idx = if use_full_index {
            retained_indices[row]
        } else {
            row
        };
        let src_row = matrix[src_idx].as_array().unwrap();
        for col in 0..cols {
            let value = src_row[col]
                .as_f64()
                .ok_or("SFF additional_design_matrix contains non-finite values.")?;
            if !value.is_finite() {
                return Err("SFF additional_design_matrix contains non-finite values.".to_string());
            }
            out_cols[base_offset + col * m + row] = value;
        }
    }
    Ok(cols)
}

fn expand(values: &[f64], indices: &[usize], length: usize) -> Vec<f64> {
    if indices.len() == length {
        return values.to_vec();
    }
    let mut out = vec![f64::NAN; length];
    for (row, &idx) in indices.iter().enumerate() {
        out[idx] = values[row];
    }
    out
}

pub fn run(dataset: &BenchmarkDataset, options: &Map<String, Value>) -> Result<OpOutput, String> {
    for name in options.keys() {
        if !matches!(
            name.as_str(),
            "centroid_col"
                | "centroid_row"
                | "windows"
                | "bins"
                | "timescale"
                | "breakindex"
                | "degree"
                | "restore_trend"
                | "additional_design_matrix"
                | "polyorder"
                | "sparse"
                | "sigma"
                | "niters"
                | "propagate_errors"
                | "random_seed"
                | "cadence_mask"
        ) {
            return Err(format!("Unsupported SFF option: {name}."));
        }
    }
    let n = dataset.time.len();
    if n < 2 {
        return Err("SFF requires at least 2 cadences.".to_string());
    }
    let flux_arr = dataset
        .flux
        .as_ref()
        .ok_or("SFF requires flux and both centroid columns.")?;
    if flux_arr.len() != n {
        return Err("SFF input time and flux arrays must have the same length.".to_string());
    }
    if let Some(ref fe) = dataset.flux_error {
        if fe.len() != n {
            return Err("SFF input fluxError must match time length.".to_string());
        }
    }

    if dataset.time.iter().any(|value| !value.is_finite())
        || (0..n).any(|i| !flux_arr.get_f64(i).is_finite())
    {
        return Err(
            "Input light curve has NaNs in time or flux. Please remove NaNs before correction."
                .into(),
        );
    }
    let opt_col = get_opt_f64_vec(options, "centroid_col")?;
    let opt_row = get_opt_f64_vec(options, "centroid_row")?;
    if let Some(ref c) = opt_col {
        if c.iter().any(|v| !v.is_finite()) {
            return Err("Centroids contain NaN values.".to_string());
        }
    }
    if let Some(ref r) = opt_row {
        if r.iter().any(|v| !v.is_finite()) {
            return Err("Centroids contain NaN values.".to_string());
        }
    }

    let centroid_col_src: &[f64] = match opt_col.as_deref() {
        Some(c) => c,
        None => dataset
            .centroid_col
            .as_deref()
            .ok_or("SFF requires flux and both centroid columns.")?,
    };
    let centroid_row_src: &[f64] = match opt_row.as_deref() {
        Some(r) => r,
        None => dataset
            .centroid_row
            .as_deref()
            .ok_or("SFF requires flux and both centroid columns.")?,
    };
    if centroid_col_src.len() != n || centroid_row_src.len() != n {
        return Err("SFF centroid_col and centroid_row must match time length.".to_string());
    }

    let windows = get_opt_usize(options, "windows", 20)?;
    let bins = get_opt_usize(options, "bins", 5)?;
    let timescale = get_opt_f64(options, "timescale", 1.5)?;
    let degree = get_opt_usize(options, "degree", 3)?;
    let restore_trend = get_opt_bool(options, "restore_trend", false)?;
    let sparse = get_opt_bool(options, "sparse", false)?;
    let sigma = get_opt_f64(options, "sigma", 5.0)?;
    let iterations = get_opt_usize(options, "niters", 5)?;
    let propagate_errors = get_opt_bool(options, "propagate_errors", false)?;
    let random_seed = match options.get("random_seed") {
        None | Some(Value::Null) => None,
        Some(value) => Some(
            value
                .as_u64()
                .filter(|&seed| seed <= u32::MAX as u64)
                .ok_or("SFF random_seed must be an integer in 0..=4294967295.")? as u32
                as i32,
        ),
    };

    if windows < 1
        || windows > 100_000
        || bins < 1
        || bins > MAX_DESIGN_COLUMNS
        || degree > MAX_DESIGN_COLUMNS
        || !timescale.is_finite()
        || !(timescale > 0.0)
        || !sigma.is_finite()
        || !(sigma > 0.0)
        || iterations < 1
    {
        return Err(
            "SFF windows, bins, timescale, degree, sigma, or niters settings are invalid."
                .to_string(),
        );
    }

    let mut has_flux_error = false;
    if let Some(ref fe) = dataset.flux_error {
        for i in 0..n {
            let v = fe.get_f64(i);
            if v.is_finite() {
                has_flux_error = true;
                if v <= 0.0 {
                    return Err(
                        "Input light curve contains flux uncertainties smaller than or equal to zero."
                            .to_string(),
                    );
                }
            }
        }
    }

    if has_flux_error
        && dataset
            .flux_error
            .as_ref()
            .is_some_and(|values| (0..n).any(|i| !values.get_f64(i).is_finite()))
    {
        return Err(
            "Input light curve has NaNs in flux_err. Please remove NaNs before correction.".into(),
        );
    }
    let flux_is_f32 = flux_arr.is_f32();
    let err_is_f32 = dataset
        .flux_error
        .as_ref()
        .map(|e| e.is_f32())
        .unwrap_or(false);

    let mut retained_indices = Vec::with_capacity(n);
    let mut norm_flux_f32: Vec<f32> = if flux_is_f32 {
        Vec::with_capacity(n)
    } else {
        Vec::new()
    };
    let mut norm_flux_f64: Vec<f64> = if !flux_is_f32 {
        Vec::with_capacity(n)
    } else {
        Vec::new()
    };
    let mut had_valid_flux_cadence = false;

    for i in 0..n {
        if !dataset.time[i].is_finite() {
            continue;
        }
        let fv = flux_arr.get_f64(i);
        if !fv.is_finite() {
            continue;
        }
        if has_flux_error && !dataset.flux_error.as_ref().unwrap().get_f64(i).is_finite() {
            continue;
        }
        had_valid_flux_cadence = true;
        if flux_is_f32 {
            match flux_arr {
                FloatArray::F32(v) => norm_flux_f32.push(v[i]),
                FloatArray::F64(_) => unreachable!(),
            }
        } else {
            norm_flux_f64.push(fv);
        }
        if !centroid_col_src[i].is_finite() || !centroid_row_src[i].is_finite() {
            continue;
        }
        retained_indices.push(i);
    }

    if retained_indices.is_empty() {
        if had_valid_flux_cadence {
            return Err("Centroids contain NaN values.".to_string());
        }
        return Err("SFF has no cadences with finite time, flux, and centroids.".to_string());
    }
    if retained_indices.len() < 2 {
        return Err("SFF requires at least 2 valid cadences.".to_string());
    }

    let m = retained_indices.len();
    let mut time = Vec::with_capacity(m);
    let mut col = Vec::with_capacity(m);
    let mut row = Vec::with_capacity(m);
    let mut min_time = f64::INFINITY;
    let mut max_time = f64::NEG_INFINITY;

    for &src in &retained_indices {
        let t = dataset.time[src];
        time.push(t);
        if t < min_time {
            min_time = t;
        }
        if t > max_time {
            max_time = t;
        }
        col.push(centroid_col_src[src]);
        row.push(centroid_row_src[src]);
    }
    if !(max_time > min_time) {
        return Err("SFF needs observations at distinct times.".to_string());
    }

    // Normalization constants (computed in source flux dtype before centroid filtering)
    let (raw_mean, raw_median) = if flux_is_f32 {
        (mean_f32(&norm_flux_f32), median_f32(&norm_flux_f32))
    } else {
        (mean_f64(&norm_flux_f64), median_f64(&norm_flux_f64))
    };

    let has_unit = dataset
        .unit
        .as_deref()
        .map(|s| !s.trim().is_empty())
        .unwrap_or(false);
    if has_unit && raw_median == 0.0 {
        return Err(
            "Input light curve has NaNs in time or flux. Please remove NaNs before correction."
                .to_string(),
        );
    }
    let should_normalize = has_unit && raw_median.is_finite() && raw_median != 0.0;
    let norm_divisor = if should_normalize { raw_median } else { 1.0 };
    let rescale = raw_mean;

    // Build working_flux preserving Float32 vs Float64
    let working_flux = if flux_is_f32 {
        let mut wf = Vec::with_capacity(m);
        if let FloatArray::F32(ref src_f32) = flux_arr {
            for &src in &retained_indices {
                wf.push(((src_f32[src] as f64) / norm_divisor) as f32);
            }
        }
        WorkingArray::F32(wf)
    } else {
        let mut wf = Vec::with_capacity(m);
        for &src in &retained_indices {
            wf.push(flux_arr.get_f64(src) / norm_divisor);
        }
        WorkingArray::F64(wf)
    };

    // Build working_err: NumPy promotes float32 errors when normalizing median is float64.
    let norm_err_is_f32 = has_flux_error && err_is_f32 && !(should_normalize && !flux_is_f32);
    let working_err = if !has_flux_error {
        WorkingArray::F64(vec![1.0_f64; m])
    } else if norm_err_is_f32 {
        let fe = dataset.flux_error.as_ref().unwrap();
        let mut we = Vec::with_capacity(m);
        for &src in &retained_indices {
            let raw_e = fe.get_f64(src);
            if !(raw_e > 0.0) {
                return Err(
                    "Input light curve contains flux uncertainties smaller than or equal to zero."
                        .to_string(),
                );
            }
            let e = (raw_e / norm_divisor) as f32;
            if e <= 0.0 {
                return Err(
                    "Input light curve contains flux uncertainties smaller than or equal to zero."
                        .to_string(),
                );
            }
            we.push(e);
        }
        WorkingArray::F32(we)
    } else {
        let fe = dataset.flux_error.as_ref().unwrap();
        let mut we = Vec::with_capacity(m);
        for &src in &retained_indices {
            let raw_e = fe.get_f64(src);
            if !(raw_e > 0.0) {
                return Err(
                    "Input light curve contains flux uncertainties smaller than or equal to zero."
                        .to_string(),
                );
            }
            let e = raw_e / norm_divisor;
            if e <= 0.0 {
                return Err(
                    "Input light curve contains flux uncertainties smaller than or equal to zero."
                        .to_string(),
                );
            }
            we.push(e);
        }
        WorkingArray::F64(we)
    };

    let mapped_break_index = parse_breakindex(options, n, &retained_indices)?;
    let arclength = estimate_arclength(&col, &row)?;
    let retained_window_points =
        compute_window_points(m, windows, &arclength, mapped_break_index.as_deref())?;

    // Order of design matrix columns: [splineColumns, sffColumns, additionalColumns]
    let mut all_cols_flat: Vec<f64> = Vec::with_capacity(200 * m);
    let mut prior_mu: Vec<f64> = Vec::with_capacity(200);
    let mut prior_sigma: Vec<f64> = Vec::with_capacity(200);

    // 1. Long-term time spline design matrix
    let baseline = if time[m - 1] - time[0] > 0.0 {
        time[m - 1] - time[0]
    } else {
        max_time - min_time
    };
    let knots_ratio = baseline / timescale;
    if !knots_ratio.is_finite() {
        return Err("SFF timescale produces invalid knot count.".to_string());
    }
    let n_knots = knots_ratio.floor() as usize;
    if n_knots > MAX_DESIGN_COLUMNS || n_knots.saturating_mul(m) > MAX_DESIGN_ELEMENTS {
        return Err("SFF design matrix exceeds column or element limits.".to_string());
    }
    let spline_count = if sparse {
        append_sparse_spline_columns(&time, None, Some(n_knots), 3, &mut all_cols_flat)?
    } else {
        append_dense_spline_columns(&time, None, Some(n_knots), 3, &mut all_cols_flat)?
    };
    let spline_prior_mu = array_split_means(&working_flux, n_knots);
    let flux_std = working_flux.pop_std_range(0, m);
    let spline_sigma = 1000.0 * flux_std + 1e-6;
    prior_mu.extend_from_slice(&spline_prior_mu);
    prior_sigma.resize(prior_sigma.len() + spline_count, spline_sigma);

    // 2. Per-window arclength B-spline design matrices
    let mut lower_idx = Vec::with_capacity(retained_window_points.len() + 1);
    lower_idx.push(0usize);
    lower_idx.extend_from_slice(&retained_window_points);
    let mut upper_idx = Vec::with_capacity(retained_window_points.len() + 1);
    upper_idx.extend_from_slice(&retained_window_points);
    upper_idx.push(m);

    let mut sorted_window_arc = Vec::with_capacity(m);
    let mut knots = Vec::with_capacity(bins);
    let mut masked_arc = vec![0.0_f64; m];

    for w in 0..lower_idx.len() {
        let a = lower_idx[w];
        let b = upper_idx[w];
        if b <= a {
            continue;
        }
        sorted_window_arc.clear();
        sorted_window_arc.extend(arclength[a..b].iter().copied().filter(|v| v.is_finite()));
        sorted_window_arc.sort_by(|x, y| x.total_cmp(y));

        knots.clear();
        for k in 1..bins {
            let q = (k as f64) * (100.0 / (bins as f64));
            knots.push(quantile_from_sorted(&sorted_window_arc, q / 100.0));
        }

        // Membership check against arclength[a..b] via binary search on sorted_window_arc
        for i in 0..m {
            let v = arclength[i];
            masked_arc[i] = if v != 0.0
                && sorted_window_arc
                    .binary_search_by(|x| x.total_cmp(&v))
                    .is_ok()
            {
                v
            } else {
                0.0
            };
        }

        let added = if sparse {
            append_sparse_spline_columns(
                &masked_arc,
                Some(&knots),
                None,
                degree,
                &mut all_cols_flat,
            )?
        } else {
            append_dense_spline_columns(
                &masked_arc,
                Some(&knots),
                None,
                degree,
                &mut all_cols_flat,
            )?
        };
        let window_prior_sigma = 10000.0 * working_flux.pop_std_range(a, b) + 1e-6;
        prior_mu.resize(prior_mu.len() + added, 0.0);
        prior_sigma.resize(prior_sigma.len() + added, window_prior_sigma);
    }

    // 3. Optional additional design matrix
    let add_count =
        parse_additional_design_matrix(options, n, &retained_indices, &mut all_cols_flat)?;
    prior_mu.resize(prior_mu.len() + add_count, 0.0);
    prior_sigma.resize(prior_sigma.len() + add_count, f64::INFINITY);

    let total_cols = all_cols_flat.len() / m;
    if total_cols > MAX_DESIGN_COLUMNS {
        return Err("SFF fit exceeds the browser's 2,048-column limit.".to_string());
    }
    if total_cols * m > MAX_DESIGN_ELEMENTS {
        return Err(
            "This SFF design matrix exceeds the browser's 8-million-value limit.".to_string(),
        );
    }

    // Parse cadence_mask
    let cadence_mask: Vec<bool> = match options.get("cadence_mask") {
        None | Some(Value::Null) => vec![true; m],
        Some(Value::Array(arr)) => {
            let to_bool = |v: &Value| -> bool {
                if let Some(b) = v.as_bool() {
                    b
                } else if let Some(x) = v.as_f64() {
                    x != 0.0 && !x.is_nan()
                } else {
                    false
                }
            };
            if arr.len() == n {
                retained_indices.iter().map(|&i| to_bool(&arr[i])).collect()
            } else if arr.len() == m {
                arr.iter().map(to_bool).collect()
            } else {
                return Err(
                    "SFF cadence_mask must match input time length or retained cadence count."
                        .to_string(),
                );
            }
        }
        _ => {
            return Err(
                "SFF cadence_mask must match input time length or retained cadence count."
                    .to_string(),
            );
        }
    };

    let cache = DesignMatrixCache::build(
        all_cols_flat,
        m,
        total_cols,
        &working_flux,
        &working_err,
        sparse,
    );

    let mut work = RegressionWork::new(m, total_cols);
    let mut outlier_mask = vec![false; m];
    let mut tmp_mask = vec![false; m];
    let mut iter_model = vec![0.0_f64; m];
    let mut residuals = vec![0.0_f64; m];
    let mut clipped = vec![false; m];
    let mut sample_buf = Vec::with_capacity(m);
    let mut sort_buf = Vec::with_capacity(m);
    let mut sq_buf = Vec::with_capacity(m);

    let mut coefficients = Vec::new();
    for _ in 0..iterations {
        for i in 0..m {
            tmp_mask[i] = cadence_mask[i] && !outlier_mask[i];
        }
        coefficients = fit_regression_coefficients(
            &cache,
            &tmp_mask,
            &prior_mu,
            &prior_sigma,
            sparse,
            &mut work,
        )?;
        cache.multiply(&coefficients, sparse, &mut iter_model);
        for i in 0..m {
            residuals[i] = working_flux.get_f64(i) - iter_model[i];
        }
        sigma_clip(
            &residuals,
            sigma,
            &mut clipped,
            &mut sample_buf,
            &mut sort_buf,
            &mut sq_buf,
        );
        for i in 0..m {
            outlier_mask[i] = outlier_mask[i] || clipped[i];
        }
    }

    // Final model: iter_model already holds multiply(allColumns, coefficients, m, sparse) from last iter!
    let model_median = median_f64_with_buf(&iter_model, &mut sort_buf);

    let mut corrected_flux = vec![0.0_f64; m];
    if restore_trend {
        let mut working_spline_model = vec![0.0_f64; m];
        cache.multiply_col_slice(
            0,
            &coefficients[..spline_count],
            sparse,
            &mut working_spline_model,
        );
        let trend_median = median_f64_with_buf(&working_spline_model, &mut sort_buf);
        for i in 0..m {
            let wm = iter_model[i] - model_median;
            let wc = working_flux.get_f64(i) - wm + (working_spline_model[i] - trend_median);
            corrected_flux[i] = wc * rescale;
        }
    } else {
        for i in 0..m {
            let wm = iter_model[i] - model_median;
            let wc = (working_flux.get_f64(i) - wm) + 0.0;
            corrected_flux[i] = wc * rescale;
        }
    }

    let working_model_err = if propagate_errors {
        model_uncertainty(&cache, &coefficients, &work.precision, random_seed, sparse)?
    } else {
        vec![0.0_f64; m]
    };

    let abs_rescale = rescale.abs();
    let err_is_f32_working = working_err.is_f32();
    let mut corrected_err = vec![0.0_f64; m];
    for i in 0..m {
        if has_flux_error {
            let e = working_err.get_f64(i);
            let obs_var = if err_is_f32_working {
                fround(e * e)
            } else {
                e * e
            };
            let me = working_model_err[i];
            let variance = obs_var + me * me;
            corrected_err[i] = variance.sqrt() * abs_rescale;
        } else {
            corrected_err[i] = f64::NAN;
        }
    }

    Ok(OpOutput::LightCurve {
        flux: expand(&corrected_flux, &retained_indices, n),
        flux_error: expand(&corrected_err, &retained_indices, n),
        trend: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::decode_dataset;
    use std::fs;
    use std::path::PathBuf;

    #[cfg(not(feature = "native-accelerate"))]
    #[test]
    fn portable_covariance_svd_resolves_correlated_small_scales() {
        // Eigenpairs of this symmetric block are known independently: the
        // 2x2 block has eigenvalues 1 and 3, and the third value is 4.
        // Scaling exposes the old absolute 1e-15 stopping threshold.
        for scale in [1.0, 1e-12, 1e-24] {
            let covariance = [
                2. * scale,
                scale,
                0.,
                scale,
                2. * scale,
                0.,
                0.,
                0.,
                4. * scale,
            ];
            let (values, vectors) = symmetric_jacobi_eigen(&covariance, 3);
            let mut sorted = values.clone();
            sorted.sort_by(f64::total_cmp);
            for (actual, expected) in sorted.iter().zip([scale, 3. * scale, 4. * scale]) {
                assert!((actual - expected).abs() <= 8. * f64::EPSILON * expected);
            }
            for row in 0..3 {
                for column in 0..3 {
                    let reconstructed: f64 = (0..3)
                        .map(|i| vectors[row * 3 + i] * values[i] * vectors[column * 3 + i])
                        .sum();
                    assert!(
                        (reconstructed - covariance[row * 3 + column]).abs()
                            <= 16. * f64::EPSILON * scale
                    );
                }
            }
        }
    }

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("..")
    }

    fn decode_validation_vec(val: &Value) -> Vec<f64> {
        val.as_array()
            .expect("validation array")
            .iter()
            .map(|item| match item {
                Value::Number(n) => n.as_f64().expect("valid f64"),
                Value::String(s) => match s.as_str() {
                    "NaN" => f64::NAN,
                    "+Infinity" => f64::INFINITY,
                    "-Infinity" => f64::NEG_INFINITY,
                    "-0" => -0.0,
                    other => panic!("unexpected validation string: {other}"),
                },
                other => panic!("unexpected validation value: {other}"),
            })
            .collect()
    }

    #[test]
    #[ignore = "requires prepared K2 dataset and a Lightkurve benchmark report"]
    fn test_sff_k2_windows20_exact_0ulp_parity() {
        let root = repo_root();
        let ds_path = root.join(".cache/astro-benchmark/datasets/k2-pixels-512.json");
        let run_path = std::env::var_os("SFF_PARITY_REPORT")
            .map(PathBuf::from)
            .map(|path| {
                if path.is_absolute() {
                    path
                } else {
                    root.join(path)
                }
            })
            .unwrap_or_else(|| root.join(".cache/astro-benchmark/runs/policy-verified.json"));

        let ds_json: Value =
            serde_json::from_str(&fs::read_to_string(&ds_path).expect("read dataset"))
                .expect("parse dataset");
        let dataset = decode_dataset(&ds_json).expect("decode dataset");

        let run_json: Value =
            serde_json::from_str(&fs::read_to_string(&run_path).expect("read SFF parity report"))
                .expect("parse SFF parity report");

        let lk_result = run_json["results"]
            .as_array()
            .expect("results array")
            .iter()
            .find(|r| {
                r["caseId"].as_str() == Some("sff-k2-windows20")
                    && r["provider"]["id"].as_str() == Some("lightkurve")
            })
            .expect("lightkurve sff-k2-windows20 result");

        let expected_flux = decode_validation_vec(&lk_result["validationOutput"]["fields"]["flux"]);
        let expected_err =
            decode_validation_vec(&lk_result["validationOutput"]["fields"]["fluxError"]);

        let mut options = Map::new();
        options.insert("windows".to_string(), Value::from(20));
        options.insert("bins".to_string(), Value::from(5));
        options.insert("timescale".to_string(), Value::from(1.5));
        options.insert("restore_trend".to_string(), Value::from(false));
        options.insert("random_seed".to_string(), Value::from(42));

        let output = run(&dataset, &options).expect("sff run succeeded");
        let (actual_flux, actual_err) = match output {
            OpOutput::LightCurve {
                flux, flux_error, ..
            } => (flux, flux_error),
            _ => panic!("expected LightCurve output"),
        };

        assert_eq!(actual_flux.len(), expected_flux.len());
        assert_eq!(actual_err.len(), expected_err.len());

        let mut flux_mismatches = 0usize;
        let mut max_flux_ulp = 0u64;
        for (i, (&a, &e)) in actual_flux.iter().zip(expected_flux.iter()).enumerate() {
            if a.to_bits() != e.to_bits() {
                let ulp = a.to_bits().abs_diff(e.to_bits());
                if flux_mismatches < 5 {
                    eprintln!(
                        "flux mismatch at {i}: actual={a:?} (0x{:016x}) expected={e:?} (0x{:016x}) ulp={ulp}",
                        a.to_bits(),
                        e.to_bits()
                    );
                }
                max_flux_ulp = max_flux_ulp.max(ulp);
                flux_mismatches += 1;
            }
        }

        let mut err_mismatches = 0usize;
        let mut max_err_ulp = 0u64;
        for (i, (&a, &e)) in actual_err.iter().zip(expected_err.iter()).enumerate() {
            if a.to_bits() != e.to_bits() {
                let ulp = a.to_bits().abs_diff(e.to_bits());
                if err_mismatches < 5 {
                    eprintln!(
                        "fluxError mismatch at {i}: actual={a:?} (0x{:016x}) expected={e:?} (0x{:016x}) ulp={ulp}",
                        a.to_bits(),
                        e.to_bits()
                    );
                }
                max_err_ulp = max_err_ulp.max(ulp);
                err_mismatches += 1;
            }
        }

        assert_eq!(
            flux_mismatches, 0,
            "flux had {flux_mismatches} mismatches (max ULP: {max_flux_ulp})"
        );
        assert_eq!(
            err_mismatches, 0,
            "fluxError had {err_mismatches} mismatches (max ULP: {max_err_ulp})"
        );
    }

    #[test]
    fn test_sff_rejects_stationary_centroids() {
        assert!(estimate_arclength(&[1.0; 8], &[2.0; 8])
            .unwrap_err()
            .contains("no centroid motion"));
    }

    #[test]
    fn test_sff_spline_partition_and_limits() {
        let x: Vec<f64> = (0..64).map(|i| i as f64).collect();
        let mut columns = Vec::new();
        let count = append_dense_spline_columns(&x, None, Some(8), 3, &mut columns).unwrap();
        assert_eq!(count, 8);
        for row in 0..x.len() {
            let sum: f64 = (0..count).map(|col| columns[col * x.len() + row]).sum();
            assert!((sum - 1.0).abs() < 1e-15);
        }
        assert!(append_dense_spline_columns(
            &x,
            None,
            Some(MAX_DESIGN_COLUMNS + 1),
            3,
            &mut Vec::new()
        )
        .is_err());
    }
}
