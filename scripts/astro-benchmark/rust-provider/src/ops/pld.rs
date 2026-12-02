/*! PLD numerical stages adapted from Lightkurve, Copyright (c) 2018-2021 The Authors.
 * MIT License; see pld-LICENSE. Production notices: pld-third-party-notices.txt.
 * Sources pinned to the port's reference revision:
 * PLDCorrector:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/pldcorrector.py
 * RegressionCorrector uncertainty propagation:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/regressioncorrector.py
 * TargetPixelFile aperture masks and photometry:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/targetpixelfile.py
 */
use crate::ops::OpOutput;
use crate::protocol::{BenchmarkDataset, FloatArray, PixelFrames};
use astro_numerics::numpy_random::NumpyMt19937;
#[cfg(not(feature = "native-accelerate"))]
use astro_numerics::{factor_lu_flat, solve_lu_factors};
use astro_numerics::{
    fma, multiply_dense_column_major_flat_into, multiply_dense_column_major_into,
    multiply_dense_matrices_flat, multiply_dense_row_major_flat_rows,
    multiply_dense_row_major_flat_rows_into, multiply_dense_row_major_into,
    multiply_fortran_matrices_flat, pairwise_sum, pairwise_sum_f32, solve_dense_linear_system_flat,
};
use serde_json::{Map, Value};
use std::collections::{HashSet, VecDeque};

const NORMAL_MIN: f64 = f64::from_bits((1023u64 - 400) << 52); // 2^-400
const NORMAL_MAX: f64 = f64::from_bits((1023u64 + 400) << 52); // 2^400
const TINY_ROT: f64 = f64::from_bits((1023u64 - 484) << 52); // 2^-484
const HUGE_ROT: f64 = f64::from_bits((1023u64 + 484) << 52); // 2^484
const SAFMIN: f64 = f64::MIN_POSITIVE; // 2^-1022
const EPSILON_HALF: f64 = f64::EPSILON / 2.0; // 2^-53

#[inline(always)]
fn fround(v: f64) -> f64 {
    (v as f32) as f64
}

#[inline(always)]
fn round_if(v: f64, is_f32: bool) -> f64 {
    if is_f32 {
        fround(v)
    } else {
        v
    }
}

#[inline(always)]
fn supported_value(v: f64) -> bool {
    v.is_finite() && (v == 0.0 || (v.abs() >= NORMAL_MIN && v.abs() <= NORMAL_MAX))
}

#[inline(always)]
fn copy_sign(magnitude: f64, sign: f64) -> f64 {
    magnitude.abs().copysign(sign)
}

// ---------------------------------------------------------------------------
// Flat row-major matrix helper
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct FlatMatrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl FlatMatrix {
    #[inline]
    fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    #[inline]
    fn from_data(rows: usize, cols: usize, data: Vec<f64>) -> Self {
        debug_assert_eq!(data.len(), rows * cols);
        Self { rows, cols, data }
    }

    #[inline(always)]
    fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    #[inline(always)]
    fn set(&mut self, r: usize, c: usize, v: f64) {
        self.data[r * self.cols + c] = v;
    }

    #[inline(always)]
    fn row(&self, r: usize) -> &[f64] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }

    fn transpose(&self) -> Self {
        let mut out = vec![0.0; self.rows * self.cols];
        for r in 0..self.rows {
            let src = &self.data[r * self.cols..(r + 1) * self.cols];
            for c in 0..self.cols {
                out[c * self.rows + r] = src[c];
            }
        }
        Self {
            rows: self.cols,
            cols: self.rows,
            data: out,
        }
    }
}

// ---------------------------------------------------------------------------
// Statistics & utilities
// ---------------------------------------------------------------------------

fn median_with_buf(values: &[f64], buf: &mut Vec<f64>) -> f64 {
    buf.clear();
    for &v in values {
        if v.is_finite() {
            buf.push(v);
        }
    }
    let len = buf.len();
    if len == 0 {
        return f64::NAN;
    }
    let mid = len / 2;
    let (_, mid_val, _) = buf.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let hi = *mid_val;
    if len % 2 == 1 {
        hi
    } else {
        let mut lo = buf[0];
        for &v in &buf[1..mid] {
            if v > lo {
                lo = v;
            }
        }
        (lo + hi) / 2.0
    }
}

fn median(values: &[f64]) -> f64 {
    let mut buf = Vec::with_capacity(values.len());
    median_with_buf(values, &mut buf)
}

fn population_std_with_buf(values: &[f64], sample: &mut Vec<f64>, squares: &mut Vec<f64>) -> f64 {
    sample.clear();
    for &v in values {
        if v.is_finite() {
            sample.push(v);
        }
    }
    let len = sample.len();
    if len == 0 {
        return f64::NAN;
    }
    let center = pairwise_sum(sample) / (len as f64);
    squares.clear();
    squares.reserve(len);
    for &v in sample.iter() {
        let d = v - center;
        squares.push(d * d);
    }
    (pairwise_sum(squares) / (len as f64)).sqrt()
}

fn float32_population_std(values: &[f64]) -> f64 {
    let len = values.len();
    if len == 0 {
        return f64::NAN;
    }
    let sample: Vec<f32> = values.iter().map(|&v| v as f32).collect();
    let center = fround(pairwise_sum_f32(&sample) / (len as f64));
    let squares: Vec<f32> = sample
        .iter()
        .map(|&v| {
            let delta = fround((v as f64) - center);
            fround(delta * delta) as f32
        })
        .collect();
    fround(fround(pairwise_sum_f32(&squares) / (len as f64)).sqrt())
}

fn quantile_from_sorted_lerp(sorted: &[f64], probability: f64) -> f64 {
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

// ---------------------------------------------------------------------------
// MT19937 NumPy RandomState uniform generator
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// PCA QR, LQ, Bidiagonal factorization, Bidiagonal SVD, General SVD
// ---------------------------------------------------------------------------

#[inline]
fn pca_reflector_norm(values: &[f64]) -> f64 {
    let mut sums = [0.0_f64; 4];
    let end = values.len() - (values.len() % 4);
    let mut i = 0;
    while i < end {
        sums[0] = fma(values[i], values[i], sums[0]);
        sums[1] = fma(values[i + 1], values[i + 1], sums[1]);
        sums[2] = fma(values[i + 2], values[i + 2], sums[2]);
        sums[3] = fma(values[i + 3], values[i + 3], sums[3]);
        i += 4;
    }
    match values.len() - end {
        3 => {
            sums[0] = fma(values[end], values[end], sums[0]);
            sums[1] = fma(values[end + 1], values[end + 1], sums[1]);
            sums[3] = fma(values[end + 2], values[end + 2], sums[3]);
        }
        2 => {
            sums[2] = fma(values[end], values[end], sums[2]);
            sums[3] = fma(values[end + 1], values[end + 1], sums[3]);
        }
        1 => {
            sums[3] = fma(values[end], values[end], sums[3]);
        }
        _ => {}
    }
    ((sums[0] + sums[2]) + (sums[1] + sums[3])).sqrt()
}

#[inline]
fn pca_strided_reflector_norm(vector: &[f64]) -> f64 {
    let mut low = 0.0_f64;
    let mut high = 0.0_f64;
    for (i, &v) in vector.iter().enumerate() {
        if i % 2 != 0 {
            high = fma(v, v, high);
        } else {
            low = fma(v, v, low);
        }
    }
    (low + high).sqrt()
}

#[inline]
fn single_transpose_product_col(
    mat: &FlatMatrix,
    row_start: usize,
    col_idx: usize,
    vector: &[f64],
) -> f64 {
    let len = vector.len();
    let cols = mat.cols;
    let mut result = 0.0_f64;
    let mut start = 0usize;
    while start < len {
        let end = (start + 256).min(len);
        let blk = end - start;
        let mut low = 0.0_f64;
        let mut high = 0.0_f64;
        if blk < 4 {
            for i in start..end {
                low += mat.data[(row_start + i) * cols + col_idx] * vector[i];
            }
        } else {
            let contracted_end = end - if blk % 2 == 0 { 2 } else { 1 };
            let mut i = start;
            while i < contracted_end {
                low = fma(mat.data[(row_start + i) * cols + col_idx], vector[i], low);
                high = fma(
                    mat.data[(row_start + i + 1) * cols + col_idx],
                    vector[i + 1],
                    high,
                );
                i += 2;
            }
            if blk % 2 == 0 {
                low += mat.data[(row_start + end - 2) * cols + col_idx] * vector[end - 2];
            }
            high += mat.data[(row_start + end - 1) * cols + col_idx] * vector[end - 1];
        }
        result += low + high;
        start += 256;
    }
    result
}

fn qr_apply_reflector(
    mat: &mut FlatMatrix,
    start: usize,
    tau: f64,
    vec_buf: &mut Vec<f64>,
    work_buf: &mut Vec<f64>,
) {
    let rows = mat.rows;
    let cols = mat.cols;
    if tau == 0.0 || start + 1 == cols {
        return;
    }
    let vec_len = rows - start;
    vec_buf.clear();
    vec_buf.reserve(vec_len);
    for r in start..rows {
        vec_buf.push(mat.data[r * cols + start]);
    }
    let width = cols - (start + 1);
    work_buf.resize(width, 0.0);
    if width == 1 {
        work_buf[0] = single_transpose_product_col(mat, start, start + 1, vec_buf);
    } else {
        let row_slices: Vec<&[f64]> = (start..rows)
            .map(|r| &mat.data[r * cols + start + 1..r * cols + cols])
            .collect();
        multiply_dense_row_major_into(&row_slices, vec_buf, width, work_buf);
    }
    let neg_tau = -tau;
    for r in start..rows {
        let scaled = mat.data[r * cols + start] * neg_tau;
        let row_slice = &mut mat.data[r * cols + start + 1..r * cols + cols];
        for c in 0..width {
            row_slice[c] = fma(scaled, work_buf[c], row_slice[c]);
        }
    }
}

struct PcaQrResult {
    packed: FlatMatrix,
    orthogonal: FlatMatrix,
}

fn pca_qr_factorization(input: &FlatMatrix) -> Option<PcaQrResult> {
    let rows = input.rows;
    let cols = input.cols;
    if rows < cols || rows - cols < 64 {
        return None;
    }
    if !input.data.iter().all(|&v| supported_value(v)) {
        return None;
    }
    let mut mat = input.clone();
    let mut tau = vec![0.0_f64; cols];
    let mut tail = Vec::with_capacity(rows);
    let mut vec_buf = Vec::with_capacity(rows);
    let mut work_buf = Vec::with_capacity(cols);

    for col in 0..cols {
        tail.clear();
        for r in (col + 1)..rows {
            let v = mat.get(r, col);
            if !supported_value(v) {
                return None;
            }
            tail.push(v);
        }
        let norm = pca_reflector_norm(&tail);
        let alpha = mat.get(col, col);
        if !supported_value(alpha) {
            return None;
        }
        let mut beta = alpha;
        if norm != 0.0 {
            let large = alpha.abs().max(norm);
            let small = alpha.abs().min(norm);
            let ratio = small / large;
            let magnitude = large * (1.0 + ratio * ratio).sqrt();
            beta = if alpha < 0.0 { magnitude } else { -magnitude };
            tau[col] = (beta - alpha) / beta;
            let inverse = 1.0 / (alpha - beta);
            for r in (col + 1)..rows {
                let idx = r * cols + col;
                mat.data[idx] *= inverse;
            }
        }
        mat.set(col, col, 1.0);
        qr_apply_reflector(&mut mat, col, tau[col], &mut vec_buf, &mut work_buf);
        mat.set(col, col, beta);
    }
    let packed = mat.clone();
    for col in (0..cols).rev() {
        mat.set(col, col, 1.0);
        qr_apply_reflector(&mut mat, col, tau[col], &mut vec_buf, &mut work_buf);
        let neg_tau = -tau[col];
        for r in (col + 1)..rows {
            mat.data[r * cols + col] *= neg_tau;
        }
        mat.set(col, col, 1.0 - tau[col]);
        for r in 0..col {
            mat.set(r, col, 0.0);
        }
    }
    Some(PcaQrResult {
        packed,
        orthogonal: mat,
    })
}

/// Fallback Householder QR (thin Q) for shapes outside `pca_qr_factorization`'s exact domain.
#[cfg(not(feature = "native-accelerate"))]
fn fallback_qr_orthogonal(input: &FlatMatrix) -> FlatMatrix {
    let m = input.rows;
    let n = input.cols;
    let mut a = input.clone();
    let mut r_diag = vec![0.0_f64; n];
    for k in 0..n {
        let mut nrm = 0.0_f64;
        for i in k..m {
            nrm = nrm.hypot(a.get(i, k));
        }
        if nrm != 0.0 {
            if a.get(k, k) < 0.0 {
                nrm = -nrm;
            }
            for i in k..m {
                let v = a.get(i, k) / nrm;
                a.set(i, k, v);
            }
            let v = a.get(k, k) + 1.0;
            a.set(k, k, v);
            for j in (k + 1)..n {
                let mut s = 0.0_f64;
                for i in k..m {
                    s += a.get(i, k) * a.get(i, j);
                }
                s = -s / a.get(k, k);
                for i in k..m {
                    let v = a.get(i, j) + s * a.get(i, k);
                    a.set(i, j, v);
                }
            }
        }
        r_diag[k] = -nrm;
    }
    let mut q = FlatMatrix::zeros(m, n);
    for k in (0..n).rev() {
        q.set(k, k, 1.0);
        for j in k..n {
            if a.get(k, k) != 0.0 {
                let mut s = 0.0_f64;
                for i in k..m {
                    s += a.get(i, k) * q.get(i, j);
                }
                s = -s / a.get(k, k);
                for i in k..m {
                    let v = q.get(i, j) + s * a.get(i, k);
                    q.set(i, j, v);
                }
            }
        }
    }
    q
}

fn pca_orthogonal_matrix(input: &FlatMatrix) -> FlatMatrix {
    if let Some(qr) = pca_qr_factorization(input) {
        qr.orthogonal
    } else {
        #[cfg(feature = "native-accelerate")]
        return FlatMatrix::from_data(
            input.rows,
            input.cols,
            astro_numerics::native_accelerate::orthogonal_q(&input.data, input.rows, input.cols)
                .expect("validated native QR input"),
        );
        #[cfg(not(feature = "native-accelerate"))]
        fallback_qr_orthogonal(input)
    }
}

fn pca_generate_reflector(alpha: f64, tail: &mut [f64], contiguous: bool) -> (f64, f64) {
    let norm = if contiguous {
        pca_reflector_norm(tail)
    } else {
        pca_strided_reflector_norm(tail)
    };
    let mut beta = alpha;
    let mut tau = 0.0_f64;
    if norm != 0.0 {
        let large = alpha.abs().max(norm);
        let small = alpha.abs().min(norm);
        let ratio = small / large;
        let magnitude = large * (1.0 + ratio * ratio).sqrt();
        beta = if alpha < 0.0 { magnitude } else { -magnitude };
        tau = (beta - alpha) / beta;
        let inverse = 1.0 / (alpha - beta);
        for v in tail.iter_mut() {
            *v *= inverse;
        }
    }
    (beta, tau)
}

fn pca_apply_reflector_submatrix(
    mat: &mut FlatMatrix,
    row_off: usize,
    col_off: usize,
    sub_rows: usize,
    sub_cols: usize,
    vector_input: &[f64],
    tau: f64,
    side_left: bool,
) {
    if tau == 0.0 || sub_rows == 0 || sub_cols == 0 {
        return;
    }
    let mut last_vector = vector_input.len();
    while last_vector > 0 && vector_input[last_vector - 1] == 0.0 {
        last_vector -= 1;
    }
    let mut last_c = if side_left { sub_cols } else { sub_rows };
    let cols = mat.cols;
    if side_left {
        while last_c > 0 {
            let c = col_off + last_c - 1;
            let mut any_nz = false;
            for r in 0..last_vector {
                if mat.data[(row_off + r) * cols + c] != 0.0 {
                    any_nz = true;
                    break;
                }
            }
            if any_nz {
                break;
            }
            last_c -= 1;
        }
    } else {
        while last_c > 0 {
            let r = row_off + last_c - 1;
            let row_slice = &mat.data[r * cols + col_off..r * cols + col_off + last_vector];
            if row_slice.iter().any(|&v| v != 0.0) {
                break;
            }
            last_c -= 1;
        }
    }
    if last_vector == 0 || last_c == 0 {
        return;
    }
    let vector = &vector_input[..last_vector];
    let mut work = vec![0.0_f64; last_c];
    if side_left {
        if last_c == 1 {
            work[0] = single_transpose_product_col(mat, row_off, col_off, vector);
        } else {
            let row_slices: Vec<&[f64]> = (0..last_vector)
                .map(|r| {
                    &mat.data
                        [(row_off + r) * cols + col_off..(row_off + r) * cols + col_off + last_c]
                })
                .collect();
            multiply_dense_row_major_into(&row_slices, vector, last_c, &mut work);
        }
        let neg_tau = -tau;
        for r in 0..last_vector {
            let scaled = neg_tau * vector[r];
            let row_slice = &mut mat.data
                [(row_off + r) * cols + col_off..(row_off + r) * cols + col_off + last_c];
            for c in 0..last_c {
                row_slice[c] = fma(scaled, work[c], row_slice[c]);
            }
        }
    } else {
        let mut active_cols = vec![0.0_f64; last_vector * last_c];
        for k in 0..last_vector {
            let col_dst = &mut active_cols[k * last_c..(k + 1) * last_c];
            for r in 0..last_c {
                col_dst[r] = mat.data[(row_off + r) * cols + col_off + k];
            }
        }
        multiply_dense_column_major_flat_into(&active_cols, vector, last_c, &mut work);
        let neg_tau = -tau;
        for r in 0..last_c {
            let scaled = neg_tau * work[r];
            let row_slice = &mut mat.data
                [(row_off + r) * cols + col_off..(row_off + r) * cols + col_off + last_vector];
            for c in 0..last_vector {
                row_slice[c] = fma(scaled, vector[c], row_slice[c]);
            }
        }
    }
}

struct PcaLqResult {
    packed: FlatMatrix,
    orthogonal: FlatMatrix,
}

fn pca_lq_factorization(input: &FlatMatrix) -> Option<PcaLqResult> {
    let rows = input.rows;
    let cols = input.cols;
    if rows < 2 || rows > 25 || cols < rows || cols > 512 {
        return None;
    }
    if !input.data.iter().all(|&v| supported_value(v)) {
        return None;
    }
    let mut mat = input.clone();
    let mut tau = Vec::with_capacity(rows);
    let mut tail = Vec::with_capacity(cols);
    let mut vec_buf = Vec::with_capacity(cols);

    for i in 0..rows {
        for c in i..cols {
            if !supported_value(mat.get(i, c)) {
                return None;
            }
        }
        tail.clear();
        tail.extend_from_slice(&mat.data[i * cols + i + 1..(i + 1) * cols]);
        let (beta, t) = pca_generate_reflector(mat.get(i, i), &mut tail, false);
        tau.push(t);
        mat.set(i, i, beta);
        mat.data[i * cols + i + 1..(i + 1) * cols].copy_from_slice(&tail);
        if i + 1 < rows {
            vec_buf.clear();
            vec_buf.push(1.0);
            vec_buf.extend_from_slice(&tail);
            pca_apply_reflector_submatrix(
                &mut mat,
                i + 1,
                i,
                rows - (i + 1),
                cols - i,
                &vec_buf,
                t,
                false,
            );
        }
    }
    let packed = mat.clone();
    for i in (0..rows).rev() {
        if i < cols - 1 {
            if i < rows - 1 {
                mat.set(i, i, 1.0);
                vec_buf.clear();
                vec_buf.extend_from_slice(&mat.data[i * cols + i..(i + 1) * cols]);
                pca_apply_reflector_submatrix(
                    &mut mat,
                    i + 1,
                    i,
                    rows - (i + 1),
                    cols - i,
                    &vec_buf,
                    tau[i],
                    false,
                );
            }
            let neg_tau = -tau[i];
            for j in (i + 1)..cols {
                mat.data[i * cols + j] *= neg_tau;
            }
        }
        mat.set(i, i, 1.0 - tau[i]);
        for j in 0..i {
            mat.set(i, j, 0.0);
        }
    }
    Some(PcaLqResult {
        packed,
        orthogonal: mat,
    })
}

struct PcaBidiagonalFactorization {
    packed: FlatMatrix,
    diagonal: Vec<f64>,
    offdiagonal: Vec<f64>,
    tauq: Vec<f64>,
    taup: Vec<f64>,
}

fn pca_bidiagonal_factor(input: &FlatMatrix) -> Option<PcaBidiagonalFactorization> {
    let m = input.rows;
    let n = input.cols;
    if m < 1 || n < 1 || m > 512 || n > 512 || m.min(n) > 25 {
        return None;
    }
    if !input.data.iter().all(|&v| supported_value(v)) {
        return None;
    }
    let mut a = input.clone();
    let size = m.min(n);
    let mut diagonal = vec![0.0_f64; size];
    let mut offdiagonal = vec![0.0_f64; size.saturating_sub(1)];
    let mut tauq = vec![0.0_f64; size];
    let mut taup = vec![0.0_f64; size];
    let mut tail = Vec::with_capacity(m.max(n));
    let mut vec_buf = Vec::with_capacity(m.max(n));

    let do_reflector = |a: &mut FlatMatrix,
                        row: usize,
                        col: usize,
                        vertical: bool,
                        tail: &mut Vec<f64>|
     -> Option<f64> {
        let alpha = a.get(row, col);
        if !supported_value(alpha) {
            return None;
        }
        tail.clear();
        if vertical {
            for r in (row + 1)..m {
                let v = a.get(r, col);
                if !supported_value(v) {
                    return None;
                }
                tail.push(v);
            }
        } else {
            for c in (col + 1)..n {
                let v = a.get(row, c);
                if !supported_value(v) {
                    return None;
                }
                tail.push(v);
            }
        }
        let (beta, t) = pca_generate_reflector(alpha, tail, vertical || m == 1);
        a.set(row, col, beta);
        if vertical {
            for (i, &v) in tail.iter().enumerate() {
                a.set(row + 1 + i, col, v);
            }
        } else {
            for (i, &v) in tail.iter().enumerate() {
                a.set(row, col + 1 + i, v);
            }
        }
        Some(t)
    };

    let do_apply = |a: &mut FlatMatrix,
                    row: usize,
                    col: usize,
                    vrow: usize,
                    vcol: usize,
                    vertical: bool,
                    tau: f64,
                    vec_buf: &mut Vec<f64>| {
        vec_buf.clear();
        if vertical {
            for r in vrow..m {
                vec_buf.push(a.get(r, vcol));
            }
        } else {
            vec_buf.extend_from_slice(&a.data[vrow * n + vcol..(vrow + 1) * n]);
        }
        pca_apply_reflector_submatrix(a, row, col, m - row, n - col, vec_buf, tau, vertical);
    };

    if m >= n {
        for i in 0..size {
            let q = do_reflector(&mut a, i, i, true, &mut tail)?;
            tauq[i] = q;
            diagonal[i] = a.get(i, i);
            a.set(i, i, 1.0);
            if i < n - 1 {
                do_apply(&mut a, i, i + 1, i, i, true, tauq[i], &mut vec_buf);
            }
            a.set(i, i, diagonal[i]);
            if i < n - 1 {
                let p = do_reflector(&mut a, i, i + 1, false, &mut tail)?;
                taup[i] = p;
                offdiagonal[i] = a.get(i, i + 1);
                a.set(i, i + 1, 1.0);
                do_apply(&mut a, i + 1, i + 1, i, i + 1, false, taup[i], &mut vec_buf);
                a.set(i, i + 1, offdiagonal[i]);
            }
        }
    } else {
        for i in 0..size {
            let p = do_reflector(&mut a, i, i, false, &mut tail)?;
            taup[i] = p;
            diagonal[i] = a.get(i, i);
            a.set(i, i, 1.0);
            if i < m - 1 {
                do_apply(&mut a, i + 1, i, i, i, false, taup[i], &mut vec_buf);
            }
            a.set(i, i, diagonal[i]);
            if i < m - 1 {
                let q = do_reflector(&mut a, i + 1, i, true, &mut tail)?;
                tauq[i] = q;
                offdiagonal[i] = a.get(i + 1, i);
                a.set(i + 1, i, 1.0);
                do_apply(&mut a, i + 1, i + 1, i + 1, i, true, tauq[i], &mut vec_buf);
                a.set(i + 1, i, offdiagonal[i]);
            }
        }
    }

    Some(PcaBidiagonalFactorization {
        packed: a,
        diagonal,
        offdiagonal,
        tauq,
        taup,
    })
}

struct TriangularSvd {
    minimum_singular: f64,
    maximum_singular: f64,
    csl: f64,
    snl: f64,
    csr: f64,
    snr: f64,
}

fn pca_triangular_svd(f: f64, g: f64, h: f64) -> TriangularSvd {
    let mut ft = f;
    let mut fa = f.abs();
    let mut ht = h;
    let mut ha = h.abs();
    let mut maximum = 1usize;
    let swap = ha > fa;
    if swap {
        maximum = 3;
        std::mem::swap(&mut ft, &mut ht);
        std::mem::swap(&mut fa, &mut ha);
    }
    let gt = g;
    let ga = g.abs();
    let mut minimum_singular = 0.0_f64;
    let mut maximum_singular = 0.0_f64;
    let mut left_cosine = 0.0_f64;
    let mut right_cosine = 0.0_f64;
    let mut left_sine = 0.0_f64;
    let mut right_sine = 0.0_f64;

    if ga == 0.0 {
        minimum_singular = ha;
        maximum_singular = fa;
        left_cosine = 1.0;
        right_cosine = 1.0;
    } else {
        let mut normal = true;
        if ga > fa {
            maximum = 2;
            if fa / ga < EPSILON_HALF {
                normal = false;
                maximum_singular = ga;
                minimum_singular = if ha > 1.0 {
                    fa / (ga / ha)
                } else {
                    (fa / ga) * ha
                };
                left_cosine = 1.0;
                left_sine = ht / gt;
                right_sine = 1.0;
                right_cosine = ft / gt;
            }
        }
        if normal {
            let difference = fa - ha;
            let mut relative_difference = if difference == fa {
                1.0
            } else {
                difference / fa
            };
            let ratio = gt / ft;
            let mut rotation = 2.0 - relative_difference;
            let square = ratio * ratio;
            let sum_norm = (rotation * rotation + square).sqrt();
            let difference_norm = if relative_difference == 0.0 {
                ratio.abs()
            } else {
                fma(relative_difference, relative_difference, square).sqrt()
            };
            let average = 0.5 * (sum_norm + difference_norm);
            minimum_singular = ha / average;
            maximum_singular = fa * average;
            if square == 0.0 {
                rotation = if relative_difference == 0.0 {
                    copy_sign(2.0, ft) * copy_sign(1.0, gt)
                } else {
                    gt / copy_sign(difference, ft) + ratio / rotation
                };
            } else {
                rotation = (ratio / (sum_norm + rotation)
                    + ratio / (difference_norm + relative_difference))
                    * (1.0 + average);
            }
            relative_difference = fma(rotation, rotation, 4.0).sqrt();
            right_cosine = 2.0 / relative_difference;
            right_sine = rotation / relative_difference;
            left_cosine = fma(right_sine, ratio, right_cosine) / average;
            left_sine = ((ht / ft) * right_sine) / average;
        }
    }
    let (csl, snl, csr, snr) = if swap {
        (right_sine, right_cosine, left_sine, left_cosine)
    } else {
        (left_cosine, left_sine, right_cosine, right_sine)
    };
    let sign = if maximum == 1 {
        copy_sign(1.0, csr) * copy_sign(1.0, csl) * copy_sign(1.0, f)
    } else if maximum == 2 {
        copy_sign(1.0, snr) * copy_sign(1.0, csl) * copy_sign(1.0, g)
    } else {
        copy_sign(1.0, snr) * copy_sign(1.0, snl) * copy_sign(1.0, h)
    };
    maximum_singular = copy_sign(maximum_singular, sign);
    minimum_singular = copy_sign(
        minimum_singular,
        sign * copy_sign(1.0, f) * copy_sign(1.0, h),
    );
    TriangularSvd {
        minimum_singular,
        maximum_singular,
        csl,
        snl,
        csr,
        snr,
    }
}

#[inline]
fn pca_bidiagonal_rotation(f: f64, g: f64) -> (f64, f64, f64) {
    if g == 0.0 {
        return (1.0, 0.0, f);
    }
    if f == 0.0 {
        return (0.0, 1.0, g);
    }
    let mut fs = f;
    let mut gs = g;
    let mut scale = fs.abs().max(gs.abs());
    let mut count = 0i32;
    if scale >= HUGE_ROT {
        loop {
            count += 1;
            fs *= TINY_ROT;
            gs *= TINY_ROT;
            scale = fs.abs().max(gs.abs());
            if scale < HUGE_ROT {
                break;
            }
        }
    } else if scale <= TINY_ROT {
        loop {
            count -= 1;
            fs *= HUGE_ROT;
            gs *= HUGE_ROT;
            scale = fs.abs().max(gs.abs());
            if scale > TINY_ROT {
                break;
            }
        }
    }
    let mut r = (fs * fs + gs * gs).sqrt();
    let mut c = fs / r;
    let mut s = gs / r;
    while count > 0 {
        r *= HUGE_ROT;
        count -= 1;
    }
    while count < 0 {
        r *= TINY_ROT;
        count += 1;
    }
    if f.abs() > g.abs() && c < 0.0 {
        c = -c;
        s = -s;
        r = -r;
    }
    (c, s, r)
}

#[inline]
fn pca_triangular_singular_values(f: f64, g: f64, h: f64) -> (f64, f64) {
    let fa = f.abs();
    let ga = g.abs();
    let ha = h.abs();
    let mn = fa.min(ha);
    let mx = fa.max(ha);
    if mn == 0.0 {
        if mx == 0.0 {
            return (0.0, ga);
        }
        let hi = mx.max(ga);
        let ratio = mx.min(ga) / hi;
        return (0.0, hi * (ratio * ratio + 1.0).sqrt());
    }
    if ga < mx {
        let as_ = 1.0 + mn / mx;
        let at = (mx - mn) / mx;
        let ratio = ga / mx;
        let au = ratio * ratio;
        let c = 2.0 / (fma(as_, as_, au).sqrt() + fma(at, at, au).sqrt());
        return (mn * c, mx / c);
    }
    let au = mx / ga;
    if au == 0.0 {
        return ((mn * mx) / ga, ga);
    }
    let as_ = (1.0 + mn / mx) * au;
    let at = ((mx - mn) / mx) * au;
    let c = 1.0 / ((as_ * as_ + 1.0).sqrt() + (at * at + 1.0).sqrt());
    let small = mn * c * au;
    (small + small, ga / (c + c))
}

struct BidiagonalLayout {
    left_alignment: usize,
    left_leading_dimension: usize,
}

struct BidiagonalSvdOut {
    diagonal: Vec<f64>,
    left: FlatMatrix,
    right_transpose: FlatMatrix,
    info: usize,
}

fn identity_matrix(n: usize) -> FlatMatrix {
    let mut m = FlatMatrix::zeros(n, n);
    for i in 0..n {
        m.set(i, i, 1.0);
    }
    m
}

fn pca_bidiagonal_qr_svd(
    diagonal: &[f64],
    off_diagonal: &[f64],
    uplo_lower: bool,
    layout: &BidiagonalLayout,
) -> BidiagonalSvdOut {
    let n = diagonal.len();
    let mut d = diagonal.to_vec();
    let mut e = off_diagonal.to_vec();
    let mut u = identity_matrix(n);
    let mut vt = identity_matrix(n);
    let tolerance = 10.0_f64.max(100.0_f64.min(EPSILON_HALF.powf(-0.125))) * EPSILON_HALF;

    let apply = |mat: &mut FlatMatrix,
                 start: usize,
                 cosine: &[f64],
                 sine: &[f64],
                 side_left: bool,
                 forward: bool,
                 drot: bool| {
        let len = cosine.len();
        for step in 0..len {
            let i = if forward { step } else { len - 1 - step };
            let c = cosine[i];
            let s = sine[i];
            if c == 1.0 && s == 0.0 {
                continue;
            }
            let a = start + i;
            let b = a + 1;
            let prefix = (layout.left_alignment / 8 + layout.left_leading_dimension * a) % 2;
            let odd_tail = drot && !side_left && (n - prefix) % 2 == 1;
            if side_left {
                let row_a = a * n;
                let row_b = b * n;
                for j in 0..n {
                    let first = mat.data[row_a + j];
                    let second = mat.data[row_b + j];
                    let x = if drot {
                        fma(c, first, s * second)
                    } else {
                        fma(s, second, c * first)
                    };
                    let y = if drot {
                        fma(-s, first, c * second)
                    } else {
                        fma(c, second, -s * first)
                    };
                    mat.data[row_a + j] = x;
                    mat.data[row_b + j] = y;
                }
            } else {
                for j in 0..n {
                    let first = mat.data[j * n + a];
                    let second = mat.data[j * n + b];
                    let final_scalar = odd_tail && j == n - 1;
                    let x = if drot && final_scalar {
                        fma(c, first, s * second)
                    } else {
                        fma(s, second, c * first)
                    };
                    let y = if drot && !final_scalar {
                        fma(-s, first, c * second)
                    } else {
                        fma(c, second, -s * first)
                    };
                    mat.data[j * n + a] = x;
                    mat.data[j * n + b] = y;
                }
            }
        }
    };

    if uplo_lower {
        let mut cosine = Vec::with_capacity(n.saturating_sub(1));
        let mut sine = Vec::with_capacity(n.saturating_sub(1));
        for i in 0..n.saturating_sub(1) {
            let (c, s, r) = pca_bidiagonal_rotation(d[i], e[i]);
            d[i] = r;
            e[i] = s * d[i + 1];
            d[i + 1] *= c;
            cosine.push(c);
            sine.push(s);
        }
        apply(&mut u, 0, &cosine, &sine, false, true, false);
    }

    let mut smallest = d[0].abs();
    let mut mu = smallest;
    if smallest != 0.0 {
        for i in 1..n {
            mu = d[i].abs() * (mu / (mu + e[i - 1].abs()));
            smallest = smallest.min(mu);
            if smallest == 0.0 {
                break;
            }
        }
    }
    let nf = n as f64;
    let threshold = (tolerance * (smallest / nf.sqrt())).max(6.0 * (nf * (nf * SAFMIN)));

    let mut m = n.saturating_sub(1);
    let mut old_start: isize = -2;
    let mut old_end: isize = -2;
    let mut direction = 0usize;
    let mut iteration_remainder: isize = -1;
    let mut iteration_groups = 0usize;

    let mut cr = vec![0.0_f64; n];
    let mut sr = vec![0.0_f64; n];
    let mut cl = vec![0.0_f64; n];
    let mut sl = vec![0.0_f64; n];

    'outer: while m > 0 {
        if iteration_remainder >= n as isize {
            iteration_remainder -= n as isize;
            iteration_groups += 1;
            if iteration_groups >= 6 * n {
                let info = e.iter().filter(|&&v| v != 0.0).count();
                return BidiagonalSvdOut {
                    diagonal: d,
                    left: u,
                    right_transpose: vt,
                    info,
                };
            }
        }
        let mut maximum = d[m].abs();
        let mut split: isize = -1;
        for i in (0..m).rev() {
            if e[i].abs() <= threshold {
                split = i as isize;
                e[i] = 0.0;
                break;
            }
            maximum = maximum.max(d[i].abs()).max(e[i].abs());
        }
        if split == (m as isize) - 1 {
            m -= 1;
            continue;
        }
        let start = (split + 1) as usize;
        if start == m - 1 {
            let t = pca_triangular_svd(d[m - 1], e[m - 1], d[m]);
            d[m - 1] = t.maximum_singular;
            e[m - 1] = 0.0;
            d[m] = t.minimum_singular;
            apply(&mut vt, m - 1, &[t.csr], &[t.snr], true, true, true);
            apply(&mut u, m - 1, &[t.csl], &[t.snl], false, true, true);
            m = m.saturating_sub(2);
            continue;
        }
        if (start as isize) > old_end || (m as isize) < old_start {
            direction = if d[start].abs() >= d[m].abs() { 1 } else { 2 };
        }
        let mut minimum;
        if direction == 1 {
            if e[m - 1].abs() <= tolerance * d[m].abs() {
                e[m - 1] = 0.0;
                continue;
            }
            mu = d[start].abs();
            minimum = mu;
            for i in start..m {
                if e[i].abs() <= tolerance * mu {
                    e[i] = 0.0;
                    continue 'outer;
                }
                mu = d[i + 1].abs() * (mu / (mu + e[i].abs()));
                minimum = minimum.min(mu);
            }
        } else {
            if e[start].abs() <= tolerance * d[start].abs() {
                e[start] = 0.0;
                continue;
            }
            mu = d[m].abs();
            minimum = mu;
            for i in (start..m).rev() {
                if e[i].abs() <= tolerance * mu {
                    e[i] = 0.0;
                    continue 'outer;
                }
                mu = d[i].abs() * (mu / (mu + e[i].abs()));
                minimum = minimum.min(mu);
            }
        }
        old_start = start as isize;
        old_end = m as isize;
        let mut shift = 0.0_f64;
        if nf * tolerance * (minimum / maximum) > EPSILON_HALF.max(0.01 * tolerance) {
            let sll = if direction == 1 {
                d[start].abs()
            } else {
                d[m].abs()
            };
            shift = if direction == 1 {
                pca_triangular_singular_values(d[m - 1], e[m - 1], d[m]).0
            } else {
                pca_triangular_singular_values(d[start], e[start], d[start + 1]).0
            };
            if sll > 0.0 {
                let ratio = shift / sll;
                if ratio * ratio < EPSILON_HALF {
                    shift = 0.0;
                }
            }
        }
        let span = m - start;
        iteration_remainder += span as isize;
        if shift == 0.0 {
            let mut cs = 1.0_f64;
            let mut oldcs = 1.0_f64;
            let mut oldsn = 0.0_f64;
            let begin = if direction == 1 { start } else { m };
            let end = if direction == 1 { m } else { start };
            let step: isize = if direction == 1 { 1 } else { -1 };
            let mut i = begin;
            while i != end {
                let off = if direction == 1 { i } else { i - 1 };
                let next = (i as isize + step) as usize;
                let (c, s, r) = pca_bidiagonal_rotation(d[i] * cs, e[off]);
                cs = c;
                if i != begin {
                    e[if direction == 1 { i - 1 } else { i }] = oldsn * r;
                }
                let (t0, t1, t2) = pca_bidiagonal_rotation(oldcs * r, d[next] * s);
                oldcs = t0;
                oldsn = t1;
                d[i] = t2;
                let j = if direction == 1 {
                    i - start
                } else {
                    i - start - 1
                };
                cr[j] = cs;
                sr[j] = if direction == 1 { s } else { -s };
                cl[j] = oldcs;
                sl[j] = if direction == 1 { oldsn } else { -oldsn };
                i = next;
            }
            let finish = if direction == 1 { m } else { start };
            let h = d[finish] * cs;
            d[finish] = h * oldcs;
            e[if direction == 1 { m - 1 } else { start }] = h * oldsn;
        } else {
            let begin = if direction == 1 { start } else { m };
            let end = if direction == 1 { m } else { start };
            let step: isize = if direction == 1 { 1 } else { -1 };
            let mut f = (d[begin].abs() - shift) * (copy_sign(1.0, d[begin]) + shift / d[begin]);
            let mut g = e[if direction == 1 { start } else { m - 1 }];
            let mut i = begin;
            while i != end {
                let off = if direction == 1 { i } else { i - 1 };
                let next = (i as isize + step) as usize;
                let (cosr, sinr, r) = pca_bidiagonal_rotation(f, g);
                if i != begin {
                    e[if direction == 1 { i - 1 } else { i }] = r;
                }
                f = fma(cosr, d[i], sinr * e[off]);
                e[off] = fma(cosr, e[off], -sinr * d[i]);
                g = sinr * d[next];
                d[next] *= cosr;
                let (cosl, sinl, rr) = pca_bidiagonal_rotation(f, g);
                d[i] = rr;
                f = fma(cosl, e[off], sinl * d[next]);
                d[next] = fma(cosl, d[next], -sinl * e[off]);
                if next != end {
                    let oi = if direction == 1 { i + 1 } else { i - 2 };
                    g = sinl * e[oi];
                    e[oi] *= cosl;
                }
                let j = if direction == 1 {
                    i - start
                } else {
                    i - start - 1
                };
                cr[j] = cosr;
                sr[j] = if direction == 1 { sinr } else { -sinr };
                cl[j] = cosl;
                sl[j] = if direction == 1 { sinl } else { -sinl };
                i = next;
            }
            e[if direction == 1 { m - 1 } else { start }] = f;
        }
        let forward = direction == 1;
        if forward {
            apply(&mut vt, start, &cr[..span], &sr[..span], true, true, false);
            apply(&mut u, start, &cl[..span], &sl[..span], false, true, false);
            if e[m - 1].abs() <= threshold {
                e[m - 1] = 0.0;
            }
        } else {
            apply(&mut vt, start, &cl[..span], &sl[..span], true, false, false);
            apply(&mut u, start, &cr[..span], &sr[..span], false, false, false);
            if e[start].abs() <= threshold {
                e[start] = 0.0;
            }
        }
    }

    for i in 0..n {
        if d[i] == 0.0 {
            d[i] = 0.0;
        }
        if d[i] < 0.0 {
            d[i] = -d[i];
            for j in 0..n {
                vt.data[i * n + j] = -vt.data[i * n + j];
            }
        }
    }
    for i in 0..n.saturating_sub(1) {
        let mut index = 0usize;
        let mut minimum = d[0];
        for j in 1..(n - i) {
            if d[j] <= minimum {
                index = j;
                minimum = d[j];
            }
        }
        let last = n - 1 - i;
        if index != last {
            d[index] = d[last];
            d[last] = minimum;
            for j in 0..n {
                vt.data.swap(index * n + j, last * n + j);
            }
            for j in 0..n {
                u.data.swap(j * n + index, j * n + last);
            }
        }
    }
    BidiagonalSvdOut {
        diagonal: d,
        left: u,
        right_transpose: vt,
        info: 0,
    }
}

fn pca_small_bidiagonal_svd(
    diagonal: &[f64],
    off_diagonal: &[f64],
    uplo_lower: bool,
    layout: &BidiagonalLayout,
) -> Option<BidiagonalSvdOut> {
    let n = diagonal.len();
    if n < 1 || n > 25 || off_diagonal.len() != n - 1 {
        return None;
    }
    if (layout.left_alignment != 0 && layout.left_alignment != 8)
        || layout.left_leading_dimension < n
        || layout.left_leading_dimension > 0x7fff_ffff
    {
        return None;
    }
    for &v in diagonal.iter().chain(off_diagonal.iter()) {
        if !supported_value(v) {
            return None;
        }
    }
    if n == 1 {
        return Some(BidiagonalSvdOut {
            diagonal: vec![diagonal[0].abs()],
            left: FlatMatrix::from_data(1, 1, vec![if diagonal[0] < 0.0 { -1.0 } else { 1.0 }]),
            right_transpose: FlatMatrix::from_data(1, 1, vec![1.0]),
            info: 0,
        });
    }
    let mut d = diagonal.to_vec();
    let mut e = off_diagonal.to_vec();
    let mut cosine = Vec::new();
    let mut sine = Vec::new();
    if uplo_lower {
        cosine.reserve(n - 1);
        sine.reserve(n - 1);
        for i in 0..(n - 1) {
            let (c, s, r) = pca_bidiagonal_rotation(d[i], e[i]);
            d[i] = r;
            e[i] = s * d[i + 1];
            d[i + 1] *= c;
            cosine.push(c);
            sine.push(-s);
        }
    }
    let mut result = pca_bidiagonal_qr_svd(&d, &e, false, layout);
    let swap = |res: &mut BidiagonalSvdOut, i: usize, j: usize| {
        res.diagonal.swap(i, j);
        for col in 0..n {
            res.right_transpose.data.swap(i * n + col, j * n + col);
        }
        for row in 0..n {
            res.left.data.swap(row * n + i, row * n + j);
        }
    };
    for i in 0..n {
        let mut index = i;
        for j in (i + 1)..n {
            if result.diagonal[j] < result.diagonal[index] {
                index = j;
            }
        }
        if index != i {
            swap(&mut result, i, index);
        }
    }
    for i in 0..(n - 1) {
        let mut index = i;
        for j in (i + 1)..n {
            if result.diagonal[j] > result.diagonal[index] {
                index = j;
            }
        }
        if index != i {
            swap(&mut result, i, index);
        }
    }
    if uplo_lower {
        for i in (0..(n - 1)).rev() {
            let c = cosine[i];
            let s = sine[i];
            for j in 0..n {
                let first = result.left.data[i * n + j];
                let second = result.left.data[(i + 1) * n + j];
                result.left.data[i * n + j] = fma(s, second, c * first);
                result.left.data[(i + 1) * n + j] = fma(c, second, -s * first);
            }
        }
    }
    Some(result)
}

fn accumulate_bidiagonal_vectors(
    packed: &FlatMatrix,
    tauq: &[f64],
    taup: &[f64],
    left: &FlatMatrix,
    right_transpose: &FlatMatrix,
) -> (FlatMatrix, FlatMatrix) {
    let rows = packed.rows;
    let cols = packed.cols;
    let size = rows.min(cols);
    let upper = rows >= cols;

    let mut u = FlatMatrix::zeros(rows, size);
    for r in 0..left.rows.min(rows) {
        u.data[r * size..(r + 1) * size].copy_from_slice(left.row(r));
    }
    let mut vt = FlatMatrix::zeros(size, cols);
    for r in 0..size {
        vt.data[r * cols..r * cols + size].copy_from_slice(right_transpose.row(r));
    }

    let mut vec_buf = Vec::with_capacity(rows.max(cols));
    let q_count = if upper { size } else { size.saturating_sub(1) };
    for i in (0..q_count).rev() {
        let start = if upper { i } else { i + 1 };
        vec_buf.clear();
        vec_buf.push(1.0);
        for r in (start + 1)..rows {
            vec_buf.push(packed.get(r, i));
        }
        pca_apply_reflector_submatrix(
            &mut u,
            start,
            0,
            rows - start,
            size,
            &vec_buf,
            tauq[i],
            true,
        );
    }
    let p_count = if upper { size.saturating_sub(1) } else { size };
    for i in (0..p_count).rev() {
        let start = if upper { i + 1 } else { i };
        vec_buf.clear();
        vec_buf.push(1.0);
        vec_buf.extend_from_slice(&packed.data[i * cols + start + 1..(i + 1) * cols]);
        pca_apply_reflector_submatrix(
            &mut vt,
            0,
            start,
            size,
            cols - start,
            &vec_buf,
            taup[i],
            false,
        );
    }
    (u, vt)
}

#[inline]
fn economic_workspace(rows: usize, cols: usize, fast: bool) -> usize {
    let size = rows.min(cols);
    let bidiag_ws = 3 * size * size + 7 * size;
    if fast {
        size * size + (67 * size).max(bidiag_ws)
    } else {
        (3 * size + 32 * (rows + cols)).max(bidiag_ws)
    }
}

struct PcaSvdResult {
    left_singular_vectors: FlatMatrix,
    right_singular_vectors: FlatMatrix,
    diagonal: Vec<f64>,
}

fn pca_general_svd(input: &FlatMatrix) -> Option<PcaSvdResult> {
    let rows = input.rows;
    let cols = input.cols;
    let size = rows.min(cols);
    if size < 3 || size > 25 || rows.max(cols) > 512 {
        return None;
    }
    let threshold = (size * 11) / 6;
    let route = if rows >= cols && rows >= threshold {
        0 // qr
    } else if cols > rows && cols >= threshold {
        1 // lq
    } else {
        2 // direct
    };
    let qr = if route == 0 {
        Some(pca_qr_factorization(input)?)
    } else {
        None
    };
    let lq = if route == 1 {
        Some(pca_lq_factorization(input)?)
    } else {
        None
    };
    let triangular = if let Some(ref q) = qr {
        let mut tri = FlatMatrix::zeros(size, size);
        for r in 0..size {
            for c in r..size {
                tri.set(r, c, q.packed.get(r, c));
            }
        }
        tri
    } else if let Some(ref l) = lq {
        let mut tri = FlatMatrix::zeros(size, size);
        for r in 0..size {
            for c in 0..=r {
                tri.set(r, c, l.packed.get(r, c));
            }
        }
        tri
    } else {
        input.clone()
    };
    let factor = pca_bidiagonal_factor(&triangular)?;
    let workspace = economic_workspace(rows, cols, route != 2);
    let u_offset = workspace + rows * cols;
    let layout = BidiagonalLayout {
        left_alignment: if u_offset % 2 == 0 { 0 } else { 8 },
        left_leading_dimension: rows,
    };
    let leaf = pca_small_bidiagonal_svd(
        &factor.diagonal,
        &factor.offdiagonal,
        triangular.rows < triangular.cols,
        &layout,
    )?;
    if leaf.info != 0 {
        return None;
    }
    let (mut u, mut vt) = accumulate_bidiagonal_vectors(
        &factor.packed,
        &factor.tauq,
        &factor.taup,
        &leaf.left,
        &leaf.right_transpose,
    );
    if let Some(ref q) = qr {
        let data =
            multiply_fortran_matrices_flat(&q.orthogonal.data, &u.data, rows, size, size).ok()?;
        u = FlatMatrix::from_data(rows, size, data);
    }
    if let Some(ref l) = lq {
        let data =
            multiply_fortran_matrices_flat(&vt.data, &l.orthogonal.data, size, size, cols).ok()?;
        vt = FlatMatrix::from_data(size, cols, data);
    }
    Some(PcaSvdResult {
        left_singular_vectors: u,
        right_singular_vectors: vt.transpose(),
        diagonal: leaf.diagonal,
    })
}

fn pca_bidiagonal_svd_2x2(f: f64, g: f64, h: f64) -> ([[f64; 2]; 2], [[f64; 2]; 2], [f64; 2]) {
    let fa = f.abs();
    let ha = h.abs();
    let ga = g.abs();
    let tolerance = 10.0_f64.max(100.0_f64.min(EPSILON_HALF.powf(-0.125))) * EPSILON_HALF;
    let minimum = fa.min(ha * (fa / (fa + ga))) / 2.0_f64.sqrt();
    let threshold = (tolerance * minimum).max(24.0 * SAFMIN);
    if ga <= threshold {
        let mut left = [[1.0, 0.0], [0.0, 1.0]];
        let mut rt = [
            [copy_sign(1.0, f), copy_sign(0.0, f)],
            [copy_sign(0.0, h), copy_sign(1.0, h)],
        ];
        let mut singular = [fa, ha];
        if fa < ha {
            singular.swap(0, 1);
            left[0].swap(0, 1);
            left[1].swap(0, 1);
            rt.swap(0, 1);
        }
        return (left, rt, singular);
    }
    let t = pca_triangular_svd(f, g, h);
    let max_sign = copy_sign(1.0, t.maximum_singular);
    let min_sign = copy_sign(1.0, t.minimum_singular);
    (
        [[t.csl, -t.snl], [t.snl, t.csl]],
        [
            [t.csr * max_sign, t.snr * max_sign],
            [-t.snr * min_sign, t.csr * min_sign],
        ],
        [t.maximum_singular.abs(), t.minimum_singular.abs()],
    )
}

/// General thin SVD fallback (one-sided Jacobi on tall/square, auto-transposing wide matrices).
#[cfg(not(feature = "native-accelerate"))]
fn fallback_svd(input: &FlatMatrix) -> PcaSvdResult {
    if input.rows < input.cols {
        let t = input.transpose();
        let res = fallback_svd(&t);
        return PcaSvdResult {
            left_singular_vectors: res.right_singular_vectors,
            right_singular_vectors: res.left_singular_vectors,
            diagonal: res.diagonal,
        };
    }
    let m = input.rows;
    let n = input.cols;
    // Column-major copies for fast column dot products
    let mut a_cols: Vec<Vec<f64>> = (0..n)
        .map(|c| (0..m).map(|r| input.get(r, c)).collect())
        .collect();
    let mut v_cols: Vec<Vec<f64>> = (0..n)
        .map(|c| {
            let mut col = vec![0.0; n];
            col[c] = 1.0;
            col
        })
        .collect();

    for _sweep in 0..64 {
        let mut converged = true;
        for p in 0..n {
            for q in (p + 1)..n {
                let mut app = 0.0_f64;
                let mut aqq = 0.0_f64;
                let mut apq = 0.0_f64;
                for r in 0..m {
                    let xp = a_cols[p][r];
                    let xq = a_cols[q][r];
                    app += xp * xp;
                    aqq += xq * xq;
                    apq += xp * xq;
                }
                if apq.abs() <= f64::EPSILON * (app * aqq).sqrt() {
                    continue;
                }
                converged = false;
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                for r in 0..m {
                    let xp = a_cols[p][r];
                    let xq = a_cols[q][r];
                    a_cols[p][r] = c * xp - s * xq;
                    a_cols[q][r] = s * xp + c * xq;
                }
                for r in 0..n {
                    let vp = v_cols[p][r];
                    let vq = v_cols[q][r];
                    v_cols[p][r] = c * vp - s * vq;
                    v_cols[q][r] = s * vp + c * vq;
                }
            }
        }
        if converged {
            break;
        }
    }

    let mut norms: Vec<(usize, f64)> = (0..n)
        .map(|c| {
            let s: f64 = a_cols[c].iter().map(|&x| x * x).sum();
            (c, s.sqrt())
        })
        .collect();
    norms.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut u = FlatMatrix::zeros(m, n);
    let mut v = FlatMatrix::zeros(n, n);
    let mut diag = Vec::with_capacity(n);
    for (out_c, &(src_c, sigma)) in norms.iter().enumerate() {
        diag.push(sigma);
        if sigma > 0.0 {
            for r in 0..m {
                u.set(r, out_c, a_cols[src_c][r] / sigma);
            }
        }
        for r in 0..n {
            v.set(r, out_c, v_cols[src_c][r]);
        }
    }
    PcaSvdResult {
        left_singular_vectors: u,
        right_singular_vectors: v,
        diagonal: diag,
    }
}

fn pca_svd(input: &FlatMatrix) -> PcaSvdResult {
    if input.cols == 2 {
        if let Some(factor) = pca_qr_factorization(input) {
            let f = factor.packed.get(0, 0);
            let g = factor.packed.get(0, 1);
            let h = factor.packed.get(1, 1);
            if f.is_finite() && g.is_finite() && h.is_finite() && f != 0.0 && h != 0.0 {
                let (left, rt, singular) = pca_bidiagonal_svd_2x2(f, g, h);
                let q = &factor.orthogonal;
                let rows = input.rows;
                let mut u = FlatMatrix::zeros(rows, 2);
                let paired_end = rows - (rows % 4);
                for row in 0..rows {
                    let first = q.get(row, 0);
                    let second = q.get(row, 1);
                    for col in 0..2 {
                        let val = if row < paired_end {
                            first * left[0][col] + second * left[1][col]
                        } else {
                            fma(second, left[1][col], first * left[0][col])
                        };
                        u.set(row, col, val);
                    }
                }
                let mut v = FlatMatrix::zeros(2, 2);
                v.set(0, 0, rt[0][0]);
                v.set(1, 0, rt[0][1]);
                v.set(0, 1, rt[1][0]);
                v.set(1, 1, rt[1][1]);
                return PcaSvdResult {
                    left_singular_vectors: u,
                    right_singular_vectors: v,
                    diagonal: vec![singular[0], singular[1]],
                };
            }
        }
    }
    if let Some(general) = pca_general_svd(input) {
        return general;
    }
    #[cfg(feature = "native-accelerate")]
    {
        let (u, diagonal, vt) =
            astro_numerics::native_accelerate::thin_svd(&input.data, input.rows, input.cols)
                .expect("validated native PCA SVD input");
        let k = diagonal.len();
        return PcaSvdResult {
            left_singular_vectors: FlatMatrix::from_data(input.rows, k, u),
            right_singular_vectors: FlatMatrix::from_data(k, input.cols, vt).transpose(),
            diagonal,
        };
    }
    #[cfg(not(feature = "native-accelerate"))]
    fallback_svd(input)
}

// ---------------------------------------------------------------------------
// Randomized centered PCA (fbpca.pca(raw=False))
// ---------------------------------------------------------------------------

#[inline]
fn gemm_small_width_into(
    left: &[f64],
    right: &[f64],
    rows: usize,
    inner: usize,
    width: usize,
    out: &mut [f64],
) {
    match width {
        5 => {
            for r in 0..rows {
                let l_row = &left[r * inner..(r + 1) * inner];
                let mut a0 = 0.0_f64;
                let mut a1 = 0.0_f64;
                let mut a2 = 0.0_f64;
                let mut a3 = 0.0_f64;
                let mut a4 = 0.0_f64;
                for k in 0..inner {
                    let l = l_row[k];
                    let r_row = &right[k * 5..k * 5 + 5];
                    a0 = l.mul_add(r_row[0], a0);
                    a1 = l.mul_add(r_row[1], a1);
                    a2 = l.mul_add(r_row[2], a2);
                    a3 = l.mul_add(r_row[3], a3);
                    a4 = l.mul_add(r_row[4], a4);
                }
                let o_row = &mut out[r * 5..r * 5 + 5];
                o_row[0] = a0;
                o_row[1] = a1;
                o_row[2] = a2;
                o_row[3] = a3;
                o_row[4] = a4;
            }
        }
        6 => {
            for r in 0..rows {
                let l_row = &left[r * inner..(r + 1) * inner];
                let mut a0 = 0.0_f64;
                let mut a1 = 0.0_f64;
                let mut a2 = 0.0_f64;
                let mut a3 = 0.0_f64;
                let mut a4 = 0.0_f64;
                let mut a5 = 0.0_f64;
                for k in 0..inner {
                    let l = l_row[k];
                    let r_row = &right[k * 6..k * 6 + 6];
                    a0 = l.mul_add(r_row[0], a0);
                    a1 = l.mul_add(r_row[1], a1);
                    a2 = l.mul_add(r_row[2], a2);
                    a3 = l.mul_add(r_row[3], a3);
                    a4 = l.mul_add(r_row[4], a4);
                    a5 = l.mul_add(r_row[5], a5);
                }
                let o_row = &mut out[r * 6..r * 6 + 6];
                o_row[0] = a0;
                o_row[1] = a1;
                o_row[2] = a2;
                o_row[3] = a3;
                o_row[4] = a4;
                o_row[5] = a5;
            }
        }
        w if w <= 24 => {
            for r in 0..rows {
                let l_row = &left[r * inner..(r + 1) * inner];
                let mut acc = [0.0_f64; 24];
                for k in 0..inner {
                    let l = l_row[k];
                    let r_row = &right[k * w..(k + 1) * w];
                    for c in 0..w {
                        acc[c] = l.mul_add(r_row[c], acc[c]);
                    }
                }
                out[r * w..(r + 1) * w].copy_from_slice(&acc[..w]);
            }
        }
        _ => {
            astro_numerics::multiply_dense_matrices_flat_into(left, right, rows, inner, width, out)
                .expect("gemm dimensions must agree");
        }
    }
}

/// Computes `out = A^T * B` (`a_cols × b_cols`) where `A` is `inner × a_cols` and `B` is `inner × b_cols`,
/// accumulating along `k = 0..inner` with bit-identical FMA order to `multiply_dense_matrices_flat(A^T, B)`.
#[inline]
fn gemm_at_b_into(
    a: &[f64],
    b: &[f64],
    inner: usize,
    a_cols: usize,
    b_cols: usize,
    out: &mut [f64],
) {
    out.fill(0.0);
    for k in 0..inner {
        let a_row = &a[k * a_cols..(k + 1) * a_cols];
        let b_row = &b[k * b_cols..(k + 1) * b_cols];
        for r in 0..a_cols {
            let l = a_row[r];
            let out_row = &mut out[r * b_cols..(r + 1) * b_cols];
            for c in 0..b_cols {
                out_row[c] = l.mul_add(b_row[c], out_row[c]);
            }
        }
    }
}

fn permuted_lower_into(
    input: &FlatMatrix,
    packed: &mut Vec<f64>,
    permutation: &mut Vec<usize>,
    out: &mut FlatMatrix,
) {
    let rows = input.rows;
    let cols = input.cols;
    packed.clear();
    packed.extend_from_slice(&input.data);
    permutation.clear();
    permutation.extend(0..rows);
    for col in 0..cols {
        let mut pivot = col;
        let mut best = packed[col * cols + col].abs();
        for row in (col + 1)..rows {
            let v = packed[row * cols + col].abs();
            if v > best {
                best = v;
                pivot = row;
            }
        }
        if pivot != col {
            for c in 0..cols {
                packed.swap(col * cols + c, pivot * cols + c);
            }
            permutation.swap(col, pivot);
        }
        let diagonal = packed[col * cols + col];
        if diagonal != 0.0 {
            let reciprocal = 1.0 / diagonal;
            let use_recip = diagonal.abs() >= SAFMIN;
            for row in (col + 1)..rows {
                let idx = row * cols + col;
                packed[idx] = if use_recip {
                    packed[idx] * reciprocal
                } else {
                    packed[idx] / diagonal
                };
            }
        }
        let pivot_row_start = col * cols;
        for row in (col + 1)..rows {
            let factor = -packed[row * cols + col];
            let row_start = row * cols;
            for trailing in (col + 1)..cols {
                packed[row_start + trailing] = fma(
                    factor,
                    packed[pivot_row_start + trailing],
                    packed[row_start + trailing],
                );
            }
        }
    }
    out.rows = rows;
    out.cols = cols;
    out.data.resize(rows * cols, 0.0);
    for row in 0..rows {
        let dst = permutation[row] * cols;
        let src = row * cols;
        for col in 0..cols {
            out.data[dst + col] = if row > col {
                packed[src + col]
            } else if row == col {
                1.0
            } else {
                0.0
            };
        }
    }
}

fn randomized_pca(
    matrix: &FlatMatrix,
    center: &[f64],
    count: usize,
    rng: &mut NumpyMt19937,
) -> (FlatMatrix, Vec<f64>) {
    let rows = matrix.rows;
    let cols = matrix.cols;
    let block = count + 2;

    if (block as f64) >= (rows as f64) / 1.25 || (block as f64) >= (cols as f64) / 1.25 {
        let mut centered = matrix.clone();
        for r in 0..rows {
            let row_slice = &mut centered.data[r * cols..(r + 1) * cols];
            for c in 0..cols {
                row_slice[c] -= fma(1.0, center[c], 0.0);
            }
        }
        let factor = pca_svd(&centered);
        return (factor.left_singular_vectors, factor.diagonal);
    }

    let ones = vec![1.0_f64; rows];
    let mut mean_right = vec![0.0_f64; block];
    let mut t_ones = vec![0.0_f64; block];
    let mut t_mat = vec![0.0_f64; block * cols];
    let mut packed = Vec::with_capacity(rows.max(cols) * block);
    let mut perm = Vec::with_capacity(rows.max(cols));
    let mut work_rows = FlatMatrix::zeros(rows, block);
    let mut work_cols = FlatMatrix::zeros(cols, block);

    let apply_into = |right: &FlatMatrix, out: &mut FlatMatrix, mean_right: &mut [f64]| {
        let width = right.cols;
        out.rows = rows;
        out.cols = width;
        out.data.resize(rows * width, 0.0);
        gemm_small_width_into(&matrix.data, &right.data, rows, cols, width, &mut out.data);
        multiply_dense_column_major_flat_into(&right.data, center, width, mean_right);
        for c in 0..width {
            mean_right[c] = fma(1.0, mean_right[c], 0.0);
        }
        for r in 0..rows {
            let o_row = &mut out.data[r * width..(r + 1) * width];
            for c in 0..width {
                o_row[c] -= mean_right[c];
            }
        }
    };

    let adjoint_into =
        |right: &FlatMatrix, out: &mut FlatMatrix, t_mat: &mut [f64], t_ones: &mut [f64]| {
            let width = right.cols;
            gemm_at_b_into(&right.data, &matrix.data, rows, width, cols, t_mat);
            multiply_dense_column_major_flat_into(&right.data, &ones, width, t_ones);
            out.rows = cols;
            out.cols = width;
            out.data.resize(cols * width, 0.0);
            for r in 0..width {
                let to = t_ones[r];
                let tm_row = &t_mat[r * cols..(r + 1) * cols];
                for c in 0..cols {
                    out.data[c * width + r] = tm_row[c] - fma(to, center[c], 0.0);
                }
            }
        };

    let mut uniform = |m: usize, n: usize| -> FlatMatrix {
        let mut data = Vec::with_capacity(m * n);
        for _ in 0..(m * n) {
            data.push(rng.next_f64() * 2.0 - 1.0);
        }
        FlatMatrix::from_data(m, n, data)
    };

    if rows >= cols {
        let start = uniform(cols, block);
        let mut q = FlatMatrix::zeros(rows, block);
        let mut q_small = FlatMatrix::zeros(cols, block);
        apply_into(&start, &mut work_rows, &mut mean_right);
        permuted_lower_into(&work_rows, &mut packed, &mut perm, &mut q);
        for iteration in 0..10 {
            adjoint_into(&q, &mut work_cols, &mut t_mat, &mut t_ones);
            permuted_lower_into(&work_cols, &mut packed, &mut perm, &mut q_small);
            apply_into(&q_small, &mut work_rows, &mut mean_right);
            if iteration < 9 {
                permuted_lower_into(&work_rows, &mut packed, &mut perm, &mut q);
            } else {
                q = pca_orthogonal_matrix(&work_rows);
            }
        }
        gemm_at_b_into(&q.data, &matrix.data, rows, block, cols, &mut t_mat);
        multiply_dense_column_major_flat_into(&q.data, &ones, block, &mut t_ones);
        for r in 0..block {
            let to = t_ones[r];
            let tm_row = &mut t_mat[r * cols..(r + 1) * cols];
            for c in 0..cols {
                tm_row[c] -= fma(to, center[c], 0.0);
            }
        }
        let compressed = FlatMatrix::from_data(block, cols, t_mat);
        let factor = pca_svd(&compressed);
        let u_cols = factor.left_singular_vectors.cols;
        let mut vectors_data = vec![0.0_f64; rows * u_cols];
        gemm_small_width_into(
            &q.data,
            &factor.left_singular_vectors.data,
            rows,
            block,
            u_cols,
            &mut vectors_data,
        );
        (
            FlatMatrix::from_data(rows, u_cols, vectors_data),
            factor.diagonal,
        )
    } else {
        let start = uniform(block, rows);
        let mut sm = multiply_dense_matrices_flat(&start.data, &matrix.data, block, rows, cols)
            .expect("start * matrix dimensions");
        let s_ones = multiply_dense_row_major_flat_rows(&start.data, &ones, block);
        work_cols.rows = cols;
        work_cols.cols = block;
        work_cols.data.resize(cols * block, 0.0);
        for r in 0..block {
            let so = s_ones[r];
            let sm_row = &mut sm[r * cols..(r + 1) * cols];
            for c in 0..cols {
                work_cols.data[c * block + r] = sm_row[c] - fma(so, center[c], 0.0);
            }
        }
        let mut q = FlatMatrix::zeros(cols, block);
        let mut q_tall = FlatMatrix::zeros(rows, block);
        permuted_lower_into(&work_cols, &mut packed, &mut perm, &mut q);
        for iteration in 0..10 {
            apply_into(&q, &mut work_rows, &mut mean_right);
            permuted_lower_into(&work_rows, &mut packed, &mut perm, &mut q_tall);
            adjoint_into(&q_tall, &mut work_cols, &mut t_mat, &mut t_ones);
            if iteration < 9 {
                permuted_lower_into(&work_cols, &mut packed, &mut perm, &mut q);
            } else {
                q = pca_orthogonal_matrix(&work_cols);
            }
        }
        apply_into(&q, &mut work_rows, &mut mean_right);
        let factor = pca_svd(&work_rows);
        (factor.left_singular_vectors, factor.diagonal)
    }
}

fn principal_components(
    columns: &[Vec<f64>],
    terms: usize,
    rows: usize,
    single_precision: bool,
    rng: &mut NumpyMt19937,
    contiguous_columns: bool,
) -> Result<Vec<Vec<f64>>, String> {
    let count = terms.min(columns.len());
    if count == 0 {
        return Err(
            "PLD PCA requires at least one component and one background regressor.".to_string(),
        );
    }
    if count > rows {
        return Err("PLD PCA needs at least as many cadences as components.".to_string());
    }
    if rows.saturating_mul(columns.len()) > 8_000_000 {
        return Err(
            "This PLD design matrix exceeds the browser's 8-million-value limit.".to_string(),
        );
    }
    let cols = columns.len();
    let mut matrix = FlatMatrix::zeros(rows, cols);
    let mut center = Vec::with_capacity(cols);
    for (col_idx, column) in columns.iter().enumerate() {
        let mean = if single_precision {
            let mut sum = 0.0_f64;
            for &v in column {
                sum = fround(sum + v);
            }
            fround(sum / (rows as f64))
        } else {
            let sum = if contiguous_columns {
                pairwise_sum(column)
            } else {
                let mut s = 0.0_f64;
                for &v in column {
                    s += v;
                }
                s
            };
            sum / (rows as f64)
        };
        center.push(mean);
        for row in 0..rows {
            matrix.data[row * cols + col_idx] = column[row];
        }
    }
    let (vectors, _singular) = randomized_pca(&matrix, &center, count, rng);
    let mut out = Vec::with_capacity(count);
    for col in 0..count {
        let mut v = Vec::with_capacity(rows);
        for row in 0..rows {
            v.push(vectors.get(row, col));
        }
        out.push(v);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Spline basis columns (dense FITPACK de Boor + sparse reference)
// ---------------------------------------------------------------------------

fn create_dense_spline_columns(
    time: &[f64],
    terms: usize,
    degree: usize,
) -> Result<Vec<Vec<f64>>, String> {
    if terms < degree + 1 {
        return Err(format!(
            "PLD spline_n_knots must be at least {} for degree {}.",
            degree + 1,
            degree
        ));
    }
    let n = time.len();
    let mut sorted = time.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let min = sorted[0];
    let max = sorted[n - 1];
    if !(max > min) {
        return Err("PLD needs observations at distinct times.".to_string());
    }
    let inside = terms - degree - 1;
    let mut interior = Vec::with_capacity(inside);
    for i in 0..inside {
        let prob = (100.0 * (((i + 1) as f64) * (1.0 / ((inside + 1) as f64)))) / 100.0;
        interior.push(quantile_from_sorted_lerp(&sorted, prob));
    }
    let mut full_knots = Vec::with_capacity(terms + degree + 1);
    for _ in 0..=degree {
        full_knots.push(min);
    }
    full_knots.extend_from_slice(&interior);
    for _ in 0..=degree {
        full_knots.push(max);
    }

    let mut result: Vec<Vec<f64>> = (0..terms).map(|_| vec![0.0_f64; n]).collect();
    let mut basis = vec![0.0_f64; degree + 1];
    let mut previous = vec![0.0_f64; degree + 1];

    for row in 0..n {
        let xi = time[row];
        let mut interval = degree;
        while interval < terms - 1 && xi >= full_knots[interval + 1] {
            interval += 1;
        }
        basis.fill(0.0);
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
        for j in 0..=degree {
            result[interval - degree + j][row] = basis[j];
        }
    }
    result.push(vec![1.0_f64; n]);
    Ok(result)
}

fn create_sparse_spline_columns(
    time: &[f64],
    terms: usize,
    degree: usize,
) -> Result<Vec<Vec<f64>>, String> {
    if terms <= degree {
        return Err("PLD spline_n_knots must be greater than spline_degree.".to_string());
    }
    let n = time.len();
    let mut sorted_indices: Vec<usize> = (0..n).collect();
    sorted_indices.sort_by(|&a, &b| time[a].total_cmp(&time[b]));
    let groups = terms - degree;
    let quotient = n / groups;
    let remainder = n % groups;
    let mut internal = Vec::with_capacity(groups.saturating_sub(1));
    let mut end = 0usize;
    for group in 0..(groups - 1) {
        end += quotient + if group < remainder { 1 } else { 0 };
        let index = sorted_indices[end - 1];
        internal.push((time[index] + time[index + 1]) / 2.0);
    }
    let min = time[sorted_indices[0]];
    let max = time[sorted_indices[n - 1]];
    let mut unique = Vec::with_capacity(internal.len() + 2);
    unique.push(min);
    unique.extend_from_slice(&internal);
    unique.push(max);
    unique.sort_by(|a, b| a.total_cmp(b));
    unique.dedup();

    let mut knots = Vec::with_capacity(degree.saturating_sub(1) + unique.len() + degree);
    for _ in 0..degree.saturating_sub(1) {
        knots.push(min);
    }
    knots.extend_from_slice(&unique);
    for _ in 0..degree {
        knots.push(max);
    }

    fn knot_at(knots: &[f64], i: isize) -> f64 {
        let idx = if i < 0 {
            (knots.len() as isize + i) as usize
        } else {
            i as usize
        };
        knots[idx]
    }
    fn basis(knots: &[f64], x: f64, order: usize, i: isize) -> f64 {
        if order == 0 {
            return if x >= knot_at(knots, i) && x <= knot_at(knots, i + 1) {
                1.0
            } else {
                0.0
            };
        }
        let left = knot_at(knots, i + order as isize) - knot_at(knots, i);
        let right = knot_at(knots, i + order as isize + 1) - knot_at(knots, i + 1);
        let l = if left != 0.0 {
            ((x - knot_at(knots, i)) / left) * basis(knots, x, order - 1, i)
        } else {
            0.0
        };
        let r = if right != 0.0 {
            ((knot_at(knots, i + order as isize + 1) - x) / right)
                * basis(knots, x, order - 1, i + 1)
        } else {
            0.0
        };
        l + r
    }

    let limit = (knots.len() as isize) - (degree as isize) - 1;
    let mut result = Vec::new();
    for i in -1..limit {
        let mut column = Vec::with_capacity(n);
        let mut any_nz = false;
        for &x in time {
            let v = basis(&knots, x, degree, i);
            if v != 0.0 {
                any_nz = true;
            }
            column.push(v);
        }
        if any_nz {
            result.push(column);
        }
    }
    result.push(vec![1.0_f64; n]);
    Ok(result)
}

// ---------------------------------------------------------------------------
// Aperture masks, regressors, polynomial products
// ---------------------------------------------------------------------------

fn threshold_pld_pixels(
    image: &[f64],
    width: usize,
    height: usize,
    threshold: f64,
    closest_to_center: bool,
) -> Vec<usize> {
    let center = median(image);
    let abs_dev: Vec<f64> = image.iter().map(|&v| (v - center).abs()).collect();
    let mad = median(&abs_dev);
    let cutoff = center + 1.4826 * mad * threshold;
    let selected: Vec<bool> = image
        .iter()
        .map(|&v| (if v.is_nan() { 0.0 } else { v }) >= cutoff)
        .collect();
    if !closest_to_center {
        return selected
            .iter()
            .enumerate()
            .filter_map(|(i, &on)| if on { Some(i) } else { None })
            .collect();
    }
    let mut closest: Option<usize> = None;
    let mut distance = f64::INFINITY;
    let half_w = (width as f64) / 2.0;
    let half_h = (height as f64) / 2.0;
    for (index, &on) in selected.iter().enumerate() {
        if !on {
            continue;
        }
        let d = (((index % width) as f64) - half_w).hypot(((index / width) as f64) - half_h);
        if d < distance {
            distance = d;
            closest = Some(index);
        }
    }
    let Some(start) = closest else {
        return Vec::new();
    };
    let mut visited = vec![false; image.len()];
    visited[start] = true;
    let mut queue = VecDeque::new();
    queue.push_back(start);
    let mut result = vec![start];
    while let Some(i) = queue.pop_front() {
        let col = i % width;
        let row = i / width;
        let neighbors = [
            if col > 0 { Some(i - 1) } else { None },
            if col + 1 < width { Some(i + 1) } else { None },
            if row > 0 { Some(i - width) } else { None },
            if row + 1 < height {
                Some(i + width)
            } else {
                None
            },
        ];
        for next in neighbors.into_iter().flatten() {
            if selected[next] && !visited[next] {
                visited[next] = true;
                queue.push_back(next);
                result.push(next);
            }
        }
    }
    result.sort_unstable();
    result
}

fn median_image(frames: &PixelFrames, cadence_rows: &[u32]) -> Vec<f64> {
    let size = frames.width * frames.height;
    let is_f32 = frames.values.is_f32();
    let mut out = Vec::with_capacity(size);
    let mut col_buf = Vec::with_capacity(cadence_rows.len());
    let mut sort_buf = Vec::with_capacity(cadence_rows.len());
    match &frames.values {
        FloatArray::F32(vals) => {
            for pixel in 0..size {
                col_buf.clear();
                for &row in cadence_rows {
                    col_buf.push(vals[(row as usize) * size + pixel] as f64);
                }
                let m = median_with_buf(&col_buf, &mut sort_buf);
                out.push(round_if(m, is_f32));
            }
        }
        FloatArray::F64(vals) => {
            for pixel in 0..size {
                col_buf.clear();
                for &row in cadence_rows {
                    col_buf.push(vals[(row as usize) * size + pixel]);
                }
                out.push(median_with_buf(&col_buf, &mut sort_buf));
            }
        }
    }
    out
}

enum MaskSpec<'a> {
    All,
    Threshold,
    Background,
    Empty,
    Pipeline,
    Bools(Vec<bool>),
    Indices(Vec<usize>),
    FromValue(&'a Value),
}

fn parse_mask(
    spec: MaskSpec<'_>,
    image: &[f64],
    frames: &PixelFrames,
) -> Result<Vec<usize>, String> {
    let size = frames.width * frames.height;
    let pixels: Vec<usize> = match spec {
        MaskSpec::All => (0..size).collect(),
        MaskSpec::Threshold => threshold_pld_pixels(image, frames.width, frames.height, 3.0, true),
        MaskSpec::Background => {
            let source: HashSet<usize> =
                threshold_pld_pixels(image, frames.width, frames.height, 0.0, false)
                    .into_iter()
                    .collect();
            (0..size).filter(|i| !source.contains(i)).collect()
        }
        MaskSpec::Empty => Vec::new(),
        MaskSpec::Pipeline => {
            let v: Vec<usize> = match &frames.pipeline_mask {
                Some(pm) => pm
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &on)| if on { Some(i) } else { None })
                    .collect(),
                None => (0..size).collect(),
            };
            if v.is_empty() {
                return Err("The pipeline aperture is missing or empty.".to_string());
            }
            v
        }
        MaskSpec::Bools(mask) => {
            if mask.len() != size {
                return Err("PLD mask shape does not match the pixel image.".to_string());
            }
            mask.iter()
                .enumerate()
                .filter_map(|(i, &on)| if on { Some(i) } else { None })
                .collect()
        }
        MaskSpec::Indices(mut indices) => {
            indices.sort_unstable();
            indices.dedup();
            indices
        }
        MaskSpec::FromValue(val) => match val {
            Value::Null => (0..size).collect(),
            Value::String(s) => match s.as_str() {
                "all" => (0..size).collect(),
                "threshold" => threshold_pld_pixels(image, frames.width, frames.height, 3.0, true),
                "background" => {
                    let source: HashSet<usize> =
                        threshold_pld_pixels(image, frames.width, frames.height, 0.0, false)
                            .into_iter()
                            .collect();
                    (0..size).filter(|i| !source.contains(i)).collect()
                }
                "empty" => Vec::new(),
                "pipeline" => return parse_mask(MaskSpec::Pipeline, image, frames),
                _ => return Err("Unsupported PLD pixel mask.".to_string()),
            },
            Value::Array(arr) => {
                if arr.is_empty() {
                    Vec::new()
                } else if arr[0].is_boolean() {
                    let bools: Vec<bool> =
                        arr.iter().map(|v| v.as_bool().unwrap_or(false)).collect();
                    return parse_mask(MaskSpec::Bools(bools), image, frames);
                } else {
                    let mut indices = Vec::with_capacity(arr.len());
                    for item in arr {
                        let i = item.as_i64().ok_or_else(|| {
                            "Aperture contains an invalid pixel index.".to_string()
                        })?;
                        if i < 0 || (i as usize) >= size {
                            return Err("Aperture contains an invalid pixel index.".to_string());
                        }
                        indices.push(i as usize);
                    }
                    return parse_mask(MaskSpec::Indices(indices), image, frames);
                }
            }
            _ => return Err("Unsupported PLD pixel mask.".to_string()),
        },
    };
    if pixels.iter().any(|&i| i >= size) {
        return Err("Aperture contains an invalid pixel index.".to_string());
    }
    Ok(pixels)
}

fn read_regressors(
    frames: &PixelFrames,
    rows: &[u32],
    pixels: &[usize],
    divisor: Option<&[f64]>,
) -> Result<Vec<Vec<f64>>, String> {
    let size = frames.width * frames.height;
    let is_f32 = frames.values.is_f32();
    let n_rows = rows.len();
    let n_pix = pixels.len();
    if n_rows == 0 || n_pix == 0 {
        return Ok(Vec::new());
    }
    let mut cols: Vec<Vec<f64>> = (0..n_pix).map(|_| Vec::with_capacity(n_rows)).collect();
    let mut finite = vec![false; n_pix];
    for (i, &row) in rows.iter().enumerate() {
        let base = (row as usize) * size;
        let div = divisor.map_or(1.0, |d| d[i]);
        for (c, &pixel) in pixels.iter().enumerate() {
            let val = round_if(frames.values.get_f64(base + pixel) / div, is_f32);
            let fin = val.is_finite();
            if i == 0 {
                finite[c] = fin;
            } else if fin != finite[c] {
                return Err(
                    "PLD requires the same regressor pixels to be finite at every retained cadence."
                        .to_string(),
                );
            }
            cols[c].push(val);
        }
    }
    let mut out = Vec::with_capacity(n_pix);
    for (c, col) in cols.into_iter().enumerate() {
        if finite[c] {
            out.push(col);
        }
    }
    Ok(out)
}

fn products(columns: &[Vec<f64>], order: usize, rows: usize) -> Result<Vec<Vec<f64>>, String> {
    let mut result: Vec<Vec<f64>> = Vec::new();
    fn visit(
        columns: &[Vec<f64>],
        from: usize,
        remaining: usize,
        value: Vec<f64>,
        result: &mut Vec<Vec<f64>>,
    ) -> Result<(), String> {
        if remaining == 0 {
            result.push(value);
            return Ok(());
        }
        for i in from..columns.len() {
            if result.len() >= 2048 {
                return Err(
                    "PLD polynomial expansion exceeds the browser's 2,048-column limit."
                        .to_string(),
                );
            }
            let next: Vec<f64> = value
                .iter()
                .zip(columns[i].iter())
                .map(|(&v, &c)| v * c)
                .collect();
            visit(columns, i, remaining - 1, next, result)?;
        }
        Ok(())
    }
    visit(columns, 0, order, vec![1.0_f64; rows], &mut result)?;
    Ok(result)
}

fn preflight_design(
    rows: usize,
    knots: usize,
    order: usize,
    components: usize,
    pld_pixels: usize,
    background_pixels: usize,
) -> Result<(), String> {
    let max_columns = 2048usize;
    let max_elements = 8_000_000usize;
    let check = |columns: usize| -> Result<(), String> {
        if columns > max_columns {
            return Err("PLD fit exceeds the browser's 2,048-column limit.".to_string());
        }
        if rows.saturating_mul(columns) > max_elements {
            return Err(
                "This PLD design matrix exceeds the browser's 8-million-value limit.".to_string(),
            );
        }
        Ok(())
    };
    check(knots + 1)?;
    if rows.saturating_mul(pld_pixels.max(background_pixels)) > max_elements {
        return Err(
            "This PLD design matrix exceeds the browser's 8-million-value limit.".to_string(),
        );
    }
    let base = components.min(pld_pixels);
    let mut model_columns = knots + 1 + components.min(background_pixels);
    check(model_columns)?;
    if base == 0 {
        return Ok(());
    }
    check(model_columns + order)?;
    let mut expansion: u128 = 1;
    for power in 1..=order {
        expansion = (expansion * ((base + power - 1) as u128)) / (power as u128);
        if expansion > max_columns as u128 {
            return Err("PLD fit exceeds the browser's 2,048-column limit.".to_string());
        }
        let exp_usize = expansion as usize;
        check(exp_usize)?;
        model_columns += components.min(exp_usize);
        check(model_columns)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Regression, sigma clipping, and uncertainty propagation
// ---------------------------------------------------------------------------

fn fit_coefficients(
    design_row_major: &[f64],
    rows: usize,
    count: usize,
    flux: &[f64],
    errors: &[f64],
    mask: &[bool],
    priors: &[f64],
    single_precision_flux: bool,
    single_precision_errors: bool,
    sparse: bool,
    precision_buf: &mut Vec<f64>,
    weighted_row_buf: &mut Vec<f64>,
    weighted_flux_buf: &mut Vec<f64>,
    target_buf: &mut Vec<f64>,
) -> Result<Vec<f64>, String> {
    precision_buf.resize(count * count, 0.0);
    precision_buf.fill(0.0);
    weighted_row_buf.resize(count, 0.0);
    weighted_flux_buf.clear();
    target_buf.resize(count, 0.0);
    target_buf.fill(0.0);

    let mut selected_rows: Vec<&[f64]> = Vec::with_capacity(rows);

    for row in 0..rows {
        if !mask[row] {
            continue;
        }
        let err = errors[row];
        let variance = if single_precision_errors {
            fround(err * err)
        } else {
            err * err
        };
        let ratio = flux[row] / variance;
        let weighted_flux = if single_precision_flux && single_precision_errors {
            fround(ratio)
        } else {
            ratio
        };
        weighted_flux_buf.push(weighted_flux);
        let row_vals = &design_row_major[row * count..(row + 1) * count];
        if sparse {
            let inv_var = if single_precision_errors {
                fround(1.0 / variance)
            } else {
                1.0 / variance
            };
            for j in 0..count {
                weighted_row_buf[j] = row_vals[j] * inv_var;
                target_buf[j] = fma(row_vals[j], weighted_flux, target_buf[j]);
            }
        } else {
            selected_rows.push(row_vals);
            for j in 0..count {
                weighted_row_buf[j] = row_vals[j] / variance;
            }
        }
        for i in 0..count {
            let ci = row_vals[i];
            let p_row = &mut precision_buf[i * count..(i + 1) * count];
            for j in 0..count {
                p_row[j] = fma(ci, weighted_row_buf[j], p_row[j]);
            }
        }
    }

    if !sparse {
        multiply_dense_column_major_into(&selected_rows, weighted_flux_buf, count, target_buf);
    }

    for i in 0..count {
        precision_buf[i * count + i] += 1.0 / (priors[i] * priors[i]);
    }

    let coefficients = solve_dense_linear_system_flat(precision_buf, target_buf)
        .map_err(|e| format!("PLD linear solve failed: {e}"))?;
    if coefficients.iter().any(|v| !v.is_finite()) {
        return Err("PLD fit is not finite.".to_string());
    }
    Ok(coefficients)
}

fn sigma_clip(
    residuals: &[f64],
    sigma: f64,
    clipped: &mut [bool],
    sample_buf: &mut Vec<f64>,
    sort_buf: &mut Vec<f64>,
    std_sample_buf: &mut Vec<f64>,
    std_sq_buf: &mut Vec<f64>,
) {
    clipped.fill(false);
    for _ in 0..5 {
        sample_buf.clear();
        for (row, &val) in residuals.iter().enumerate() {
            if !clipped[row] {
                sample_buf.push(val);
            }
        }
        let center = median_with_buf(sample_buf, sort_buf);
        let limit = sigma * population_std_with_buf(sample_buf, std_sample_buf, std_sq_buf);
        let lo = center - limit;
        let hi = center + limit;
        let mut changed = false;
        for (row, &value) in residuals.iter().enumerate() {
            if !clipped[row] && (!value.is_finite() || value < lo || value > hi) {
                clipped[row] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

fn multiply_columns_sparse(
    design_row_major: &[f64],
    coefficients: &[f64],
    rows: usize,
    out: &mut [f64],
) {
    let count = coefficients.len();
    out.fill(0.0);
    for col in 0..count {
        let weight = coefficients[col];
        for row in 0..rows {
            out[row] = fma(design_row_major[row * count + col], weight, out[row]);
        }
    }
}

fn model_uncertainty(
    design_row_major: &[f64],
    coefficients: &[f64],
    precision: &[f64],
    rows: usize,
    rng: &mut NumpyMt19937,
    sparse: bool,
) -> Result<Vec<f64>, String> {
    let k = coefficients.len();
    #[cfg(feature = "native-accelerate")]
    let sampler = {
        let covariance = astro_numerics::native_accelerate::inverse(precision, k)?;
        astro_numerics::native_accelerate::MultivariateNormal::new(coefficients, &covariance)?
    };
    #[cfg(not(feature = "native-accelerate"))]
    let transform = {
        let lu = factor_lu_flat(precision, k)
            .map_err(|e| format!("PLD precision LU factorization failed: {e}"))?;
        let mut cov = FlatMatrix::zeros(k, k);
        let mut rhs = vec![0.0_f64; k];
        for j in 0..k {
            rhs.fill(0.0);
            rhs[j] = 1.0;
            let col = solve_lu_factors(&lu, &rhs)
                .map_err(|e| format!("PLD precision inversion failed: {e}"))?;
            for i in 0..k {
                cov.set(i, j, col[i]);
            }
        }
        // RandomState.multivariate_normal uses SVD, not a Cholesky factor. Its
        // standard normal stream continues after randomized PCA; resetting a second
        // RNG changes the sampled error estimate even with the same public seed.
        let svd = pca_svd(&cov);
        let mut transform = svd.right_singular_vectors;
        for j in 0..k {
            let scale = svd.diagonal[j].sqrt();
            for i in 0..k {
                transform.set(i, j, transform.get(i, j) * scale);
            }
        }
        transform
    };

    let mut samples: Vec<Vec<f64>> = (0..rows).map(|_| Vec::with_capacity(100)).collect();
    #[cfg(not(feature = "native-accelerate"))]
    let mut noise = vec![0.0_f64; k];
    let mut weights = vec![0.0_f64; k];
    let mut model = vec![0.0_f64; rows];
    for _ in 0..100 {
        #[cfg(not(feature = "native-accelerate"))]
        for v in noise.iter_mut() {
            *v = rng.next_normal();
        }
        #[cfg(feature = "native-accelerate")]
        {
            weights = sampler.sample(rng)?;
        }
        #[cfg(not(feature = "native-accelerate"))]
        for i in 0..k {
            let mut val = coefficients[i];
            for j in 0..k {
                val += transform.get(i, j) * noise[j];
            }
            weights[i] = val;
        }
        if sparse {
            multiply_columns_sparse(design_row_major, &weights, rows, &mut model);
        } else {
            multiply_dense_row_major_flat_rows_into(design_row_major, &weights, rows, &mut model);
        }
        for r in 0..rows {
            samples[r].push(model[r]);
        }
    }
    let mut out = Vec::with_capacity(rows);
    for mut s in samples {
        s.sort_by(|a, b| a.total_cmp(b));
        let center = (s[49] + s[50]) / 2.0;
        out.push(
            ((quantile_from_sorted_lerp(&s, 0.16) - center).abs()
                + (quantile_from_sorted_lerp(&s, 0.84) - center).abs())
                / 2.0,
        );
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Option parsing helpers
// ---------------------------------------------------------------------------

fn opt_usize_nullable(options: &Map<String, Value>, key: &str) -> Result<Option<usize>, String> {
    match options.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            if let Some(u) = v.as_u64() {
                Ok(Some(u as usize))
            } else if let Some(i) = v.as_i64() {
                if i >= 0 {
                    Ok(Some(i as usize))
                } else {
                    Err(
                        "PLD order, PCA, spline, clipping, or iteration settings are invalid."
                            .to_string(),
                    )
                }
            } else if let Some(f) = v.as_f64() {
                if f.is_finite() && f >= 0.0 && f.fract() == 0.0 {
                    Ok(Some(f as usize))
                } else {
                    Err(
                        "PLD order, PCA, spline, clipping, or iteration settings are invalid."
                            .to_string(),
                    )
                }
            } else {
                Err(
                    "PLD order, PCA, spline, clipping, or iteration settings are invalid."
                        .to_string(),
                )
            }
        }
    }
}

fn opt_bool_nullable(options: &Map<String, Value>, key: &str) -> Result<Option<bool>, String> {
    match options.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        _ => Err(format!("PLD option {key} must be a boolean or null.")),
    }
}

fn opt_f64(options: &Map<String, Value>, key: &str, default: f64) -> Result<f64, String> {
    match options.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v.as_f64().ok_or_else(|| {
            "PLD order, PCA, spline, clipping, or iteration settings are invalid.".to_string()
        }),
    }
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

pub fn run(dataset: &BenchmarkDataset, options: &Map<String, Value>) -> Result<OpOutput, String> {
    const ALLOWED_OPTIONS: &[&str] = &[
        "aperturePixels",
        "pld_order",
        "pca_components",
        "spline_n_knots",
        "spline_degree",
        "niters",
        "sigma",
        "pld_aperture_mask",
        "background_aperture_mask",
        "normalize_background_pixels",
        "sparse",
        "restore_trend",
        "propagate_errors",
        "random_seed",
        "cadence_mask",
    ];
    if let Some(key) = options
        .keys()
        .find(|key| !ALLOWED_OPTIONS.contains(&key.as_str()))
    {
        return Err(format!("Unsupported PLD option: {key}."));
    }
    let frames = dataset
        .pixel_frames
        .as_ref()
        .ok_or_else(|| "PLD requires a target pixel file.".to_string())?;
    let frame_errors = frames
        .errors
        .as_ref()
        .ok_or_else(|| "PLD requires pixel flux uncertainties (FLUX_ERR).".to_string())?;
    let n = dataset.time.len();
    if frames.cadence_rows.len() != n {
        return Err("Pixel rows and observation times are not aligned.".to_string());
    }

    let frame_size = frames
        .width
        .checked_mul(frames.height)
        .filter(|&size| size > 0)
        .ok_or_else(|| "Pixel frame dimensions must be positive.".to_string())?;
    if n == 0 {
        return Err("PLD has no cadences with valid flux and uncertainties.".to_string());
    }
    if frames.values.len() == 0 || frame_errors.len() != frames.values.len() {
        return Err(
            "PLD requires pixel flux values and uncertainties of matching length.".to_string(),
        );
    }
    if frames.cadence_rows.iter().any(|&row| {
        (row as usize)
            .checked_add(1)
            .and_then(|r| r.checked_mul(frame_size))
            .is_none_or(|end| end > frames.values.len())
    }) {
        return Err("Cadence row index is out of bounds for pixel cube.".to_string());
    }

    let image = median_image(frames, &frames.cadence_rows);
    let aperture = match options.get("aperturePixels") {
        None | Some(Value::Null) => {
            threshold_pld_pixels(&image, frames.width, frames.height, 3.0, true)
        }
        Some(v) => {
            let arr = v.as_array().ok_or_else(|| {
                "options.aperturePixels must be an array of integer pixel indices.".to_string()
            })?;
            let mut idx = Vec::with_capacity(arr.len());
            for item in arr {
                let i = item.as_i64().ok_or_else(|| {
                    "options.aperturePixels must be an array of integer pixel indices.".to_string()
                })?;
                if i < 0 {
                    return Err("Aperture contains an invalid pixel index.".to_string());
                }
                idx.push(i as usize);
            }
            parse_mask(MaskSpec::Indices(idx), &image, frames)?
        }
    };
    if aperture.is_empty() {
        return Err("The PLD source aperture is empty.".to_string());
    }

    let is_f32_flux = frames.values.is_f32();
    let is_f32_err = frame_errors.is_f32();

    let mut indices = Vec::with_capacity(n);
    let mut flux = Vec::with_capacity(n);
    let mut errors = Vec::with_capacity(n);
    let mut time = Vec::with_capacity(n);
    let mut rows = Vec::with_capacity(n);

    for (index, &row_u32) in frames.cadence_rows.iter().enumerate() {
        let row = row_u32 as usize;
        let offset = row * frame_size;
        let all_zero = match &frames.values {
            FloatArray::F32(v) => v[offset..offset + frame_size].iter().all(|&x| x == 0.0),
            FloatArray::F64(v) => v[offset..offset + frame_size].iter().all(|&x| x == 0.0),
        };
        if all_zero {
            continue;
        }
        let mut sum = 0.0_f64;
        let mut variance = 0.0_f64;
        let mut finite_flux = false;
        let mut finite_error = false;
        for &pixel in &aperture {
            let value = frames.values.get_f64(offset + pixel);
            let error = frame_errors.get_f64(offset + pixel);
            if !value.is_nan() {
                sum = round_if(sum + value, is_f32_flux);
                finite_flux = finite_flux || value.is_finite();
            }
            if !error.is_nan() {
                variance = round_if(variance + round_if(error * error, is_f32_err), is_f32_err);
                finite_error = finite_error || error.is_finite();
            }
        }
        if !finite_flux || !finite_error || sum.is_nan() || variance.is_nan() {
            continue;
        }
        if !sum.is_finite() || !variance.is_finite() || variance <= 0.0 {
            return Err(
                "PLD requires finite flux and positive aperture uncertainties.".to_string(),
            );
        }
        let t_val = dataset.time[index];
        if !t_val.is_finite() {
            return Err("PLD requires finite observation times.".to_string());
        }
        indices.push(index);
        flux.push(sum);
        errors.push(round_if(variance.sqrt(), is_f32_err));
        time.push(t_val);
        rows.push(row_u32);
    }

    if indices.is_empty() {
        return Err("PLD has no cadences with valid flux and uncertainties.".to_string());
    }

    let n_retained = rows.len();
    let retained_image_owned;
    let retained_image: &[f64] = if n_retained == n {
        &image
    } else {
        retained_image_owned = median_image(frames, &rows);
        &retained_image_owned
    };

    let is_k2 = dataset.mission.as_deref() == Some("K2");
    let order = opt_usize_nullable(options, "pld_order")?.unwrap_or(if is_k2 { 3 } else { 1 });
    let components =
        opt_usize_nullable(options, "pca_components")?.unwrap_or(if is_k2 { 16 } else { 3 });
    let degree = opt_usize_nullable(options, "spline_degree")?.unwrap_or(5);
    let knots = opt_usize_nullable(options, "spline_n_knots")?.unwrap_or(n_retained / 50);
    let iterations = opt_usize_nullable(options, "niters")?.unwrap_or(5);
    let sigma = opt_f64(options, "sigma", 5.0)?;
    if order < 1 || components < 1 || iterations < 1 || !(sigma > 0.0) {
        return Err(
            "PLD order, PCA, spline, clipping, or iteration settings are invalid.".to_string(),
        );
    }

    let pld_pixels = match options.get("pld_aperture_mask") {
        None | Some(Value::Null) => parse_mask(
            if is_k2 {
                MaskSpec::Threshold
            } else {
                MaskSpec::Empty
            },
            retained_image,
            frames,
        )?,
        Some(v) => parse_mask(MaskSpec::FromValue(v), retained_image, frames)?,
    };
    let background_pixels = match options.get("background_aperture_mask") {
        None => parse_mask(MaskSpec::Background, retained_image, frames)?,
        Some(Value::Null) => parse_mask(MaskSpec::All, retained_image, frames)?,
        Some(v) => parse_mask(MaskSpec::FromValue(v), retained_image, frames)?,
    };

    preflight_design(
        n_retained,
        knots,
        order,
        components,
        pld_pixels.len(),
        background_pixels.len(),
    )?;

    let normalize_background =
        opt_bool_nullable(options, "normalize_background_pixels")?.unwrap_or(is_k2);
    let sparse = opt_bool_nullable(options, "sparse")?.unwrap_or(false);
    let restore_trend = opt_bool_nullable(options, "restore_trend")?.unwrap_or(true);
    let propagate_errors = opt_bool_nullable(options, "propagate_errors")?.unwrap_or(false);
    let random_seed = match options.get("random_seed") {
        None | Some(Value::Null) => 42,
        Some(value) => value
            .as_u64()
            .filter(|seed| *seed <= u32::MAX as u64)
            .ok_or("PLD random_seed must be an integer in 0..=4294967295.")?
            as u32,
    };
    let mut pca_rng = NumpyMt19937::new(random_seed);

    let background_divisor: Option<Vec<f64>> = if normalize_background {
        let mut divs = Vec::with_capacity(n_retained);
        for &row_u32 in &rows {
            let offset = (row_u32 as usize) * frame_size;
            let mut sum = 0.0_f64;
            for &pixel in &background_pixels {
                let val = frames.values.get_f64(offset + pixel);
                sum = round_if(sum + if val.is_nan() { 0.0 } else { val }, is_f32_flux);
            }
            divs.push(sum);
        }
        Some(divs)
    } else {
        None
    };

    let bg_regs = read_regressors(
        frames,
        &rows,
        &background_pixels,
        background_divisor.as_deref(),
    )?;
    let background = principal_components(
        &bg_regs,
        components,
        n_retained,
        is_f32_flux,
        &mut pca_rng,
        false,
    )?;

    let spline = if sparse {
        create_sparse_spline_columns(&time, knots, degree)?
    } else {
        create_dense_spline_columns(&time, knots, degree)?
    };

    let mut std_s = Vec::new();
    let mut std_sq = Vec::new();
    let prior_sigma = if is_f32_flux {
        fround(float32_population_std(&flux) * 10.0)
    } else {
        population_std_with_buf(&flux, &mut std_s, &mut std_sq) * 10.0
    };
    if !(prior_sigma > 0.0) || !prior_sigma.is_finite() {
        return Err(
            "PLD needs nonzero finite flux variation to define its coefficient priors.".to_string(),
        );
    }

    let mut pixel_columns: Vec<Vec<f64>> = Vec::new();
    let mut priors: Vec<f64> = Vec::new();
    if !pld_pixels.is_empty() {
        let raw = read_regressors(frames, &rows, &pld_pixels, Some(&flux))?;
        let base = if components > 0 {
            principal_components(
                &raw,
                components,
                n_retained,
                is_f32_flux,
                &mut pca_rng,
                false,
            )?
        } else {
            raw
        };
        for power in 1..=order {
            let expanded = products(&base, power, n_retained)?;
            let denom = if components > 0 {
                components as f64
            } else {
                expanded.len() as f64
            };
            let reduced = if components > 0 {
                principal_components(&expanded, components, n_retained, false, &mut pca_rng, true)?
            } else {
                expanded
            };
            let p_val = prior_sigma / denom;
            for col in reduced {
                pixel_columns.push(col);
                priors.push(p_val);
            }
        }
    }

    let n_pixel_cols = pixel_columns.len();
    let n_bg_cols = background.len();
    let n_spline_cols = spline.len();
    let total_cols = n_pixel_cols + n_bg_cols + n_spline_cols;
    if total_cols > 2048 {
        return Err("PLD fit exceeds the browser's 2,048-column limit.".to_string());
    }
    priors.resize(total_cols, prior_sigma);

    // Pack all columns into a flat row-major matrix for fast cache-friendly regression and GEMV.
    let mut design_row_major = vec![0.0_f64; n_retained * total_cols];
    for (c, col) in pixel_columns
        .iter()
        .chain(background.iter())
        .chain(spline.iter())
        .enumerate()
    {
        for r in 0..n_retained {
            design_row_major[r * total_cols + c] = col[r];
        }
    }

    let cadence_mask: Vec<bool> = match options.get("cadence_mask") {
        None | Some(Value::Null) => vec![true; n_retained],
        Some(v) => {
            let arr = v.as_array().ok_or_else(|| {
                "PLD cadence_mask must match observation.time length.".to_string()
            })?;
            if arr.len() != n {
                return Err("PLD cadence_mask must match observation.time length.".to_string());
            }
            indices
                .iter()
                .map(|&i| match &arr[i] {
                    Value::Bool(b) => *b,
                    Value::Number(num) => num.as_f64().unwrap_or(0.0) != 0.0,
                    _ => false,
                })
                .collect()
        }
    };

    let mut outliers = vec![false; n_retained];
    let mut fit_mask = vec![false; n_retained];
    let mut clipped = vec![false; n_retained];
    let mut model = vec![0.0_f64; n_retained];
    let mut residuals = vec![0.0_f64; n_retained];
    let mut precision_buf = Vec::with_capacity(total_cols * total_cols);
    let mut weighted_row_buf = Vec::with_capacity(total_cols);
    let mut weighted_flux_buf = Vec::with_capacity(n_retained);
    let mut target_buf = Vec::with_capacity(total_cols);
    let mut sample_buf = Vec::with_capacity(n_retained);
    let mut sort_buf = Vec::with_capacity(n_retained);
    let mut std_sample_buf = Vec::with_capacity(n_retained);
    let mut std_sq_buf = Vec::with_capacity(n_retained);

    let mut coefficients = Vec::new();
    for _ in 0..iterations {
        let mut any_fit = false;
        for i in 0..n_retained {
            let on = cadence_mask[i] && !outliers[i];
            fit_mask[i] = on;
            any_fit = any_fit || on;
        }
        if !any_fit {
            return Err("No cadences remain in the PLD fit.".to_string());
        }
        coefficients = fit_coefficients(
            &design_row_major,
            n_retained,
            total_cols,
            &flux,
            &errors,
            &fit_mask,
            &priors,
            is_f32_flux,
            is_f32_err,
            sparse,
            &mut precision_buf,
            &mut weighted_row_buf,
            &mut weighted_flux_buf,
            &mut target_buf,
        )?;
        if sparse {
            multiply_columns_sparse(&design_row_major, &coefficients, n_retained, &mut model);
        } else {
            multiply_dense_row_major_flat_rows_into(
                &design_row_major,
                &coefficients,
                n_retained,
                &mut model,
            );
        }
        for i in 0..n_retained {
            residuals[i] = flux[i] - model[i];
        }
        sigma_clip(
            &residuals,
            sigma,
            &mut clipped,
            &mut sample_buf,
            &mut sort_buf,
            &mut std_sample_buf,
            &mut std_sq_buf,
        );
        for i in 0..n_retained {
            outliers[i] = outliers[i] || clipped[i];
        }
    }

    // `model` already holds the final `rawModel = multiplyColumns(columns, coefficients, rows, sparse)`!
    let model_median = median_with_buf(&model, &mut sort_buf);

    let mut corrected = vec![0.0_f64; n_retained];
    if restore_trend {
        let spline_coeffs = &coefficients[n_pixel_cols + n_bg_cols..];
        let mut spline_model = vec![0.0_f64; n_retained];
        if sparse {
            for (c, col) in spline.iter().enumerate() {
                let w = spline_coeffs[c];
                for r in 0..n_retained {
                    spline_model[r] = fma(col[r], w, spline_model[r]);
                }
            }
        } else {
            multiply_dense_column_major_into(&spline, spline_coeffs, n_retained, &mut spline_model);
        }
        let trend_median = median_with_buf(&spline_model, &mut sort_buf);
        for i in 0..n_retained {
            let m = model[i] - model_median;
            corrected[i] = flux[i] - m + (spline_model[i] - trend_median);
        }
    } else {
        for i in 0..n_retained {
            let m = model[i] - model_median;
            corrected[i] = flux[i] - m;
        }
    }

    let model_error = if propagate_errors {
        model_uncertainty(
            &design_row_major,
            &coefficients,
            &precision_buf,
            n_retained,
            &mut pca_rng,
            sparse,
        )?
    } else {
        vec![0.0_f64; n_retained]
    };

    let mut out_flux = vec![f64::NAN; n];
    let mut out_err = vec![f64::NAN; n];
    for (row, &orig_idx) in indices.iter().enumerate() {
        out_flux[orig_idx] = corrected[row];
        let e = errors[row];
        let me = model_error[row];
        out_err[orig_idx] = (round_if(e * e, is_f32_err) + me * me).sqrt();
    }

    Ok(OpOutput::LightCurve {
        flux: out_flux,
        flux_error: out_err,
        trend: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::decode_dataset;
    use std::path::PathBuf;

    #[test]
    fn statistics_preserve_float32_rounding() {
        assert_eq!(median(&[3.0, f64::NAN, 1.0, 2.0, 4.0]), 2.5);
        assert!(median(&[f64::NAN]).is_nan());
        assert_eq!(
            float32_population_std(&[1.0, 2.0, 3.0]),
            (2.0_f32 / 3.0).sqrt() as f64
        );
    }

    #[test]
    fn numpy_random_state_seed42() {
        let mut rng = NumpyMt19937::new(42);
        assert_eq!(rng.next_f64(), 0.3745401188473625);
        assert_eq!(rng.next_f64(), 0.9507143064099162);
    }

    #[test]
    fn numpy_gaussian_stream_and_cached_state_match() {
        let mut rng = NumpyMt19937::new(42);
        let expected = [
            0.4967141530112327,
            -0.13826430117118466,
            0.6476885381006925,
            1.5230298564080254,
            -0.23415337472333597,
            -0.23413695694918055,
        ];
        for value in expected {
            assert_eq!(rng.next_normal(), value);
        }
    }

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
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
            .expect("validation field must be array")
            .iter()
            .map(|item| match item {
                Value::Number(n) => n.as_f64().unwrap(),
                Value::String(s) => match s.as_str() {
                    "NaN" => f64::NAN,
                    "+Infinity" => f64::INFINITY,
                    "-Infinity" => f64::NEG_INFINITY,
                    "-0" => -0.0,
                    other => panic!("unexpected validation string: {other}"),
                },
                other => panic!("unexpected validation item: {other}"),
            })
            .collect()
    }

    fn assert_exact_bits(label: &str, actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        let mut mismatches = 0usize;
        let mut max_ulp: u64 = 0;
        let mut first_msg = String::new();
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            if a.is_nan() && e.is_nan() {
                continue;
            }
            if a.to_bits() != e.to_bits() {
                let ulp = a.to_bits().abs_diff(e.to_bits());
                if ulp > max_ulp {
                    max_ulp = ulp;
                }
                if mismatches == 0 {
                    first_msg = format!(
                        "{label}[{i}]: actual={a:.17e} (0x{:016x}) expected={e:.17e} (0x{:016x}) ulp={ulp}",
                        a.to_bits(),
                        e.to_bits()
                    );
                }
                mismatches += 1;
            }
        }
        assert_eq!(
            mismatches, 0,
            "{label}: {mismatches} bitwise mismatches (max_ulp={max_ulp}); first: {first_msg}"
        );
    }

    #[test]
    #[ignore = "requires prepared datasets and policy-verified.json; run explicitly for real-data parity"]
    fn test_pld_exact_parity() {
        let root = repo_root();
        let policy_path = root.join(".cache/astro-benchmark/runs/policy-verified.json");
        let policy_str = std::fs::read_to_string(&policy_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", policy_path.display()));
        let policy: Value = serde_json::from_str(&policy_str).expect("parse policy-verified.json");
        let results = policy["results"].as_array().expect("results array");

        let cases = [
            (
                "pld-kepler-default",
                "kepler-pixels-473.json",
                serde_json::json!({ "random_seed": 42 }),
            ),
            (
                "pld-k2-order1-pca4",
                "k2-pixels-512.json",
                serde_json::json!({ "pld_order": 1, "pca_components": 4, "random_seed": 42 }),
            ),
        ];

        for (case_id, dataset_file, opts_val) in &cases {
            let ds_path = root
                .join(".cache/astro-benchmark/datasets")
                .join(dataset_file);
            let ds_str = std::fs::read_to_string(&ds_path)
                .unwrap_or_else(|e| panic!("failed to read {}: {e}", ds_path.display()));
            let ds_val: Value = serde_json::from_str(&ds_str).expect("parse dataset");
            let dataset = decode_dataset(&ds_val).expect("decode dataset");
            let options = opts_val.as_object().unwrap();

            let lk_entry = results
                .iter()
                .find(|r| {
                    r["caseId"].as_str() == Some(*case_id)
                        && r["provider"]["id"].as_str() == Some("lightkurve")
                })
                .unwrap_or_else(|| panic!("missing lightkurve result for {case_id}"));
            let expected_flux =
                decode_validation_vec(&lk_entry["validationOutput"]["fields"]["flux"]);
            let expected_err =
                decode_validation_vec(&lk_entry["validationOutput"]["fields"]["fluxError"]);

            let out = run(&dataset, options).unwrap_or_else(|e| panic!("{case_id} failed: {e}"));
            let (flux, flux_error) = match out {
                OpOutput::LightCurve {
                    flux, flux_error, ..
                } => (flux, flux_error),
                _ => panic!("expected LightCurve output"),
            };

            assert_exact_bits(&format!("{case_id}.flux"), &flux, &expected_flux);
            assert_exact_bits(&format!("{case_id}.fluxError"), &flux_error, &expected_err);
        }
    }
}
