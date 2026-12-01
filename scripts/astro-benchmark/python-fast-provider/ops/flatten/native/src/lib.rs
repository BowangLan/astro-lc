// Adapted from Lightkurve gap-aware flattening (MIT); SciPy interpolation (BSD-3-Clause).
// https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/lightcurve.py
// https://github.com/scipy/scipy/blob/e4e854eaa8f18d807cd3496028e257e36caa93cc/scipy/interpolate/_interpolate.py
// Upstream license texts: ../...
//! Fast PyO3 Rust port of flatten_core.flatten_lightcurve_core.

use std::cmp::Ordering;

use pyo3::exceptions::PyValueError;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

const MAX_DEG_P1: usize = 6;
const SLIDING_BLOCK: usize = 256;

#[inline]
fn extract_f64_vec(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let py = obj.py();
    if obj.is_instance_of::<PyList>() {
        unsafe {
            let ptr = obj.as_ptr();
            let len = ffi::PyList_Size(ptr);
            if len < 0 {
                return Err(PyErr::fetch(py));
            }
            let n = len as usize;
            let mut out = Vec::with_capacity(n);
            for i in 0..len {
                let item = ffi::PyList_GetItem(ptr, i);
                if item.is_null() {
                    return Err(PyErr::fetch(py));
                }
                let val = ffi::PyFloat_AsDouble(item);
                if val == -1.0 && !ffi::PyErr_Occurred().is_null() {
                    return Err(PyErr::fetch(py));
                }
                out.push(val);
            }
            return Ok(out);
        }
    }
    obj.extract::<Vec<f64>>()
}

#[inline]
fn slice_to_pylist<'py>(py: Python<'py>, data: &[f64]) -> PyResult<Bound<'py, PyList>> {
    unsafe {
        let n = data.len() as ffi::Py_ssize_t;
        let list_ptr = ffi::PyList_New(n);
        if list_ptr.is_null() {
            return Err(PyErr::fetch(py));
        }
        for (i, &val) in data.iter().enumerate() {
            let item = ffi::PyFloat_FromDouble(val);
            if item.is_null() {
                ffi::Py_DECREF(list_ptr);
                return Err(PyErr::fetch(py));
            }
            if ffi::PyList_SetItem(list_ptr, i as ffi::Py_ssize_t, item) < 0 {
                ffi::Py_DECREF(list_ptr);
                return Err(PyErr::fetch(py));
            }
        }
        Ok(Bound::from_owned_ptr(py, list_ptr).cast_into_unchecked::<PyList>())
    }
}

#[inline]
fn div_to_pylist<'py>(py: Python<'py>, num: &[f64], den: &[f64]) -> PyResult<Bound<'py, PyList>> {
    unsafe {
        let n = num.len() as ffi::Py_ssize_t;
        let list_ptr = ffi::PyList_New(n);
        if list_ptr.is_null() {
            return Err(PyErr::fetch(py));
        }
        for i in 0..num.len() {
            let item = ffi::PyFloat_FromDouble(num[i] / den[i]);
            if item.is_null() {
                ffi::Py_DECREF(list_ptr);
                return Err(PyErr::fetch(py));
            }
            if ffi::PyList_SetItem(list_ptr, i as ffi::Py_ssize_t, item) < 0 {
                ffi::Py_DECREF(list_ptr);
                return Err(PyErr::fetch(py));
            }
        }
        Ok(Bound::from_owned_ptr(py, list_ptr).cast_into_unchecked::<PyList>())
    }
}

#[inline]
fn median_in_place(buf: &mut [f64]) -> f64 {
    let n = buf.len();
    if n == 0 {
        return f64::NAN;
    }
    let mid = n / 2;
    let (left, pivot, _) = buf.select_nth_unstable_by(mid, f64::total_cmp);
    if n & 1 == 1 {
        *pivot
    } else {
        let mut left_max = left[0];
        for &v in &left[1..] {
            if v.total_cmp(&left_max) == Ordering::Greater {
                left_max = v;
            }
        }
        (left_max + *pivot) * 0.5
    }
}

#[inline]
fn solve_linear(
    matrix: &[[f64; MAX_DEG_P1]; MAX_DEG_P1],
    vector: &[f64; MAX_DEG_P1],
    n: usize,
) -> Option<[f64; MAX_DEG_P1]> {
    let mut rows = [[0.0f64; MAX_DEG_P1 + 1]; MAX_DEG_P1];
    for i in 0..n {
        for j in 0..n {
            rows[i][j] = matrix[i][j];
        }
        rows[i][n] = vector[i];
    }

    for col in 0..n {
        let mut pivot = col;
        let mut max_abs = rows[col][col].abs();
        for row in (col + 1)..n {
            let val = rows[row][col].abs();
            if val > max_abs {
                max_abs = val;
                pivot = row;
            }
        }
        if max_abs < 1e-14 {
            return None;
        }
        if pivot != col {
            rows.swap(col, pivot);
        }
        let scale = rows[col][col];
        for j in col..=n {
            rows[col][j] /= scale;
        }
        let pivot_row = rows[col];
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = rows[row][col];
            for j in col..=n {
                rows[row][j] -= factor * pivot_row[j];
            }
        }
    }

    let mut out = [0.0f64; MAX_DEG_P1];
    for i in 0..n {
        out[i] = rows[i][n];
    }
    Some(out)
}

#[inline]
fn convolve_interior_direct(
    row_flux: &[f64],
    center_coeff: &[f64],
    fitted: &mut [f64],
    seg_start: usize,
    end: usize,
    half: usize,
    window: usize,
) {
    let mut j = seg_start + half;
    let j_end = end - half;

    while j + 8 <= j_end {
        let start = j - half;
        let mut acc = [0.0f64; 8];
        let flux_slice = &row_flux[start..start + window + 7];
        for k in 0..window {
            let ck = center_coeff[k];
            let f = &flux_slice[k..k + 8];
            acc[0] += ck * f[0];
            acc[1] += ck * f[1];
            acc[2] += ck * f[2];
            acc[3] += ck * f[3];
            acc[4] += ck * f[4];
            acc[5] += ck * f[5];
            acc[6] += ck * f[6];
            acc[7] += ck * f[7];
        }
        fitted[j..j + 8].copy_from_slice(&acc);
        j += 8;
    }

    while j + 4 <= j_end {
        let start = j - half;
        let mut acc = [0.0f64; 4];
        let flux_slice = &row_flux[start..start + window + 3];
        for k in 0..window {
            let ck = center_coeff[k];
            let f = &flux_slice[k..k + 4];
            acc[0] += ck * f[0];
            acc[1] += ck * f[1];
            acc[2] += ck * f[2];
            acc[3] += ck * f[3];
        }
        fitted[j..j + 4].copy_from_slice(&acc);
        j += 4;
    }

    while j < j_end {
        let start = j - half;
        let flux_slice = &row_flux[start..start + window];
        let mut val = 0.0f64;
        for k in 0..window {
            val += center_coeff[k] * flux_slice[k];
        }
        fitted[j] = val;
        j += 1;
    }
}

/// O(N) block-reset shifted sliding-moment Savitzky-Golay filter for degree 0..=3.
/// Exact mathematically to center_coeff convolution, with periodic block resets every
/// SLIDING_BLOCK samples and dynamic-range guard so elementwise relative error stays <1e-14.
#[inline]
fn convolve_interior(
    row_flux: &[f64],
    center_coeff: &[f64],
    center_proj: &[f64; MAX_DEG_P1],
    scale: f64,
    polyorder: usize,
    fitted: &mut [f64],
    seg_start: usize,
    end: usize,
    half: usize,
    window: usize,
) {
    let j_start = seg_start + half;
    let j_end = end - half;
    if j_start >= j_end {
        return;
    }

    // Use O(N) sliding moments when window is large enough and segment is well-conditioned.
    if window >= 21 && polyorder <= 3 {
        let seg = &row_flux[seg_start..end];
        let mut seg_min = seg[0];
        let mut seg_max = seg[0];
        let mut seg_min_abs = seg[0].abs();
        for &v in &seg[1..] {
            if v < seg_min {
                seg_min = v;
            }
            if v > seg_max {
                seg_max = v;
            }
            let av = v.abs();
            if av < seg_min_abs {
                seg_min_abs = av;
            }
        }
        let span = seg_max - seg_min;
        if seg_min_abs > 0.0 && span.is_finite() && span <= 100.0 * seg_min_abs {
            if polyorder <= 1 {
                let alpha0 = center_proj[0];
                let mut j0 = j_start;
                while j0 < j_end {
                    let j1 = (j0 + SLIDING_BLOCK).min(j_end);
                    let y_ref = row_flux[j0];
                    let w_slice = &row_flux[j0 - half..j0 - half + window];
                    let mut s0 = 0.0f64;
                    for &v in w_slice {
                        s0 += v - y_ref;
                    }
                    fitted[j0] = y_ref + alpha0 * s0;
                    for j in j0..(j1 - 1) {
                        let z_out = row_flux[j - half] - y_ref;
                        let z_in = row_flux[j + half + 1] - y_ref;
                        s0 = (s0 - z_out) + z_in;
                        fitted[j + 1] = y_ref + alpha0 * s0;
                    }
                    j0 = j1;
                }
                return;
            } else {
                // polyorder == 2 or 3: center kernel is alpha0 + alpha2 * r^2
                let alpha0 = center_proj[0];
                let alpha2 = center_proj[2] / (scale * scale);
                let h_f = half as f64;
                let h2_f = h_f * h_f;
                let mut j0 = j_start;
                while j0 < j_end {
                    let j1 = (j0 + SLIDING_BLOCK).min(j_end);
                    let y_ref = row_flux[j0];
                    let w_slice = &row_flux[j0 - half..j0 - half + window];
                    let mut s0 = 0.0f64;
                    let mut s1 = 0.0f64;
                    let mut s2 = 0.0f64;
                    let mut r = -h_f;
                    for &v in w_slice {
                        let z = v - y_ref;
                        s0 += z;
                        s1 += r * z;
                        s2 += (r * r) * z;
                        r += 1.0;
                    }
                    fitted[j0] = y_ref + alpha0 * s0 + alpha2 * s2;
                    for j in j0..(j1 - 1) {
                        let z_out = row_flux[j - half] - y_ref;
                        let z_in = row_flux[j + half + 1] - y_ref;
                        let t0 = s0 - z_out;
                        let u1 = s1 + h_f * z_out;
                        let u2 = s2 - h2_f * z_out;
                        s0 = t0 + z_in;
                        s1 = u1 - t0 + h_f * z_in;
                        s2 = u2 - 2.0 * u1 + t0 + h2_f * z_in;
                        fitted[j + 1] = y_ref + alpha0 * s0 + alpha2 * s2;
                    }
                    j0 = j1;
                }
                return;
            }
        }
    }

    convolve_interior_direct(row_flux, center_coeff, fitted, seg_start, end, half, window);
}

#[pyfunction]
fn flatten_lightcurve_core<'py>(
    py: Python<'py>,
    time: &Bound<'py, PyAny>,
    flux: &Bound<'py, PyAny>,
    flux_error: &Bound<'py, PyAny>,
    window_length: i64,
    polyorder: i64,
    break_tolerance: i64,
    iterations: i64,
    sigma: f64,
) -> PyResult<Bound<'py, PyTuple>> {
    if window_length < 3 || window_length % 2 != 1 || window_length > 1001 {
        return Err(PyValueError::new_err(
            "Flatten window must be an odd integer between 3 and 1001 cadences.",
        ));
    }
    if polyorder < 0 || polyorder >= window_length || polyorder > 5 {
        return Err(PyValueError::new_err(
            "Flatten polynomial order must be between 0 and 5 and below the window length.",
        ));
    }
    if iterations < 1 || iterations > 20 {
        return Err(PyValueError::new_err(
            "Flatten iterations must be an integer between 1 and 20.",
        ));
    }
    if !sigma.is_finite() || sigma <= 0.0 {
        return Err(PyValueError::new_err(
            "Flatten sigma must be finite and positive.",
        ));
    }
    if break_tolerance < 0 {
        return Err(PyValueError::new_err(
            "Flatten gap tolerance must be finite and positive, or 0 to disable.",
        ));
    }

    let time = extract_f64_vec(time)?;
    let flux = extract_f64_vec(flux)?;
    let flux_error = extract_f64_vec(flux_error)?;

    let n = time.len();
    let has_err = !flux_error.is_empty();
    if flux.len() != n || (has_err && flux_error.len() != n) {
        return Err(PyValueError::new_err(
            "Flux columns must have matching lengths.",
        ));
    }

    for i in 0..n {
        let ti = time[i];
        if !ti.is_finite() || (i > 0 && ti < time[i - 1]) {
            return Err(PyValueError::new_err(
                "Flattening requires finite timestamps sorted in ascending order.",
            ));
        }
    }

    if n == 0 {
        let e0 = slice_to_pylist(py, &[])?;
        let e1 = slice_to_pylist(py, &[])?;
        let e2 = slice_to_pylist(py, &[])?;
        return PyTuple::new(py, [e0, e1, e2]);
    }

    let mut finite = Vec::with_capacity(n);
    for &v in &flux {
        if v.is_finite() {
            finite.push(v);
        }
    }
    if finite.is_empty() {
        return Err(PyValueError::new_err(
            "No finite samples remain for flattening.",
        ));
    }

    let inv_nf = 1.0 / (finite.len() as f64);
    let mut global_mean = 0.0f64;
    for &v in &finite {
        global_mean += v * inv_nf;
    }
    let mut global_var = 0.0f64;
    for &v in &finite {
        let d = v - global_mean;
        global_var += d * d * inv_nf;
    }
    let global_std = global_var.sqrt();
    let global_center = median_in_place(&mut finite);

    let global_limit = sigma * global_std;
    let mut kept = Vec::with_capacity(n);
    for &v in &flux {
        kept.push(u8::from(
            v.is_finite() && (v - global_center).abs() <= global_limit,
        ));
    }

    let window = window_length as usize;
    let half = (window - 1) / 2;
    let degree = polyorder as usize;
    let deg_p1 = degree + 1;
    let bt = if break_tolerance == 0 {
        f64::NAN
    } else {
        break_tolerance as f64
    };
    let center = ((window - 1) as f64) * 0.5;
    let scale = if center > 1.0 { center } else { 1.0 };

    // Precompute scaled Vandermonde basis, normal matrix, and center Savitzky-Golay kernel.
    let mut basis = vec![[0.0f64; MAX_DEG_P1]; window];
    for j in 0..window {
        let u = ((j as f64) - center) / scale;
        basis[j][0] = 1.0;
        let mut p = 1.0f64;
        for k in 1..deg_p1 {
            p *= u;
            basis[j][k] = p;
        }
    }

    let mut normal = [[0.0f64; MAX_DEG_P1]; MAX_DEG_P1];
    for row_b in &basis {
        for r in 0..deg_p1 {
            let br = row_b[r];
            for c in 0..deg_p1 {
                normal[r][c] += br * row_b[c];
            }
        }
    }

    let mut eval_center = [0.0f64; MAX_DEG_P1];
    eval_center[0] = 1.0;
    let center_proj = solve_linear(&normal, &eval_center, deg_p1)
        .ok_or_else(|| PyValueError::new_err("Could not fit the flattening polynomial."))?;

    let mut center_coeff = Vec::with_capacity(window);
    for row_b in &basis {
        let mut s = 0.0f64;
        for k in 0..deg_p1 {
            s += row_b[k] * center_proj[k];
        }
        center_coeff.push(s);
    }

    let mut trend = vec![0.0f64; n];
    let mut rows = Vec::with_capacity(n);
    let mut row_time = Vec::with_capacity(n);
    let mut row_flux = Vec::with_capacity(n);
    let mut scratch = Vec::with_capacity(n);
    let mut fitted = vec![0.0f64; n];
    let mut residuals = Vec::with_capacity(n);
    let mut anchors = Vec::with_capacity(n);

    for _ in 0..iterations {
        rows.clear();
        row_time.clear();
        row_flux.clear();
        for i in 0..n {
            if kept[i] != 0 {
                rows.push(i);
                row_time.push(time[i]);
                row_flux.push(flux[i]);
            }
        }
        let m = rows.len();
        if m == 0 {
            return Err(PyValueError::new_err(
                "No finite samples remain for flattening.",
            ));
        }

        let gap_limit = if m > 1 && !bt.is_nan() {
            scratch.clear();
            for i in 0..(m - 1) {
                scratch.push(row_time[i + 1] - row_time[i]);
            }
            bt * median_in_place(&mut scratch)
        } else {
            f64::NAN
        };

        let mut seg_start = 0usize;
        for end in 1..=m {
            if end < m && !(row_time[end] - row_time[end - 1] > gap_limit) {
                continue;
            }
            let size = end - seg_start;
            if size < window || (size as f64) < bt {
                scratch.clear();
                scratch.extend_from_slice(&row_flux[seg_start..end]);
                let baseline = median_in_place(&mut scratch);
                fitted[seg_start..end].fill(baseline);
            } else {
                // Left boundary: single polynomial fit over [seg_start, seg_start + window)
                let mut rhs_left = [0.0f64; MAX_DEG_P1];
                let left_flux = &row_flux[seg_start..seg_start + window];
                for k in 0..window {
                    let yk = left_flux[k];
                    let bk = &basis[k];
                    for d in 0..deg_p1 {
                        rhs_left[d] += bk[d] * yk;
                    }
                }
                let poly_left = solve_linear(&normal, &rhs_left, deg_p1).ok_or_else(|| {
                    PyValueError::new_err("Could not fit the flattening polynomial.")
                })?;
                for offset in 0..half {
                    let bo = &basis[offset];
                    let mut val = 0.0f64;
                    for d in 0..deg_p1 {
                        val += bo[d] * poly_left[d];
                    }
                    fitted[seg_start + offset] = val;
                }

                // Interior: O(N) sliding-moment or SIMD direct Savitzky-Golay convolution
                convolve_interior(
                    &row_flux,
                    &center_coeff,
                    &center_proj,
                    scale,
                    degree,
                    &mut fitted,
                    seg_start,
                    end,
                    half,
                    window,
                );

                // Right boundary: single polynomial fit over [end - window, end)
                let r_start = end - window;
                let mut rhs_right = [0.0f64; MAX_DEG_P1];
                let right_flux = &row_flux[r_start..end];
                for k in 0..window {
                    let yk = right_flux[k];
                    let bk = &basis[k];
                    for d in 0..deg_p1 {
                        rhs_right[d] += bk[d] * yk;
                    }
                }
                let poly_right = solve_linear(&normal, &rhs_right, deg_p1).ok_or_else(|| {
                    PyValueError::new_err("Could not fit the flattening polynomial.")
                })?;
                for offset in (window - half)..window {
                    let bo = &basis[offset];
                    let mut val = 0.0f64;
                    for d in 0..deg_p1 {
                        val += bo[d] * poly_right[d];
                    }
                    fitted[r_start + offset] = val;
                }
            }
            seg_start = end;
        }

        residuals.clear();
        let inv_m = 1.0 / (m as f64);
        let mut res_mean = 0.0f64;
        for j in 0..m {
            let r = row_flux[j] - fitted[j];
            residuals.push(r);
            res_mean += r * inv_m;
        }
        let mut res_var = 0.0f64;
        for &r in &residuals {
            let d = r - res_mean;
            res_var += d * d * inv_m;
        }
        let res_std = res_var.sqrt();
        let clip_limit = sigma * res_std + 1e-14;

        anchors.clear();
        let mut changed = false;
        for j in 0..m {
            if residuals[j].abs() < clip_limit {
                anchors.push(j);
            } else {
                kept[rows[j]] = 0;
                changed = true;
            }
        }

        let n_anchors = anchors.len();
        if n_anchors == 0 {
            return Err(PyValueError::new_err(
                "No usable trend samples remain after flattening sigma clipping.",
            ));
        }

        if n_anchors == 1 {
            trend.fill(fitted[anchors[0]]);
        } else {
            let mut right = 1usize;
            let last_anchor = n_anchors - 1;
            for i in 0..n {
                let ti = time[i];
                while right < last_anchor && row_time[anchors[right]] < ti {
                    right += 1;
                }
                let left_anchor = anchors[right - 1];
                let right_anchor = anchors[right];
                let left_time = row_time[left_anchor];
                let right_time = row_time[right_anchor];
                let delta = right_time - left_time;
                if delta > 0.0 {
                    trend[i] = ((ti - left_time) / delta) * fitted[right_anchor]
                        + ((right_time - ti) / delta) * fitted[left_anchor];
                } else {
                    trend[i] = fitted[left_anchor];
                }
            }
        }

        if !changed {
            break;
        }
    }

    for &v in &trend {
        if !v.is_finite() || v == 0.0 {
            return Err(PyValueError::new_err(
                "Flattening produced a zero or non-finite trend. Disable Flatten or choose a different window.",
            ));
        }
    }

    let py_flux = div_to_pylist(py, &flux, &trend)?;
    let py_err = if has_err {
        div_to_pylist(py, &flux_error, &trend)?
    } else {
        slice_to_pylist(py, &[])?
    };
    let py_trend = slice_to_pylist(py, &trend)?;
    PyTuple::new(py, [py_flux, py_err, py_trend])
}

#[pymodule]
fn fa_flatten_core_flatten_lightcurve_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(flatten_lightcurve_core, m)?)?;
    Ok(())
}
