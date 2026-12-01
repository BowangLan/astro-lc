// Adapted from Lightkurve CBV/RegressionCorrector (MIT), Copyright (c) 2018-2021 The Authors.
// https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/cbvcorrector.py
// https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/regressioncorrector.py
// Upstream license texts: ../...
//! Ultra-fast 0-ULP exact Rust PyO3 port of cbv_core.cbv_gaussian_prior_core.
//!
//! Uses `astro_numerics` for bit-exact ARM64 Accelerate/OpenBLAS/NumPy GEMV,
//! FMA normal-equation accumulation, and LAPACK DGESV/DGETRS pivoted LU solve.

use std::collections::HashMap;

use astro_numerics::{
    multiply_dense_column_major_flat_into, multiply_dense_row_major_flat_cols_into,
    solve_dense_linear_system_flat,
};
use pyo3::exceptions::PyValueError;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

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
fn extract_i64_vec(obj: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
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
                let val = ffi::PyLong_AsLongLong(item);
                if val == -1 && !ffi::PyErr_Occurred().is_null() {
                    return Err(PyErr::fetch(py));
                }
                out.push(val);
            }
            return Ok(out);
        }
    }
    obj.extract::<Vec<i64>>()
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
fn median_in_place(buf: &mut [f64]) -> f64 {
    let n = buf.len();
    if n == 0 {
        return f64::NAN;
    }
    let mid = n / 2;
    let (left, pivot, _) = buf.select_nth_unstable_by(mid, f64::total_cmp);
    let upper = *pivot;
    if (n & 1) == 1 {
        upper
    } else {
        let mut lower = left[0];
        for &v in &left[1..] {
            if v.total_cmp(&lower).is_gt() {
                lower = v;
            }
        }
        (lower + upper) * 0.5
    }
}

#[inline]
fn median_finite(values: &[f64], scratch: &mut Vec<f64>) -> f64 {
    scratch.clear();
    for &v in values {
        if v.is_finite() {
            scratch.push(v);
        }
    }
    median_in_place(scratch)
}

#[inline]
fn population_std_finite(values: &[f64]) -> f64 {
    let mut mean = 0.0_f64;
    let mut square = 0.0_f64;
    let mut count = 0usize;
    for &value in values {
        if !value.is_finite() {
            continue;
        }
        count += 1;
        let delta = value - mean;
        mean += delta / (count as f64);
        square += delta * (value - mean);
    }
    if count == 0 {
        return f64::NAN;
    }
    if square < 0.0 {
        square = 0.0;
    }
    (square / (count as f64)).sqrt()
}

#[inline]
fn sigma_clip_into(
    residuals: &[f64],
    mask: &[bool],
    sigma: f64,
    clipped: &mut [bool],
    sample: &mut Vec<f64>,
) {
    let n = residuals.len();
    for i in 0..n {
        clipped[i] = !mask[i];
    }
    for _ in 0..5 {
        sample.clear();
        for row in 0..n {
            if !clipped[row] {
                let v = residuals[row];
                if v.is_finite() {
                    sample.push(v);
                }
            }
        }
        if sample.is_empty() {
            break;
        }
        // Compute population std BEFORE median_in_place permutes `sample`
        // (Welford's algorithm is order-sensitive in floating-point arithmetic).
        let std_val = population_std_finite(sample);
        let center = median_in_place(sample);
        let limit = sigma * std_val;
        let low = center - limit;
        let high = center + limit;
        let mut changed = false;
        for row in 0..n {
            if clipped[row] {
                continue;
            }
            let value = residuals[row];
            if !value.is_finite() || value < low || value > high {
                clipped[row] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn cbv_gaussian_prior_core<'py>(
    py: Python<'py>,
    time: &Bound<'py, PyAny>,
    flux: &Bound<'py, PyAny>,
    flux_error: &Bound<'py, PyAny>,
    cadenceno: &Bound<'py, PyAny>,
    cbv_cadenceno: &Bound<'py, PyAny>,
    cbv_vectors_flat: &Bound<'py, PyAny>,
    num_vectors: i64,
    alpha: f64,
    sigma: f64,
    niters: i64,
) -> PyResult<Bound<'py, PyTuple>> {
    let time_vec = extract_f64_vec(time)?;
    let flux_vec = extract_f64_vec(flux)?;
    let flux_error_vec = extract_f64_vec(flux_error)?;
    let cadenceno_vec = extract_i64_vec(cadenceno)?;
    let cbv_cadenceno_vec = extract_i64_vec(cbv_cadenceno)?;
    let cbv_vectors_vec = extract_f64_vec(cbv_vectors_flat)?;

    let total_cadences = time_vec.len();
    if total_cadences == 0 {
        return Err(PyValueError::new_err(
            "CBVCorrector requires a non-empty light curve.",
        ));
    }
    if flux_vec.len() != total_cadences {
        return Err(PyValueError::new_err(
            "CBVCorrector requires time and flux arrays to have the same length.",
        ));
    }
    let has_err_input = !flux_error_vec.is_empty();
    if has_err_input && flux_error_vec.len() != total_cadences {
        return Err(PyValueError::new_err(
            "CBVCorrector requires fluxError to have the same length as flux.",
        ));
    }
    if cadenceno_vec.len() != total_cadences {
        return Err(PyValueError::new_err(
            "CBVCorrector requires cadenceno to have the same length as time.",
        ));
    }

    if num_vectors <= 0 {
        return Err(PyValueError::new_err(
            "No matching CBV vectors or extra design matrix columns were found.",
        ));
    }
    let n_vec = num_vectors as usize;
    let cbv_len = cbv_cadenceno_vec.len();
    let expected_flat = n_vec.checked_mul(cbv_len).ok_or_else(|| {
        PyValueError::new_err("CBV vectors flat length overflow.")
    })?;
    if cbv_vectors_vec.len() != expected_flat {
        return Err(PyValueError::new_err(
            "CBV vectors flat length must equal num_vectors * len(cbv_cadenceno).",
        ));
    }
    if !alpha.is_finite() || alpha < 0.0 {
        return Err(PyValueError::new_err(
            "alpha must be a non-negative finite number.",
        ));
    }
    if !sigma.is_finite() || sigma <= 0.0 {
        return Err(PyValueError::new_err(
            "sigma must be a positive finite number.",
        ));
    }
    if niters < 1 {
        return Err(PyValueError::new_err(
            "niters must be an integer >= 1.",
        ));
    }
    let iterations = niters as usize;

    // Filter NaN / non-finite cadences (matching lc.remove_nans() + RegressionCorrector.__init__)
    let has_finite_errors = has_err_input && flux_error_vec.iter().any(|e| e.is_finite());

    let mut retained_indices = Vec::with_capacity(total_cadences);
    let mut retained_flux = Vec::with_capacity(total_cadences);
    let mut retained_flux_err = Vec::with_capacity(total_cadences);
    let mut retained_cadenceno = Vec::with_capacity(total_cadences);

    for i in 0..total_cadences {
        let t = time_vec[i];
        let f = flux_vec[i];
        if !t.is_finite() || !f.is_finite() {
            continue;
        }
        let err = if has_finite_errors {
            let e = flux_error_vec[i];
            if !e.is_finite() {
                continue;
            }
            if e <= 0.0 {
                return Err(PyValueError::new_err(
                    "Input light curve contains flux uncertainties smaller than or equal to zero.",
                ));
            }
            e
        } else {
            1.0
        };
        retained_indices.push(i);
        retained_flux.push(f);
        retained_flux_err.push(err);
        retained_cadenceno.push(cadenceno_vec[i]);
    }

    let rows = retained_indices.len();
    if rows == 0 {
        return Err(PyValueError::new_err(
            "CBVCorrector has no cadences with finite time and flux.",
        ));
    }

    let cols = n_vec + 1;
    let mut columns_flat = vec![f64::NAN; cols * rows];
    // Trailing constant column
    columns_flat[n_vec * rows..cols * rows].fill(1.0);

    // Align CBV basis vectors by cadence number
    if cbv_len == rows && retained_cadenceno == cbv_cadenceno_vec {
        // Fast path: 1-to-1 aligned cadences (no lookup needed)
        columns_flat[..n_vec * rows].copy_from_slice(&cbv_vectors_vec);
    } else if cbv_len > 0 && cbv_cadenceno_vec.windows(2).all(|w| w[0] < w[1]) {
        // Fast path: strictly increasing CBV cadence grid -> binary search without HashMap
        for r in 0..rows {
            if let Ok(src) = cbv_cadenceno_vec.binary_search(&retained_cadenceno[r]) {
                for v in 0..n_vec {
                    columns_flat[v * rows + r] = cbv_vectors_vec[v * cbv_len + src];
                }
            }
        }
    } else if cbv_len > 0 {
        // General case: arbitrary / duplicate cadence grid (first occurrence wins)
        let mut cbv_index_by_cadence: HashMap<i64, usize> = HashMap::with_capacity(cbv_len);
        for (j, &c) in cbv_cadenceno_vec.iter().enumerate() {
            cbv_index_by_cadence.entry(c).or_insert(j);
        }
        for r in 0..rows {
            if let Some(&src) = cbv_index_by_cadence.get(&retained_cadenceno[r]) {
                for v in 0..n_vec {
                    columns_flat[v * rows + r] = cbv_vectors_vec[v * cbv_len + src];
                }
            }
        }
    }

    // Identify rows where flux, flux_error, and all design matrix columns are finite
    let mut valid_rows = vec![false; rows];
    for r in 0..rows {
        let mut ok = retained_flux[r].is_finite()
            && retained_flux_err[r].is_finite()
            && retained_flux_err[r] > 0.0;
        if ok {
            for c in 0..cols {
                if !columns_flat[c * rows + r].is_finite() {
                    ok = false;
                    break;
                }
            }
        }
        valid_rows[r] = ok;
    }

    let mut scratch = Vec::with_capacity(rows);
    let median_err = median_finite(&retained_flux_err, &mut scratch);
    let prior_sigma = if alpha == 0.0 {
        f64::INFINITY
    } else {
        median_err / alpha.sqrt()
    };
    let prior_inv_var = if prior_sigma.is_finite() && prior_sigma > 0.0 {
        let prior_var = prior_sigma * prior_sigma;
        if prior_var > 0.0 {
            1.0 / prior_var
        } else {
            f64::INFINITY
        }
    } else {
        0.0
    };

    let mut outlier_mask = vec![false; rows];
    let mut tmp_mask = vec![false; rows];
    let mut clipped = vec![false; rows];
    let mut selected_rows = Vec::with_capacity(rows);
    let mut weighted_flux = vec![0.0_f64; rows];
    let mut flat_xt = vec![0.0_f64; rows * cols];
    let mut col_div_var = vec![0.0_f64; cols];
    let mut precision = vec![0.0_f64; cols * cols];
    let mut target = vec![0.0_f64; cols];
    let mut iter_model = vec![0.0_f64; rows];
    let mut residuals = vec![0.0_f64; rows];

    for iter in 0..iterations {
        selected_rows.clear();
        for r in 0..rows {
            let on = valid_rows[r] && !outlier_mask[r];
            tmp_mask[r] = on;
            if on {
                selected_rows.push(r);
            }
        }
        let m = selected_rows.len();
        if m == 0 {
            return Err(PyValueError::new_err(
                "No cadences remain in the CBV Gaussian prior fit.",
            ));
        }

        precision.fill(0.0);
        for (k, &r) in selected_rows.iter().enumerate() {
            let err = retained_flux_err[r];
            let variance = err * err;
            if variance == 0.0 {
                return Err(PyValueError::new_err("Flux variance underflowed to zero."));
            }
            weighted_flux[k] = retained_flux[r] / variance;
            let row_base = k * cols;
            for i in 0..cols {
                let v = columns_flat[i * rows + r];
                flat_xt[row_base + i] = v;
                col_div_var[i] = v / variance;
            }
            let x_row = &flat_xt[row_base..row_base + cols];
            for i in 0..cols {
                let ci = x_row[i];
                let p_row = &mut precision[i * cols..(i + 1) * cols];
                for j in 0..cols {
                    p_row[j] = ci.mul_add(col_div_var[j], p_row[j]);
                }
            }
        }

        for i in 0..cols {
            precision[i * cols + i] += prior_inv_var;
        }

        // B = X.T.dot(flux / flux_err**2) via exact column-major GEMV
        multiply_dense_column_major_flat_into(
            &flat_xt[..m * cols],
            &weighted_flux[..m],
            cols,
            &mut target,
        );

        // Solve A * w = B via exact pivoted LU (LAPACK DGESV/DGETRS)
        let coefficients = solve_dense_linear_system_flat(&precision, &target)
            .map_err(|_| PyValueError::new_err("Precision matrix is singular."))?;

        // Model = X.dot(w) via exact row-major GEMV
        multiply_dense_row_major_flat_cols_into(&columns_flat, &coefficients, rows, &mut iter_model);
        for r in 0..rows {
            if !valid_rows[r] {
                iter_model[r] = f64::NAN;
            }
        }

        if iter + 1 < iterations {
            for r in 0..rows {
                residuals[r] = retained_flux[r] - iter_model[r];
            }
            sigma_clip_into(&residuals, &tmp_mask, sigma, &mut clipped, &mut scratch);
            for r in 0..rows {
                if clipped[r] {
                    outlier_mask[r] = true;
                }
            }
        }
    }

    // `iter_model` from the final iteration is identical to `raw_model`
    let model_med = median_finite(&iter_model, &mut scratch);

    let mut out_flux = vec![f64::NAN; total_cadences];
    let mut out_flux_error = vec![f64::NAN; total_cadences];
    for r in 0..rows {
        let idx = retained_indices[r];
        if valid_rows[r] {
            let model_r = iter_model[r] - model_med;
            out_flux[idx] = retained_flux[r] - model_r;
            out_flux_error[idx] = retained_flux_err[r];
        } else {
            out_flux[idx] = f64::NAN;
            out_flux_error[idx] = f64::NAN;
        }
    }

    let py_flux = slice_to_pylist(py, &out_flux)?;
    let py_err = slice_to_pylist(py, &out_flux_error)?;
    PyTuple::new(py, [py_flux, py_err])
}

#[pymodule]
fn fa_cbv_core_cbv_gaussian_prior_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(cbv_gaussian_prior_core, m)?)?;
    Ok(())
}
