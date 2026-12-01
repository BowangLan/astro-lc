# Adapted from Lightkurve CBV/RegressionCorrector (MIT), Copyright (c) 2018-2021 The Authors.
# https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/cbvcorrector.py
# https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/regressioncorrector.py
# Upstream license texts are preserved in this operation directory.
"""Pure Python implementation of CBV Gaussian-prior light-curve correction.

Matches apps/web/src/lib/correctors/cbvcorrector/cbvcorrector.ts and cbv-numerics.ts
for 0-ULP Lightkurve parity, with a clean top-level core function suitable for
fast-anything PyO3 Rust porting.
"""

from __future__ import annotations

import math
import struct
import sys
from typing import Any, Callable

_MIN_NORMAL = sys.float_info.min


def _median_finite(values: list[float]) -> float:
    finite = [v for v in values if math.isfinite(v)]
    n = len(finite)
    if n == 0:
        return math.nan
    finite.sort()
    mid = n // 2
    if n % 2 == 1:
        return finite[mid]
    return (finite[mid - 1] + finite[mid]) * 0.5


def _population_std_finite(values: list[float]) -> float:
    mean = 0.0
    square = 0.0
    count = 0
    for value in values:
        if not math.isfinite(value):
            continue
        count += 1
        delta = value - mean
        mean += delta / count
        square += delta * (value - mean)
    if count == 0:
        return math.nan
    if square < 0.0:
        square = 0.0
    return math.sqrt(square / count)


def _sigma_clip(residuals: list[float], mask: list[bool], sigma: float) -> list[bool]:
    n = len(residuals)
    clipped = [not selected for selected in mask]
    for _ in range(5):
        sample = [
            residuals[row]
            for row in range(n)
            if not clipped[row] and math.isfinite(residuals[row])
        ]
        if not sample:
            break
        center = _median_finite(sample)
        limit = sigma * _population_std_finite(sample)
        low = center - limit
        high = center + limit
        changed = False
        for row in range(n):
            if clipped[row]:
                continue
            value = residuals[row]
            if not math.isfinite(value) or value < low or value > high:
                clipped[row] = True
                changed = True
        if not changed:
            break
    return clipped


def _solve_lu_flat(matrix: list[float], target: list[float], size: int) -> list[float]:
    """Pivoted LU dense linear solve matching LAPACK DGESV/DGETRS."""
    lu = matrix[:]
    pivots = list(range(size))

    for col in range(size):
        pivot = col
        pivot_abs = abs(lu[col * size + col])
        for row in range(col + 1, size):
            v = abs(lu[row * size + col])
            if v > pivot_abs:
                pivot = row
                pivot_abs = v
        pivots[col] = pivot
        if pivot != col:
            row_a = col * size
            row_b = pivot * size
            for k in range(size):
                lu[row_a + k], lu[row_b + k] = lu[row_b + k], lu[row_a + k]

        diagonal = lu[col * size + col]
        if diagonal == 0.0:
            raise ValueError("Precision matrix is singular.")
        if abs(diagonal) >= _MIN_NORMAL:
            inv_diag = 1.0 / diagonal
            for row in range(col + 1, size):
                lu[row * size + col] *= inv_diag
        else:
            for row in range(col + 1, size):
                lu[row * size + col] /= diagonal

        for row in range(col + 1, size):
            factor = lu[row * size + col]
            row_off = row * size
            col_off = col * size
            for k in range(col + 1, size):
                lu[row_off + k] -= factor * lu[col_off + k]

    # Apply row permutations to RHS
    permuted = target[:]
    for row in range(size):
        pivot = pivots[row]
        if pivot != row:
            permuted[row], permuted[pivot] = permuted[pivot], permuted[row]

    # Forward substitution (unit lower triangular L)
    y = permuted
    for row in range(size):
        s = y[row]
        row_off = row * size
        for col in range(row):
            s -= lu[row_off + col] * y[col]
        y[row] = s

    # Back substitution (upper triangular U)
    x = [0.0] * size
    for row in range(size - 1, -1, -1):
        s = y[row]
        row_off = row * size
        for col in range(row + 1, size):
            s -= lu[row_off + col] * x[col]
        x[row] = s / lu[row_off + row]

    return x


def cbv_gaussian_prior_core(
    time: list[float],
    flux: list[float],
    flux_error: list[float],
    cadenceno: list[int],
    cbv_cadenceno: list[int],
    cbv_vectors_flat: list[float],
    num_vectors: int,
    alpha: float,
    sigma: float,
    niters: int,
) -> tuple[list[float], list[float]]:
    """CBV Gaussian-prior ridge regression with iterative sigma clipping."""
    total_cadences = len(time)
    if total_cadences == 0:
        raise ValueError("CBVCorrector requires a non-empty light curve.")
    if len(flux) != total_cadences:
        raise ValueError("CBVCorrector requires time and flux arrays to have the same length.")
    has_err_input = len(flux_error) > 0
    if has_err_input and len(flux_error) != total_cadences:
        raise ValueError("CBVCorrector requires fluxError to have the same length as flux.")
    if len(cadenceno) != total_cadences:
        raise ValueError("CBVCorrector requires cadenceno to have the same length as time.")

    if num_vectors <= 0:
        raise ValueError("No matching CBV vectors or extra design matrix columns were found.")
    cbv_len = len(cbv_cadenceno)
    if len(cbv_vectors_flat) != num_vectors * cbv_len:
        raise ValueError("CBV vectors flat length must equal num_vectors * len(cbv_cadenceno).")
    if not math.isfinite(alpha) or alpha < 0.0:
        raise ValueError("alpha must be a non-negative finite number.")
    if not math.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("sigma must be a positive finite number.")
    if niters < 1:
        raise ValueError("niters must be an integer >= 1.")

    # Filter NaN / non-finite cadences (matching lc.remove_nans() + RegressionCorrector.__init__)
    has_finite_errors = False
    if has_err_input:
        for e in flux_error:
            if math.isfinite(e):
                has_finite_errors = True
                break

    retained_indices: list[int] = []
    for i in range(total_cadences):
        if not math.isfinite(time[i]) or not math.isfinite(flux[i]):
            continue
        if has_finite_errors:
            err = flux_error[i]
            if not math.isfinite(err):
                continue
            if err <= 0.0:
                raise ValueError(
                    "Input light curve contains flux uncertainties smaller than or equal to zero."
                )
        retained_indices.append(i)

    rows = len(retained_indices)
    if rows == 0:
        raise ValueError("CBVCorrector has no cadences with finite time and flux.")

    retained_flux = [flux[i] for i in retained_indices]
    retained_flux_err = (
        [flux_error[i] for i in retained_indices] if has_finite_errors else [1.0] * rows
    )
    retained_cadenceno = [cadenceno[i] for i in retained_indices]

    # Align CBV basis vectors by cadence number (first occurrence wins)
    cbv_index_by_cadence: dict[int, int] = {}
    for j in range(cbv_len):
        c = cbv_cadenceno[j]
        if c not in cbv_index_by_cadence:
            cbv_index_by_cadence[c] = j

    cols = num_vectors + 1
    columns: list[list[float]] = [[math.nan] * rows for _ in range(num_vectors)]
    columns.append([1.0] * rows)

    for r in range(rows):
        src = cbv_index_by_cadence.get(retained_cadenceno[r])
        if src is not None:
            for v in range(num_vectors):
                columns[v][r] = cbv_vectors_flat[v * cbv_len + src]

    # Identify rows where flux, flux_error, and all design matrix columns are finite
    valid_rows = [False] * rows
    for r in range(rows):
        ok = (
            math.isfinite(retained_flux[r])
            and math.isfinite(retained_flux_err[r])
            and retained_flux_err[r] > 0.0
        )
        if ok:
            for c in range(cols):
                if not math.isfinite(columns[c][r]):
                    ok = False
                    break
        valid_rows[r] = ok

    median_err = _median_finite(retained_flux_err)
    prior_sigma = math.inf if alpha == 0.0 else median_err / math.sqrt(alpha)
    if math.isfinite(prior_sigma) and prior_sigma > 0.0:
        prior_var = prior_sigma * prior_sigma
        prior_inv_var = 1.0 / prior_var if prior_var > 0.0 else math.inf
    else:
        prior_inv_var = 0.0

    outlier_mask = [False] * rows
    coefficients = [0.0] * cols

    for _ in range(niters):
        tmp_mask = [valid_rows[r] and not outlier_mask[r] for r in range(rows)]
        selected_rows = [r for r in range(rows) if tmp_mask[r]]
        if not selected_rows:
            raise ValueError("No cadences remain in the CBV Gaussian prior fit.")

        target = [0.0] * cols
        precision = [0.0] * (cols * cols)

        for r in selected_rows:
            err = retained_flux_err[r]
            variance = err * err
            if variance == 0.0:
                raise ValueError("Flux variance underflowed to zero.")
            wf = retained_flux[r] / variance
            col_div_var = [columns[j][r] / variance for j in range(cols)]
            for i in range(cols):
                ci = columns[i][r]
                target[i] += ci * wf
                row_off = i * cols
                for j in range(cols):
                    precision[row_off + j] += ci * col_div_var[j]

        for i in range(cols):
            precision[i * cols + i] += prior_inv_var

        coefficients = _solve_lu_flat(precision, target, cols)

        iter_model = [math.nan] * rows
        residuals = [math.nan] * rows
        for r in range(rows):
            if valid_rows[r]:
                s = 0.0
                for c in range(cols):
                    s += columns[c][r] * coefficients[c]
                iter_model[r] = s
                residuals[r] = retained_flux[r] - s

        clipped = _sigma_clip(residuals, tmp_mask, sigma)
        for r in range(rows):
            if clipped[r]:
                outlier_mask[r] = True

    raw_model = [math.nan] * rows
    for r in range(rows):
        if valid_rows[r]:
            s = 0.0
            for c in range(cols):
                s += columns[c][r] * coefficients[c]
            raw_model[r] = s

    model_med = _median_finite(raw_model)

    out_flux = [math.nan] * total_cadences
    out_flux_error = [math.nan] * total_cadences
    for r in range(rows):
        idx = retained_indices[r]
        if valid_rows[r]:
            model_r = raw_model[r] - model_med
            out_flux[idx] = retained_flux[r] - model_r
            out_flux_error[idx] = retained_flux_err[r]
        else:
            out_flux[idx] = math.nan
            out_flux_error[idx] = math.nan

    return (out_flux, out_flux_error)


def _decode_float_list(descriptor: dict[str, Any]) -> list[float]:
    dtype = descriptor["dtype"]
    raw = descriptor["values"]
    if dtype == "float32":
        return [
            math.nan if v is None else struct.unpack("<f", struct.pack("<f", float(v)))[0]
            for v in raw
        ]
    return [math.nan if v is None else float(v) for v in raw]


def _decode_int_list(descriptor: dict[str, Any]) -> list[int]:
    return [int(v) for v in descriptor["values"]]


def _match_cbv_sets(cbv_sets: list[dict[str, Any]], requested_type: str) -> list[dict[str, Any]]:
    if requested_type.startswith("MultiScale"):
        band_str = requested_type[len("MultiScale") :]
        if not band_str.isdigit() or int(band_str) < 1:
            raise ValueError(f'Invalid MultiScale CBV type "{requested_type}".')
        band = int(band_str)
        return [s for s in cbv_sets if s.get("cbvType") == "MultiScale" and s.get("band") == band]
    return [s for s in cbv_sets if s.get("cbvType") == requested_type]


def prepare_benchmark_callable(
    data: dict[str, Any], options: dict[str, Any]
) -> Callable[[], dict[str, list[float]]]:
    if "flux" not in data or data["flux"] is None:
        raise ValueError("This operation requires dataset.flux.")
    if not data.get("cbvs"):
        raise ValueError("CBV correction requires calibration vectors.")
    if data.get("cadenceno") is None:
        raise ValueError("Aligning CBVs requires cadence numbers (cadenceno).")

    solver = options.get("solver", "gaussian_prior")
    if solver != "gaussian_prior":
        raise ValueError(f"Unsupported CBV solver: {solver}")

    time_arr = _decode_float_list(data["time"])
    flux_arr = _decode_float_list(data["flux"])
    flux_err_arr = (
        _decode_float_list(data["fluxError"]) if data.get("fluxError") is not None else []
    )
    cadenceno_arr = _decode_int_list(data["cadenceno"])

    cbv_type = options.get("cbv_type", ["SingleScale"])
    cbv_indices = options.get("cbv_indices", [list(range(1, 9))])
    if len(cbv_type) != len(cbv_indices):
        raise ValueError("cbv_type and cbv_indices must be the same length.")

    cbv_sets = data["cbvs"]
    selected_vectors: list[list[float]] = []
    cbv_cadenceno_arr: list[int] | None = None

    for req_type, req_spec in zip(cbv_type, cbv_indices):
        matched_sets = _match_cbv_sets(cbv_sets, req_type)
        for mset in matched_sets:
            vec_map = mset["vectors"]
            avail_keys = sorted(int(k) for k in vec_map.keys() if str(k).isdigit() and int(k) >= 1)
            avail_set = set(avail_keys)
            if req_spec == "ALL":
                keys = avail_keys
            else:
                keys = [int(idx) for idx in req_spec if int(idx) in avail_set]
            if keys:
                set_cad = _decode_int_list(mset["cadenceno"])
                if cbv_cadenceno_arr is None:
                    cbv_cadenceno_arr = set_cad
                elif set_cad != cbv_cadenceno_arr:
                    raise ValueError("Multiple CBV sets with different cadence grids are not supported here.")
                for k in keys:
                    selected_vectors.append(_decode_float_list(vec_map[str(k)]))

    if cbv_cadenceno_arr is None or not selected_vectors:
        raise ValueError("No matching CBV vectors were found.")

    num_vectors = len(selected_vectors)
    cbv_vectors_flat: list[float] = []
    for vec in selected_vectors:
        cbv_vectors_flat.extend(vec)

    alpha = float(options.get("alpha", 1e-20))
    sigma = float(options.get("sigma", 5.0))
    niters = int(options.get("niters", 5))

    def _run() -> dict[str, list[float]]:
        out_flux, out_flux_error = cbv_gaussian_prior_core(
            time_arr,
            flux_arr,
            flux_err_arr,
            cadenceno_arr,
            cbv_cadenceno_arr,
            cbv_vectors_flat,
            num_vectors,
            alpha,
            sigma,
            niters,
        )
        return {
            "flux": out_flux,
            "fluxError": out_flux_error,
        }

    return _run

# >>> fast-anything: cbv_core.cbv_gaussian_prior_core >>>
# Uses the verified Rust port. FAST_ANYTHING_DISABLE=1 runs the Python above instead.
# Undo with:  fast-anything disable cbv_core.cbv_gaussian_prior_core
def _fast_anything_load():
    import os, sys
    if os.environ.get("FAST_ANYTHING_DISABLE"):
        return None
    lib = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".fast/lib"))
    if lib not in sys.path:
        sys.path.append(lib)
    try:
        from fa_cbv_core_cbv_gaussian_prior_core import cbv_gaussian_prior_core
    except ImportError as exc:
        raise ImportError(
            "Missing cbv PyO3 extension; run python3 scripts/astro-benchmark/"
            "python-fast-provider/build-owned-ports.py cbv, or set FAST_ANYTHING_DISABLE=1 "
            "to explicitly use the Python reference."
        ) from exc
    return cbv_gaussian_prior_core
cbv_gaussian_prior_core = _fast_anything_load() or cbv_gaussian_prior_core
del _fast_anything_load
# <<< fast-anything: cbv_core.cbv_gaussian_prior_core <<<
