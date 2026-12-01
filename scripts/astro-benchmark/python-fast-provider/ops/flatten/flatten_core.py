# Adapted from Lightkurve gap-aware flattening (MIT); SciPy interpolation (BSD-3-Clause).
# https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/lightcurve.py
# https://github.com/scipy/scipy/blob/e4e854eaa8f18d807cd3496028e257e36caa93cc/scipy/interpolate/_interpolate.py
# Upstream license texts are preserved in this operation directory.
"""Pure Python implementation of gap-aware iterative Savitzky-Golay light-curve flattening.

Matches apps/web/src/lib/lightcurve/flatten/flatten-lightcurve.ts for Lightkurve parity,
with a clean top-level core function suitable for fast-anything PyO3 Rust porting.
"""

from __future__ import annotations

import math
import struct
from typing import Any, Callable


def _median(values: list[float]) -> float:
    n = len(values)
    if n == 0:
        return math.nan
    s = sorted(values)
    mid = n // 2
    if n % 2 == 1:
        return s[mid]
    return (s[mid - 1] + s[mid]) * 0.5


def _solve_linear(matrix: list[list[float]], vector: list[float]) -> list[float] | None:
    n = len(vector)
    rows = [row[:] + [vector[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = col
        max_abs = abs(rows[col][col])
        for row in range(col + 1, n):
            val = abs(rows[row][col])
            if val > max_abs:
                max_abs = val
                pivot = row
        if max_abs < 1e-14:
            return None
        if pivot != col:
            rows[col], rows[pivot] = rows[pivot], rows[col]
        scale = rows[col][col]
        pivot_row = rows[col]
        for j in range(col, n + 1):
            pivot_row[j] /= scale
        for row in range(n):
            if row == col:
                continue
            target_row = rows[row]
            factor = target_row[col]
            for j in range(col, n + 1):
                target_row[j] -= factor * pivot_row[j]
    return [rows[i][n] for i in range(n)]


def flatten_lightcurve_core(
    time: list[float],
    flux: list[float],
    flux_error: list[float],
    window_length: int,
    polyorder: int,
    break_tolerance: int,
    iterations: int,
    sigma: float,
) -> tuple[list[float], list[float], list[float]]:
    if window_length < 3 or window_length % 2 != 1 or window_length > 1001:
        raise ValueError("Flatten window must be an odd integer between 3 and 1001 cadences.")
    if polyorder < 0 or polyorder >= window_length or polyorder > 5:
        raise ValueError(
            "Flatten polynomial order must be between 0 and 5 and below the window length."
        )
    if iterations < 1 or iterations > 20:
        raise ValueError("Flatten iterations must be an integer between 1 and 20.")
    if not math.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("Flatten sigma must be finite and positive.")
    if break_tolerance < 0:
        raise ValueError("Flatten gap tolerance must be finite and positive, or 0 to disable.")

    n = len(time)
    has_err = len(flux_error) > 0
    if len(flux) != n or (has_err and len(flux_error) != n):
        raise ValueError("Flux columns must have matching lengths.")

    for i in range(n):
        ti = time[i]
        if not math.isfinite(ti) or (i > 0 and ti < time[i - 1]):
            raise ValueError("Flattening requires finite timestamps sorted in ascending order.")

    if n == 0:
        return ([], [], [])

    finite = [v for v in flux if math.isfinite(v)]
    if not finite:
        raise ValueError("No finite samples remain for flattening.")

    inv_nf = 1.0 / len(finite)
    global_center = _median(finite)
    global_mean = 0.0
    for v in finite:
        global_mean += v * inv_nf
    global_var = 0.0
    for v in finite:
        d = v - global_mean
        global_var += d * d * inv_nf
    global_std = math.sqrt(global_var)

    global_limit = sigma * global_std
    kept = [
        1 if (math.isfinite(v) and abs(v - global_center) <= global_limit) else 0
        for v in flux
    ]

    bt = math.nan if break_tolerance == 0 else float(break_tolerance)
    half = (window_length - 1) // 2
    degree = polyorder
    deg_p1 = degree + 1
    center = (window_length - 1) * 0.5
    scale = center if center > 1.0 else 1.0

    # Precompute scaled Vandermonde basis, normal matrix, and center Savitzky-Golay kernel.
    basis: list[list[float]] = []
    for j in range(window_length):
        u = (j - center) / scale
        row_b = [1.0] * deg_p1
        p = 1.0
        for k in range(1, deg_p1):
            p *= u
            row_b[k] = p
        basis.append(row_b)

    normal = [[0.0] * deg_p1 for _ in range(deg_p1)]
    for row_b in basis:
        for r in range(deg_p1):
            br = row_b[r]
            nr = normal[r]
            for c in range(deg_p1):
                nr[c] += br * row_b[c]

    eval_center = [0.0] * deg_p1
    eval_center[0] = 1.0
    center_proj = _solve_linear(normal, eval_center)
    if center_proj is None:
        raise ValueError("Could not fit the flattening polynomial.")
    center_coeff = [
        sum(row_b[k] * center_proj[k] for k in range(deg_p1)) for row_b in basis
    ]

    trend = [0.0] * n

    for _ in range(iterations):
        rows = [i for i in range(n) if kept[i]]
        m = len(rows)
        if m == 0:
            raise ValueError("No finite samples remain for flattening.")

        row_time = [time[r] for r in rows]
        row_flux = [flux[r] for r in rows]

        if m > 1 and not math.isnan(bt):
            gaps = [row_time[i + 1] - row_time[i] for i in range(m - 1)]
            gap_limit = bt * _median(gaps)
        else:
            gap_limit = math.nan

        fitted = [0.0] * m
        seg_start = 0
        for end in range(1, m + 1):
            if end < m and not (row_time[end] - row_time[end - 1] > gap_limit):
                continue
            size = end - seg_start
            if size < window_length or size < bt:
                baseline = _median(row_flux[seg_start:end])
                for j in range(seg_start, end):
                    fitted[j] = baseline
            else:
                # Left boundary: single polynomial fit over [seg_start, seg_start + window_length)
                rhs_left = [0.0] * deg_p1
                for k in range(window_length):
                    yk = row_flux[seg_start + k]
                    bk = basis[k]
                    for d in range(deg_p1):
                        rhs_left[d] += bk[d] * yk
                poly_left = _solve_linear(normal, rhs_left)
                if poly_left is None:
                    raise ValueError("Could not fit the flattening polynomial.")
                for offset in range(half):
                    bo = basis[offset]
                    val = 0.0
                    for d in range(deg_p1):
                        val += bo[d] * poly_left[d]
                    fitted[seg_start + offset] = val

                # Interior: fixed center Savitzky-Golay convolution
                for j in range(seg_start + half, end - half):
                    start = j - half
                    val = 0.0
                    for k in range(window_length):
                        val += center_coeff[k] * row_flux[start + k]
                    fitted[j] = val

                # Right boundary: single polynomial fit over [end - window_length, end)
                r_start = end - window_length
                rhs_right = [0.0] * deg_p1
                for k in range(window_length):
                    yk = row_flux[r_start + k]
                    bk = basis[k]
                    for d in range(deg_p1):
                        rhs_right[d] += bk[d] * yk
                poly_right = _solve_linear(normal, rhs_right)
                if poly_right is None:
                    raise ValueError("Could not fit the flattening polynomial.")
                for offset in range(window_length - half, window_length):
                    bo = basis[offset]
                    val = 0.0
                    for d in range(deg_p1):
                        val += bo[d] * poly_right[d]
                    fitted[r_start + offset] = val

            seg_start = end

        residuals = [row_flux[j] - fitted[j] for j in range(m)]
        inv_m = 1.0 / m
        res_mean = 0.0
        for v in residuals:
            res_mean += v * inv_m
        res_var = 0.0
        for v in residuals:
            d = v - res_mean
            res_var += d * d * inv_m
        res_std = math.sqrt(res_var)
        clip_limit = sigma * res_std + 1e-14

        anchors: list[int] = []
        changed = False
        for j in range(m):
            if abs(residuals[j]) < clip_limit:
                anchors.append(j)
            else:
                kept[rows[j]] = 0
                changed = True

        n_anchors = len(anchors)
        if n_anchors == 0:
            raise ValueError("No usable trend samples remain after flattening sigma clipping.")

        if n_anchors == 1:
            val0 = fitted[anchors[0]]
            for i in range(n):
                trend[i] = val0
        else:
            right = 1
            last_anchor = n_anchors - 1
            for i in range(n):
                ti = time[i]
                while right < last_anchor and row_time[anchors[right]] < ti:
                    right += 1
                left_anchor = anchors[right - 1]
                right_anchor = anchors[right]
                left_time = row_time[left_anchor]
                right_time = row_time[right_anchor]
                delta = right_time - left_time
                if delta > 0.0:
                    trend[i] = (
                        ((ti - left_time) / delta) * fitted[right_anchor]
                        + ((right_time - ti) / delta) * fitted[left_anchor]
                    )
                else:
                    trend[i] = fitted[left_anchor]

        if not changed:
            break

    for v in trend:
        if not math.isfinite(v) or v == 0.0:
            raise ValueError(
                "Flattening produced a zero or non-finite trend. Disable Flatten or choose a different window."
            )

    out_flux = [flux[i] / trend[i] for i in range(n)]
    out_flux_error = [flux_error[i] / trend[i] for i in range(n)] if has_err else []
    return (out_flux, out_flux_error, trend)


def _decode_float_list(descriptor: dict[str, Any]) -> list[float]:
    dtype = descriptor["dtype"]
    raw = descriptor["values"]
    if dtype == "float32":
        return [
            math.nan if v is None else struct.unpack("<f", struct.pack("<f", float(v)))[0]
            for v in raw
        ]
    return [math.nan if v is None else float(v) for v in raw]


def prepare_benchmark_callable(
    data: dict[str, Any], options: dict[str, Any]
) -> Callable[[], dict[str, list[float]]]:
    if "flux" not in data or data["flux"] is None:
        raise ValueError("This operation requires dataset.flux.")
    time_arr = _decode_float_list(data["time"])
    flux_arr = _decode_float_list(data["flux"])
    flux_err_arr = (
        _decode_float_list(data["fluxError"]) if data.get("fluxError") is not None else []
    )

    window_length = int(options.get("windowLength", 101))
    polyorder = int(options.get("polyorder", 2))
    if "breakTolerance" in options and options["breakTolerance"] is None:
        break_tolerance = 0
    else:
        bt = options.get("breakTolerance", 5)
        break_tolerance = int(bt)
    iterations = int(options.get("iterations", 3))
    sigma = float(options.get("sigma", 3.0))

    def _run() -> dict[str, list[float]]:
        out_flux, out_flux_error, trend = flatten_lightcurve_core(
            time_arr,
            flux_arr,
            flux_err_arr,
            window_length,
            polyorder,
            break_tolerance,
            iterations,
            sigma,
        )
        return {
            "flux": out_flux,
            "fluxError": out_flux_error,
            "trend": trend,
        }

    return _run

# >>> fast-anything: flatten_core.flatten_lightcurve_core >>>
# Uses the verified Rust port. FAST_ANYTHING_DISABLE=1 runs the Python above instead.
# Undo with:  fast-anything disable flatten_core.flatten_lightcurve_core
def _fast_anything_load():
    import os, sys
    if os.environ.get("FAST_ANYTHING_DISABLE"):
        return None
    lib = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".fast/lib"))
    if lib not in sys.path:
        sys.path.append(lib)
    try:
        from fa_flatten_core_flatten_lightcurve_core import flatten_lightcurve_core
    except ImportError as exc:
        raise ImportError(
            "Missing flatten PyO3 extension; run python3 scripts/astro-benchmark/"
            "python-fast-provider/build-owned-ports.py flatten, or set FAST_ANYTHING_DISABLE=1 "
            "to explicitly use the Python reference."
        ) from exc
    return flatten_lightcurve_core
flatten_lightcurve_core = _fast_anything_load() or flatten_lightcurve_core
del _fast_anything_load
# <<< fast-anything: flatten_core.flatten_lightcurve_core <<<
