"""Pure Python implementation of Self Flat-Fielding (SFF) correction.

Matches apps/web/src/lib/correctors/sffcorrector/sffcorrector.ts (Lightkurve SFFCorrector)
with a top-level core function ported through fast-anything to compiled Rust.
Copyright (c) 2018-2021 The Authors. MIT License; see LICENSE.
https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/sffcorrector.py
https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/regressioncorrector.py
https://github.com/scipy/scipy/blob/e4e854eaa8f18d807cd3496028e257e36caa93cc/scipy/optimize/src/minpack.c
"""

from __future__ import annotations

import ctypes
import math
import struct
from typing import Any, Callable

_libm = ctypes.CDLL(None)
_fma = _libm.fma
_fma.argtypes = (ctypes.c_double, ctypes.c_double, ctypes.c_double)
_fma.restype = ctypes.c_double

_MAX_DESIGN_COLUMNS = 2048
_MAX_DESIGN_ELEMENTS = 8_000_000
_MAX_WINDOWS = 100_000
_EPSILON = 2.220446049250313e-16
_DWARF = 2.2250738585072014e-308
_GAUSSIAN_MIN_STDDEV = 1.1754943508222875e-38
_GIANT = 2.0**63.5


def _fround(v: float) -> float:
    if not math.isfinite(v):
        return v
    try:
        return struct.unpack("<f", struct.pack("<f", v))[0]
    except OverflowError:
        return math.copysign(math.inf, v)


def _numpy_sum_f64(values: list[float], start: int, length: int) -> float:
    if length < 8:
        s = -0.0
        for i in range(start, start + length):
            s += values[i]
        return s
    if length > 128:
        half = (length // 2 // 8) * 8
        return _numpy_sum_f64(values, start, half) + _numpy_sum_f64(
            values, start + half, length - half
        )
    l0 = values[start]
    l1 = values[start + 1]
    l2 = values[start + 2]
    l3 = values[start + 3]
    l4 = values[start + 4]
    l5 = values[start + 5]
    l6 = values[start + 6]
    l7 = values[start + 7]
    end = start + length - (length % 8)
    i = start + 8
    while i < end:
        l0 += values[i]
        l1 += values[i + 1]
        l2 += values[i + 2]
        l3 += values[i + 3]
        l4 += values[i + 4]
        l5 += values[i + 5]
        l6 += values[i + 6]
        l7 += values[i + 7]
        i += 8
    s = ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7))
    for i in range(end, start + length):
        s += values[i]
    return s


def _numpy_sum_f32(values: list[float], start: int, length: int) -> float:
    fround = _fround
    if length < 8:
        s = -0.0
        for i in range(start, start + length):
            s = fround(s + values[i])
        return s
    if length > 128:
        half = (length // 2 // 8) * 8
        return fround(
            _numpy_sum_f32(values, start, half)
            + _numpy_sum_f32(values, start + half, length - half)
        )
    l0 = values[start]
    l1 = values[start + 1]
    l2 = values[start + 2]
    l3 = values[start + 3]
    l4 = values[start + 4]
    l5 = values[start + 5]
    l6 = values[start + 6]
    l7 = values[start + 7]
    end = start + length - (length % 8)
    i = start + 8
    while i < end:
        l0 = fround(l0 + values[i])
        l1 = fround(l1 + values[i + 1])
        l2 = fround(l2 + values[i + 2])
        l3 = fround(l3 + values[i + 3])
        l4 = fround(l4 + values[i + 4])
        l5 = fround(l5 + values[i + 5])
        l6 = fround(l6 + values[i + 6])
        l7 = fround(l7 + values[i + 7])
        i += 8
    s = fround(
        fround(fround(l0 + l1) + fround(l2 + l3))
        + fround(fround(l4 + l5) + fround(l6 + l7))
    )
    for i in range(end, start + length):
        s = fround(s + values[i])
    return s


def _mean_slice(values: list[float], start: int, length: int, is_f32: bool) -> float:
    if length == 0:
        return math.nan
    if is_f32:
        return _fround(_numpy_sum_f32(values, start, length) / length)
    return _numpy_sum_f64(values, start, length) / length


def _median(values: list[float], is_f32: bool) -> float:
    s = [v for v in values if math.isfinite(v)]
    n = len(s)
    if n == 0:
        return math.nan
    s.sort()
    mid = n // 2
    if n % 2 == 1:
        return s[mid]
    if is_f32:
        return _fround(_fround(s[mid - 1] + s[mid]) / 2.0)
    return (s[mid - 1] + s[mid]) / 2.0


def _population_std_slice(values: list[float], start: int, length: int, is_f32: bool) -> float:
    if length == 0:
        return 0.0
    center = _mean_slice(values, start, length, is_f32)
    if is_f32:
        fround = _fround
        sq = [0.0] * length
        for i in range(length):
            d = fround(values[start + i] - center)
            sq[i] = fround(d * d)
        return fround(math.sqrt(fround(_numpy_sum_f32(sq, 0, length) / length)))
    sq = [0.0] * length
    for i in range(length):
        d = values[start + i] - center
        sq[i] = d * d
    return math.sqrt(_numpy_sum_f64(sq, 0, length) / length)


def _quantile_from_sorted(sorted_vals: list[float], probability: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return math.nan
    clamped = 0.0 if probability < 0.0 else (1.0 if probability > 1.0 else probability)
    position = (n - 1) * clamped
    low = math.floor(position)
    high = math.ceil(position)
    fraction = position - low
    delta = sorted_vals[high] - sorted_vals[low]
    if fraction >= 0.5:
        return sorted_vals[high] - delta * (1.0 - fraction)
    return sorted_vals[low] + delta * fraction


def _gradient1d(values: list[float]) -> list[float]:
    n = len(values)
    out = [0.0] * n
    if n <= 1:
        return out
    out[0] = values[1] - values[0]
    out[n - 1] = values[n - 1] - values[n - 2]
    for i in range(1, n - 1):
        out[i] = (values[i + 1] - values[i - 1]) * 0.5
    return out


def _estimate_arclength(col_in: list[float], row_in: list[float]) -> list[float]:
    n = len(col_in)
    if n == 0:
        raise ValueError("Centroid arrays must not be empty.")
    min_col = math.inf
    min_row = math.inf
    isfinite = math.isfinite
    for i in range(n):
        c = col_in[i]
        r = row_in[i]
        if isfinite(c) and c < min_col:
            min_col = c
        if isfinite(r) and r < min_row:
            min_row = r
    if not isfinite(min_col) or not isfinite(min_row):
        raise ValueError("Centroids contain NaN values.")

    col = [0.0] * n
    row = [0.0] * n
    has_motion = False
    max_col = -math.inf
    sum_c = 0.0
    sum_r = 0.0
    finite_count = 0
    for i in range(n):
        c = col_in[i] - min_col
        r = row_in[i] - min_row
        col[i] = c
        row[i] = r
        if isfinite(c) and isfinite(r):
            if c != 0.0 or r != 0.0:
                has_motion = True
            if c > max_col:
                max_col = c
            sum_c += c
            sum_r += r
            finite_count += 1
    if not has_motion:
        raise ValueError(
            "Arclength cannot be computed because there is no centroid motion."
        )

    if finite_count >= 2:
        mean_c = sum_c / finite_count
        mean_r = sum_r / finite_count
        cov_cr = 0.0
        var_c = 0.0
        for i in range(n):
            c = col[i]
            r = row[i]
            if not isfinite(c) or not isfinite(r):
                continue
            dc = c - mean_c
            cov_cr += dc * (r - mean_r)
            var_c += dc * dc
        if var_c > 0.0 and cov_cr / var_c < 0.0:
            for i in range(n):
                col[i] = max_col - col[i]

    sqrt = math.sqrt
    return [sqrt(col[i] * col[i] + row[i] * row[i]) for i in range(n)]


def _enorm(values: list[float], start: int, length: int, orig_length: int) -> float:
    small = 0.5 / _GIANT
    large = _GIANT / orig_length
    s1 = 0.0
    s2 = 0.0
    s3 = 0.0
    max1 = 0.0
    max3 = 0.0
    for i in range(start, start + length):
        v = abs(values[i])
        if v <= small or v >= large:
            if v > small:
                if v > max1:
                    t = max1 / v
                    s1 = 1.0 + s1 * (t * t)
                    max1 = v
                else:
                    t = v / max1
                    s1 += t * t
            elif v > max3:
                t = max3 / v
                s3 = 1.0 + s3 * (t * t)
                max3 = v
            elif v != 0.0:
                t = v / max3
                s3 += t * t
        else:
            s2 += v * v
    if s1 != 0.0:
        return max1 * math.sqrt(s1 + s2 / max1 / max1)
    if s2 != 0.0:
        if s2 >= max3:
            return math.sqrt(s2 * (1.0 + (max3 / s2) * (max3 * s3)))
        return math.sqrt(max3 * (s2 / max3 + max3 * s3))
    return max3 * math.sqrt(s3)


def _qr_factor(
    m_act: int,
    m_orig: int,
    n: int,
    a: list[float],
    perm: list[int],
    diag: list[float],
    col_norms: list[float],
    work: list[float],
) -> None:
    for j in range(n):
        cn = _enorm(a, j * m_act, m_act, m_orig)
        col_norms[j] = cn
        diag[j] = cn
        work[j] = cn
        perm[j] = j
    limit = m_act if m_act < n else n
    for j in range(limit):
        largest = j
        for k in range(j, n):
            if diag[k] > diag[largest]:
                largest = k
        if largest != j:
            base_j = m_act * j
            base_l = m_act * largest
            for i in range(m_act):
                a[i + base_j], a[i + base_l] = a[i + base_l], a[i + base_j]
            diag[largest] = diag[j]
            work[largest] = work[j]
            perm[j], perm[largest] = perm[largest], perm[j]
        base_j = m_act * j
        mag = _enorm(a, base_j + j, m_act - j, m_orig - j)
        if mag == 0.0:
            diag[j] = -mag
            continue
        if a[j + base_j] < 0.0:
            mag = -mag
        for i in range(j, m_act):
            a[i + base_j] /= mag
        a[j + base_j] += 1.0
        for k in range(j + 1, n):
            base_k = m_act * k
            s = 0.0
            for i in range(j, m_act):
                s += a[i + base_j] * a[i + base_k]
            scale = s / a[j + base_j]
            for i in range(j, m_act):
                a[i + base_k] -= scale * a[i + base_j]
            if diag[k] != 0.0:
                ratio = a[j + base_k] / diag[k]
                temp = 1.0 - ratio * ratio
                diag[k] *= math.sqrt(temp if temp > 0.0 else 0.0)
                t = diag[k] / work[k]
                if 0.05 * (t * t) <= _EPSILON:
                    diag[k] = _enorm(a, j + 1 + base_k, m_act - j - 1, m_orig - j - 1)
                    work[k] = diag[k]
        diag[j] = -mag


def _qr_solve(
    n: int,
    r: list[float],
    stride: int,
    perm: list[int],
    diag: list[float],
    qtb: list[float],
    x: list[float],
    sdiag: list[float],
    work: list[float],
) -> None:
    for j in range(n):
        for i in range(j, n):
            r[i + j * stride] = r[j + i * stride]
        x[j] = r[j + j * stride]
        work[j] = qtb[j]
    for j in range(n):
        p = perm[j]
        if diag[p] != 0.0:
            for k in range(j, n):
                sdiag[k] = 0.0
            sdiag[j] = diag[p]
            qtbpj = 0.0
            for k in range(j, n):
                if sdiag[k] == 0.0:
                    continue
                rkk = r[stride * k + k]
                if abs(rkk) < abs(sdiag[k]):
                    cot = rkk / sdiag[k]
                    sine = 0.5 / math.sqrt(0.25 + 0.25 * (cot * cot))
                    cosine = sine * cot
                else:
                    tan = sdiag[k] / rkk
                    cosine = 0.5 / math.sqrt(0.25 + 0.25 * (tan * tan))
                    sine = cosine * tan
                r[stride * k + k] = rkk * cosine + sine * sdiag[k]
                val = cosine * work[k] + sine * qtbpj
                qtbpj = -sine * work[k] + cosine * qtbpj
                work[k] = val
                for i in range(k + 1, n):
                    rik = r[i + stride * k]
                    nxt = cosine * rik + sine * sdiag[i]
                    sdiag[i] = -sine * rik + cosine * sdiag[i]
                    r[i + stride * k] = nxt
        sdiag[j] = r[stride * j + j]
        r[stride * j + j] = x[j]
    singular = n
    for j in range(n):
        if sdiag[j] == 0.0 and singular == n:
            singular = j
        if singular < n:
            work[j] = 0.0
    for j in range(singular - 1, -1, -1):
        s = 0.0
        for i in range(j + 1, singular):
            s += r[i + j * stride] * work[i]
        work[j] = (work[j] - s) / sdiag[j]
    for j in range(n):
        x[perm[j]] = work[j]


def _lm_parameter(
    n: int,
    r: list[float],
    stride: int,
    perm: list[int],
    diag: list[float],
    qtb: list[float],
    delta: float,
    par: float,
    x: list[float],
    sdiag: list[float],
    wa1: list[float],
    wa2: list[float],
) -> float:
    singular = n
    for j in range(n):
        wa1[j] = qtb[j]
        if r[j + j * stride] == 0.0 and singular == n:
            singular = j
        if singular < n:
            wa1[j] = 0.0
    for j in range(singular - 1, -1, -1):
        wa1[j] /= r[j + j * stride]
        for i in range(j):
            wa1[i] -= r[i + j * stride] * wa1[j]
    for j in range(n):
        x[perm[j]] = wa1[j]
    for j in range(n):
        wa2[j] = diag[j] * x[j]
    dxnorm = _enorm(wa2, 0, n, n)
    fp = dxnorm - delta
    if fp <= 0.1 * delta:
        return 0.0
    lower = 0.0
    if singular == n:
        for j in range(n):
            p = perm[j]
            wa1[j] = diag[p] * (wa2[p] / dxnorm)
        for j in range(n):
            s = 0.0
            for i in range(j):
                s += r[i + j * stride] * wa1[i]
            wa1[j] = (wa1[j] - s) / r[j + j * stride]
        mag = _enorm(wa1, 0, n, n)
        lower = fp / delta / mag / mag
    for j in range(n):
        s = 0.0
        for i in range(j + 1):
            s += r[i + j * stride] * qtb[i]
        wa1[j] = s / diag[perm[j]]
    gnorm = _enorm(wa1, 0, n, n)
    upper = gnorm / delta
    if upper == 0.0:
        upper = _DWARF / (delta if delta < 0.1 else 0.1)
    par = min(max(par, lower), upper)
    if par == 0.0:
        par = gnorm / dxnorm
    iteration = 1
    while True:
        if par == 0.0:
            par = max(_DWARF, upper * 0.001)
        root = math.sqrt(par)
        for j in range(n):
            wa1[j] = root * diag[j]
        _qr_solve(n, r, stride, perm, wa1, qtb, x, sdiag, wa2)
        for j in range(n):
            wa2[j] = diag[j] * x[j]
        dxnorm = _enorm(wa2, 0, n, n)
        prev = fp
        fp = dxnorm - delta
        if (
            abs(fp) <= 0.1 * delta
            or (lower == 0.0 and fp <= prev and prev < 0.0)
            or iteration == 10
        ):
            return par
        for j in range(n):
            p = perm[j]
            wa1[j] = diag[p] * (wa2[p] / dxnorm)
        for j in range(n):
            wa1[j] /= sdiag[j]
            for i in range(j + 1, n):
                wa1[i] -= r[i + j * stride] * wa1[j]
        mag = _enorm(wa1, 0, n, n)
        corr = fp / delta / mag / mag
        if fp > 0.0:
            lower = max(lower, par)
        if fp < 0.0:
            upper = min(upper, par)
        par = max(lower, par + corr)
        iteration += 1


def _fit_gaussian_minpack_sparse_weights(
    x: list[float], y: list[float], weights: list[float]
) -> float:
    """Weighted 1D Gaussian MINPACK LMDER fit, returning fitted stddev."""
    n = 3
    m_orig = len(x)
    # Compact rows: always keep indices 0, 1, 2 (Householder pivots) plus all rows with nonzero weight.
    act_x: list[float] = []
    act_y: list[float] = []
    act_w: list[float] = []
    for i in range(m_orig):
        if i < n or weights[i] != 0.0:
            act_x.append(x[i])
            act_y.append(y[i])
            act_w.append(weights[i])
    m = len(act_x)

    params = [100.0, 0.0, 0.01]
    residual = [0.0] * m
    jac = [0.0] * (m * n)
    diag = [0.0] * n
    perm = [0] * n
    qtf = [0.0] * n
    wa1 = [0.0] * n
    wa2 = [0.0] * n
    wa3 = [0.0] * n
    wa4 = [0.0] * m

    exp = math.exp
    isfinite = math.isfinite

    def evaluate(p: list[float], out: list[float]) -> None:
        std = p[2] if p[2] > _GAUSSIAN_MIN_STDDEV else _GAUSSIAN_MIN_STDDEV
        p0 = p[0]
        p1 = p[1]
        std2 = std * std
        for i in range(m):
            dist = act_x[i] - p1
            model = p0 * exp((-0.5 * (dist * dist)) / std2)
            v = act_w[i] * (model - act_y[i])
            if not isfinite(v):
                raise ValueError("Gaussian objective returned a nonfinite value.")
            out[i] = v

    def derivative() -> None:
        p0 = params[0]
        p1 = params[1]
        p2 = params[2]
        std2 = p2 * p2
        std3 = p2 * p2 * p2
        inv_neg_half_std2 = -0.5 / std2
        m2 = m * 2
        for i in range(m):
            dist = act_x[i] - p1
            ex = exp(inv_neg_half_std2 * (dist * dist))
            w = act_w[i]
            jac[i] = w * ex
            jac[i + m] = w * ((p0 * ex * dist) / std2)
            jac[i + m2] = w * ((p0 * ex * (dist * dist)) / std3)

    evaluate(params, residual)
    fnorm = _enorm(residual, 0, m, m_orig)
    par = 0.0
    iteration = 1
    evaluations = 1
    delta = 0.0
    xnorm = 0.0
    ftol = 1.49012e-8
    xtol = 1e-7

    while True:
        derivative()
        _qr_factor(m, m_orig, n, jac, perm, wa1, wa2, wa3)
        if iteration == 1:
            for j in range(n):
                diag[j] = wa2[j] if wa2[j] != 0.0 else 1.0
                wa3[j] = diag[j] * params[j]
            xnorm = _enorm(wa3, 0, n, n)
            delta = 100.0 * xnorm if xnorm != 0.0 else 100.0
        for i in range(m):
            wa4[i] = residual[i]
        for j in range(n):
            base_j = m * j
            if jac[j + base_j] != 0.0:
                s = 0.0
                for i in range(j, m):
                    s += jac[i + base_j] * wa4[i]
                scale = -s / jac[j + base_j]
                for i in range(j, m):
                    wa4[i] += jac[i + base_j] * scale
            jac[j + base_j] = wa1[j]
            qtf[j] = wa4[j]
        gnorm = 0.0
        if fnorm != 0.0:
            for j in range(n):
                p = perm[j]
                if wa2[p] != 0.0:
                    s = 0.0
                    base_j = m * j
                    for i in range(j + 1):
                        s += jac[i + base_j] * (qtf[i] / fnorm)
                    val = abs(s / wa2[p])
                    if val > gnorm:
                        gnorm = val
        if gnorm <= 0.0:
            return params[2] if params[2] > _GAUSSIAN_MIN_STDDEV else _GAUSSIAN_MIN_STDDEV
        for j in range(n):
            if wa2[j] > diag[j]:
                diag[j] = wa2[j]

        while True:
            par = _lm_parameter(n, jac, m, perm, diag, qtf, delta, par, wa1, wa2, wa3, wa4)
            for j in range(n):
                wa1[j] = -wa1[j]
                wa2[j] = params[j] + wa1[j]
                wa3[j] = diag[j] * wa1[j]
            pnorm = _enorm(wa3, 0, n, n)
            if iteration == 1 and pnorm < delta:
                delta = pnorm
            evaluate(wa2, wa4)
            evaluations += 1
            fnorm1 = _enorm(wa4, 0, m, m_orig)
            if 0.1 * fnorm1 < fnorm:
                t = fnorm1 / fnorm
                actual_red = 1.0 - t * t
            else:
                actual_red = -1.0
            wa3[0] = 0.0
            wa3[1] = 0.0
            wa3[2] = 0.0
            for j in range(n):
                step = wa1[perm[j]]
                base_j = m * j
                for i in range(j + 1):
                    wa3[i] += jac[i + base_j] * step
            temp1 = _enorm(wa3, 0, n, n) / fnorm
            temp2 = (math.sqrt(par) * pnorm) / fnorm
            pred_red = temp1 * temp1 + (temp2 * temp2) / 0.5
            dir_deriv = -(temp1 * temp1 + temp2 * temp2)
            ratio = actual_red / pred_red if pred_red != 0.0 else 0.0
            if ratio <= 0.25:
                if actual_red < 0.0:
                    scale = (0.5 * dir_deriv) / (dir_deriv + 0.5 * actual_red)
                else:
                    scale = 0.5
                if 0.1 * fnorm1 >= fnorm or scale < 0.1:
                    scale = 0.1
                delta = scale * min(delta, pnorm / 0.1)
                par /= scale
            elif par == 0.0 or ratio >= 0.75:
                delta = pnorm / 0.5
                par *= 0.5
            if ratio >= 0.0001:
                params[0] = wa2[0]
                params[1] = wa2[1]
                params[2] = wa2[2]
                for j in range(n):
                    wa2[j] = diag[j] * params[j]
                for i in range(m):
                    residual[i] = wa4[i]
                xnorm = _enorm(wa2, 0, n, n)
                fnorm = fnorm1
                iteration += 1
            if (
                (abs(actual_red) <= ftol and pred_red <= ftol and 0.5 * ratio <= 1.0)
                or delta <= xtol * xnorm
                or evaluations >= 100
                or (
                    abs(actual_red) <= _EPSILON
                    and pred_red <= _EPSILON
                    and 0.5 * ratio <= 1.0
                )
                or delta <= _EPSILON * xnorm
                or gnorm <= _EPSILON
            ):
                return (
                    params[2]
                    if params[2] > _GAUSSIAN_MIN_STDDEV
                    else _GAUSSIAN_MIN_STDDEV
                )
            if ratio >= 0.0001:
                break


def _find_thruster_firings(arclength: list[float]) -> list[bool]:
    n = len(arclength)
    if n < 3:
        return [False] * n
    dadt = _gradient1d(arclength)
    d2adt2 = _gradient1d(dadt)

    min_edge = -0.5
    requested_step = 0.0001
    step = (min_edge + requested_step) - min_edge
    n_edges = 10000
    n_bins = n_edges - 1
    edges = [min_edge + i * step for i in range(n_edges)]
    max_edge = edges[n_bins]
    counts = [0.0] * n_bins
    in_range = 0
    isfinite = math.isfinite

    for i in range(n):
        v = d2adt2[i]
        if not isfinite(v) or v < min_edge or v > max_edge:
            continue
        left = 0
        right = n_edges
        while left < right:
            mid = (left + right) >> 1
            if edges[mid] <= v:
                left = mid + 1
            else:
                right = mid
        b = left - 1
        if b >= n_bins:
            b = n_bins - 1
        counts[b] += 1.0
        in_range += 1

    stddev = 0.01
    if in_range > 0:
        density = [0.0] * n_bins
        weights = [0.0] * n_bins
        xbins = [0.0] * n_bins
        sqrt = math.sqrt
        for i in range(n_bins):
            xbins[i] = edges[i + 1] - step
            d = counts[i] / (edges[i + 1] - edges[i]) / in_range
            density[i] = d
            weights[i] = sqrt(d)
        fitted_std = _fit_gaussian_minpack_sparse_weights(xbins, density, weights)
        if isfinite(fitted_std) and fitted_std > 0.0:
            stddev = fitted_std

    def start_or_end(is_start: bool) -> list[bool]:
        thresh = -5.0 * stddev if is_start else 5.0 * stddev
        raw = [False] * n
        numeric = [0.0] * n
        for i in range(n):
            v = d2adt2[i]
            hit = isfinite(v) and (v < thresh if is_start else v > thresh)
            raw[i] = hit
            numeric[i] = 1.0 if hit else 0.0
        grad_raw = _gradient1d(numeric)
        split_points = [i for i in range(n) if grad_raw[i] == 0.0]
        out = [False] * n
        start = 0
        num_splits = len(split_points)
        for s_idx in range(num_splits + 1):
            end = split_points[s_idx] if s_idx < num_splits else n
            if end > start:
                max_abs = -1.0
                for i in range(start, end):
                    if raw[i]:
                        av = abs(dadt[i])
                        if av > max_abs:
                            max_abs = av
                if max_abs >= 0.0:
                    for i in range(start, end):
                        if raw[i] and abs(dadt[i]) == max_abs:
                            out[i] = True
            start = end
        return out

    start_hits = start_or_end(True)
    end_hits = start_or_end(False)
    combined = [start_hits[i] or end_hits[i] for i in range(n)]
    combined_num = [1.0 if combined[i] else 0.0 for i in range(n)]
    grad_comb = _gradient1d(combined_num)
    return [combined[i] and grad_comb[i] >= 0.0 for i in range(n)]


def _compute_window_points(arclength: list[float], windows: int) -> list[int]:
    n = len(arclength)
    if windows == 1:
        return []
    dt = n / windows
    count = math.ceil(n / dt)
    initial_points: list[int] = []
    for k in range(count):
        val = k * dt
        if val < n:
            initial_points.append(int(val))

    thruster_mask = _find_thruster_firings(arclength)
    thruster_indices = [i for i, hit in enumerate(thruster_mask) if hit]
    if thruster_indices:
        snapped: list[int] = []
        for wp in initial_points:
            best_idx = 0
            best_dist = abs(thruster_indices[0] - wp)
            for t in range(1, len(thruster_indices)):
                dist = abs(thruster_indices[t] - wp)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = t
            snapped.append(thruster_indices[best_idx] + 1)
    else:
        snapped = initial_points

    merged = sorted(set(snapped))
    if len(merged) >= 2:
        diffs = [float(merged[i + 1] - merged[i]) for i in range(len(merged) - 1)]
        med_len = _median(diffs, False)
        if math.isfinite(med_len):
            if merged and merged[0] < 0.4 * med_len:
                merged.pop(0)
            if merged and merged[-1] > n - 0.4 * med_len:
                merged.pop()
    return [wp for wp in merged if 0 < wp < n]


def _create_spline_columns(
    x: list[float],
    knots: list[float] | None,
    n_knots: int | None,
    degree: int,
) -> list[list[float]]:
    n = len(x)
    if n == 0:
        return []
    s = sorted(x)
    mn = s[0]
    mx = s[n - 1]
    if not (mx > mn):
        return [[1.0] * n]

    if knots is not None:
        interior = sorted(knots)
    elif n_knots is not None:
        if n_knots < degree + 1:
            raise ValueError(
                f"Spline n_knots ({n_knots}) must be at least {degree + 1} for degree {degree}."
            )
        inside = n_knots - degree - 1
        interior = [
            _quantile_from_sorted(s, (100.0 * ((i + 1) * (1.0 / (inside + 1)))) / 100.0)
            for i in range(inside)
        ]
    else:
        raise ValueError("Pass either knots or n_knots.")

    terms = len(interior) + degree + 1
    full_knots = [mn] * (degree + 1) + interior + [mx] * (degree + 1)
    result = [[0.0] * n for _ in range(terms)]
    basis = [0.0] * (degree + 1)
    prev = [0.0] * (degree + 1)

    for row in range(n):
        xi = x[row]
        interval = degree
        while interval < terms - 1 and xi >= full_knots[interval + 1]:
            interval += 1
        basis[0] = 1.0
        for d in range(1, degree + 1):
            for j in range(d):
                prev[j] = basis[j]
            basis[0] = 0.0
            for j in range(1, d + 1):
                upper = full_knots[interval + j]
                lower = full_knots[interval + j - d]
                if upper == lower:
                    basis[j] = 0.0
                    continue
                weight = prev[j - 1] / (upper - lower)
                basis[j - 1] = _fma(weight, upper - xi, basis[j - 1])
                basis[j] = weight * (xi - lower)
        base_col = interval - degree
        for j in range(degree + 1):
            result[base_col + j][row] = basis[j]
    return result


def _array_split_means(values: list[float], sections: int, is_f32: bool) -> list[float]:
    n = len(values)
    quotient = n // sections
    remainder = n % sections
    means = [0.0] * sections
    start = 0
    for i in range(sections):
        size = quotient + (1 if i < remainder else 0)
        means[i] = _mean_slice(values, start, size, is_f32)
        start += size
    return means


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    lu = [row[:] for row in a]
    pivots = list(range(n))
    fma = _fma
    for k in range(n):
        piv = k
        max_abs = abs(lu[k][k])
        for i in range(k + 1, n):
            v = abs(lu[i][k])
            if v > max_abs:
                max_abs = v
                piv = i
        if max_abs == 0.0 or not math.isfinite(max_abs):
            raise ValueError("SFF regression matrix is singular.")
        if piv != k:
            lu[k], lu[piv] = lu[piv], lu[k]
            pivots[k], pivots[piv] = pivots[piv], pivots[k]
        piv_row = lu[k]
        inv_diag = 1.0 / piv_row[k]
        nz_cols = [j for j in range(k + 1, n) if piv_row[j] != 0.0]
        for i in range(k + 1, n):
            row_i = lu[i]
            factor = row_i[k] * inv_diag
            row_i[k] = factor
            if factor != 0.0:
                neg_f = -factor
                for j in nz_cols:
                    row_i[j] = fma(neg_f, piv_row[j], row_i[j])

    # Forward substitution Ly = Pb
    y = [b[pivots[i]] for i in range(n)]
    for i in range(1, n):
        row_i = lu[i]
        s = y[i]
        for j in range(i):
            if row_i[j] != 0.0:
                s = fma(-row_i[j], y[j], s)
        y[i] = s

    # Back substitution Ux = y
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        row_i = lu[i]
        s = y[i]
        for j in range(i + 1, n):
            if row_i[j] != 0.0:
                s = fma(-row_i[j], x[j], s)
        x[i] = s / row_i[i]
    return x


def _sigma_clip(residuals: list[float], sigma: float) -> list[bool]:
    m = len(residuals)
    clipped = [False] * m
    isfinite = math.isfinite
    for _ in range(5):
        sample = [residuals[r] for r in range(m) if not clipped[r] and isfinite(residuals[r])]
        if not sample:
            break
        center = _median(sample, False)
        limit = sigma * _population_std_slice(sample, 0, len(sample), False)
        lo = center - limit
        hi = center + limit
        changed = False
        for r in range(m):
            if clipped[r]:
                continue
            v = residuals[r]
            if not isfinite(v) or v < lo or v > hi:
                clipped[r] = True
                changed = True
        if not changed:
            break
    return clipped


def sff_correct_core(
    time: list[float],
    flux: list[float],
    flux_error: list[float],
    flux_is_f32: bool,
    flux_error_is_f32: bool,
    centroid_col: list[float],
    centroid_row: list[float],
    windows: int,
    bins: int,
    timescale: float,
    restore_trend: bool,
    random_seed: int,
) -> tuple[list[float], list[float]]:
    """Core Self Flat-Fielding (SFF) corrector matching Lightkurve SFFCorrector."""
    _ = random_seed
    n = len(time)
    if n < 2:
        raise ValueError("SFF requires at least 2 cadences.")
    if len(flux) != n:
        raise ValueError("SFF input time and flux arrays must have the same length.")
    has_err_input = len(flux_error) > 0
    if has_err_input and len(flux_error) != n:
        raise ValueError("SFF input fluxError must match time length.")
    if len(centroid_col) != n or len(centroid_row) != n:
        raise ValueError("SFF centroid_col and centroid_row must match time length.")

    if (
        windows < 1
        or windows > _MAX_WINDOWS
        or bins < 1
        or bins > _MAX_DESIGN_COLUMNS
        or not math.isfinite(timescale)
        or not (timescale > 0.0)
    ):
        raise ValueError("SFF windows, bins, or timescale settings are invalid.")

    degree = 3
    sigma = 5.0
    iterations = 5
    isfinite = math.isfinite

    flux_vals = [_fround(v) for v in flux] if flux_is_f32 else flux
    err_vals = (
        [_fround(v) for v in flux_error]
        if (has_err_input and flux_error_is_f32)
        else flux_error
    )

    has_flux_error = False
    if has_err_input:
        for i in range(n):
            v = err_vals[i]
            if isfinite(v):
                has_flux_error = True
                if v <= 0.0:
                    raise ValueError(
                        "Input light curve contains flux uncertainties smaller than or equal to zero."
                    )

    retained_indices: list[int] = []
    norm_values: list[float] = []
    had_valid_flux = False
    for i in range(n):
        if not isfinite(time[i]) or not isfinite(flux_vals[i]):
            continue
        if has_flux_error and not isfinite(err_vals[i]):
            continue
        had_valid_flux = True
        norm_values.append(flux_vals[i])
        if not isfinite(centroid_col[i]) or not isfinite(centroid_row[i]):
            continue
        retained_indices.append(i)

    m = len(retained_indices)
    if m == 0:
        if had_valid_flux:
            raise ValueError("Centroids contain NaN values.")
        raise ValueError("SFF has no cadences with finite time, flux, and centroids.")
    if m < 2:
        raise ValueError("SFF requires at least 2 valid cadences.")

    t_arr = [0.0] * m
    raw_flux = [0.0] * m
    raw_err = [0.0] * m
    col_arr = [0.0] * m
    row_arr = [0.0] * m
    min_time = math.inf
    max_time = -math.inf
    for idx in range(m):
        src = retained_indices[idx]
        t = time[src]
        t_arr[idx] = t
        if t < min_time:
            min_time = t
        if t > max_time:
            max_time = t
        raw_flux[idx] = flux_vals[src]
        col_arr[idx] = centroid_col[src]
        row_arr[idx] = centroid_row[src]
        if has_flux_error:
            err = err_vals[src]
            if not (err > 0.0):
                raise ValueError(
                    "Input light curve contains flux uncertainties smaller than or equal to zero."
                )
            raw_err[idx] = err
        else:
            raw_err[idx] = 1.0

    if not (max_time > min_time):
        raise ValueError("SFF needs observations at distinct times.")

    raw_mean = _mean_slice(norm_values, 0, len(norm_values), flux_is_f32)
    raw_median = _median(norm_values, flux_is_f32)
    if raw_median == 0.0:
        raise ValueError(
            "Input light curve has NaNs in time or flux. Please remove NaNs before correction."
        )
    should_normalize = isfinite(raw_median) and raw_median != 0.0
    norm_divisor = raw_median if should_normalize else 1.0
    rescale = raw_mean

    working_flux_is_f32 = flux_is_f32
    working_err_is_f32 = has_flux_error and (
        False if (should_normalize and not flux_is_f32) else flux_error_is_f32
    )

    working_flux = [0.0] * m
    working_err = [1.0] * m
    for i in range(m):
        wf = raw_flux[i] / norm_divisor
        working_flux[i] = _fround(wf) if working_flux_is_f32 else wf
        if has_flux_error:
            we = raw_err[i] / norm_divisor
            we = _fround(we) if working_err_is_f32 else we
            if not (we > 0.0) or not isfinite(we):
                raise ValueError(
                    "Input light curve contains flux uncertainties smaller than or equal to zero."
                )
            working_err[i] = we

    baseline = t_arr[m - 1] - t_arr[0] if t_arr[m - 1] - t_arr[0] > 0.0 else max_time - min_time
    knots_ratio = baseline / timescale
    if not isfinite(knots_ratio):
        raise ValueError("SFF timescale produces invalid knot count.")
    n_knots = math.floor(knots_ratio)
    if n_knots < degree + 1:
        raise ValueError(
            f"Spline n_knots ({n_knots}) must be at least {degree + 1} for degree {degree}."
        )
    if n_knots > _MAX_DESIGN_COLUMNS or n_knots * m > _MAX_DESIGN_ELEMENTS:
        raise ValueError("SFF design matrix exceeds column or element limits.")

    arclength = _estimate_arclength(col_arr, row_arr)
    window_points = _compute_window_points(arclength, windows)

    lower_idx = [0] + window_points
    upper_idx = window_points + [m]

    sff_columns: list[list[float]] = []
    sff_prior_mu: list[float] = []
    sff_prior_sigma: list[float] = []

    for w in range(len(lower_idx)):
        a = lower_idx[w]
        b = upper_idx[w]
        if b <= a:
            continue
        win_sorted = sorted(arclength[a:b])
        knots = [
            _quantile_from_sorted(win_sorted, (k * (100.0 / bins)) / 100.0)
            for k in range(1, bins)
        ]
        win_set = set(win_sorted)
        masked_arc = [arclength[i] if arclength[i] in win_set else 0.0 for i in range(m)]
        dm_cols = _create_spline_columns(masked_arc, knots, None, degree)
        if (
            n_knots + len(sff_columns) + len(dm_cols) > _MAX_DESIGN_COLUMNS
            or (n_knots + len(sff_columns) + len(dm_cols)) * m > _MAX_DESIGN_ELEMENTS
        ):
            raise ValueError("SFF design matrix exceeds column or element limits.")
        win_prior_sigma = 10000.0 * _population_std_slice(
            working_flux, a, b - a, working_flux_is_f32
        ) + 1e-6
        for col in dm_cols:
            sff_columns.append(col)
            sff_prior_mu.append(0.0)
            sff_prior_sigma.append(win_prior_sigma)

    spline_columns = _create_spline_columns(t_arr, None, n_knots, degree)
    spline_prior_mu = _array_split_means(working_flux, n_knots, working_flux_is_f32)
    flux_std = _population_std_slice(working_flux, 0, m, working_flux_is_f32)
    spline_sigma_val = 1000.0 * flux_std + 1e-6
    spline_prior_sigma = [spline_sigma_val] * len(spline_columns)

    all_columns = spline_columns + sff_columns
    count = len(all_columns)
    if count > _MAX_DESIGN_COLUMNS:
        raise ValueError("SFF fit exceeds the 2,048-column limit.")
    if count * m > _MAX_DESIGN_ELEMENTS:
        raise ValueError("This SFF design matrix exceeds the 8-million-value limit.")
    if count == 0:
        raise ValueError("SFF regression requires at least one design-matrix column.")

    prior_mu = spline_prior_mu + sff_prior_mu
    prior_sigma = spline_prior_sigma + sff_prior_sigma

    # Precompute row-wise sparse nonzeros and per-row variances / weighted fluxes.
    row_nz_cols: list[list[int]] = []
    row_nz_vals: list[list[float]] = []
    for r in range(m):
        cols_r: list[int] = []
        vals_r: list[float] = []
        for c in range(count):
            v = all_columns[c][r]
            if v != 0.0:
                cols_r.append(c)
                vals_r.append(v)
        row_nz_cols.append(cols_r)
        row_nz_vals.append(vals_r)

    variances = [0.0] * m
    weighted_flux_all = [0.0] * m
    round_wf = working_flux_is_f32 and working_err_is_f32
    for r in range(m):
        e = working_err[r]
        var = _fround(e * e) if working_err_is_f32 else e * e
        variances[r] = var
        wf = working_flux[r] / var
        weighted_flux_all[r] = _fround(wf) if round_wf else wf

    outlier_mask = [False] * m
    coefficients: list[float] = []
    iter_model = [0.0] * m

    for _ in range(iterations):
        selected_rows = [r for r in range(m) if not outlier_mask[r]]
        if not selected_rows:
            raise ValueError("No cadences remain in the SFF fit.")

        precision = [[0.0] * count for _ in range(count)]
        target = [0.0] * count

        fma = _fma
        for r in selected_rows:
            var = variances[r]
            wf = weighted_flux_all[r]
            cols_r = row_nz_cols[r]
            vals_r = row_nz_vals[r]
            nnz = len(cols_r)
            w_vals = [vals_r[k] / var for k in range(nnz)]
            for a in range(nnz):
                ci = vals_r[a]
                i_col = cols_r[a]
                target[i_col] = fma(ci, wf, target[i_col])
                p_row = precision[i_col]
                for b in range(nnz):
                    j_col = cols_r[b]
                    p_row[j_col] = fma(ci, w_vals[b], p_row[j_col])

        for i in range(count):
            sig = prior_sigma[i]
            if isfinite(sig):
                sig2 = sig * sig
                precision[i][i] += 1.0 / sig2
                target[i] += prior_mu[i] / sig2

        coefficients = _solve_linear_system(precision, target)
        for v in coefficients:
            if not isfinite(v):
                raise ValueError("SFF regression fit produced non-finite coefficients.")

        for r in range(m):
            cols_r = row_nz_cols[r]
            vals_r = row_nz_vals[r]
            s = 0.0
            for k in range(len(cols_r)):
                s += vals_r[k] * coefficients[cols_r[k]]
            iter_model[r] = s

        residuals = [working_flux[r] - iter_model[r] for r in range(m)]
        clipped = _sigma_clip(residuals, sigma)
        changed = False
        for r in range(m):
            if clipped[r] and not outlier_mask[r]:
                outlier_mask[r] = True
                changed = True
        if not changed:
            break

    model_median = _median(iter_model, False)
    working_model = [v - model_median for v in iter_model]

    spline_count = len(spline_columns)
    if restore_trend:
        working_spline_model = [0.0] * m
        for r in range(m):
            s = 0.0
            for c in range(spline_count):
                s += spline_columns[c][r] * coefficients[c]
            working_spline_model[r] = s
        trend_median = _median(working_spline_model, False)
        working_corrected = [
            working_flux[i] - working_model[i] + (working_spline_model[i] - trend_median)
            for i in range(m)
        ]
    else:
        working_corrected = [working_flux[i] - working_model[i] for i in range(m)]

    abs_rescale = abs(rescale)
    out_flux = [math.nan] * n
    out_err = [math.nan] * n
    for idx in range(m):
        src = retained_indices[idx]
        out_flux[src] = working_corrected[idx] * rescale
        if has_flux_error:
            we = working_err[idx]
            var = _fround(we * we) if working_err_is_f32 else we * we
            out_err[src] = math.sqrt(var) * abs_rescale
        else:
            out_err[src] = math.nan

    return (out_flux, out_err)


def _decode_float_list(descriptor: dict[str, Any]) -> tuple[list[float], bool]:
    dtype = descriptor["dtype"]
    is_f32 = dtype == "float32"
    raw = descriptor["values"]
    if is_f32:
        out = [
            math.nan if v is None else _fround(float(v))
            for v in raw
        ]
    else:
        out = [math.nan if v is None else float(v) for v in raw]
    return out, is_f32


def prepare_benchmark_callable(
    data: dict[str, Any], options: dict[str, Any]
) -> Callable[[], dict[str, list[float]]]:
    if not data.get("flux") or not data.get("centroidCol") or not data.get("centroidRow"):
        raise ValueError("SFF requires flux and both centroid columns.")

    time_arr, _ = _decode_float_list(data["time"])
    flux_arr, flux_is_f32 = _decode_float_list(data["flux"])
    if data.get("fluxError") is not None:
        flux_err_arr, flux_err_is_f32 = _decode_float_list(data["fluxError"])
    else:
        flux_err_arr, flux_err_is_f32 = [], False
    centroid_col, _ = _decode_float_list(data["centroidCol"])
    centroid_row, _ = _decode_float_list(data["centroidRow"])

    windows = int(options.get("windows", 20))
    bins = int(options.get("bins", 5))
    timescale = float(options.get("timescale", 1.5))
    restore_trend = bool(options.get("restore_trend", False))
    random_seed = int(options.get("random_seed", 42))

    def _run() -> dict[str, list[float]]:
        out_flux, out_flux_error = sff_correct_core(
            time_arr,
            flux_arr,
            flux_err_arr,
            flux_is_f32,
            flux_err_is_f32,
            centroid_col,
            centroid_row,
            windows,
            bins,
            timescale,
            restore_trend,
            random_seed,
        )
        return {
            "flux": out_flux,
            "fluxError": out_flux_error,
        }

    return _run

# >>> fast-anything: sff_core.sff_correct_core >>>
# Uses the verified Rust port. FAST_ANYTHING_DISABLE=1 runs the Python above instead.
# Undo with:  fast-anything disable sff_core.sff_correct_core
def _fast_anything_load():
    import os, sys
    if os.environ.get("FAST_ANYTHING_DISABLE"):
        return None
    lib = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".fast/lib"))
    if lib not in sys.path:
        sys.path.append(lib)
    try:
        from fa_sff_core_sff_correct_core import sff_correct_core
    except ImportError:
        return None
    return sff_correct_core
sff_correct_core = _fast_anything_load() or sff_correct_core
del _fast_anything_load
# <<< fast-anything: sff_core.sff_correct_core <<<

# Keep this outside the generated block: re-running enable regenerates its loader.
import os as _sff_os
if (
    not _sff_os.environ.get("FAST_ANYTHING_DISABLE")
    and sff_correct_core.__module__ != "fa_sff_core_sff_correct_core"
):
    raise ImportError(
        "Missing SFF PyO3 extension; run apps/api/.venv/bin/python "
        "scripts/astro-benchmark/build_native.py --python-only --operation sff, "
        "or set FAST_ANYTHING_DISABLE=1 for the Python reference."
    )
del _sff_os
