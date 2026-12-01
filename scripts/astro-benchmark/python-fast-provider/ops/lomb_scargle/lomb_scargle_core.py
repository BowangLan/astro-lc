# Adapted from Astropy fast LS/NUFFT (BSD-3-Clause); Lightkurve amplitude normalization (MIT).
# https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/timeseries/periodograms/lombscargle/implementations/fast_impl.py
# https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/timeseries/periodograms/lombscargle/implementations/utils.py
# https://github.com/lightkurve/lightkurve/blob/3d79898eff31b261189bd936d4fad8d2f2e4610a/src/lightkurve/periodogram.py
# Upstream license texts are preserved in this operation directory.
"""Pure-Python Astropy 8 low-rank NUFFT Lomb-Scargle amplitude periodogram.

Designed as the clean reference implementation for fast-anything PyO3 porting.
Uses Astropy 8's Ruiz-Antolin & Townsend (2018) low-rank NUFFT with Nfft = next_fast_length(count)
and rank K = 15 (Astropy LUT threshold 2.2e-14) for >1e-13 accuracy relative to the exact DFT.
"""

from __future__ import annotations

import math
import struct
from typing import Any


def lomb_scargle_core(
    time: list[float],
    flux: list[float],
    min_period: float,
    max_period: float,
    frequency_factor: float,
) -> tuple[list[float], list[float]]:
    """Compute Lightkurve equal-weight amplitude Lomb-Scargle periodogram via Astropy 8 LRA NUFFT."""
    if len(time) != len(flux) or len(time) < 3:
        return ([], [])
    if (
        not math.isfinite(min_period)
        or not math.isfinite(max_period)
        or not math.isfinite(frequency_factor)
    ):
        return ([], [])
    if min_period <= 0.0 or max_period <= min_period or frequency_factor <= 0.0:
        return ([], [])

    t_vals: list[float] = []
    y_vals: list[float] = []
    for t_i, y_i in zip(time, flux):
        if math.isfinite(t_i) and math.isfinite(y_i):
            t_vals.append(t_i)
            y_vals.append(y_i)

    n = len(t_vals)
    if n < 3:
        return ([], [])

    span = t_vals[-1] - t_vals[0]
    if not math.isfinite(span) or span <= 0.0:
        return ([], [])

    step = frequency_factor / (5.0 * span)
    if not math.isfinite(step) or step <= 0.0:
        return ([], [])

    inv_min = 1.0 / min_period
    inv_max = 1.0 / max_period
    raw_count = (inv_min - inv_max) / step
    if not math.isfinite(raw_count) or raw_count < 1.0 or raw_count >= 75000.0:
        return ([], [])

    count = 1 + math.floor(raw_count)
    if count < 2 or count > 75000:
        return ([], [])

    period = [1.0 / (inv_min - step * float(i)) for i in range(count)]
    f0 = 1.0 / period[count - 1]
    df = 1.0 / period[count - 2] - f0
    if not (math.isfinite(f0) and math.isfinite(df) and df > 0.0):
        return ([], [])

    t0 = t_vals[0]
    shifted = [t - t0 for t in t_vals]
    min_t = min(shifted)
    max_t_rel = max(shifted) - min_t

    # Next 3-smooth FFT length >= count (mathematically sufficient for LRA NUFFT Type-I).
    size = 1
    while size < count:
        size <<= 1
    if (size // 16) * 9 > count:
        size = (size // 16) * 9
    elif (size // 128) * 81 > count:
        size = (size // 128) * 81
    elif (size // 4) * 3 > count:
        size = (size // 4) * 3
    elif (size // 32) * 27 > count:
        size = (size // 32) * 27

    if not math.isfinite(max_t_rel * (2.0 * df) * size) or max_t_rel * (2.0 * df) * size > 1e14:
        return ([], [])

    inv_n = 1.0 / float(n)
    mean = 0.0
    for v in y_vals:
        mean += v * inv_n
    centered = [(v - mean) * inv_n for v in y_vals]

    # Precompute factorials up to 36 for 8-term Bessel J_m series.
    fact = [1.0] * 37
    for i in range(1, 37):
        fact[i] = fact[i - 1] * float(i)

    # Factor `size` into [optional 2, radix-4 stages, radix-3 stages] matching Rust Stockham plan.
    factors: list[int] = []
    rem = size
    twos = 0
    while rem % 2 == 0:
        twos += 1
        rem //= 2
    if twos % 2 == 1:
        factors.append(2)
        twos -= 1
    for _ in range(twos // 2):
        factors.append(4)
    while rem % 3 == 0:
        factors.append(3)
        rem //= 3

    two_pi = 2.0 * math.pi
    pi = math.pi
    sqrt3_over_2 = 0.86602540378443864676372317075294

    # Stage twiddles for unnormalized Stockham IFFT (+2*pi*i).
    stage_twiddles: list[tuple[int, int, list[float], list[float]]] = []
    m_sub = 1
    for r in factors:
        tw_len = 0 if m_sub == 1 else m_sub * (r - 1)
        tw_c = [0.0] * tw_len
        tw_s = [0.0] * tw_len
        if m_sub > 1:
            step_angle = two_pi / float(m_sub * r)
            for j in range(1, r):
                base = (j - 1) * m_sub
                for k in range(m_sub):
                    ang = step_angle * float(j * k)
                    tw_c[base + k] = math.cos(ang)
                    tw_s[base + k] = math.sin(ang)
        stage_twiddles.append((r, m_sub, tw_c, tw_s))
        m_sub *= r

    # Precompute Chebyshev basis T_q(2k / size - 1) for k = 0..count-1.
    max_rank = 15
    inv_size_2 = 2.0 / float(size)
    t_out_flat = [0.0] * (count * max_rank)
    for k in range(count):
        xk = inv_size_2 * float(k) - 1.0
        base = k * max_rank
        t_out_flat[base] = 1.0
        t_out_flat[base + 1] = xk
        two_xk = 2.0 * xk
        for q in range(1, max_rank - 1):
            t_out_flat[base + q + 1] = two_xk * t_out_flat[base + q] - t_out_flat[base + q - 1]

    yh_re = [0.0] * count
    yh_im = [0.0] * count
    w1_re = [0.0] * count
    w1_im = [0.0] * count
    w2_re = [0.0] * count
    w2_im = [0.0] * count

    buf_re = [0.0] * size
    buf_im = [0.0] * size

    for pass_idx in range(2):
        f_base = f0 if pass_idx == 0 else f0 * 2.0
        df_cur = df if pass_idx == 0 else df * 2.0
        scale_x = df_cur * float(size)

        indices = [0] * n
        errors = [0.0] * n
        gamma = 0.0
        for i in range(n):
            x = (shifted[i] - min_t) * scale_x
            nearest = round(x)
            indices[i] = int(nearest) % size
            err = x - float(nearest)
            errors[i] = err
            ae = abs(err)
            if ae > gamma:
                gamma = ae

        rank = 1 if gamma <= 5e-13 else max_rank

        # Build rank x rank Bessel-Chebyshev coupling matrix C[p, q].
        c_mat = [0.0] * (rank * rank)
        arg = -gamma * pi * 0.5
        half_arg = 0.5 * arg
        neg_half_sq = -(half_arg * half_arg)

        j_vals = [0.0] * rank
        pow_m = 1.0
        for m in range(rank):
            num = pow_m
            acc = 0.0
            for kk in range(8):
                acc += num / (fact[kk] * fact[m + kk])
                num *= neg_half_sq
            j_vals[m] = acc
            pow_m *= half_arg

        for p in range(rank):
            for q in range(rank):
                if (q - p) & 1:
                    continue
                m1 = (p + q) >> 1
                diff = q - p
                m2 = abs(diff) >> 1
                j2 = -j_vals[m2] if (diff < 0 and (m2 & 1)) else j_vals[m2]
                val = 4.0 * j_vals[m1] * j2
                if p == 0:
                    val *= 0.5
                if q == 0:
                    val *= 0.5
                if (q & 3) >= 2:
                    val = -val
                c_mat[p * rank + q] = val

        if pass_idx == 0:
            yh_b_re = [[0.0] * size for _ in range(rank)]
            yh_b_im = [[0.0] * size for _ in range(rank)]
            w1_b_re = [[0.0] * size for _ in range(rank)]
            w1_b_im = [[0.0] * size for _ in range(rank)]
        else:
            w2_b_re = [[0.0] * size for _ in range(rank)]
            w2_b_im = [[0.0] * size for _ in range(rank)]

        inv_gamma = 0.0 if gamma == 0.0 else 1.0 / gamma
        two_pi_fbase = two_pi * f_base
        tp = [0.0] * rank

        if pass_idx == 0:
            for i in range(n):
                err = errors[i]
                if gamma == 0.0:
                    for p in range(rank):
                        tp[p] = 1.0
                else:
                    u = err * inv_gamma
                    tp[0] = 1.0
                    if rank > 1:
                        tp[1] = u
                        two_u = 2.0 * u
                        for p in range(1, rank - 1):
                            tp[p + 1] = two_u * tp[p] - tp[p - 1]
                phi = two_pi_fbase * (shifted[i] - min_t) + pi * err
                cp = math.cos(phi)
                sp = math.sin(phi)
                idx = indices[i]
                hi = centered[i]
                a_y = hi * cp
                b_y = hi * sp
                a_w = inv_n * cp
                b_w = inv_n * sp
                for p in range(rank):
                    w_p = tp[p]
                    yh_b_re[p][idx] += w_p * a_y
                    yh_b_im[p][idx] += w_p * b_y
                    w1_b_re[p][idx] += w_p * a_w
                    w1_b_im[p][idx] += w_p * b_w
        else:
            for i in range(n):
                err = errors[i]
                if gamma == 0.0:
                    for p in range(rank):
                        tp[p] = 1.0
                else:
                    u = err * inv_gamma
                    tp[0] = 1.0
                    if rank > 1:
                        tp[1] = u
                        two_u = 2.0 * u
                        for p in range(1, rank - 1):
                            tp[p + 1] = two_u * tp[p] - tp[p - 1]
                phi = two_pi_fbase * (shifted[i] - min_t) + pi * err
                cp = math.cos(phi)
                sp = math.sin(phi)
                idx = indices[i]
                a_w = inv_n * cp
                b_w = inv_n * sp
                for p in range(rank):
                    w_p = tp[p]
                    w2_b_re[p][idx] += w_p * a_w
                    w2_b_im[p][idx] += w_p * b_w

        # Run Stockham radix-4/2/3 unnormalized IFFT on each grid B[p].
        grid_sets = (
            [(yh_b_re, yh_b_im), (w1_b_re, w1_b_im)]
            if pass_idx == 0
            else [(w2_b_re, w2_b_im)]
        )
        for grids_re, grids_im in grid_sets:
            for p in range(rank):
                src_re = grids_re[p]
                src_im = grids_im[p]
                dst_re = buf_re
                dst_im = buf_im
                for r, m_cur, tw_c, tw_s in stage_twiddles:
                    l_cur = size // (r * m_cur)
                    if r == 4:
                        q1 = size // 4
                        q2 = 2 * q1
                        q3 = 3 * q1
                        if m_cur == 1:
                            for jj in range(l_cur):
                                x0r = src_re[jj]
                                x0i = src_im[jj]
                                x1r = src_re[q1 + jj]
                                x1i = src_im[q1 + jj]
                                x2r = src_re[q2 + jj]
                                x2i = src_im[q2 + jj]
                                x3r = src_re[q3 + jj]
                                x3i = src_im[q3 + jj]
                                s0r = x0r + x2r
                                s0i = x0i + x2i
                                d0r = x0r - x2r
                                d0i = x0i - x2i
                                s1r = x1r + x3r
                                s1i = x1i + x3i
                                d1r = x1r - x3r
                                d1i = x1i - x3i
                                ob = jj * 4
                                dst_re[ob] = s0r + s1r
                                dst_im[ob] = s0i + s1i
                                dst_re[ob + 1] = d0r - d1i
                                dst_im[ob + 1] = d0i + d1r
                                dst_re[ob + 2] = s0r - s1r
                                dst_im[ob + 2] = s0i - s1i
                                dst_re[ob + 3] = d0r + d1i
                                dst_im[ob + 3] = d0i - d1r
                        else:
                            m2 = 2 * m_cur
                            m4 = 4 * m_cur
                            for jj in range(l_cur):
                                in0 = jj * m_cur
                                in1 = in0 + q1
                                in2 = in0 + q2
                                in3 = in0 + q3
                                out0 = jj * m4
                                out1 = out0 + m_cur
                                out2 = out1 + m_cur
                                out3 = out2 + m_cur
                                for kk in range(m_cur):
                                    x0r = src_re[in0 + kk]
                                    x0i = src_im[in0 + kk]
                                    b1r = src_re[in1 + kk]
                                    b1i = src_im[in1 + kk]
                                    b2r = src_re[in2 + kk]
                                    b2i = src_im[in2 + kk]
                                    b3r = src_re[in3 + kk]
                                    b3i = src_im[in3 + kk]
                                    c1 = tw_c[kk]
                                    s1 = tw_s[kk]
                                    c2 = tw_c[m_cur + kk]
                                    s2 = tw_s[m_cur + kk]
                                    c3 = tw_c[m2 + kk]
                                    s3 = tw_s[m2 + kk]
                                    x1r = b1r * c1 - b1i * s1
                                    x1i = b1r * s1 + b1i * c1
                                    x2r = b2r * c2 - b2i * s2
                                    x2i = b2r * s2 + b2i * c2
                                    x3r = b3r * c3 - b3i * s3
                                    x3i = b3r * s3 + b3i * c3
                                    s0r = x0r + x2r
                                    s0i = x0i + x2i
                                    d0r = x0r - x2r
                                    d0i = x0i - x2i
                                    s1r = x1r + x3r
                                    s1i = x1i + x3i
                                    d1r = x1r - x3r
                                    d1i = x1i - x3i
                                    dst_re[out0 + kk] = s0r + s1r
                                    dst_im[out0 + kk] = s0i + s1i
                                    dst_re[out1 + kk] = d0r - d1i
                                    dst_im[out1 + kk] = d0i + d1r
                                    dst_re[out2 + kk] = s0r - s1r
                                    dst_im[out2 + kk] = s0i - s1i
                                    dst_re[out3 + kk] = d0r + d1i
                                    dst_im[out3 + kk] = d0i - d1r
                    elif r == 2:
                        half = size // 2
                        if m_cur == 1:
                            for jj in range(l_cur):
                                ar = src_re[jj]
                                ai = src_im[jj]
                                br = src_re[half + jj]
                                bi = src_im[half + jj]
                                ob = jj * 2
                                dst_re[ob] = ar + br
                                dst_im[ob] = ai + bi
                                dst_re[ob + 1] = ar - br
                                dst_im[ob + 1] = ai - bi
                        else:
                            for jj in range(l_cur):
                                in0 = jj * m_cur
                                in1 = in0 + half
                                out0 = jj * (2 * m_cur)
                                out1 = out0 + m_cur
                                for kk in range(m_cur):
                                    ar = src_re[in0 + kk]
                                    ai = src_im[in0 + kk]
                                    br = src_re[in1 + kk]
                                    bi = src_im[in1 + kk]
                                    tc = tw_c[kk]
                                    ts = tw_s[kk]
                                    tr = br * tc - bi * ts
                                    ti = br * ts + bi * tc
                                    dst_re[out0 + kk] = ar + tr
                                    dst_im[out0 + kk] = ai + ti
                                    dst_re[out1 + kk] = ar - tr
                                    dst_im[out1 + kk] = ai - ti
                    else:
                        third = size // 3
                        two_third = third * 2
                        if m_cur == 1:
                            for jj in range(l_cur):
                                x0r = src_re[jj]
                                x0i = src_im[jj]
                                x1r = src_re[third + jj]
                                x1i = src_im[third + jj]
                                x2r = src_re[two_third + jj]
                                x2i = src_im[two_third + jj]
                                t1r = x1r + x2r
                                t1i = x1i + x2i
                                t2r = x0r - 0.5 * t1r
                                t2i = x0i - 0.5 * t1i
                                t3r = sqrt3_over_2 * (x1r - x2r)
                                t3i = sqrt3_over_2 * (x1i - x2i)
                                ob = jj * 3
                                dst_re[ob] = x0r + t1r
                                dst_im[ob] = x0i + t1i
                                dst_re[ob + 1] = t2r - t3i
                                dst_im[ob + 1] = t2i + t3r
                                dst_re[ob + 2] = t2r + t3i
                                dst_im[ob + 2] = t2i - t3r
                        else:
                            for jj in range(l_cur):
                                in0 = jj * m_cur
                                in1 = in0 + third
                                in2 = in0 + two_third
                                out0 = jj * (3 * m_cur)
                                out1 = out0 + m_cur
                                out2 = out1 + m_cur
                                for kk in range(m_cur):
                                    x0r = src_re[in0 + kk]
                                    x0i = src_im[in0 + kk]
                                    b1r = src_re[in1 + kk]
                                    b1i = src_im[in1 + kk]
                                    b2r = src_re[in2 + kk]
                                    b2i = src_im[in2 + kk]
                                    c1 = tw_c[kk]
                                    s1 = tw_s[kk]
                                    c2 = tw_c[m_cur + kk]
                                    s2 = tw_s[m_cur + kk]
                                    x1r = b1r * c1 - b1i * s1
                                    x1i = b1r * s1 + b1i * c1
                                    x2r = b2r * c2 - b2i * s2
                                    x2i = b2r * s2 + b2i * c2
                                    t1r = x1r + x2r
                                    t1i = x1i + x2i
                                    t2r = x0r - 0.5 * t1r
                                    t2i = x0i - 0.5 * t1i
                                    t3r = sqrt3_over_2 * (x1r - x2r)
                                    t3i = sqrt3_over_2 * (x1i - x2i)
                                    dst_re[out0 + kk] = x0r + t1r
                                    dst_im[out0 + kk] = x0i + t1i
                                    dst_re[out1 + kk] = t2r - t3i
                                    dst_im[out1 + kk] = t2i + t3r
                                    dst_re[out2 + kk] = t2r + t3i
                                    dst_im[out2 + kk] = t2i - t3r
                    src_re, dst_re = dst_re, src_re
                    src_im, dst_im = dst_im, src_im
                if src_re is not grids_re[p]:
                    grids_re[p][:] = src_re
                    grids_im[p][:] = src_im

        # Contract with W[p](k) = sum_q C[p, q] * T_q(2k/size - 1) for k = 0..count-1.
        wp = [0.0] * rank
        need_phase = min_t != 0.0
        for k in range(count):
            t_base = k * max_rank
            for p in range(rank):
                acc = 0.0
                row = p * rank
                start_q = p & 1
                for q in range(start_q, rank, 2):
                    acc += c_mat[row + q] * t_out_flat[t_base + q]
                wp[p] = acc

            if need_phase:
                ang = two_pi * min_t * (f_base + df_cur * float(k))
                cp_k = math.cos(ang)
                sp_k = math.sin(ang)

            if pass_idx == 0:
                re_y = 0.0
                im_y = 0.0
                re_w = 0.0
                im_w = 0.0
                for p in range(0, rank, 2):
                    w = wp[p]
                    re_y += w * yh_b_re[p][k]
                    im_y += w * yh_b_im[p][k]
                    re_w += w * w1_b_re[p][k]
                    im_w += w * w1_b_im[p][k]
                for p in range(1, rank, 2):
                    w = wp[p]
                    re_y += w * yh_b_im[p][k]
                    im_y -= w * yh_b_re[p][k]
                    re_w += w * w1_b_im[p][k]
                    im_w -= w * w1_b_re[p][k]
                if need_phase:
                    yh_re[k] = re_y * cp_k - im_y * sp_k
                    yh_im[k] = re_y * sp_k + im_y * cp_k
                    w1_re[k] = re_w * cp_k - im_w * sp_k
                    w1_im[k] = re_w * sp_k + im_w * cp_k
                else:
                    yh_re[k] = re_y
                    yh_im[k] = im_y
                    w1_re[k] = re_w
                    w1_im[k] = im_w
            else:
                re_w2 = 0.0
                im_w2 = 0.0
                for p in range(0, rank, 2):
                    w = wp[p]
                    re_w2 += w * w2_b_re[p][k]
                    im_w2 += w * w2_b_im[p][k]
                for p in range(1, rank, 2):
                    w = wp[p]
                    re_w2 += w * w2_b_im[p][k]
                    im_w2 -= w * w2_b_re[p][k]
                if need_phase:
                    w2_re[k] = re_w2 * cp_k - im_w2 * sp_k
                    w2_im[k] = re_w2 * sp_k + im_w2 * cp_k
                else:
                    w2_re[k] = re_w2
                    w2_im[k] = im_w2

    # Compute Lightkurve equal-weight amplitude spectrum (floating mean).
    amplitude = [0.0] * count
    sqrt_half = math.sqrt(0.5)
    sqrt_4_over_n = math.sqrt(4.0 / float(n))
    half_n = 0.5 * float(n)
    for k in range(count):
        s_val = w1_im[k]
        c_val = w1_re[k]
        s2_val = w2_im[k]
        c2_val = w2_re[k]
        num_tan = s2_val - 2.0 * s_val * c_val
        den_tan = c2_val - (c_val * c_val - s_val * s_val)
        if den_tan == 0.0:
            if num_tan > 0.0:
                s2w = 1.0
                c2w = 0.0
            elif num_tan < 0.0:
                s2w = -1.0
                c2w = 0.0
            else:
                s2w = 0.0
                c2w = 1.0
        else:
            tangent = num_tan / den_tan
            if abs(tangent) > 1e150:
                s2w = 1.0 if tangent > 0.0 else -1.0
                c2w = 0.0
            else:
                denom = math.sqrt(1.0 + tangent * tangent)
                s2w = tangent / denom
                c2w = 1.0 / denom

        one_plus = 1.0 + c2w
        one_minus = 1.0 - c2w
        cw = sqrt_half * math.sqrt(one_plus if one_plus > 0.0 else 0.0)
        sign_s2w = 1.0 if s2w > 0.0 else (-1.0 if s2w < 0.0 else 0.0)
        sw = sqrt_half * sign_s2w * math.sqrt(one_minus if one_minus > 0.0 else 0.0)

        yc = yh_re[k] * cw + yh_im[k] * sw
        ys = yh_im[k] * cw - yh_re[k] * sw
        cc_term = c_val * cw + s_val * sw
        ss_term = s_val * cw - c_val * sw
        cc = 0.5 * (1.0 + c2_val * c2w + s2_val * s2w) - cc_term * cc_term
        ss = 0.5 * (1.0 - c2_val * c2w - s2_val * s2w) - ss_term * ss_term

        term_c = (yc * yc) / cc if cc > 0.0 else 0.0
        term_s = (ys * ys) / ss if ss > 0.0 else 0.0
        psd = (term_c + term_s) * half_n
        amplitude[count - 1 - k] = math.sqrt(psd if psd > 0.0 else 0.0) * sqrt_4_over_n

    return (period, amplitude)


def _decode_float_list(descriptor: dict[str, Any]) -> list[float]:
    dtype = descriptor["dtype"]
    raw = descriptor["values"]
    if dtype == "float32":
        return [
            math.nan if v is None else struct.unpack("<f", struct.pack("<f", float(v)))[0]
            for v in raw
        ]
    return [math.nan if v is None else float(v) for v in raw]


def _median(values: list[float]) -> float:
    s = sorted(values)
    mid = len(s) // 2
    if len(s) % 2 == 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def prepare_benchmark_callable(data: dict[str, Any], options: dict[str, Any]):
    """Decode benchmark dataset once and return a zero-arg callable for timed runs."""
    time_list = _decode_float_list(data["time"])
    flux_list = _decode_float_list(data["flux"])

    span = time_list[-1] - time_list[0]
    min_period_opt = options.get("minimumPeriod")
    if min_period_opt is None:
        gaps = [
            time_list[i] - time_list[i - 1]
            for i in range(1, len(time_list))
            if time_list[i] > time_list[i - 1]
        ]
        min_period = 2.0 * _median(gaps)
    else:
        min_period = float(min_period_opt)

    max_period_opt = options.get("maximumPeriod")
    max_period = span / 3.0 if max_period_opt is None else float(max_period_opt)
    frequency_factor = float(options.get("frequencyFactor", 1.0))

    def run() -> dict[str, list[float]]:
        period, power = lomb_scargle_core(
            time_list, flux_list, min_period, max_period, frequency_factor
        )
        return {"period": period, "power": power}

    return run

# >>> fast-anything: lomb_scargle_core.lomb_scargle_core >>>
# Uses the verified Rust port. FAST_ANYTHING_DISABLE=1 runs the Python above instead.
# Undo with:  fast-anything disable lomb_scargle_core.lomb_scargle_core
def _fast_anything_load():
    import os, sys
    if os.environ.get("FAST_ANYTHING_DISABLE"):
        return None
    lib = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".fast/lib"))
    if lib not in sys.path:
        sys.path.append(lib)
    try:
        from fa_lomb_scargle_core_lomb_scargle_core import lomb_scargle_core
    except ImportError as exc:
        raise ImportError(
            "Missing lomb_scargle PyO3 extension; run python3 scripts/astro-benchmark/"
            "python-fast-provider/build-owned-ports.py lomb_scargle, or set FAST_ANYTHING_DISABLE=1 "
            "to explicitly use the Python reference."
        ) from exc
    return lomb_scargle_core
lomb_scargle_core = _fast_anything_load() or lomb_scargle_core
del _fast_anything_load
# <<< fast-anything: lomb_scargle_core.lomb_scargle_core <<<
